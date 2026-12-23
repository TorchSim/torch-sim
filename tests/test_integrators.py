import math
import re
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, Literal

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import (
    DEVICE,
    DTYPE,
    IdealGas,
    assert_same,
    make_left_handed,
    md_init,
    reuse_outputs,
)
from torch_sim.integrators import NVTNoseHooverState, initialize_momenta, npt
from torch_sim.integrators.md import (
    SUZUKI_YOSHIDA_WEIGHTS,
    MDState,
    momentum_step,
    nose_hoover_chain_half_step,
    nose_hoover_chain_init,
    nose_hoover_chain_update_masses,
)
from torch_sim.integrators.npt import (
    _cell_basis,
    _exp_phi1,
    _strain_force,
    npt_crescale_triclinic_average_step,
)
from torch_sim.integrators.nvt import NVTVRescaleState, _ou_step, _vrescale_update
from torch_sim.models.einstein import EinsteinModel
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.pair_potential import PairPotentialModel
from torch_sim.quantities import (
    calc_kinetic_energy,
    compute_instantaneous_pressure_tensor,
)
from torch_sim.state import coerce_prng
from torch_sim.units import MetalUnits


DT = torch.tensor(0.001, dtype=DTYPE)
KT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
MULTI_KT = (
    torch.tensor([300, 10_000], dtype=DTYPE, device=DEVICE) * MetalUnits.temperature
)
PRESSURE = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
ZERO_PRESSURE = torch.tensor(0.0, dtype=DTYPE) * MetalUnits.pressure
LANGEVIN_KWARGS = {"alpha": 40 * DT, "cell_alpha": 40 * DT, "b_tau": 1 / (1000 * DT)}
CRESCALE_KWARGS = {
    "tau_p": torch.tensor(0.1, dtype=DTYPE),
    "isothermal_compressibility": torch.tensor(1e-4, dtype=DTYPE),
}


def _run_md[T: MDState](
    state: T,
    model: ModelInterface,
    step_fn: Callable[..., T],
    n_steps: int,
    invariant_fn: Callable[[Any], torch.Tensor] | None = None,
    **step_kwargs: Any,
) -> tuple[T, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run n_steps, returning the final state and per-step energy, T (K), invariant."""
    energies, temperatures, invariants = [], [], []
    for _ in range(n_steps):
        state = step_fn(state=state, model=model, **step_kwargs)
        kT = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(kT / MetalUnits.temperature)
        if invariant_fn is not None:
            invariants.append(invariant_fn(state))
    stacked_invariants = torch.stack(invariants) if invariants else None
    return state, torch.stack(energies), torch.stack(temperatures), stacked_invariants


def _assert_stable_run(
    state: MDState,
    energies: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    temp_tol: float,
    max_energy_std: float = 1.0,
) -> None:
    """Mean T of each system is near 300 K, energies are stable, systems stay apart."""
    target = KT.item() / MetalUnits.temperature
    for mean_temp in temperatures.mean(dim=0):
        assert abs(mean_temp - target) < temp_tol
    for energy_std in energies.std(dim=0):
        assert energy_std < max_energy_std
    n_atoms = 8
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001


def _assert_invariant_conserved(
    invariants: torch.Tensor | None, max_drift: float | list[float]
) -> None:
    """Each system's invariant stays within (its) max_drift in eV of its first value."""
    # A relative spread can't fail for the negative invariants of bound systems
    assert invariants is not None
    drift = (invariants - invariants[0]).abs().max(dim=0).values
    assert torch.all(drift < torch.tensor(max_drift, dtype=DTYPE, device=DEVICE)), drift


@pytest.fixture
def shell_safe_lj_model() -> LennardJonesModel:
    """Ar LJ model whose cutoff lies between fcc neighbor shells (8.32 and 9.11 A).

    The lj_model cutoff is 2% above a shell: when an NPT cell breathes, the shell's
    384 pairs cross it together and their unshifted energies move the invariant by
    0.07 eV, 1000x the integration error.
    """
    return LennardJonesModel(
        sigma=3.405, epsilon=0.0104, cutoff=8.7, device=DEVICE, dtype=DTYPE,
        compute_forces=True, compute_stress=True,
    )  # fmt: skip


@pytest.fixture
def smooth_lj_model() -> PairPotentialModel:
    """Ar LJ model going smoothly to zero at its cutoff, for cells that change shape.

    Their pairs cross an unshifted cutoff one by one and move the invariant by 1e-2 eV.
    """

    def energy(dr: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        idr6 = (3.405 / dr) ** 6
        return 4 * 0.0104 * (idr6**2 - idr6) * (1 - (dr / 8.7) ** 2) ** 3

    return PairPotentialModel(
        energy, cutoff=8.7, device=DEVICE, dtype=DTYPE, compute_stress=True
    )


def _bare_md_state[T: MDState](
    state_cls: type[T], system_idx: torch.Tensor, momenta: torch.Tensor
) -> T:
    """Force-free state of unit-cell systems with random masses and given momenta."""
    n_atoms, n_systems = len(system_idx), int(system_idx.max()) + 1
    return state_cls(
        positions=torch.zeros(n_atoms, 3, dtype=DTYPE),
        masses=torch.rand(n_atoms, dtype=DTYPE) + 0.5,
        cell=torch.eye(3, dtype=DTYPE).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18),
        system_idx=system_idx,
        momenta=momenta,
        forces=torch.zeros(n_atoms, 3, dtype=DTYPE),
        energy=torch.zeros(n_systems, dtype=DTYPE),
    )


@pytest.mark.parametrize("friction", [0.0, 0.5, 50.0])
def test_ou_step_fluctuation_dissipation(friction: float) -> None:
    """The Langevin O step relaxes <p^2/m> to each system's kT by 1 - exp(-2 gamma dt)."""
    system_idx = torch.arange(2).repeat_interleave(20_000)
    state = _bare_md_state(
        MDState, system_idx, torch.ones(len(system_idx), 3, dtype=DTYPE)
    )
    state.momenta *= state.masses.sqrt().unsqueeze(-1)  # p^2/m = 1 for every component
    state.rng = 0
    kT = torch.tensor([0.5, 2.0], dtype=DTYPE)
    gamma = torch.tensor(friction, dtype=DTYPE)
    state = _ou_step(state, torch.tensor(1.0, dtype=DTYPE), kT, gamma)
    decay = math.exp(-2 * friction)
    # the standard error of 60_000 components is below 0.6%
    torch.testing.assert_close(
        state.calc_kT(), decay + (1 - decay) * kT, rtol=0.03, atol=0
    )


@pytest.mark.parametrize("dt_over_tau", [0.7, 50.0])
def test_vrescale_kinetic_energy_statistics(dt_over_tau: float) -> None:
    """A rescale moves each KE toward Gamma(N_f/2, kT) at its system's kT (Bussi A7)."""
    n_systems = 20_000  # of two atoms: N_f = 3 without the center-of-mass motion
    system_idx = torch.arange(n_systems).repeat_interleave(2)
    momenta = torch.randn(2 * n_systems, 3, dtype=DTYPE)
    state = _bare_md_state(NVTVRescaleState, system_idx, momenta)
    state.rng = 0
    kT = torch.tensor([0.5, 2.0], dtype=DTYPE).repeat_interleave(n_systems // 2)
    old_kinetic = 1.5 * state.calc_kT()
    dt = torch.tensor(dt_over_tau, dtype=DTYPE)
    state = _vrescale_update(state, torch.tensor(1.0, dtype=DTYPE), kT, dt)
    kinetic, keep = 1.5 * state.calc_kT(), math.exp(-dt_over_tau)
    for kT_half, old, new in zip(
        (0.5, 2.0), old_kinetic.chunk(2), kinetic.chunk(2), strict=True
    ):
        # for dt >> tau the mean N_f kT / 2 and variance N_f kT^2 / 2 of the canonical
        # distribution, else mixed with the old energies; standard errors are 1% and 3%
        mean = keep * old.mean() + (1 - keep) * 1.5 * kT_half
        var = (
            keep**2 * old.var()
            + (1 - keep) ** 2 * 1.5 * kT_half**2
            + 2 * keep * (1 - keep) * kT_half * old.mean()
        )
        assert new.mean().item() == pytest.approx(mean.item(), rel=0.05)
        assert new.var().item() == pytest.approx(var.item(), rel=0.1)

    # no factor can heat a system at rest, whose kinetic energy it would divide by
    state.momenta[0:2] = 0
    state = _vrescale_update(state, torch.tensor(1.0, dtype=DTYPE), kT, dt)
    assert not state.momenta[:2].any()
    assert state.momenta.isfinite().all()


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "tau_kwargs", "step_kwargs"),
    [
        (ts.nvt_nose_hoover_init, ts.nvt_nose_hoover_step, {"tau": 0.05}, {}),
        (
            ts.npt_nose_hoover_init,
            ts.npt_nose_hoover_step,
            {"t_tau": 0.05, "b_tau": 0.5},
            {"external_pressure": PRESSURE},
        ),
    ],
    ids=["nvt", "npt"],
)
def test_nose_hoover_chain_time_steps(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    tau_kwargs: dict[str, float],
    step_kwargs: dict[str, torch.Tensor],
) -> None:
    """Chains span dt/2 of each step's dt, which may be per-system."""
    for n_weights, weights in SUZUKI_YOSHIDA_WEIGHTS.items():
        assert sum(weights) == pytest.approx(1, abs=1e-14)  # in float32: 1 - 1e-7
        if n_weights > 1:  # the errors of third order in dt cancel
            assert sum(weight**3 for weight in weights) == pytest.approx(0, abs=1e-13)
        assert weights == weights[::-1]  # symmetric, so time reversible
    # 3 systems, so a (3,) dt misbroadcast over the 3 chain links would go unnoticed
    three = ts.concatenate_states([ar_double_sim_state, ar_double_sim_state[0]])
    dts = torch.tensor([0.001, 0.002, 0.003], dtype=DTYPE)
    states = []
    for init_dt in (0.01, dts):  # the chains used to keep their init dt
        three.rng = 42
        states.append(init_fn(three, lj_model, kT=KT, dt=init_dt, **tau_kwargs))
    kwargs = {"model": lj_model, "kT": KT} | step_kwargs
    singles = [states[1][idx] for idx in range(3)]
    for _ in range(10):
        states = [step_fn(state, dt=dts, **kwargs) for state in states]
        singles = [
            step_fn(sub, dt=dt, **kwargs) for sub, dt in zip(singles, dts, strict=True)
        ]
    for attr in ("positions", "momenta", "cell"):
        assert_same(getattr(states[0], attr), getattr(states[1], attr), attr)
        # each system steps as it would alone with its dt
        for idx, single in enumerate(singles):
            assert_same(getattr(states[1][idx], attr), getattr(single, attr), attr)


def test_nose_hoover_chain_half_step() -> None:
    """A half step is undone by -dt, is the identity at dt=0, and follows kT changes."""
    n_systems, system_idx = 3, torch.tensor([0, 0, 1, 1, 2, 2], device=DEVICE)
    gen = torch.Generator().manual_seed(0)
    P = torch.randn(6, 3, dtype=DTYPE, generator=gen).to(DEVICE)
    KE = calc_kinetic_energy(
        momenta=P, masses=torch.ones(6, dtype=DTYPE, device=DEVICE), system_idx=system_idx
    )
    kT = torch.tensor([0.01, 0.02, 0.03], dtype=DTYPE, device=DEVICE)
    tau = torch.tensor([0.05, 0.1, 0.2], dtype=DTYPE, device=DEVICE)
    chain = nose_hoover_chain_init(torch.full((n_systems,), 9, device=DEVICE), kT, tau, 3)
    # Q_j = kT·tau², with the first link also scaled by the 9 DOF
    expected_Q = (kT * tau**2).unsqueeze(-1) * torch.tensor(
        [9.0, 1.0, 1.0], dtype=DTYPE, device=DEVICE
    )
    torch.testing.assert_close(chain.masses, expected_Q, rtol=1e-15, atol=0)
    torch.testing.assert_close(
        nose_hoover_chain_update_masses(chain, 2 * kT).masses,
        2 * expected_Q,
        rtol=1e-15,
        atol=0,
    )
    dts = torch.tensor([0.01, 0.02, 0.03], dtype=DTYPE, device=DEVICE)
    steps = {"chain_steps": 2, "sy_steps": 3}
    # thermal chain momenta, p_xi ~ sqrt(Q·kT)
    p_xi = torch.randn(n_systems, 3, dtype=DTYPE, generator=gen).to(DEVICE)
    chain = replace(chain, momenta=p_xi * torch.sqrt(chain.masses * kT.unsqueeze(-1)))
    scale, chain_fwd = nose_hoover_chain_half_step(KE, chain, kT, dts, **steps)
    assert not torch.allclose(scale, torch.ones_like(scale))
    P_fwd = P * scale[system_idx, None]
    KE_fwd = calc_kinetic_energy(
        momenta=P_fwd,
        masses=torch.ones(6, dtype=DTYPE, device=DEVICE),
        system_idx=system_idx,
    )
    scale_back, chain_back = nose_hoover_chain_half_step(
        KE_fwd, chain_fwd, kT, -dts, **steps
    )
    torch.testing.assert_close(scale * scale_back, torch.ones_like(scale))
    for attr in ("positions", "momenta"):
        torch.testing.assert_close(
            getattr(chain_back, attr), getattr(chain, attr), rtol=0, atol=1e-13
        )
    scale_same, chain_same = nose_hoover_chain_half_step(
        KE, chain, kT, torch.zeros_like(dts), **steps
    )
    assert torch.equal(scale_same, torch.ones_like(scale))
    assert torch.equal(chain_same.momenta, chain.momenta)
    # fewer substeps integrate the same dt less accurately, so the step counts are used
    scale_coarse, _ = nose_hoover_chain_half_step(
        KE, chain, kT, dts, chain_steps=1, sy_steps=1
    )
    assert not torch.equal(scale_coarse, scale)
    for bad in ({"chain_steps": 0, "sy_steps": 3}, {"chain_steps": 1, "sy_steps": 2}):
        with pytest.raises(ValueError, match="Need chain_steps >= 1 and sy_steps in"):
            nose_hoover_chain_half_step(KE, chain, kT, dts, **bad)


@pytest.mark.parametrize(
    "atom_systems",
    [[0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 1, 2, 3]],
    ids=["pairs", "with_single_atoms"],
)
def test_initialize_momenta(atom_systems: list[int]) -> None:
    """Sampled momenta lose their COM motion in multi-atom systems only."""
    system_idx = torch.tensor(atom_systems, device=DEVICE)
    n_atoms = len(system_idx)
    positions = torch.randn(n_atoms, 3, dtype=DTYPE, device=DEVICE)
    masses = torch.rand(n_atoms, dtype=DTYPE, device=DEVICE) + 0.5
    kT = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=DTYPE, device=DEVICE)

    gen = coerce_prng(42, device=DEVICE)
    momenta = initialize_momenta(positions, masses, system_idx, kT, generator=gen)
    assert momenta.shape == positions.shape
    assert momenta.dtype == DTYPE
    assert momenta.device == DEVICE

    generator = torch.Generator(device=DEVICE).manual_seed(42)
    raw_momenta = torch.randn(
        positions.shape, device=DEVICE, dtype=DTYPE, generator=generator
    ) * torch.sqrt(masses * kT[system_idx]).unsqueeze(-1)
    for sys_idx in range(4):
        mask = system_idx == sys_idx
        expected = raw_momenta[mask]  # single atoms keep their momentum
        if mask.sum() > 1:  # the COM velocity is removed from every atom
            system_masses = masses[mask].unsqueeze(-1)
            com_velocity = expected.sum(dim=0) / system_masses.sum()
            expected = expected - system_masses * com_velocity
            zeros = torch.zeros(3, dtype=DTYPE, device=DEVICE)
            assert torch.allclose(momenta[mask].mean(dim=0), zeros, atol=1e-10)
        assert torch.allclose(momenta[mask], expected)


@pytest.mark.parametrize("n_atoms", [2, 4])
@pytest.mark.parametrize("integrator", ["nvt_langevin", "nvt_vrescale"])
def test_tethered_atoms_are_thermalized(integrator: str, n_atoms: int) -> None:
    """Tethers thermalize the center of mass, so all 3N DOF get kT and count, also after
    batches with and without tethers are split and joined."""
    n_systems, kT, dt = 500, 1.0, 0.1
    system_idx = torch.arange(n_systems, device=DEVICE).repeat_interleave(n_atoms)
    sites = ts.SimState(
        positions=torch.zeros(len(system_idx), 3, dtype=DTYPE, device=DEVICE),
        masses=torch.ones(len(system_idx), dtype=DTYPE, device=DEVICE),
        cell=100 * torch.eye(3, dtype=DTYPE, device=DEVICE).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.ones(len(system_idx), dtype=torch.long, device=DEVICE),
        system_idx=system_idx,
    )
    sites.rng = 0
    gas, tethers = IdealGas(), EinsteinModel(sites, 1.0)
    model = SumModel(gas, tethers)
    assert gas.conserves_momentum
    assert not model.conserves_momentum
    init_fn, step_fn = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator(integrator)]
    kwargs = {"gamma": 1.0} if integrator == "nvt_langevin" else {"tau": 1.0}
    state = sites.clone()
    noise = torch.randn(
        state.positions.shape, generator=state.rng, dtype=DTYPE, device=DEVICE
    )
    state.positions = noise  # equilibrium, which must last
    state = init_fn(state=state, model=model, kT=kT)
    samples = []
    for step in range(400):
        state = step_fn(state=state, model=model, dt=dt, kT=kT, **kwargs)
        if step % 5 == 0:
            kinetic = state.momenta.square().mean()
            samples.append(torch.stack((state.positions.square().mean(), kinetic)))
    means = torch.stack(samples).mean(0).tolist()
    assert means == pytest.approx([kT, kT], abs=0.04)

    free = init_fn(state=sites[[0, 1]], model=gas, kT=kT)
    joined = ts.concatenate_states([free, state[[3, 4]]])[[2, 0]]
    n_free = 3 * n_atoms - 3 * joined.momentum_conserving
    assert joined.get_number_of_degrees_of_freedom().tolist() == [3 * n_atoms, n_free]
    resumed = init_fn(state=joined, model=gas, kT=kT)
    assert resumed.get_number_of_degrees_of_freedom().tolist() == [n_free, n_free]


@pytest.mark.parametrize(
    "integrator", ["nve", "nvt_vrescale", "nvt_nose_hoover", "npt_nose_hoover"]
)
def test_resumed_runs_recount_dof(integrator: str) -> None:
    """Runs that continue with another model or constraint count the DOF they now have,
    also in the chains of their thermostats."""

    class TetheredGas(IdealGas):
        """Atoms tied to where they start."""

        conserves_momentum = False
        sites = torch.arange(24, dtype=DTYPE, device=DEVICE).view(8, 3)

        def forward(self, state: ts.SimState, **_kw: object) -> dict[str, torch.Tensor]:
            """Return linear forces, all other outputs stay zero."""
            forces = 0.1 * (self.sites - state.positions)
            return super().forward(state) | {"forces": forces}

    state = ts.SimState(
        positions=TetheredGas.sites.clone(),
        masses=torch.full((8,), 40.0, dtype=DTYPE, device=DEVICE),
        cell=100 * torch.eye(3, dtype=DTYPE, device=DEVICE).repeat(2, 1, 1),
        pbc=True,
        atomic_numbers=torch.full((8,), 18, device=DEVICE),
        system_idx=torch.arange(2, device=DEVICE).repeat_interleave(4),
    )
    state.rng = 0
    free, tethered = IdealGas(), TetheredGas()
    # a sum follows changes of the models in it
    tethers = TetheredGas()
    tethers.conserves_momentum = True
    summed = SumModel(free, tethers)
    tethers.conserves_momentum = False

    kwargs: dict[str, Any] = {"integrator": ts.Integrator(integrator), "n_steps": 3}
    if integrator.startswith("npt"):
        kwargs["external_pressure"] = 0.0

    def run(state: ts.SimState, model: ModelInterface, n_dof: int) -> MDState:
        """Run a few steps and check the DOF that the state and its chain count."""
        state = ts.integrate(state, model, temperature=300, timestep=0.001, **kwargs)
        assert state.get_number_of_degrees_of_freedom().tolist() == [n_dof] * 2
        if "nose_hoover" in integrator:
            chain = state.chain if integrator.startswith("nvt") else state.thermostat
            assert chain.degrees_of_freedom.tolist() == [n_dof] * 2
        return state

    def net_momenta(state: MDState) -> torch.Tensor:
        return state.momenta.view(2, 4, 3).sum(dim=1).norm(dim=1)

    state = run(state, tethered, 12)
    assert (net_momenta(state) > 1e-3).all()
    state = run(state, free, 9)
    assert (net_momenta(state) < 1e-12).all()
    state = run(state, summed, 12)
    state = run(state, free, 9)
    state.constraints = [ts.constraints.FixAtoms(atom_idx=[0, 1, 4, 5])]
    run(state, free, 6)


@pytest.mark.parametrize(
    ("init_fn", "conserves_momentum"),
    [
        (ts.nve_init, True),
        (ts.nvt_vrescale_init, True),
        (ts.nvt_nose_hoover_init, True),
        (ts.npt_nose_hoover_init, True),
        (ts.npt_crescale_init, True),
        (ts.nvt_langevin_init, False),
        (ts.npt_langevin_init, False),
    ],
)
@pytest.mark.parametrize("from_langevin", [False, True])
def test_initial_temperature_matches_target(
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    *,
    conserves_momentum: bool,
    from_langevin: bool,
) -> None:
    """Sampled or continued momenta read the target temperature on average."""
    # Momentum-conserving dynamics drop the COM motion and its 3 DOF, also when
    # continuing from Langevin, whose noise thermalizes it, so Langevin keeps it and
    # counts all 3N DOF. Getting either wrong is off by (N - 1) / N = 0.875 for 8
    # atoms, ~7 standard errors here.
    n_sys, temperature = 256, 40.0
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 1, 1))
    state = ts.io.atoms_to_state([atoms] * n_sys, device=DEVICE, dtype=DTYPE)
    state.rng = 0
    kT = temperature * MetalUnits.temperature
    if from_langevin:  # momenta with COM motion
        state = ts.nvt_langevin_init(state, lj_model, kT=kT)
    md_state = md_init(
        init_fn, state=state, model=lj_model, kT=kT, dt=0.004 * MetalUnits.time
    )

    n_dof = 3 * len(atoms) - (3 if conserves_momentum else 0)
    assert md_state.get_number_of_degrees_of_freedom().tolist() == [n_dof] * n_sys
    total = torch.zeros(n_sys, 3, dtype=DTYPE, device=DEVICE)
    total.index_add_(0, md_state.system_idx, md_state.momenta)
    assert (total.norm(dim=1).max() < 1e-12) == conserves_momentum
    mean_ratio = (md_state.calc_temperature() / temperature).mean().item()
    assert abs(mean_ratio - 1) < 0.05  # ~3 standard errors


@pytest.mark.parametrize(
    (
        "init_fn",
        "step_fn",
        "dt",
        "init_kwargs",
        "step_kwargs",
        "n_steps",
        "temp_tol",
        "strain_shape",
    ),
    [
        pytest.param(
            ts.nvt_langevin_init,
            ts.nvt_langevin_step,
            DT,
            {},
            {},
            100,
            100,
            None,
            id="nvt_langevin",
        ),
        pytest.param(
            ts.nvt_vrescale_init,
            ts.nvt_vrescale_step,
            DT,
            {},
            {},
            100,
            100,
            None,
            id="nvt_vrescale",
        ),
        pytest.param(
            partial(ts.npt_langevin_init, cell_dof="anisotropic"),
            ts.npt_langevin_step,
            DT,
            LANGEVIN_KWARGS,
            {"external_pressure": PRESSURE},
            200,
            150,
            (2, 3),
            id="npt_langevin_anisotropic",
        ),
        pytest.param(
            partial(ts.npt_langevin_init, cell_dof="triclinic"),
            ts.npt_langevin_step,
            DT,
            LANGEVIN_KWARGS,
            {"external_pressure": PRESSURE},
            200,
            150,
            (2, 6),
            id="npt_langevin_triclinic",
        ),
        pytest.param(
            ts.npt_langevin_init,
            ts.npt_langevin_step,
            DT * MetalUnits.time,
            {
                "alpha": DT * MetalUnits.time,
                "cell_alpha": 10 * DT * MetalUnits.time,
                "b_tau": 30 * DT * MetalUnits.time,
            },
            {"external_pressure": PRESSURE},
            200,
            150,
            (2, 1),
            id="npt_langevin_isotropic",
        ),
        pytest.param(
            ts.npt_crescale_init,
            ts.npt_crescale_triclinic_step,
            DT,
            CRESCALE_KWARGS,
            {"external_pressure": PRESSURE},
            200,
            150,
            None,
            id="npt_crescale_triclinic",
        ),
        pytest.param(
            ts.npt_crescale_init,
            ts.npt_crescale_isotropic_step,
            DT,
            CRESCALE_KWARGS,
            {"external_pressure": PRESSURE},
            200,
            150,
            None,
            id="npt_crescale_isotropic",
        ),
    ],
)
def test_thermostat_holds_temperature(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    dt: torch.Tensor,
    init_kwargs: dict[str, Any],
    step_kwargs: dict[str, Any],
    n_steps: int,
    temp_tol: float,
    strain_shape: tuple[int, ...] | None,
) -> None:
    """Each integrator holds 300 K with stable energies and consistent strain cells."""
    ar_double_sim_state.rng = 42
    state = md_init(
        init_fn, state=ar_double_sim_state, model=lj_model, dt=dt, kT=KT, **init_kwargs
    )
    if strain_shape is not None:
        assert state.cell_positions.shape == strain_shape

    state, energies, temperatures, _ = _run_md(
        state, lj_model, step_fn, n_steps, dt=dt, kT=KT, **step_kwargs
    )

    _assert_stable_run(state, energies, temperatures, temp_tol=temp_tol)
    if strain_shape is not None:  # cell reconstruction from strain is consistent
        assert torch.allclose(state.cell, state.current_cell)


def _momenta_drawn_on_cpu(state: ts.SimState) -> torch.Tensor:
    """Momenta at 300 K that are the same on every device, for pinned results."""
    momenta = initialize_momenta(
        state.positions.cpu(),
        state.masses.cpu(),
        state.system_idx.cpu(),
        KT,
        torch.Generator().manual_seed(42),
    )
    return momenta.to(DEVICE)


def test_nvt_nose_hoover(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """NVT Nose-Hoover pins final temperatures, holds 300 K, conserves invariant."""
    momenta = _momenta_drawn_on_cpu(ar_double_sim_state)
    state = ts.nvt_nose_hoover_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT, momenta=momenta
    )
    state, energies, temperatures, invariants = _run_md(
        state,
        lj_model,
        ts.nvt_nose_hoover_step,
        100,
        invariant_fn=lambda state: ts.nvt_nose_hoover_invariant(state, KT),
        dt=DT,
        kT=KT,
    )

    assert torch.allclose(
        temperatures[-1], torch.tensor([305.6361, 305.4769], dtype=DTYPE, device=DEVICE)
    )
    _assert_stable_run(state, energies, temperatures, temp_tol=100.0)
    _assert_invariant_conserved(invariants, max_drift=5e-5)  # 1e-5 here

    # initializing a Nose-Hoover state again continues its chain with the new settings
    assert isinstance(state, NVTNoseHooverState)
    assert state.chain.momenta.abs().min() > 0
    continued = ts.nvt_nose_hoover_init(state, lj_model, dt=DT, kT=KT, tau=50 * DT)
    assert torch.equal(continued.chain.positions, state.chain.positions)
    assert torch.equal(continued.chain.momenta, state.chain.momenta)
    torch.testing.assert_close(continued.chain.tau, 5 * state.chain.tau)
    # which a chain of another length cannot do
    longer = ts.nvt_nose_hoover_init(state, lj_model, dt=DT, kT=KT, chain_length=5)
    assert longer.chain.positions.shape == longer.chain.momenta.shape == (2, 5)
    assert not longer.chain.positions.any()
    assert not longer.chain.momenta.any()


def test_npt_nose_hoover(
    ar_double_sim_state: ts.SimState, shell_safe_lj_model: LennardJonesModel
) -> None:
    """NPT Nose-Hoover pins final temperatures, holds 300 K, conserves invariant."""
    lj_model = shell_safe_lj_model
    pressure = 100 * PRESSURE  # 1000 bar: P V grows by 0.01-0.02 eV with the cells
    momenta = _momenta_drawn_on_cpu(ar_double_sim_state)
    state = ts.npt_nose_hoover_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT, momenta=momenta
    )
    state, energies, temperatures, invariants = _run_md(
        state,
        lj_model,
        ts.npt_nose_hoover_step,
        100,
        invariant_fn=lambda state: ts.npt_nose_hoover_invariant(state, KT, pressure),
        dt=DT,
        kT=KT,
        external_pressure=pressure,
    )

    assert torch.allclose(
        temperatures[-1], torch.tensor([300.0662, 315.1859], dtype=DTYPE, device=DEVICE)
    )
    # NPT allows more energy and invariant fluctuation than NVT due to volume changes
    _assert_stable_run(state, energies, temperatures, temp_tol=100.0, max_energy_std=2.0)
    _assert_invariant_conserved(invariants, max_drift=1.5e-4)  # 3e-5 here

    # another integrator starts from the state's current cell at rest
    langevin_state = ts.npt_langevin_init(state, lj_model, dt=DT, kT=KT)
    assert torch.equal(langevin_state.reference_cell, state.cell)
    assert not langevin_state.cell_positions.any()
    assert not langevin_state.cell_velocities.any()


@pytest.mark.parametrize("cell_dof", ["isotropic", "anisotropic", "triclinic"])
def test_npt_nose_hoover_cell_dof(
    ar_double_sim_state: ts.SimState, smooth_lj_model: PairPotentialModel, cell_dof: Any
) -> None:
    """Each cell_dof moves only its own cell DOF and conserves the invariant, and
    initializing the state again continues it."""
    pressure = 100 * PRESSURE
    kwargs: dict[str, Any] = {"model": smooth_lj_model, "dt": DT, "kT": KT}
    ar_double_sim_state.rng = 42
    start = ts.npt_nose_hoover_init(ar_double_sim_state, cell_dof=cell_dof, **kwargs)
    # orthonormal, so all cell DOF have the same mass, and symmetric, so none rotates
    basis = _cell_basis(start.cell_momentum.shape[1], start)
    assert torch.equal(basis, basis.mT)
    overlap = torch.einsum("kij,lij->kl", basis, basis)
    torch.testing.assert_close(
        overlap, torch.eye(len(basis), dtype=DTYPE, device=DEVICE), rtol=0, atol=1e-15
    )
    exp, _ = _exp_phi1(0.3 * basis)
    torch.testing.assert_close(exp, torch.matrix_exp(0.3 * basis), rtol=0, atol=1e-15)
    state, _, _, invariants = _run_md(
        start.clone(),
        step_fn=ts.npt_nose_hoover_step,
        n_steps=300,
        invariant_fn=lambda state: ts.npt_nose_hoover_invariant(state, KT, pressure),
        external_pressure=pressure,
        **kwargs,
    )
    _assert_invariant_conserved(invariants, max_drift=1e-3)
    deformation = state.cell @ torch.linalg.inv(start.cell)
    stretch = deformation.diagonal(dim1=1, dim2=2)
    shear = deformation - torch.diag_embed(stretch)
    assert (stretch - 1).abs().min() > 1e-5
    # compared per system, so that one wrong system fails
    assert ((stretch.std(dim=1) > 1e-12) == (cell_dof != "isotropic")).all()
    assert ((shear.abs().amax(dim=(1, 2)) > 1e-12) == (cell_dof == "triclinic")).all()

    for new_dof in (None, "isotropic", "anisotropic", "triclinic"):
        again = ts.npt_nose_hoover_init(state, cell_dof=new_dof, **kwargs)
        assert torch.equal(again.thermostat.momenta, state.thermostat.momenta)
        for got, previous in (
            (again.cell_momentum, state.cell_momentum),
            (again.barostat.positions, state.barostat.positions),
            (again.barostat.momenta, state.barostat.momenta),
        ):
            assert previous.all()
            kept = new_dof in {None, cell_dof}
            assert torch.equal(got, previous) if kept else not got.any()


@pytest.mark.parametrize("cell_dof", ["isotropic", "anisotropic", "triclinic"])
def test_npt_langevin_cell_dof(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel, cell_dof: Any
) -> None:
    """Each cell_dof moves only its own cell DOF, and initializing again continues it."""
    kwargs: dict[str, Any] = {"model": lj_model, "dt": DT, "kT": KT}
    ar_double_sim_state.rng = 42
    start = ts.npt_langevin_init(ar_double_sim_state, cell_dof=cell_dof, **kwargs)
    state, *_ = _run_md(
        start.clone(),
        step_fn=ts.npt_langevin_step,
        n_steps=20,
        external_pressure=100 * PRESSURE,
        **kwargs,
    )
    deformation = state.cell @ torch.linalg.inv(start.cell)
    stretch = deformation.diagonal(dim1=1, dim2=2)
    shear = deformation - torch.diag_embed(stretch)
    assert (stretch - 1).abs().min() > 1e-8
    # compared per system, so that one wrong system fails
    assert ((stretch.std(dim=1) > 1e-12) == (cell_dof != "isotropic")).all()
    assert ((shear.abs().amax(dim=(1, 2)) > 1e-12) == (cell_dof == "triclinic")).all()

    n_cell_dof = {"isotropic": 1, "anisotropic": 3, "triclinic": 6}
    new_dofs: tuple[Any, ...] = (None, *n_cell_dof)
    for new_dof in new_dofs:
        again = ts.npt_langevin_init(state, cell_dof=new_dof, **kwargs)
        assert again.cell_positions.shape == (2, n_cell_dof[new_dof or cell_dof])
        torch.testing.assert_close(again.current_cell, state.cell, rtol=1e-14, atol=1e-14)
        kept = new_dof in {None, cell_dof}
        for attr in ("cell_positions", "cell_velocities"):
            got, previous = getattr(again, attr), getattr(state, attr)
            assert previous.all()
            assert torch.equal(got, previous) if kept else not got.any()

    state.set_cell(2 * state.cell, scale_atoms=True)
    with pytest.raises(ValueError, match="reference cell"):
        ts.npt_langevin_init(state, **kwargs)
    with pytest.raises(ValueError, match="reference cell"):
        ts.npt_langevin_step(state, external_pressure=PRESSURE, **kwargs)


@pytest.mark.parametrize("cell_dof", ["isotropic", "triclinic"])
def test_npt_nose_hoover_converges_to_equations_of_motion(
    ar_double_sim_state: ts.SimState, smooth_lj_model: PairPotentialModel, cell_dof: Any
) -> None:
    """All variables approach an independent solution of the MTK equations as dt^2."""
    kT = torch.tensor([300.0, 150.0], dtype=DTYPE, device=DEVICE) * MetalUnits.temperature
    pressure = torch.tensor([1e3, 2e4], dtype=DTYPE, device=DEVICE) * MetalUnits.pressure
    dt, t_tau = torch.tensor([0.2, 2.0], dtype=DTYPE, device=DEVICE)  # 0.2 is 2 fs
    b_tau = torch.tensor([10.0, 14.0], dtype=DTYPE, device=DEVICE)
    # a non-symmetric cell, where a row-vector cell update would show
    deform = torch.tensor(
        [[1.0, 0.03, -0.02], [0.0, 1.01, 0.04], [0.0, 0.0, 0.98]],
        dtype=DTYPE,
        device=DEVICE,
    )
    ar_double_sim_state.cell = deform @ ar_double_sim_state.cell
    ar_double_sim_state.positions = ar_double_sim_state.positions @ deform.T
    ar_double_sim_state.rng = 42
    coupling: dict[str, Any] = {"chain_length": 1, "t_tau": t_tau, "b_tau": b_tau}
    state = ts.npt_nose_hoover_init(
        ar_double_sim_state, smooth_lj_model, kT=kT, dt=dt, cell_dof=cell_dof, **coupling
    )
    basis, eye = (
        _cell_basis(state.cell_momentum.shape[1], state),
        torch.eye(3, device=DEVICE),
    )
    system_idx, masses = state.system_idx, state.masses
    cell_mass = ((state.n_atoms_per_system + 1) * kT * b_tau**2)[:, None]
    state.cell_momentum = cell_mass * torch.linspace(
        -3e-3, 4e-3, len(basis), device=DEVICE
    )
    n_dof = 3.0 * state.n_atoms_per_system - 3

    def variables(state: Any) -> list[torch.Tensor]:
        chains = [state.thermostat.momenta, state.barostat.momenta]
        return [state.positions, state.momenta, state.cell, state.cell_momentum, *chains]

    def derivative(values: list[torch.Tensor]) -> list[torch.Tensor]:
        positions, momenta, cell, cell_momentum, thermostat_p, barostat_p = values
        moved = state.clone()
        moved.positions, moved.cell = positions, cell
        output, volume = smooth_lj_model(moved), torch.linalg.det(cell)
        kwargs: dict[str, Any] = {"masses": masses, "system_idx": system_idx}
        two_kinetic = 2 * calc_kinetic_energy(momenta=momenta, **kwargs)
        pressure_tensor = compute_instantaneous_pressure_tensor(
            momenta=momenta, stress=output["stress"], volumes=volume, **kwargs
        )
        velocity = torch.einsum("sk,kij->sij", cell_momentum / cell_mass, basis)
        drag = thermostat_p[:, 0] / (n_dof * kT * t_tau**2)
        drag = drag + torch.einsum("sii->s", velocity) / n_dof
        isotropic = two_kinetic / n_dof - pressure * volume
        force = volume[:, None, None] * pressure_tensor + isotropic[:, None, None] * eye
        barostat_drag = barostat_p[..., 0] / (kT * b_tau**2)[:, None]
        atom_velocity = velocity[system_idx]
        return [
            momenta / masses[:, None]
            + torch.einsum("nij,nj->ni", atom_velocity, positions),
            output["forces"]
            - torch.einsum("nij,nj->ni", atom_velocity, momenta)
            - drag[system_idx, None] * momenta,
            velocity @ cell,
            torch.einsum("sij,kij->sk", force, basis) - barostat_drag * cell_momentum,
            (two_kinetic - n_dof * kT)[:, None],
            (cell_momentum**2 / cell_mass - kT[:, None])[..., None],
        ]

    def advance(values: list, slopes: list, step: torch.Tensor) -> list[torch.Tensor]:
        return [val + step * slope for val, slope in zip(values, slopes, strict=True)]

    # 4th-order Runge-Kutta in steps of dt/4, whose error is negligible here
    exact = variables(state)
    for _ in range(40):
        slopes = [derivative(exact)]
        for divisor in (8, 8, 4):
            slopes.append(derivative(advance(exact, slopes[-1], dt / divisor)))
        for slope, weight in zip(slopes, (1, 2, 2, 1), strict=True):
            exact = advance(exact, slope, weight * dt / 24)

    errors = []
    for n_steps in (20, 40):
        run, step = state.clone(), 10 * dt / n_steps
        for _ in range(n_steps):
            run = ts.npt_nose_hoover_step(
                run, smooth_lj_model, dt=step, kT=kT, external_pressure=pressure
            )
        pairs = zip(variables(run), exact, strict=True)
        errors.append(torch.stack([(got - want).abs().max() for got, want in pairs]))
    ratio = errors[0] / errors[1]
    torch.testing.assert_close(ratio, torch.full_like(ratio, 4), rtol=0.05, atol=0)


def test_npt_nose_hoover_triclinic_cell_equipartition(
    ar_supercell_sim_state: ts.SimState, smooth_lj_model: PairPotentialModel
) -> None:
    """Every cell DOF reaches its share of kT from a cell at rest."""
    # one barostat chain on the total cell kinetic energy left the shear components of
    # a cold crystal at a quarter of kT/2 after 10 ps
    state = ts.concatenate_states([ar_supercell_sim_state] * 4)
    state.rng = 0
    dt = torch.tensor(0.5, dtype=DTYPE)  # 5 fs
    kT = torch.tensor(30.0, dtype=DTYPE) * MetalUnits.temperature
    kwargs: dict[str, Any] = {"model": smooth_lj_model, "dt": dt, "kT": kT}
    state = ts.npt_nose_hoover_init(
        state, cell_dof="triclinic", t_tau=20 * dt, b_tau=20 * dt, **kwargs
    )
    ratios = []
    for _ in range(400):
        state = ts.npt_nose_hoover_step(state, external_pressure=0.0, **kwargs)
        ratios.append(state.cell_momentum**2 / (state.cell_mass[:, None] * kT))
    # <p^2/(W kT)> = 1 for the lengths and the angles
    lengths, angles = torch.stack(ratios[200:]).split(3, dim=-1)
    assert lengths.mean().item() == pytest.approx(1, abs=0.3)
    assert angles.mean().item() == pytest.approx(1, abs=0.4)


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "init_kwargs", "step_kwargs", "invariant_fn", "max_drift"),
    [
        pytest.param(
            ts.nvt_langevin_init,
            ts.nvt_langevin_step,
            {},
            {},
            None,
            None,
            id="nvt_langevin",
        ),
        pytest.param(
            partial(ts.npt_langevin_init, cell_dof="anisotropic"),
            ts.npt_langevin_step,
            LANGEVIN_KWARGS,
            {"external_pressure": ZERO_PRESSURE},
            None,
            None,
            id="npt_langevin_anisotropic",
        ),
        pytest.param(
            ts.nvt_nose_hoover_init,
            ts.nvt_nose_hoover_step,
            {},
            {},
            lambda state: ts.nvt_nose_hoover_invariant(state, MULTI_KT),
            [1e-4, 2e-3],  # 2e-5 and 4e-4 here
            id="nvt_nose_hoover",
        ),
        pytest.param(
            ts.npt_nose_hoover_init,
            ts.npt_nose_hoover_step,
            {},
            {"external_pressure": ZERO_PRESSURE},
            lambda state: ts.npt_nose_hoover_invariant(state, MULTI_KT, ZERO_PRESSURE),
            # 6e-5 here, and 0.16 at 10^4 K, where pairs still cross the cutoff
            [3e-4, 0.5],
            id="npt_nose_hoover",
        ),
    ],
)
def test_multi_kt(
    ar_double_sim_state: ts.SimState,
    shell_safe_lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    init_kwargs: dict[str, Any],
    step_kwargs: dict[str, Any],
    invariant_fn: Callable[[Any], torch.Tensor] | None,
    max_drift: list[float] | None,
) -> None:
    """Per-system kT targets are each held, with conserved invariants if defined."""
    lj_model = shell_safe_lj_model
    ar_double_sim_state.rng = 42
    state = md_init(
        init_fn,
        state=ar_double_sim_state,
        model=lj_model,
        dt=DT,
        kT=MULTI_KT,
        **init_kwargs,
    )
    _, _, temperatures, invariants = _run_md(
        state, lj_model, step_fn, 200, invariant_fn, dt=DT, kT=MULTI_KT, **step_kwargs
    )

    mean_temps = temperatures.mean(dim=0)
    assert torch.allclose(mean_temps, MULTI_KT / MetalUnits.temperature, rtol=0.5)
    if max_drift is not None:
        _assert_invariant_conserved(invariants, max_drift)


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "pressure_kwargs", "chain_names"),
    [
        (ts.nvt_nose_hoover_init, ts.nvt_nose_hoover_step, {}, ("chain",)),
        (
            ts.npt_nose_hoover_init,
            ts.npt_nose_hoover_step,
            {"external_pressure": ZERO_PRESSURE},
            ("thermostat", "barostat"),
        ),
        (
            partial(ts.npt_nose_hoover_init, cell_dof="triclinic"),
            ts.npt_nose_hoover_step,
            {"external_pressure": ZERO_PRESSURE},
            ("thermostat", "barostat"),
        ),
    ],
    ids=["nvt", "npt", "npt_triclinic"],
)
def test_nose_hoover_multi_equivalent_to_single(
    mixed_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    pressure_kwargs: dict[str, torch.Tensor],
    chain_names: tuple[str, ...],
) -> None:
    """A batch runs like its systems run alone from the same momenta, chains intact."""
    n_steps = 100
    init_kwargs: dict[str, Any] = {"model": lj_model, "dt": DT, "kT": KT}
    kwargs: dict[str, Any] = init_kwargs | pressure_kwargs

    final_temperatures = []
    initial_momenta = []
    for sys_idx in range(mixed_double_sim_state.n_systems):
        sub_state = mixed_double_sim_state[sys_idx]
        sub_state.rng = 42
        state = init_fn(state=sub_state, **init_kwargs)
        initial_momenta.append(state.momenta.clone())
        state, _, temperatures, _ = _run_md(
            state, step_fn=step_fn, n_steps=n_steps, **kwargs
        )
        final_temperatures.append(temperatures[-1])

    mixed_double_sim_state.rng = 42
    state = init_fn(
        state=mixed_double_sim_state,
        momenta=torch.concat(initial_momenta),
        **init_kwargs,
    )
    state, _, temperatures, _ = _run_md(state, step_fn=step_fn, n_steps=n_steps, **kwargs)
    assert torch.allclose(torch.concat(final_temperatures), temperatures[-1])

    # Slicing, splitting and .to() keep each system's own chains
    for chain_name in chain_names:
        chain = getattr(state, chain_name)
        torch.testing.assert_close(
            getattr(state[1], chain_name).momenta, chain.momenta[1:]
        )
        rejoined = getattr(ts.concatenate_states(state.split()), chain_name)
        torch.testing.assert_close(rejoined.momenta, chain.momenta)
        float32_chain = getattr(state.to(dtype=torch.float32), chain_name)
        assert float32_chain.momenta.dtype == torch.float32


@pytest.mark.parametrize(
    "integrator_name", ["npt_crescale_isotropic", "npt_crescale_triclinic"]
)
def test_npt_crescale_default_coupling_is_stable(integrator_name: str) -> None:
    """The default barostat coupling keeps the cell finite and its volume stable."""
    # With tau_p = 3 * dt the barostat relaxed pressure within a single step,
    # integrating the virial-pressure noise of a small cell as signal: this
    # equilibrated LJ solid tripled in volume within ~4 steps. Guidance puts the
    # barostat time at 10^2-10^4 timesteps (GROMACS tau-p 5 ps, LAMMPS "a Pdamp of
    # around 1000 timesteps"). The local reduced-unit LJ model is stiff enough for
    # the default compressibility (1e-6 bar^-1 ~ 100 GPa); the softer lj_model
    # fixture lengthens the effective coupling time (only beta/tau_p enters the
    # equations of motion) and masks the instability.
    model = LennardJonesModel(
        sigma=1.0,
        epsilon=1.0,
        cutoff=1.2,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )
    atoms = bulk("Ar", "fcc", a=2**0.5 * 2 ** (1 / 6)).repeat((3, 3, 3))
    state = ts.io.atoms_to_state([atoms], device=DEVICE, dtype=DTYPE)
    state.rng = 42

    step_fn = getattr(ts, f"{integrator_name}_step")
    dt = torch.tensor(0.002, dtype=DTYPE)
    kT = torch.tensor(5.0, dtype=DTYPE) * MetalUnits.temperature
    # Hold the system at its own pressure: any volume runaway is the barostat's
    # doing, not a response to a genuine pressure imbalance.
    external_pressure = torch.tensor(0.0, dtype=DTYPE)

    state = ts.npt_crescale_init(state=state, model=model, dt=dt, kT=kT)
    initial_volume = state.volume.clone()

    for step in range(100):
        state = step_fn(
            state=state, model=model, dt=dt, kT=kT, external_pressure=external_pressure
        )
        assert torch.isfinite(state.cell).all(), (
            f"{integrator_name}: non-finite cell at step {step + 1} with default "
            "barostat coupling"
        )

    ratio = (state.volume / initial_volume).tolist()
    assert all(0.5 < r < 2.0 for r in ratio), (
        f"{integrator_name}: default barostat changed the volume by {ratio} in "
        "100 steps at the system's own pressure"
    )


@pytest.mark.parametrize(
    ("tau_p", "compressibility"),
    [
        (
            torch.tensor([0.1, 0.05], dtype=DTYPE, device=DEVICE),
            torch.tensor([1e-4, 5e-5], dtype=DTYPE, device=DEVICE),
        ),
        (0.1, 1e-4),
    ],
    ids=["per_system", "scalar"],
)
def test_npt_crescale_init_per_system_coupling(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    tau_p: float | torch.Tensor,
    compressibility: float | torch.Tensor,
) -> None:
    """tau_p and isothermal_compressibility are stored per system, scalars broadcast."""
    # A ``x or default`` guard broke this: a multi-element tensor raises "Boolean
    # value of Tensor with more than one value is ambiguous"
    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=DT,
        kT=KT,
        tau_p=tau_p,
        isothermal_compressibility=compressibility,
    )
    for value, stored in (
        (tau_p, state.tau_p),
        (compressibility, state.isothermal_compressibility),
    ):
        expected = torch.as_tensor(value, dtype=DTYPE, device=DEVICE).expand(
            ar_double_sim_state.n_systems
        )
        torch.testing.assert_close(stored, expected)
        if isinstance(value, float):
            stored[0] = 2 * value
            assert stored[1] == value
            stored[0] = value

    # The steps' thermostat tau had the same ``tau or default`` guard. At kT=0 the
    # steps are noise-free, so a batched step with per-system tau matches each system
    # stepped alone with its own tau (to ~2 ulp from batched 3x3 matrix_exp/inverse).
    taus = torch.tensor([0.1, 0.2], dtype=DTYPE, device=DEVICE)
    zero = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
    kwargs = {"model": lj_model, "dt": DT, "kT": zero, "external_pressure": zero}
    for step_name in ("triclinic", "triclinic_average", "isotropic"):
        step_fn = getattr(npt, f"npt_crescale_{step_name}_step")
        stepped = step_fn(state=state.clone(), tau=taus, **kwargs)
        for idx, tau in enumerate(taus):
            single = step_fn(state=state[idx], tau=tau, **kwargs)
            for attr in ("positions", "momenta", "cell"):
                torch.testing.assert_close(
                    getattr(stepped[idx], attr),
                    getattr(single, attr),
                    rtol=1e-14,
                    atol=1e-14,
                )


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "pressure", "wrong_shape"),
    [
        (
            ts.npt_crescale_init,
            ts.npt_crescale_triclinic_step,
            torch.tensor([[0, 1, 2], [1, 3, 4], [2, 4, 5]], dtype=DTYPE) * 1e-4,
            (3, 3, 3),
        ),
        (
            partial(ts.npt_langevin_init, cell_dof="triclinic"),
            ts.npt_langevin_step,
            torch.tensor([[0, 1, 2], [1, 3, 4], [2, 4, 5]], dtype=DTYPE) * 1e-4,
            (3, 3, 3),
        ),
        (  # C-rescale scalar pressures; the average barostat takes no stress
            ts.npt_crescale_init,
            npt_crescale_triclinic_average_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (3, 3),
        ),
        (
            ts.npt_crescale_init,
            ts.npt_crescale_isotropic_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (3,),
        ),
        (
            ts.npt_langevin_init,
            ts.npt_langevin_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (2, 1),
        ),
        (
            ts.npt_nose_hoover_init,
            ts.npt_nose_hoover_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (3,),
        ),
    ],
    ids=[
        "triclinic",
        "langevin-triclinic",
        "triclinic-average",
        "isotropic",
        "langevin",
        "nose-hoover",
    ],
)
def test_npt_steps_share_a_bare_pressure_across_systems(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    pressure: torch.Tensor,
    wrong_shape: tuple[int, ...],
) -> None:
    """One system's pressure, with or without a leading dim of 1, acts on every system
    like the same pressure given per system; other shapes raise."""
    n_systems = ar_double_sim_state.n_systems
    finals = []
    for shape in (pressure, pressure[None], pressure.expand(n_systems, *pressure.shape)):
        ar_double_sim_state.rng = 5
        state = init_fn(state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT)
        for _ in range(3):
            state = step_fn(state, lj_model, dt=DT, kT=KT, external_pressure=shape)
        finals.append(state)
    for final in finals[1:]:
        for attr in ("positions", "momenta", "cell"):
            assert_same(getattr(final, attr), getattr(finals[0], attr), attr)
    momenta, rng_state = state.momenta.clone(), state.rng.get_state()
    with pytest.raises(ValueError, match=rf"got {re.escape(str(wrong_shape))}"):
        step_fn(state, lj_model, dt=DT, kT=KT, external_pressure=torch.zeros(wrong_shape))
    assert torch.equal(state.momenta, momenta)
    assert torch.equal(state.rng.get_state(), rng_state)


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "name", "on_init"),
    [
        (ts.nvt_langevin_init, ts.nvt_langevin_step, "gamma", False),
        (ts.npt_langevin_init, ts.npt_langevin_step, "alpha", True),
    ],
)
def test_langevin_friction_of_shape_1_is_shared(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    name: str,
    *,
    on_init: bool,
) -> None:
    """A friction of shape (1,) acts on every system like the same scalar."""
    step_kwargs = {"external_pressure": ZERO_PRESSURE} if on_init else {}
    finals = []
    for value in (10.0, torch.tensor([10.0], dtype=DTYPE)):
        ar_double_sim_state.rng = 3
        setting = {name: value}
        state = md_init(
            init_fn,
            state=ar_double_sim_state,
            model=lj_model,
            dt=DT,
            kT=KT,
            **(setting if on_init else {}),
        )
        for _ in range(3):
            state = step_fn(
                state,
                lj_model,
                dt=DT,
                kT=KT,
                **step_kwargs,
                **({} if on_init else setting),
            )
        finals.append(state)
    for attr in ("positions", "momenta", "cell"):
        assert_same(getattr(finals[0], attr), getattr(finals[1], attr), attr)


def test_npt_crescale_triclinic_shear(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Triclinic crescale deforms the cell under shear stress, moving atoms along."""
    # Full 3x3 external pressure tensor with shear components
    p_hydro = 10.0 * MetalUnits.pressure
    shear = 1.0 * MetalUnits.pressure
    external_pressure = torch.tensor(  # leading dim 1: shared by both systems
        [
            [
                [p_hydro, shear, 0.0],
                [shear, p_hydro, 0.0],
                [0.0, 0.0, p_hydro],
            ]
        ],
        dtype=DTYPE,
        device=DEVICE,
    )

    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT, **CRESCALE_KWARGS
    )
    assert state.initial_cell is not None
    assert state.initial_cell_inv is not None
    assert state.initial_volume is not None
    initial_cell = state.cell.clone()
    state, energies, temperatures, _ = _run_md(
        state,
        lj_model,
        ts.npt_crescale_triclinic_step,
        200,
        dt=DT,
        kT=KT,
        external_pressure=external_pressure,
    )
    _assert_stable_run(state, energies, temperatures, temp_tol=150.0)
    cell_change = torch.norm(state.cell - initial_cell)
    assert cell_change > 1e-6, "Cell should have changed under shear stress"

    # With no forces or noise and tiny momenta, atoms must move with the cell
    free_model = LennardJonesModel(
        sigma=3.405, epsilon=0.0, device=DEVICE, dtype=DTYPE, compute_stress=True
    )
    zero_kT = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
    free_state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=free_model,
        dt=DT,
        kT=zero_kT,
        tau_p=10 * DT,
        isothermal_compressibility=torch.tensor(1.0, dtype=DTYPE, device=DEVICE),
    )
    free_state.momenta = torch.full_like(free_state.momenta, 1e-9)

    def frac_positions(state: ts.SimState) -> torch.Tensor:
        cells = state.cell[state.system_idx]
        return torch.linalg.solve(cells, state.positions.unsqueeze(-1)).squeeze(-1)

    frac_before = frac_positions(free_state)
    free_state = ts.npt_crescale_triclinic_step(
        state=free_state,
        model=free_model,
        dt=DT,
        kT=zero_kT,
        external_pressure=1e4 * external_pressure,
    )
    torch.testing.assert_close(
        frac_positions(free_state), frac_before, atol=1e-10, rtol=0
    )
    # The rotation-free update keeps the upper-triangular cells upper-triangular
    assert torch.all(free_state.cell.tril(-1) == 0)

    # The same crystal in another lattice basis must deform the same way
    basis_change = torch.tensor(
        [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE, device=DEVICE
    )
    shear_strain = torch.tensor(
        [[1.0, 0.05, 0.0], [0.0, 1.0, 0.02], [0.0, 0.0, 0.97]], dtype=DTYPE, device=DEVICE
    )
    deviatoric_pressure = MetalUnits.pressure * torch.diag(
        torch.tensor([1e4, 0.0, -1e4], dtype=DTYPE, device=DEVICE)
    ).unsqueeze(0)  # leading dim 1: shared by all systems
    deformations = []
    for basis in (torch.eye(3, dtype=DTYPE, device=DEVICE), basis_change):
        crystal = ts.io.atoms_to_state(
            bulk("Ar", "fcc", a=5.26, cubic=True), DEVICE, DTYPE
        )
        crystal.cell = crystal.cell @ basis
        crystal = ts.npt_crescale_init(
            state=crystal,
            model=free_model,
            dt=DT,
            kT=zero_kT,
            tau_p=10 * DT,
            isothermal_compressibility=torch.tensor(1e-2, dtype=DTYPE, device=DEVICE),
        )
        crystal.momenta = torch.full_like(crystal.momenta, 1e-9)
        # Shear away from the reference cell, moving the atoms with it
        crystal.cell = shear_strain @ crystal.cell
        crystal.positions = crystal.positions @ shear_strain.T
        cell_before = crystal.cell.clone()
        crystal = ts.npt_crescale_triclinic_step(
            state=crystal,
            model=free_model,
            dt=DT,
            kT=zero_kT,
            external_pressure=deviatoric_pressure,
        )
        deformations.append(crystal.cell @ torch.linalg.inv(cell_before))
    torch.testing.assert_close(deformations[0], deformations[1], atol=1e-12, rtol=0)


def test_npt_nose_hoover_step_accepts_float_inputs(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """NPT Nose-Hoover takes float inputs and heats from a kT=0 start without NaN."""
    # A kT=0 init gave zero cell and chain masses and a 0/0 NaN barostat KE
    kwargs: dict[str, Any] = {"model": lj_model, "dt": 0.001, "external_pressure": 0.0}
    state = ts.npt_nose_hoover_init(ar_double_sim_state, lj_model, kT=0.0, dt=0.001)
    for _ in range(3):
        state = ts.npt_nose_hoover_step(state, kT=300 * MetalUnits.temperature, **kwargs)
    assert state.positions.shape == state.momenta.shape == (state.n_atoms, 3)
    barostat_p = state.barostat.momenta
    for tensor in (state.positions, state.momenta, state.cell, barostat_p):
        assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("atoms_per_system", [(2, 2), (2, 2, 2), (1, 3), (1, 2, 3)])
@pytest.mark.parametrize("per_system_dt", [False, True])
def test_nve_free_particle_timestep(
    atoms_per_system: tuple[int, ...], *, per_system_dt: bool
) -> None:
    """Free particles move isotropically with their own system's timestep."""
    n_systems, n_atoms = len(atoms_per_system), sum(atoms_per_system)
    positions = torch.zeros(n_atoms, 3, dtype=DTYPE, device=DEVICE)
    positions[:, 0] = torch.cat(
        [
            2.0 * torch.arange(count, dtype=DTYPE, device=DEVICE)
            for count in atoms_per_system
        ]
    )
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(n_atoms, dtype=DTYPE, device=DEVICE),
        cell=(10.0 * torch.eye(3, dtype=DTYPE, device=DEVICE)).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18, device=DEVICE),
        system_idx=torch.arange(n_systems, device=DEVICE).repeat_interleave(
            torch.tensor(atoms_per_system, device=DEVICE)
        ),
    )
    free_model = LennardJonesModel(
        sigma=1.0, epsilon=0.0, dtype=DTYPE, cutoff=3.0, device=DEVICE
    )
    state = ts.nve_init(state, free_model, kT=0.0)
    state.momenta = torch.ones_like(state.momenta)
    initial_positions = state.positions.clone()
    dt = (
        torch.tensor([0.1, 0.2, 0.3][:n_systems], dtype=DTYPE, device=DEVICE)
        if per_system_dt
        else 0.2
    )

    state = ts.nve_step(state, free_model, dt=dt)

    for system in range(n_systems):
        displacement = [0.1, 0.2, 0.3][system] if per_system_dt else 0.2
        torch.testing.assert_close(
            (state.positions - initial_positions)[state.system_idx == system],
            torch.full(
                (atoms_per_system[system], 3), displacement, dtype=DTYPE, device=DEVICE
            ),
        )
    torch.testing.assert_close(state.momenta, torch.ones_like(state.momenta))


@pytest.mark.parametrize("atoms_per_system", [(2, 2), (2, 2, 2), (1, 3), (1, 2, 3)])
@pytest.mark.parametrize("per_system_dt", [False, True])
def test_momentum_step_timestep(
    atoms_per_system: tuple[int, ...], *, per_system_dt: bool
) -> None:
    """Constant forces advance every momentum component by its system's dt."""
    n_systems, n_atoms = len(atoms_per_system), sum(atoms_per_system)
    state = MDState(
        positions=torch.zeros(n_atoms, 3, dtype=DTYPE),
        masses=torch.ones(n_atoms, dtype=DTYPE),
        cell=torch.eye(3, dtype=DTYPE).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18),
        system_idx=torch.arange(n_systems).repeat_interleave(
            torch.tensor(atoms_per_system)
        ),
        momenta=torch.zeros(n_atoms, 3, dtype=DTYPE),
        forces=torch.ones(n_atoms, 3, dtype=DTYPE),
        energy=torch.zeros(n_systems, dtype=DTYPE),
    )
    dt = torch.tensor([0.1, 0.2, 0.3][:n_systems], dtype=DTYPE) if per_system_dt else 0.2

    state = momentum_step(state, dt)

    for system in range(n_systems):
        increment = [0.1, 0.2, 0.3][system] if per_system_dt else 0.2
        torch.testing.assert_close(
            state.momenta[state.system_idx == system],
            torch.full((atoms_per_system[system], 3), increment, dtype=DTYPE),
        )


def test_nve(ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel) -> None:
    """NVE conserves the potential energy of each system to 1e-4 eV over 100 steps."""
    ar_double_sim_state.rng = 42
    state = ts.nve_init(state=ar_double_sim_state, model=lj_model, kT=KT)
    _, energies, _, _ = _run_md(state, lj_model, ts.nve_step, 100, dt=DT)
    for traj in energies.T:
        assert torch.allclose(traj, traj[0], atol=1e-4)


@pytest.mark.parametrize(
    "sim_state_fixture_name", ["casio3_sim_state", "ar_supercell_sim_state"]
)
def test_compare_single_vs_batched_integrators(
    sim_state_fixture_name: str,
    request: pytest.FixtureRequest,
    lj_model: LennardJonesModel,
) -> None:
    """NVE from rest gives the same trajectory alone and batched (PBC wrapping)."""
    # casio3 has a triclinic cell, added after #171
    sim_state = request.getfixturevalue(sim_state_fixture_name)
    final_states = []
    for init_state in (sim_state, ts.concatenate_states([sim_state, sim_state])):
        state = ts.nve_init(
            state=init_state,
            model=lj_model,
            kT=torch.tensor(100.0) * MetalUnits.temperature,
        )
        state.momenta = torch.zeros_like(state.momenta)  # start from rest
        state, *_ = _run_md(state, lj_model, ts.nve_step, 100, dt=torch.tensor(0.001))
        final_states.append(state)

    single_state, batched_state = final_states
    for final_state in (batched_state[0], batched_state[1]):
        for attr in ("positions", "momenta", "forces", "masses", "cell", "energy"):
            torch.testing.assert_close(
                getattr(single_state, attr), getattr(final_state, attr)
            )


@pytest.mark.parametrize(
    ("init_name", "step_name", "kinds", "init_kwargs", "step_kwargs"),
    [
        (  # zero particle and cell friction zero the GJF noise
            "npt_langevin_init",
            "npt_langevin_step",
            ("isotropic", "anisotropic", "triclinic"),
            {"alpha": 0, "cell_alpha": 0},
            {},
        ),
        (  # kT = 0 zeroes the barostat noise and makes the thermostat a plain damping
            "npt_crescale_init",
            "npt_crescale_{}_step",
            ("isotropic", "triclinic", "triclinic_average"),
            CRESCALE_KWARGS,
            {"kT": 0.0, "tau": 1.0},
        ),
    ],
    ids=["langevin", "crescale"],
)
def test_npt_per_system_dt(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_name: str,
    step_name: str,
    kinds: tuple[str, ...],
    init_kwargs: dict[str, Any],
    step_kwargs: dict[str, Any],
) -> None:
    """With per-system dt and pressure each system steps exactly as it would alone."""
    # 3 systems: a (3,) dt broadcast over the Cartesian axes instead of raising
    three = ts.concatenate_states([ar_double_sim_state, ar_double_sim_state[0]])
    three.rng = 42
    dts = torch.tensor([0.001, 0.002, 0.003], dtype=DTYPE)
    kwargs = {"model": lj_model, "kT": KT} | step_kwargs
    for kind in kinds:
        pressures = PRESSURE + 1e-3 * torch.arange(3, dtype=DTYPE)
        step_fn = getattr(npt, step_name.format(kind))
        cell_dof = {"cell_dof": kind} if step_name == "npt_langevin_step" else {}
        state = getattr(npt, init_name)(
            three, lj_model, kT=KT, dt=dts, **cell_dof, **init_kwargs
        )
        singles = [state[idx] for idx in range(state.n_systems)]
        for _ in range(10):
            state = step_fn(state, dt=dts, external_pressure=pressures, **kwargs)
            singles = [
                step_fn(sub, dt=dt, external_pressure=pressure, **kwargs)
                for sub, dt, pressure in zip(singles, dts, pressures, strict=True)
            ]
        # bit-exact also for the triclinic kinds: tsm.matrix_exp evaluates a lone matrix
        # on the batched path, and the CPU 3x3 inverse doesn't depend on the batch size
        for idx, single in enumerate(singles):
            for attr in ("positions", "momenta", "cell"):
                assert_same(getattr(state[idx], attr), getattr(single, attr), attr)


@pytest.mark.parametrize("cell_dof", ["isotropic", "anisotropic", "triclinic"])
def test_npt_langevin_step(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel, cell_dof: Any
) -> None:
    """Strain force, cell, drift and kick match closed forms at a finite strain and
    stress, also for a model that reuses the buffers of its outputs."""
    reuse_outputs(lj_model)
    ar_double_sim_state.rng = 300
    dt = 0.02
    kT = torch.tensor([KT, 3 * KT], dtype=DTYPE, device=DEVICE)  # per system
    state = ts.npt_langevin_init(
        ar_double_sim_state,
        lj_model,
        dt=dt,
        kT=kT,
        cell_dof=cell_dof,
        b_tau=0.5,
        alpha=0,
        cell_alpha=0,
    )
    # the second system checks the limit of equal principal strains
    strains = torch.tensor([[0.08, -0.12, 0.1], [0.1, 0.1, 0.1]], dtype=DTYPE)
    if cell_dof == "isotropic":
        strains = math.sqrt(3) * strains[:, :1]
    state.cell_positions[:, :3] = strains.to(DEVICE)
    state.set_cell(state.current_cell, scale_atoms=True)
    output = lj_model(state)
    state.stress, state.forces = output["stress"], output["forces"]
    target = torch.tensor(
        [[0.001, -0.002, 0.001], [-0.002, 0, 0.003], [0.001, 0.003, -0.001]],
        dtype=DTYPE,
        device=DEVICE,
    )
    target = torch.stack([target, -2 * target])  # per system
    # For principal strains ε_i, the shear work carries sinh(ε_i - ε_j) / (ε_i - ε_j)
    drive = -state.volume[:, None, None] * (state.stress + target)
    force = drive.diagonal(dim1=-2, dim2=-1)
    force = force + (state.n_atoms_per_system[:, None] + 1) * kT[:, None]
    if cell_dof == "isotropic":
        force = force.sum(dim=1, keepdim=True) / math.sqrt(3)
    if cell_dof == "triclinic":
        for row, col in [(0, 1), (1, 2), (2, 0)]:
            gap = state.cell_positions[0, row] - state.cell_positions[0, col]
            shear = math.sqrt(2) * drive[:, row, col]
            shear[0] *= gap.sinh() / gap
            force = torch.cat([force, shear[:, None]], dim=1)
    strain = state.cell_positions + dt**2 * force / (2 * state.cell_masses[:, None])
    old_cell, old_positions = state.cell[state.system_idx], state.positions
    drift = dt * (state.velocities + dt * state.forces / (2 * state.masses[:, None]))
    half_kicked = state.momenta + dt * state.forces / 2

    state = ts.npt_langevin_step(state, lj_model, dt=dt, kT=kT, external_pressure=target)
    tol = 64 * torch.finfo(DTYPE).eps  # a few 3x3 products and solves
    momenta, forces = half_kicked + dt * state.forces / 2, state.forces.clone()
    torch.testing.assert_close(state.momenta, momenta, rtol=0, atol=tol)
    lj_model(ar_double_sim_state)  # which the returned state must not see
    assert_same(state.forces, forces)
    torch.testing.assert_close(state.cell_positions, strain, rtol=tol, atol=tol)
    if cell_dof == "triclinic":
        assert state.cell_positions[:, 3:].abs().min() > 1e-6  # the cells did tilt
    # The drift is constant in the cell halfway between the old and the new one
    new_cell = state.cell[state.system_idx]
    frac_step = torch.linalg.solve(new_cell, state.positions) - torch.linalg.solve(
        old_cell, old_positions
    )
    actual = torch.einsum("nij,nj->ni", (old_cell + new_cell) / 2, frac_step)
    torch.testing.assert_close(actual, drift, rtol=0, atol=10 * tol)


@pytest.mark.parametrize(
    ("temperature", "pressure", "match"),
    [
        ([KT, 0.0], 0.0, "temperature"),
        ([KT, -KT], 0.0, "temperature"),
        ([KT, KT], [[1, 2, 0], [0, 1, 0], [0, 0, 1]], "symmetric"),
    ],
)
def test_npt_langevin_rejects_invalid_targets(
    ar_double_sim_state: ts.SimState, temperature: list, pressure: Any, match: str
) -> None:
    """Reject invalid targets before changing any state or drawing noise."""
    model = IdealGas()
    kT = torch.tensor(temperature, dtype=DTYPE)
    if match == "temperature":
        with pytest.raises(ValueError, match=match):
            ts.npt_langevin_init(ar_double_sim_state, model, kT=kT, dt=DT)
    state = ts.npt_langevin_init(
        ar_double_sim_state, model, kT=KT, dt=DT, cell_dof="triclinic"
    )
    before = state.clone()
    with pytest.raises(ValueError, match=match):
        ts.npt_langevin_step(
            state, model, kT=kT, dt=DT, external_pressure=torch.tensor(pressure)
        )
    assert torch.equal(state.rng.get_state(), before.rng.get_state())
    assert torch.equal(state.cell_masses, before.cell_masses)
    assert torch.equal(state.positions, before.positions)


def _cell_batch(n_systems: int, n_atoms: int, cell: torch.Tensor) -> ts.SimState:
    """Build independent copies of one cell with unit masses."""
    state = ts.SimState(
        positions=cell.new_zeros(n_systems * n_atoms, 3),
        masses=cell.new_ones(n_systems * n_atoms),
        cell=cell.expand(n_systems, 3, 3).clone(),
        pbc=True,
        atomic_numbers=torch.ones(n_systems * n_atoms, dtype=torch.long, device=DEVICE),
        system_idx=torch.arange(n_systems, device=DEVICE).repeat_interleave(n_atoms),
    )
    state.rng = 0
    return state


@pytest.mark.parametrize("cell_dof", ["isotropic", "anisotropic", "triclinic"])
def test_npt_langevin_stationary_cell(cell_dof: Any) -> None:
    """A fixed nonzero strain must leave stationary particles exactly in place."""
    cell = torch.tensor(
        [[2, 0.2, 0.4], [0, 2, 0.3], [0, 0, 1]], dtype=torch.float32, device=DEVICE
    )
    gas = _cell_batch(64, 1, cell)
    model = IdealGas(gas.dtype)
    dt = 1e-5
    state = ts.npt_langevin_init(
        gas, model, kT=1.0, dt=dt, cell_dof=cell_dof, b_tau=1, alpha=0, cell_alpha=0
    )
    state.cell_positions.uniform_(0.01, 0.1, generator=state.rng)
    state.cell = state.current_cell
    state.positions.uniform_(0.2, 0.8, generator=state.rng)
    state.momenta.zero_()
    before = state.clone()
    pressure = 2 / state.volume  # balance the one-particle gas plus the volume Jacobian
    for _ in range(5):
        ts.npt_langevin_step(state, model, dt=dt, kT=1.0, external_pressure=pressure)
    assert torch.equal(state.cell, before.cell)
    assert torch.equal(state.positions, before.positions)


@pytest.mark.filterwarnings("ignore:Constraints are present in the system")
@pytest.mark.parametrize(
    ("constraint", "cell_dof"),
    [
        (None, "isotropic"),
        ("FixAtoms", "isotropic"),
        ("FixAtoms", "anisotropic"),
        ("FixAtoms", "triclinic"),
        ("FixCom", "isotropic"),
    ],
)
def test_npt_langevin_samples_ideal_gas_volumes(
    constraint: str | None, cell_dof: Literal["isotropic", "anisotropic", "triclinic"]
) -> None:
    """An ideal gas with N_f degrees of freedom samples V**(N_f/3) exp(-PV/kT) dV."""
    n_systems, n_atoms, dt = 256, 4, 0.05
    gas = _cell_batch(
        n_systems, n_atoms, torch.eye(3, dtype=DTYPE, device=DEVICE) * n_atoms ** (1 / 3)
    )
    system_idx = torch.arange(n_systems, device=DEVICE)
    n_free = torch.full_like(system_idx, n_atoms)
    if constraint == "FixAtoms":  # the first 0 to 3 atoms, depending on the system
        n_free -= system_idx % n_atoms
        fixed = torch.arange(n_atoms, device=DEVICE) < (n_atoms - n_free)[:, None]
        gas.constraints = [ts.constraints.FixAtoms(atom_mask=fixed.flatten())]
    elif constraint == "FixCom":
        n_free -= 1
        gas.constraints = [ts.constraints.FixCom(system_idx)]
    model = IdealGas()
    state = ts.npt_langevin_init(
        gas, model, kT=1.0, dt=dt, b_tau=1, cell_alpha=8, cell_dof=cell_dof
    )
    samples = []
    for step in range(600):
        ts.npt_langevin_step(state, model, dt=dt, kT=1.0, external_pressure=1.0)
        if step >= 200 and step % 10 == 0:
            samples.append(state.volume)
    # Independent chains, not time steps, determine the standard error.
    errors = torch.stack(samples).mean(dim=0) - (n_free + 1)
    assert errors.mean().abs() < 4.5 * errors.std() / math.sqrt(n_systems)


class _ElasticCell(ModelInterface):
    """Energy ½·ε·C·ε in the log strain ε of the cell, so no forces on the atoms."""

    def __init__(self, reference_cell: torch.Tensor, stiffness: torch.Tensor) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, DTYPE
        self._compute_stress = self._compute_forces = True
        self.reference_cell, self.stiffness = reference_cell, stiffness

    def forward(self, state: ts.SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Energy, zero forces and the stress from autograd through the strain."""
        eye = torch.eye(3, device=DEVICE, dtype=DTYPE)
        eta = torch.zeros_like(state.cell, requires_grad=True)
        stretch = state.cell @ torch.linalg.inv(self.reference_cell)
        stretch = (eye + (eta + eta.mT) / 2) @ stretch
        eig_vals, eig_vecs = torch.linalg.eigh(stretch.mT @ stretch)
        strain = eig_vecs @ torch.diag_embed(eig_vals.log() / 2) @ eig_vecs.mT
        strain = torch.einsum("sij,kij->sk", strain, _cell_basis(6, state))
        energy = torch.einsum("si,ij,sj->s", strain, self.stiffness, strain) / 2
        (virial,) = torch.autograd.grad(energy.sum(), eta)
        return {
            "energy": energy.detach(),
            "forces": torch.zeros_like(state.positions),
            "stress": virial / state.volume[:, None, None],
        }


def test_triclinic_langevin_samples_strains() -> None:
    """Strains that couple lengths and angles have the exact mean and covariance."""
    n_systems, n_atoms, kT, dt = 400, 4, 0.03, 0.1
    kwargs: dict[str, Any] = {"dtype": DTYPE, "device": DEVICE}
    cell = torch.tensor([[4, 1.2, -0.7], [0, 3.8, 0.9], [0, 0, 4.3]], **kwargs)
    coupling = torch.tensor([1, -0.5, 0.5, 1, 0.5, -1], **kwargs)
    stiffness = kT * 20 * (torch.eye(6, **kwargs) + torch.outer(coupling, coupling) / 4)
    model = _ElasticCell(cell, stiffness)
    covariance = kT * torch.linalg.inv(stiffness)
    mean = (n_atoms + 1) * covariance[:, :3].sum(dim=1)  # V**N dV in log strain

    state = _cell_batch(n_systems, n_atoms, cell)
    init_kwargs: dict[str, Any] = {"kT": kT, "dt": dt, "b_tau": 1.0, "cell_alpha": 0.3}
    md_state = ts.npt_langevin_init(state, model, cell_dof="triclinic", **init_kwargs)
    # start from the target distribution; equal principal strains have no eigh gradient
    noise = torch.randn(n_systems, 6, generator=md_state.rng, **kwargs)
    md_state.cell_positions = mean + noise @ torch.linalg.cholesky(covariance).mT
    md_state.cell = md_state.current_cell
    md_state = ts.npt_langevin_init(md_state, model, **init_kwargs)
    force = _strain_force(
        md_state, torch.zeros(1, 3, 3, **kwargs), torch.tensor(kT, **kwargs)
    )
    expected_force = -md_state.cell_positions @ stiffness
    expected_force[:, :3] += (n_atoms + 1) * kT
    torch.testing.assert_close(force, expected_force, rtol=1e-12, atol=1e-12)
    samples = []
    for step in range(600):
        md_state = ts.npt_langevin_step(
            md_state, model, dt=dt, kT=kT, external_pressure=0.0
        )
        if step >= 200 and step % 10 == 0:
            samples.append(md_state.cell_positions - mean)
    deviation = torch.stack(samples, dim=1)
    products = torch.einsum("sti,stj->sij", deviation, deviation) / len(samples)
    for values, expected in (
        (deviation.mean(dim=1), torch.zeros_like(mean)),
        (products.flatten(1), covariance.flatten()),
    ):
        std_err = values.std(dim=0) / math.sqrt(n_systems)
        assert ((values.mean(dim=0) - expected) / std_err).abs().max() < 4.5


@pytest.mark.parametrize("n_cell_dof", [1, 3, 6])
def test_strain_force_atoms_per_system(n_cell_dof: int) -> None:
    """The kinetic strain force scales with the atoms per system, and a large volume
    keeps the precision of float32."""
    s1, s2 = torch.zeros(8, dtype=torch.long), torch.ones(64, dtype=torch.long)

    state = ts.NPTLangevinState(
        positions=torch.zeros((72, 3)),
        momenta=torch.zeros((72, 3)),
        energy=torch.zeros(2),
        forces=torch.zeros((72, 3)),
        masses=torch.ones(72),
        cell=torch.eye(3).repeat(2, 1, 1),
        pbc=True,
        system_idx=torch.cat([s1, s2]),
        atomic_numbers=torch.ones(72, dtype=torch.long),
        stress=torch.zeros((2, 3, 3)),
        reference_cell=torch.eye(3).repeat(2, 1, 1),
        cell_positions=torch.zeros(2, n_cell_dof),
        cell_velocities=torch.zeros(2, n_cell_dof),
        cell_masses=torch.ones(2),
        alpha=torch.ones(2),
        cell_alpha=torch.ones(2),
        b_tau=torch.ones(2),
    )

    force = _strain_force(state, torch.zeros(1, 3, 3), torch.ones(2))
    # Zero stress and target pressure leave (N + 1) kT on the diagonal.
    expected = torch.tensor([[9.0], [65.0]]).expand(2, min(n_cell_dof, 3))
    if n_cell_dof == 1:
        expected = math.sqrt(3) * expected
    torch.testing.assert_close(
        force[:, :3], expected, rtol=3 * torch.finfo(force.dtype).eps, atol=0
    )
    assert not force[:, 3:].any()

    state = state.to(dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    state.cell_positions = 0.2 * torch.rand(2, n_cell_dof, generator=generator).double()
    stress = torch.rand(2, 3, 3, generator=generator).double()
    state.stress, state.cell = stress + stress.mT, 100 * state.cell
    forces = [
        _strain_force(big, torch.zeros_like(big.cell), torch.zeros_like(big.energy))
        for big in (state.to(dtype=torch.float32), state)
    ]
    error = (forces[0].double() - forces[1]).abs().amax(dim=1)
    max_error = 20 * torch.finfo(torch.float32).eps
    assert (error / forces[1].abs().amax(dim=1)).max() < max_error


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "n_steps", "init_kwargs", "step_kwargs", "attrs"),
    [
        pytest.param(
            ts.nvt_langevin_init,
            ts.nvt_langevin_step,
            10,
            {},
            {},
            ("positions", "momenta"),
            id="nvt_langevin",
        ),
        pytest.param(
            partial(ts.npt_langevin_init, cell_dof="anisotropic"),
            ts.npt_langevin_step,
            20,
            # small b_tau to ensure the barostat is active
            {"alpha": 40 * DT, "cell_alpha": 40 * DT, "b_tau": DT},
            {"external_pressure": PRESSURE},
            ("positions", "momenta", "cell"),
            id="npt_langevin_anisotropic",
        ),
        pytest.param(
            partial(ts.npt_langevin_init, cell_dof="triclinic"),
            ts.npt_langevin_step,
            20,
            {"alpha": 40 * DT, "cell_alpha": 40 * DT, "b_tau": DT},
            {"external_pressure": PRESSURE},
            ("positions", "momenta", "cell", "cell_velocities"),
            id="npt_langevin_triclinic",
        ),
    ],
)
def test_langevin_reproducibility(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    n_steps: int,
    init_kwargs: dict[str, Any],
    step_kwargs: dict[str, Any],
    attrs: tuple[str, ...],
) -> None:
    """Runs with the same seed give identical trajectories, other seeds diverge."""

    def run(seed: int) -> list[torch.Tensor]:
        # init clones the state, so every run starts from the same fixture
        ar_double_sim_state.rng = seed
        state = md_init(
            init_fn,
            state=ar_double_sim_state,
            model=lj_model,
            dt=DT,
            kT=KT,
            **init_kwargs,
        )
        state, *_ = _run_md(
            state, lj_model, step_fn, n_steps, dt=DT, kT=KT, **step_kwargs
        )
        return [getattr(state, attr).clone() for attr in attrs]

    run_a, run_b, run_c = run(123), run(123), run(456)
    for tensor_a, tensor_b, tensor_c in zip(run_a, run_b, run_c, strict=True):
        torch.testing.assert_close(tensor_a, tensor_b)
        assert not torch.allclose(tensor_a, tensor_c)


@pytest.mark.parametrize(
    ("init_fn", "step_fn"),
    [
        (ts.npt_crescale_init, ts.npt_crescale_isotropic_step),
        (ts.npt_crescale_init, ts.npt_crescale_triclinic_step),
        (ts.npt_nose_hoover_init, ts.npt_nose_hoover_step),
        (ts.npt_langevin_init, ts.npt_langevin_step),
        (partial(ts.npt_langevin_init, cell_dof="triclinic"), ts.npt_langevin_step),
    ],
    ids=[
        "crescale_isotropic",
        "crescale_triclinic",
        "nose_hoover",
        "langevin",
        "langevin_triclinic",
    ],
)
def test_npt_is_independent_of_cell_handedness(
    init_fn: Callable,
    step_fn: Callable,
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """NPT dynamics of a left-handed cell match the right-handed description."""
    # The barostats use the cell volume (e.g. sqrt(V)), which must be |det(cell)|:
    # a signed determinant gives NaN or the wrong pressure for a left-handed cell.
    final = {}
    for name, start in (
        ("right", ar_double_sim_state.clone()),
        ("left", make_left_handed(ar_double_sim_state)),
    ):
        start.rng = 42
        state = init_fn(state=start, model=lj_model, dt=DT, kT=KT)
        final[name], *_ = _run_md(
            state, lj_model, step_fn, 10, dt=DT, kT=KT, external_pressure=PRESSURE
        )

    assert torch.isfinite(final["left"].energy).all()
    # The triclinic barostat re-orthonormalises its random deformation, so the two
    # trajectories agree to ~1e-6
    for attr in ("energy", "volume", "positions"):
        torch.testing.assert_close(
            getattr(final["left"], attr),
            getattr(final["right"], attr),
            rtol=1e-5,
            atol=1e-5,
        )


class _NoNeighborList(ModelInterface):
    """Atoms tied to the origin, with a stress that grows with the cell."""

    def __init__(self) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, DTYPE
        self._compute_stress = self._compute_forces = True

    def forward(self, state: ts.SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Energy, forces and stress that are only NaN for systems with a NaN cell."""
        stress = 1e-3 * state.cell @ state.cell.mT
        return {"energy": state.volume, "forces": -state.positions, "stress": stress}


def test_npt_langevin_samples_harmonic_atoms() -> None:
    """Harmonic atoms in a nearly rigid cell get the exact variances at a large dt."""
    n_atoms, dt = 20_000, 0.5
    kwargs: dict[str, Any] = {"dtype": DTYPE, "device": DEVICE}
    kT, masses = torch.tensor([1.0, 3.0], **kwargs), torch.tensor([1.0, 2.0], **kwargs)
    system_idx = torch.arange(2, device=DEVICE).repeat_interleave(n_atoms)
    state = ts.SimState(
        positions=torch.zeros(2 * n_atoms, 3, **kwargs),
        masses=masses[system_idx],
        cell=10 * torch.eye(3, **kwargs).expand(2, 3, 3).clone(),
        pbc=True,
        atomic_numbers=torch.ones(2 * n_atoms, dtype=torch.long, device=DEVICE),
        system_idx=system_idx,
    )
    state.rng = 0
    model = _NoNeighborList()  # a spring constant of 1
    state = ts.npt_langevin_init(state, model, kT=kT / 5, dt=dt, alpha=1.0, b_tau=1e4)
    for _ in range(80):
        state = ts.npt_langevin_step(state, model, dt=dt, kT=kT, external_pressure=0.0)
    # the cell mass follows the target temperature
    torch.testing.assert_close(state.cell_masses, (n_atoms + 1) * kT * 1e8)
    std_err = math.sqrt(2 / (3 * n_atoms))
    for values, expected in (
        (state.positions, kT),
        (state.momenta, kT * masses * (1 - dt**2 / (4 * masses))),
    ):
        variance = values.square().reshape(2, -1).mean(dim=1)
        assert (variance / expected - 1).abs().max() < 4.5 * std_err


@pytest.mark.parametrize("cell_dof", ["isotropic", "anisotropic", "triclinic"])
def test_npt_langevin_isolates_diverged_system(
    ar_double_sim_state: ts.SimState, cell_dof: Any
) -> None:
    """A diverged system turns NaN and leaves the other system's trajectory as it was."""
    # no neighbor list, as the NaN cell raises in one on some platforms
    kwargs: dict[str, Any] = {"model": _NoNeighborList(), "dt": DT, "kT": KT}
    finals = []
    for strain in (0.0, torch.inf):
        ar_double_sim_state.rng = 0
        state = ts.npt_langevin_init(ar_double_sim_state, cell_dof=cell_dof, **kwargs)
        state.cell_positions[0] = strain
        for _ in range(2):
            state = ts.npt_langevin_step(state, external_pressure=PRESSURE, **kwargs)
        finals.append(state)
    assert finals[1].cell[0].isnan().all()
    for attr in ("positions", "momenta", "cell"):
        assert torch.equal(getattr(finals[1][1], attr), getattr(finals[0][1], attr))
        assert getattr(finals[0][1], attr).isfinite().all()
