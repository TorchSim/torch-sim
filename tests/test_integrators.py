import math
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, make_left_handed, md_init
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
    _npt_langevin_anisotropic_compute_cell_force,
    npt_crescale_triclinic_average_step,
)
from torch_sim.integrators.nvt import NVTVRescaleState, _ou_step, _vrescale_update
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.pair_potential import PairPotentialModel
from torch_sim.quantities import calc_kinetic_energy
from torch_sim.state import coerce_prng
from torch_sim.units import MetalUnits


DT = torch.tensor(0.001, dtype=DTYPE)
KT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
MULTI_KT = torch.tensor([300, 10_000], dtype=DTYPE) * MetalUnits.temperature
PRESSURE = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
ZERO_PRESSURE = torch.tensor(0.0, dtype=DTYPE) * MetalUnits.pressure
LANGEVIN_KWARGS = {"alpha": 40 * DT, "cell_alpha": 40 * DT, "b_tau": 1 / (1000 * DT)}
CRESCALE_KWARGS = {
    "tau_p": torch.tensor(0.1, dtype=DTYPE),
    "isothermal_compressibility": torch.tensor(1e-4, dtype=DTYPE),
}


def _run_md(
    state: MDState,
    model: ModelInterface,
    step_fn: Callable[..., MDState],
    n_steps: int,
    invariant_fn: Callable[[Any], torch.Tensor] | None = None,
    **step_kwargs: Any,
) -> tuple[MDState, torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
    assert torch.all(drift < torch.tensor(max_drift, dtype=DTYPE)), drift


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


def _smooth_lj(dr: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
    """Ar LJ pair energy switched off smoothly between 7.5 and 8.7 A."""
    idr6 = (3.405 / dr) ** 6
    x = ((dr - 7.5) / 1.2).clamp(0, 1)
    return 4 * 0.0104 * (idr6**2 - idr6) * (1 - x**3 * (10 - 15 * x + 6 * x**2))


@pytest.fixture
def smooth_lj_model() -> PairPotentialModel:
    """Ar LJ model whose energy goes smoothly to zero at its cutoff.

    Unlike shell_safe_lj_model it suits cells that change shape: their pairs cross
    an unshifted cutoff one by one and move the invariant by 1e-2 eV.
    """
    return PairPotentialModel(
        pair_fn=_smooth_lj, cutoff=8.7, device=DEVICE, dtype=DTYPE, compute_stress=True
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


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "tau_kwargs", "step_kwargs"),
    [
        (ts.nvt_nose_hoover_init, ts.nvt_nose_hoover_step, {"tau": 0.05}, {}),
        (
            ts.npt_nose_hoover_isotropic_init,
            ts.npt_nose_hoover_isotropic_step,
            {"t_tau": 0.05, "b_tau": 0.5},
            {"external_pressure": PRESSURE},
        ),
        (
            ts.npt_nose_hoover_triclinic_init,
            ts.npt_nose_hoover_triclinic_step,
            {"t_tau": 0.05, "b_tau": 0.5},
            {"external_pressure": PRESSURE},
        ),
    ],
    ids=["nvt", "npt", "npt_triclinic"],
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
    for weights in SUZUKI_YOSHIDA_WEIGHTS.values():  # float32 weights summed to 1 - 1e-7
        assert sum(weights) == pytest.approx(1, abs=1e-14)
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
        torch.testing.assert_close(
            getattr(states[0], attr), getattr(states[1], attr), rtol=0, atol=0
        )
        # each system steps as it would alone with its dt
        for idx, single in enumerate(singles):
            torch.testing.assert_close(
                getattr(states[1][idx], attr), getattr(single, attr), rtol=0, atol=0
            )


def test_nose_hoover_chain_half_step() -> None:
    """A half step is undone by -dt, is the identity at dt=0, and follows kT changes."""
    n_systems, system_idx = 3, torch.tensor([0, 0, 1, 1, 2, 2])
    gen = torch.Generator().manual_seed(0)
    P = torch.randn(6, 3, dtype=DTYPE, generator=gen)
    KE = calc_kinetic_energy(
        momenta=P, masses=torch.ones(6, dtype=DTYPE), system_idx=system_idx
    )
    kT = torch.tensor([0.01, 0.02, 0.03], dtype=DTYPE)
    tau = torch.tensor([0.05, 0.1, 0.2], dtype=DTYPE)
    chain = nose_hoover_chain_init(torch.full((n_systems,), 9), kT, tau, 3)
    # Q_j = kT·tau², with the first link also scaled by the 9 DOF
    expected_Q = (kT * tau**2).unsqueeze(-1) * torch.tensor([9.0, 1.0, 1.0], dtype=DTYPE)
    torch.testing.assert_close(chain.masses, expected_Q, rtol=1e-15, atol=0)
    torch.testing.assert_close(
        nose_hoover_chain_update_masses(chain, 2 * kT).masses,
        2 * expected_Q,
        rtol=1e-15,
        atol=0,
    )
    dts = torch.tensor([0.01, 0.02, 0.03], dtype=DTYPE)
    steps = {"chain_steps": 2, "sy_steps": 3}
    # thermal chain momenta, p_xi ~ sqrt(Q·kT)
    p_xi = torch.randn(n_systems, 3, dtype=DTYPE, generator=gen)
    chain = replace(chain, momenta=p_xi * torch.sqrt(chain.masses * kT.unsqueeze(-1)))
    P_fwd, chain_fwd = nose_hoover_chain_half_step(
        P, KE, chain, kT, dts, system_idx, **steps
    )
    assert not torch.allclose(P_fwd, P)
    KE_fwd = calc_kinetic_energy(
        momenta=P_fwd, masses=torch.ones(6, dtype=DTYPE), system_idx=system_idx
    )
    P_back, chain_back = nose_hoover_chain_half_step(
        P_fwd, KE_fwd, chain_fwd, kT, -dts, system_idx, **steps
    )
    torch.testing.assert_close(P_back, P, rtol=0, atol=1e-13)
    for attr in ("positions", "momenta"):
        torch.testing.assert_close(
            getattr(chain_back, attr), getattr(chain, attr), rtol=0, atol=1e-13
        )
    P_same, chain_same = nose_hoover_chain_half_step(
        P, KE, chain, kT, torch.zeros_like(dts), system_idx, **steps
    )
    assert torch.equal(P_same, P)
    assert torch.equal(chain_same.momenta, chain.momenta)
    # fewer substeps integrate the same dt less accurately, so the step counts are used
    P_coarse, _ = nose_hoover_chain_half_step(
        P, KE, chain, kT, dts, system_idx, chain_steps=1, sy_steps=1
    )
    assert not torch.equal(P_coarse, P_fwd)
    for bad in ({"chain_steps": 0, "sy_steps": 3}, {"chain_steps": 1, "sy_steps": 2}):
        with pytest.raises(ValueError, match="Need chain_steps >= 1 and sy_steps in"):
            nose_hoover_chain_half_step(P, KE, chain, kT, dts, system_idx, **bad)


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


@pytest.mark.parametrize(
    ("init_fn", "conserves_momentum"),
    [
        (ts.nve_init, True),
        (ts.nvt_vrescale_init, True),
        (ts.nvt_nose_hoover_init, True),
        (ts.npt_nose_hoover_isotropic_init, True),
        (ts.npt_nose_hoover_triclinic_init, True),
        (ts.npt_crescale_init, True),
        (ts.nvt_langevin_init, False),
        (ts.npt_langevin_isotropic_init, False),
        (ts.npt_langevin_anisotropic_init, False),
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
            ts.npt_langevin_anisotropic_init,
            ts.npt_langevin_anisotropic_step,
            DT,
            LANGEVIN_KWARGS,
            {"external_pressure": PRESSURE},
            200,
            150,
            (2, 3),
            id="npt_langevin_anisotropic",
        ),
        pytest.param(
            ts.npt_langevin_isotropic_init,
            ts.npt_langevin_isotropic_step,
            DT * MetalUnits.time,
            {
                "alpha": DT * MetalUnits.time,
                "cell_alpha": 10 * DT * MetalUnits.time,
                "b_tau": 30 * DT * MetalUnits.time,
            },
            {"external_pressure": PRESSURE},
            200,
            150,
            (2,),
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


def test_nvt_nose_hoover(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """NVT Nose-Hoover pins final temperatures, holds 300 K, conserves invariant."""
    ar_double_sim_state.rng = 42
    state = ts.nvt_nose_hoover_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT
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
        temperatures[-1], torch.tensor([305.6400, 305.4556], dtype=DTYPE)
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
    ar_double_sim_state.rng = 42
    state = ts.npt_nose_hoover_isotropic_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT
    )
    state, energies, temperatures, invariants = _run_md(
        state,
        lj_model,
        ts.npt_nose_hoover_isotropic_step,
        100,
        invariant_fn=lambda state: ts.npt_nose_hoover_isotropic_invariant(
            state, KT, pressure
        ),
        dt=DT,
        kT=KT,
        external_pressure=pressure,
    )

    assert torch.allclose(
        temperatures[-1], torch.tensor([300.0565, 315.1339], dtype=DTYPE)
    )
    # NPT allows more energy and invariant fluctuation than NVT due to volume changes
    _assert_stable_run(state, energies, temperatures, temp_tol=100.0, max_energy_std=2.0)
    _assert_invariant_conserved(invariants, max_drift=1.5e-4)  # 3e-5 here

    # another integrator starts from the state's current cell at rest, though its
    # state has a reference cell too
    assert not torch.allclose(state.reference_cell, state.cell)
    langevin_state = ts.npt_langevin_isotropic_init(state, lj_model, dt=DT, kT=KT)
    assert torch.equal(langevin_state.reference_cell, state.cell)
    assert not langevin_state.cell_positions.any()
    assert not langevin_state.cell_velocities.any()


def test_npt_nose_hoover_triclinic_isotropic_limit(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """A cell momentum p_g = (p_eps/d)·I drives the isotropic barostat's dynamics."""
    ar_double_sim_state.positions += 0.1 * torch.randn_like(ar_double_sim_state.positions)
    ar_double_sim_state.rng = 42
    iso = ts.npt_nose_hoover_isotropic_init(ar_double_sim_state, lj_model, kT=KT, dt=DT)
    tri = ts.npt_nose_hoover_triclinic_init(
        ar_double_sim_state, lj_model, kT=KT, dt=DT, momenta=iso.momenta
    )
    n_dof = tri.get_number_of_degrees_of_freedom().to(DTYPE)
    alpha = 1 + 3 / n_dof
    # W = W_eps / d, so p_g / W equals the isotropic cell velocity p_eps / W_eps
    torch.testing.assert_close(3 * tri.cell_mass, iso.cell_mass, rtol=1e-14, atol=0)
    # the isotropic force is the trace of the triclinic one
    tri_force = npt._npt_nose_hoover_triclinic_compute_cell_force(
        tri, n_dof, tri.momenta, tri.stress, PRESSURE
    )
    iso_force = npt._npt_nose_hoover_isotropic_compute_cell_force(
        iso, alpha, iso.volume, iso.momenta, iso.stress, PRESSURE
    )
    torch.testing.assert_close(tri_force.diagonal(dim1=-2, dim2=-1).sum(-1), iso_force)

    # any orthonormal basis diagonalizes an isotropic cell velocity
    cell_velocity = torch.tensor([0.5, -0.8], dtype=DTYPE)
    eigvals = cell_velocity.unsqueeze(-1).expand(2, 3)
    basis = torch.linalg.qr(torch.randn(2, 3, 3, dtype=DTYPE)).Q
    kappa = eigvals + (eigvals.sum(dim=-1) / n_dof).unsqueeze(-1)
    dts = torch.tensor([0.01, 0.02], dtype=DTYPE)
    torch.testing.assert_close(
        npt._npt_nose_hoover_triclinic_exp_iL2(
            tri, kappa, basis, tri.momenta, tri.forces, dts / 2
        ),
        npt._npt_nose_hoover_isotropic_exp_iL2(
            iso, alpha, iso.momenta, iso.forces, cell_velocity, dts / 2
        ),
    )
    torch.testing.assert_close(
        npt._npt_nose_hoover_triclinic_exp_iL1(tri, tri.velocities, eigvals, basis, dts),
        npt._npt_nose_hoover_isotropic_exp_iL1(iso, iso.velocities, cell_velocity, dts),
    )


def test_npt_nose_hoover_triclinic_shear_swings_through_zero(
    ar_double_sim_state: ts.SimState, smooth_lj_model: PairPotentialModel
) -> None:
    """Under hydrostatic pressure a sheared cell's shear swings through zero,
    conserving the invariant, with each step deforming the cell without rotating it."""
    model = smooth_lj_model
    pressure = 100 * PRESSURE
    kT = torch.tensor([300.0, 150.0], dtype=DTYPE) * MetalUnits.temperature
    shear = torch.eye(3, dtype=DTYPE)
    shear[0, 1] = shear[1, 0] = 0.02
    ar_double_sim_state.cell = shear @ ar_double_sim_state.cell
    ar_double_sim_state.positions = ar_double_sim_state.positions @ shear.T
    ar_double_sim_state.rng = 42
    state = ts.npt_nose_hoover_triclinic_init(
        state=ar_double_sim_state, model=model, dt=DT, kT=kT
    )
    assert state.cell_momentum.shape == (2, 3, 3)
    # one chain of DOF 1 for each of the 6 components of the symmetric cell momentum
    assert state.barostat.positions.shape == (2, 6, 3)
    assert state.barostat.degrees_of_freedom.tolist() == [[1.0] * 6] * 2
    shears, invariants = [], []
    for _ in range(300):
        state = ts.npt_nose_hoover_triclinic_step(
            state, model, dt=DT, kT=kT, external_pressure=pressure
        )
        shears.append(state.cell[:, 0, 1])
        invariants.append(ts.npt_nose_hoover_triclinic_invariant(state, kT, pressure))
    # the xy shear of 0.02 * 10.52 A swings through zero
    assert torch.all(torch.stack(shears).abs().min(dim=0).values < 0.002 * 10.52)
    # the measured drift is 2.3e-4 and 3.0e-4 eV, falling as dt^2
    _assert_invariant_conserved(torch.stack(invariants), max_drift=1e-3)

    # the cell deforms by exp(v_g dt), symmetric for the symmetric cell momentum
    cell_before = state.cell.clone()
    state = ts.npt_nose_hoover_triclinic_step(
        state, model, dt=DT, kT=kT, external_pressure=pressure
    )
    deformation = state.cell @ torch.linalg.inv(cell_before)
    assert not torch.allclose(deformation, torch.eye(3, dtype=DTYPE))
    torch.testing.assert_close(deformation, deformation.mT, rtol=0, atol=1e-14)


def test_npt_nose_hoover_triclinic_cell_equipartition(
    ar_supercell_sim_state: ts.SimState, smooth_lj_model: PairPotentialModel
) -> None:
    """Each cell momentum component reaches its share of kT from a cell at rest."""
    # In a cold crystal the shear components barely exchange energy with the rest:
    # one barostat chain on the total cell kinetic energy left them at 1% of kT/2
    # for 40 ps at 30 K, and heated the diagonal to twice kT/2 to hold the total
    state = ts.concatenate_states([ar_supercell_sim_state] * 4)
    state.rng = 0
    dt = torch.tensor(0.5, dtype=DTYPE)  # 5 fs
    kT = torch.tensor(30.0, dtype=DTYPE) * MetalUnits.temperature
    state = ts.npt_nose_hoover_triclinic_init(
        state, smooth_lj_model, kT=kT, dt=dt, t_tau=20 * dt, b_tau=20 * dt
    )
    upper = torch.triu_indices(3, 3, 1)
    diagonal, off_diagonal = [], []
    for step in range(400):
        state = ts.npt_nose_hoover_triclinic_step(
            state, smooth_lj_model, dt=dt, kT=kT, external_pressure=0.0
        )
        if step >= 200:
            ratio = state.cell_momentum**2 / (state.cell_mass * kT).reshape(-1, 1, 1)
            diagonal.append(ratio.diagonal(dim1=-2, dim2=-1))
            off_diagonal.append(ratio[:, upper[0], upper[1]])
    # <p_ii^2/(W kT)> = 1 and <p_ij^2/(W kT)> = 1/2, 0.93 and 0.43 here
    assert torch.stack(diagonal).mean().item() == pytest.approx(1, abs=0.3)
    assert torch.stack(off_diagonal).mean().item() == pytest.approx(0.5, abs=0.2)


def test_npt_nose_hoover_triclinic_rejects_stress_tensor(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Only hydrostatic pressure is supported, so a 3x3 external stress raises."""
    state = ts.npt_nose_hoover_triclinic_init(
        state=ar_double_sim_state, model=lj_model, dt=DT, kT=KT
    )
    with pytest.raises(ValueError, match="hydrostatic external_pressure"):
        ts.npt_nose_hoover_triclinic_step(
            state, lj_model, dt=DT, kT=KT, external_pressure=PRESSURE * torch.eye(3)
        )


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
            ts.npt_langevin_anisotropic_init,
            ts.npt_langevin_anisotropic_step,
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
            ts.npt_nose_hoover_isotropic_init,
            ts.npt_nose_hoover_isotropic_step,
            {},
            {"external_pressure": ZERO_PRESSURE},
            lambda state: ts.npt_nose_hoover_isotropic_invariant(
                state, MULTI_KT, ZERO_PRESSURE
            ),
            # 6e-5 here, and 0.16 at 10^4 K, where pairs still cross the cutoff
            [3e-4, 0.5],
            id="npt_nose_hoover",
        ),
        pytest.param(
            ts.npt_nose_hoover_triclinic_init,
            ts.npt_nose_hoover_triclinic_step,
            {},
            {"external_pressure": ZERO_PRESSURE},
            lambda state: ts.npt_nose_hoover_triclinic_invariant(
                state, MULTI_KT, ZERO_PRESSURE
            ),
            [6e-4, 1.2e-2],  # 1.9e-4 and 4e-3 here, with smooth_lj_model
            id="npt_nose_hoover_triclinic",
        ),
    ],
)
def test_multi_kt(
    ar_double_sim_state: ts.SimState,
    shell_safe_lj_model: LennardJonesModel,
    smooth_lj_model: PairPotentialModel,
    init_fn: Callable[..., MDState],
    step_fn: Callable[..., MDState],
    init_kwargs: dict[str, Any],
    step_kwargs: dict[str, Any],
    invariant_fn: Callable[[Any], torch.Tensor] | None,
    max_drift: list[float] | None,
) -> None:
    """Per-system kT targets are each held, with conserved invariants if defined."""
    # the shell-safe cutoff only holds for isotropic cells: pairs cross it one by
    # one as a triclinic cell changes shape
    triclinic = step_fn is ts.npt_nose_hoover_triclinic_step
    lj_model = smooth_lj_model if triclinic else shell_safe_lj_model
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
            ts.npt_nose_hoover_isotropic_init,
            ts.npt_nose_hoover_isotropic_step,
            {"external_pressure": ZERO_PRESSURE},
            ("thermostat", "barostat"),
        ),
        (
            ts.npt_nose_hoover_triclinic_init,
            ts.npt_nose_hoover_triclinic_step,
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
        (torch.tensor([0.1, 0.05], dtype=DTYPE), torch.tensor([1e-4, 5e-5], dtype=DTYPE)),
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
        expected = torch.as_tensor(value, dtype=DTYPE).expand(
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
    taus = torch.tensor([0.1, 0.2], dtype=DTYPE)
    zero = torch.tensor(0.0, dtype=DTYPE)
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
            ts.npt_langevin_anisotropic_init,
            ts.npt_langevin_anisotropic_step,
            torch.tensor([0.0, 1e-4, 3e-4], dtype=DTYPE),
            (2,),
        ),
        (
            ts.npt_crescale_init,
            ts.npt_crescale_triclinic_step,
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
            ts.npt_langevin_isotropic_init,
            ts.npt_langevin_isotropic_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (2, 1),
        ),
        (
            ts.npt_nose_hoover_isotropic_init,
            ts.npt_nose_hoover_isotropic_step,
            torch.tensor(1e-4, dtype=DTYPE),
            (3,),
        ),
    ],
    ids=[
        "anisotropic",
        "triclinic",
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
            assert torch.equal(getattr(final, attr), getattr(finals[0], attr)), attr
    momenta, rng_state = state.momenta.clone(), state.rng.get_state()
    with pytest.raises(ValueError, match=rf"got {re.escape(str(wrong_shape))}"):
        step_fn(state, lj_model, dt=DT, kT=KT, external_pressure=torch.zeros(wrong_shape))
    assert torch.equal(state.momenta, momenta)
    assert torch.equal(state.rng.get_state(), rng_state)


@pytest.mark.parametrize(
    ("init_fn", "step_fn", "name", "on_init"),
    [
        (ts.nvt_langevin_init, ts.nvt_langevin_step, "gamma", False),
        (ts.npt_langevin_isotropic_init, ts.npt_langevin_isotropic_step, "alpha", True),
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
        assert torch.equal(getattr(finals[0], attr), getattr(finals[1], attr)), attr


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
    zero_kT = torch.tensor(0.0, dtype=DTYPE)
    free_state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=free_model,
        dt=DT,
        kT=zero_kT,
        tau_p=10 * DT,
        isothermal_compressibility=torch.tensor(1.0, dtype=DTYPE),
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
        [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE
    )
    shear_strain = torch.tensor(
        [[1.0, 0.05, 0.0], [0.0, 1.0, 0.02], [0.0, 0.0, 0.97]], dtype=DTYPE
    )
    deviatoric_pressure = MetalUnits.pressure * torch.diag(
        torch.tensor([1e4, 0.0, -1e4], dtype=DTYPE)
    ).unsqueeze(0)  # leading dim 1: shared by all systems
    deformations = []
    for basis in (torch.eye(3, dtype=DTYPE), basis_change):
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
            isothermal_compressibility=torch.tensor(1e-2, dtype=DTYPE),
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


@pytest.mark.parametrize(
    ("init_fn", "step_fn"),
    [
        (ts.npt_nose_hoover_isotropic_init, ts.npt_nose_hoover_isotropic_step),
        (ts.npt_nose_hoover_triclinic_init, ts.npt_nose_hoover_triclinic_step),
    ],
    ids=["isotropic", "triclinic"],
)
def test_npt_nose_hoover_step_accepts_float_inputs(
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    init_fn: Callable[
        ..., npt.NPTNoseHooverIsotropicState | npt.NPTNoseHooverTriclinicState
    ],
    step_fn: Callable[
        ..., npt.NPTNoseHooverIsotropicState | npt.NPTNoseHooverTriclinicState
    ],
) -> None:
    """NPT Nose-Hoover takes float inputs and heats from a kT=0 start without NaN."""
    # A kT=0 init gave zero cell and chain masses and a 0/0 NaN barostat KE
    kwargs: dict[str, Any] = {"model": lj_model, "dt": 0.001, "external_pressure": 0.0}
    state = init_fn(state=ar_double_sim_state, kT=0.0, model=lj_model, dt=0.001)
    for _ in range(3):
        state = step_fn(state=state, kT=300 * MetalUnits.temperature, **kwargs)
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
    positions = torch.zeros(n_atoms, 3, dtype=DTYPE)
    positions[:, 0] = torch.cat(
        [2.0 * torch.arange(count, dtype=DTYPE) for count in atoms_per_system]
    )
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(n_atoms, dtype=DTYPE),
        cell=(10.0 * torch.eye(3, dtype=DTYPE)).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18),
        system_idx=torch.arange(n_systems).repeat_interleave(
            torch.tensor(atoms_per_system)
        ),
    )
    free_model = LennardJonesModel(sigma=1.0, epsilon=0.0, dtype=DTYPE, cutoff=3.0)
    state = ts.nve_init(state, free_model, kT=0.0)
    state.momenta = torch.ones_like(state.momenta)
    initial_positions = state.positions.clone()
    dt = torch.tensor([0.1, 0.2, 0.3][:n_systems], dtype=DTYPE) if per_system_dt else 0.2

    state = ts.nve_step(state, free_model, dt=dt)

    for system in range(n_systems):
        displacement = [0.1, 0.2, 0.3][system] if per_system_dt else 0.2
        torch.testing.assert_close(
            (state.positions - initial_positions)[state.system_idx == system],
            torch.full((atoms_per_system[system], 3), displacement, dtype=DTYPE),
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
            "npt_langevin_{}_init",
            "npt_langevin_{}_step",
            ("isotropic", "anisotropic"),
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
    """With per-system dt each system steps exactly as it would alone with its dt."""
    # 3 systems: a (3,) dt broadcast over the Cartesian axes instead of raising
    three = ts.concatenate_states([ar_double_sim_state, ar_double_sim_state[0]])
    three.rng = 42
    dts = torch.tensor([0.001, 0.002, 0.003], dtype=DTYPE)
    kwargs = {"model": lj_model, "kT": KT, "external_pressure": PRESSURE} | step_kwargs
    for kind in kinds:
        init_fn = getattr(npt, init_name.format(kind))
        step_fn = getattr(npt, step_name.format(kind))
        state = init_fn(three, lj_model, kT=KT, dt=dts, **init_kwargs)
        singles = [state[idx] for idx in range(state.n_systems)]
        for _ in range(10):
            state = step_fn(state, dt=dts, **kwargs)
            singles = [
                step_fn(sub, dt=dt, **kwargs)
                for sub, dt in zip(singles, dts, strict=True)
            ]
        # bit-exact also for the triclinic kinds: tsm.matrix_exp evaluates a lone matrix
        # on the batched path, and the CPU 3x3 inverse doesn't depend on the batch size
        for idx, single in enumerate(singles):
            for attr in ("positions", "momenta", "cell"):
                assert torch.equal(getattr(state[idx], attr), getattr(single, attr))


def test_compute_cell_force_atoms_per_system() -> None:
    """The anisotropic Langevin cell force scales with the atoms per system."""
    s1, s2 = torch.zeros(8, dtype=torch.long), torch.ones(64, dtype=torch.long)

    state = ts.NPTLangevinAnisotropicState(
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
        cell_positions=torch.zeros(2, 3),
        cell_velocities=torch.zeros(2, 3),
        cell_masses=torch.ones(2),
        alpha=torch.ones(2),
        cell_alpha=torch.ones(2),
        b_tau=torch.ones(2),
    )

    cell_force = _npt_langevin_anisotropic_compute_cell_force(
        state, torch.zeros(2, 3), torch.tensor([1.0, 1.0])
    )
    # zero stress and target pressure leave the kinetic term V * N * kT / V = N
    expected = torch.tensor([8.0, 64.0]).unsqueeze(-1).expand(2, 3)
    torch.testing.assert_close(cell_force, expected)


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
            ts.npt_langevin_anisotropic_init,
            ts.npt_langevin_anisotropic_step,
            20,
            # small b_tau to ensure the barostat is active
            {"alpha": 40 * DT, "cell_alpha": 40 * DT, "b_tau": DT},
            {"external_pressure": PRESSURE},
            ("positions", "momenta", "cell"),
            id="npt_langevin_anisotropic",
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
        (ts.npt_nose_hoover_isotropic_init, ts.npt_nose_hoover_isotropic_step),
        (ts.npt_nose_hoover_triclinic_init, ts.npt_nose_hoover_triclinic_step),
        (ts.npt_langevin_isotropic_init, ts.npt_langevin_isotropic_step),
    ],
    ids=[
        "crescale_isotropic",
        "crescale_triclinic",
        "nose_hoover",
        "nose_hoover_triclinic",
        "langevin",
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
