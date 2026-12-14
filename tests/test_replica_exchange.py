"""Tests for parallel tempering (replica exchange MD)."""

import functools
import math
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.constraints import FixAtoms
from torch_sim.enhanced_sampling import (
    RMSDBiasModel,
    demux_walkers,
    exchange_acceptance,
    exchange_replicas,
    replica_walker,
)
from torch_sim.integrators import MDState
from torch_sim.models.einstein import EinsteinModel
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.typing import SystemExtras
from torch_sim.units import MetalUnits


DTYPE = torch.float64
NVT_INTEGRATORS = (
    ts.Integrator.nvt_langevin,
    ts.Integrator.nvt_vrescale,
    ts.Integrator.nvt_nose_hoover,
)


@pytest.fixture
def lj() -> LennardJonesModel:
    """Argon Lennard-Jones with stress for C-Rescale."""
    return LennardJonesModel(
        sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, dtype=DTYPE, compute_stress=True
    )


def _argon(*repeats: tuple[int, int, int]) -> ts.SimState:
    """Argon crystals of the given supercells as one batch."""
    atoms = [bulk("Ar", "fcc", a=5.26, cubic=True).repeat(rep) for rep in repeats]
    return ts.initialize_state(atoms, DEVICE, DTYPE)


def _rattled_ladders(temperatures: list[float]) -> tuple[ts.SimState, torch.Tensor]:
    """Ladders of a 4- and an 8-atom crystal, colder replicas rattled further.

    Colder replicas hold higher LJ energies, so every proposed swap is accepted.
    """
    ladder, temps = ts.replica_ladder(_argon((1, 1, 1), (1, 1, 2)), temperatures)
    position = torch.arange(ladder.n_systems) % len(temperatures)
    amplitude = 0.05 * (len(temperatures) - position).to(DTYPE)
    noise = torch.randn(
        ladder.positions.shape, generator=torch.Generator().manual_seed(0)
    )
    ladder.positions = ladder.positions + amplitude[ladder.system_idx, None] * noise
    return ladder, temps


def _pairs(
    n_pairs: int, kT: tuple[float, float], energy: tuple[float, float]
) -> tuple[MDState, torch.Tensor]:
    """``n_pairs`` two-replica ladders of single atoms with set energies and kT."""
    n_systems = 2 * n_pairs
    state = MDState(
        positions=torch.zeros(n_systems, 3, dtype=DTYPE),
        momenta=torch.ones(n_systems, 3, dtype=DTYPE),
        forces=torch.zeros(n_systems, 3, dtype=DTYPE),
        energy=torch.tensor(energy, dtype=DTYPE).repeat(n_pairs),
        masses=torch.ones(n_systems, dtype=DTYPE),
        cell=10 * torch.eye(3, dtype=DTYPE).repeat(n_systems, 1, 1),
        pbc=True,
        atomic_numbers=torch.ones(n_systems, dtype=torch.long),
        system_idx=torch.arange(n_systems),
        group_idx=torch.arange(n_systems) // 2,
    )
    state.rng = 7
    return state, torch.tensor(kT, dtype=DTYPE).repeat(n_pairs)


@pytest.mark.parametrize(
    ("kT", "energy", "volume", "pressure", "expected"),
    [
        # the hot replica holds the lower energy: the swap is always taken
        ((0.01, 0.02), (1.0, 0.98), None, None, 1.0),
        # the cold replica holds the lower energy: exp(-(1/kT_c - 1/kT_h) (U_h - U_c))
        ((0.01, 0.02), (0.98, 1.0), None, None, math.exp(-50 * 0.02)),
        ((0.01, 0.011), (0.0, 0.01), None, None, math.exp(-(100 - 100 / 1.1) * 0.01)),
        # equal temperatures accept any swap
        ((0.02, 0.02), (0.0, 1.0), None, None, 1.0),
        # same energies, same pressure: the hot replica holding the smaller volume
        # keeps it with exp(-P (1/kT_c - 1/kT_h) (V_c - V_s))
        ((0.01, 0.02), (0.0, 0.0), (1000.0, 1001.0), 0.01, math.exp(-0.5)),
        ((0.01, 0.02), (0.0, 0.0), (1001.0, 1000.0), 0.01, 1.0),
        # same temperature, pressures 0 and 0.002 eV/Å³: the high-pressure replica
        # holding the larger volume always gives it away, else exp(-β ΔP ΔV)
        ((0.02, 0.02), (0.0, 0.0), (1000.0, 1010.0), (0.0, 0.002), 1.0),
        ((0.02, 0.02), (0.0, 0.0), (1010.0, 1000.0), (0.0, 0.002), math.exp(-1.0)),
    ],
)
def test_exchange_acceptance_follows_metropolis(
    kT: tuple[float, float],
    energy: tuple[float, float],
    volume: tuple[float, float] | None,
    pressure: float | tuple[float, float] | None,
    expected: float,
) -> None:
    """The fraction of accepted swaps matches the analytic Metropolis probability."""
    n_pairs = 20_000
    state, kT_tensor = _pairs(n_pairs, kT, energy)
    if volume is not None:
        lengths = torch.tensor(volume, dtype=DTYPE).repeat(n_pairs) ** (1 / 3)
        state.cell = lengths[:, None, None] * torch.eye(3, dtype=DTYPE)
    external_pressure = (
        None
        if pressure is None
        else torch.tensor(pressure, dtype=DTYPE).expand(2).repeat(n_pairs)
    )
    state.system_extras[SystemExtras.REPLICA_ATTEMPTS] = torch.zeros(
        2 * n_pairs, dtype=torch.long
    )
    state.system_extras[SystemExtras.REPLICA_ACCEPTS] = torch.zeros_like(
        state.system_extras[SystemExtras.REPLICA_ATTEMPTS]
    )
    lower = torch.arange(2 * n_pairs) % 2 == 0
    exchange_replicas(state, kT_tensor, lower, external_pressure=external_pressure)
    rate = exchange_acceptance(state)[::2]
    assert torch.isnan(exchange_acceptance(state)[1::2]).all()
    sigma = math.sqrt(max(expected * (1 - expected), 1e-12) / n_pairs)
    assert abs(rate.mean().item() - expected) <= 4 * sigma + 1e-12


@pytest.mark.parametrize("lower_position", [0, 1])
def test_swap_moves_whole_configurations(
    lj: LennardJonesModel, lower_position: int
) -> None:
    """A swap moves configurations with rescaled momenta and leaves thermostats."""
    ladder, temps = _rattled_ladders([10.0, 30.0, 90.0])
    init, _ = ts.parallel_tempering(ts.Integrator.nvt_nose_hoover, exchange_interval=1)
    kT = temps * MetalUnits.temperature
    state = init(ladder, lj, kT=kT, dt=torch.tensor(0.002))
    # distinct thermostat states, so a swapped chain would show
    state.chain.momenta = torch.rand_like(state.chain.momenta)
    before = state.clone()
    position = torch.arange(state.n_systems) % 3
    lower = position == lower_position
    state = exchange_replicas(state, kT, lower, replica_fields=frozenset({"chain"}))

    partner = torch.arange(state.n_systems)
    partner[lower] += 1
    partner[lower.roll(1)] -= 1
    atom = torch.cat(
        [torch.nonzero(before.system_idx == sys).squeeze(1) for sys in partner.tolist()]
    )
    torch.testing.assert_close(state.positions, before.positions[atom], rtol=0, atol=0)
    torch.testing.assert_close(state.energy, before.energy[partner], rtol=0, atol=0)
    assert torch.equal(replica_walker(state), replica_walker(before)[partner])
    # the stored energy and forces are those of the new configurations
    output = lj(state)
    torch.testing.assert_close(state.energy, output["energy"], rtol=0, atol=1e-12)
    torch.testing.assert_close(state.forces, output["forces"], rtol=0, atol=1e-12)
    # momenta from kT_j arrive at kT_i with kinetic energy scaled by kT_i / kT_j
    kinetic = ts.calc_kinetic_energy(
        masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
    )
    kinetic_before = ts.calc_kinetic_energy(
        masses=before.masses, momenta=before.momenta, system_idx=before.system_idx
    )
    torch.testing.assert_close(
        kinetic / kinetic_before[partner], kT / kT[partner], rtol=1e-12, atol=0
    )
    for name in ("positions", "momenta", "masses", "tau"):
        torch.testing.assert_close(
            getattr(state.chain, name), getattr(before.chain, name)
        )
    attempts = state.system_extras[SystemExtras.REPLICA_ATTEMPTS]
    assert torch.equal(attempts, lower.long())
    assert torch.equal(state.system_extras[SystemExtras.REPLICA_ACCEPTS], lower.long())


def test_step_alternates_even_and_odd_pairs_within_ladders(
    lj: LennardJonesModel,
) -> None:
    """Rounds alternate between even and odd pairs and never pair two ladders."""
    ladder, temps = _rattled_ladders([10.0, 30.0, 90.0])
    integrator = ts.parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=2)
    attempts = []
    for n_steps in (1, 2, 4):
        state = ts.integrate(
            ladder,
            lj,
            integrator=integrator,
            temperature=temps,
            timestep=0.001,
            n_steps=n_steps,
        )
        attempts.append(state.system_extras[SystemExtras.REPLICA_ATTEMPTS].tolist())
        assert torch.equal(
            state.system_extras[SystemExtras.REPLICA_STEP], torch.full((6,), n_steps)
        )
    assert attempts == [[0] * 6, [1, 0, 0, 1, 0, 0], [1, 1, 0, 1, 1, 0]]


def test_einstein_ladders_sample_canonical_distributions() -> None:
    """Langevin replicas of Einstein crystals sample U ~ Gamma(3N/2, kT).

    Checks each replica's mean potential energy and kinetic temperature and the
    acceptance of each pair against independent canonical samples.
    """
    temperatures = [100.0, 130.0, 170.0, 220.0]
    n_ladders, n_atoms = 32, 4
    crystal = _argon((1, 1, 1))
    ladder, temps = ts.replica_ladder(
        ts.concatenate_states([crystal] * n_ladders), temperatures
    )
    ladder.rng = 302
    model = EinsteinModel(ladder, frequencies=10 / MetalUnits.time)
    integrator = ts.parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=10)
    run: dict[str, Any] = {
        "integrator": integrator,
        "temperature": temps,
        "timestep": 0.01,
    }
    state = ts.integrate(ladder, model, n_steps=500, **run)
    energies, kinetic_temps = [], []
    reporter = ts.TrajectoryReporter(
        None,
        prop_calculators={
            10: {
                "U": lambda s: energies.append(s.energy) or s.energy,
                "T": lambda s: kinetic_temps.append(s.calc_temperature()) or s.energy,
            }
        },
    )
    attempts0 = state.system_extras[SystemExtras.REPLICA_ATTEMPTS].clone()
    accepts0 = state.system_extras[SystemExtras.REPLICA_ACCEPTS].clone()
    state = ts.integrate(state, model, n_steps=3000, trajectory_reporter=reporter, **run)

    kT = (temps * MetalUnits.temperature).view(n_ladders, -1)
    mean_energy = torch.stack(energies).view(len(energies), n_ladders, -1).mean((0, 1))
    expected_energy = 1.5 * n_atoms * kT[0]
    mean_temp = torch.stack(kinetic_temps).view(len(energies), n_ladders, -1).mean((0, 1))
    assert (mean_energy / expected_energy - 1).abs().max() < 0.03
    assert (mean_temp / torch.tensor(temperatures, dtype=DTYPE) - 1).abs().max() < 0.03

    attempts = state.system_extras[SystemExtras.REPLICA_ATTEMPTS] - attempts0
    accepts = state.system_extras[SystemExtras.REPLICA_ACCEPTS] - accepts0
    rate = (accepts.view(n_ladders, -1).sum(0) / attempts.view(n_ladders, -1).sum(0))[:-1]
    gamma = torch.distributions.Gamma(1.5 * n_atoms, 1 / kT[0])
    torch.manual_seed(0)
    samples = gamma.sample((1_000_000,))
    beta = 1 / kT[0]
    log_ratio = (beta[:-1] - beta[1:]) * (samples[:, :-1] - samples[:, 1:])
    expected_rate = log_ratio.exp().clamp(max=1).mean(0)
    assert (rate - expected_rate).abs().max() < 0.04


@pytest.mark.parametrize("integrator", NVT_INTEGRATORS[1:])
def test_replicas_match_plain_runs(integrator: ts.Integrator) -> None:
    """Each replica samples the ensemble of a run at its own temperature alone.

    Compares the mean thermal potential energy of each replica of 16 ladders with
    that of the same integrator without exchanges, and the kinetic temperatures
    with their targets.
    """
    lj = LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2 * 3.405, dtype=DTYPE)
    temperatures = [30.0, 40.0, 53.0]
    crystal = _argon((1, 1, 1))
    lattice_energy = lj(crystal)["energy"]
    ladder, temps = ts.replica_ladder(ts.concatenate_states([crystal] * 16), temperatures)
    ladder.rng = 302
    run: dict[str, Any] = {"temperature": temps, "timestep": 0.004}
    means, states = [], []
    for integ in (ts.parallel_tempering(integrator, exchange_interval=5), integrator):
        frames: list[torch.Tensor] = []
        state = ts.integrate(ladder, lj, integrator=integ, n_steps=300, **run)
        reporter = ts.TrajectoryReporter(
            None,
            prop_calculators={
                5: {"x": functools.partial(_record, frames, lattice_energy)}
            },
        )
        state = ts.integrate(
            state, lj, integrator=integ, n_steps=1500, trajectory_reporter=reporter, **run
        )
        means.append(torch.stack(frames).view(len(frames), 2, 16, 3).mean((0, 2)))
        states.append(state)
    (pt_excess, pt_temp), (excess, _) = means
    rate = exchange_acceptance(states[0])
    assert rate[~rate.isnan()].min() > 0.3
    torch.testing.assert_close(pt_excess, excess, rtol=0.06, atol=0)
    torch.testing.assert_close(
        pt_temp, torch.tensor(temperatures, dtype=DTYPE), rtol=0.03, atol=0
    )


def _record(
    frames: list[torch.Tensor],
    lattice_energy: torch.Tensor,
    state: MDState,
    _model: object,
) -> torch.Tensor:
    """Store the thermal potential energy and kinetic temperature of each system."""
    frames.append(torch.stack([state.energy - lattice_energy, state.calc_temperature()]))
    return state.energy


class IdealGas(ModelInterface):
    """Non-interacting atoms."""

    def __init__(self) -> None:
        """Compute zero energies, forces and stresses in float64 on the CPU."""
        super().__init__()
        self._device, self._dtype = torch.device("cpu"), DTYPE
        self._compute_forces = self._compute_stress = True

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return zeros."""
        zeros = state.positions.new_zeros
        return {
            "energy": zeros(state.n_systems),
            "forces": torch.zeros_like(state.positions),
            "stress": zeros(state.n_systems, 3, 3),
        }


def test_crescale_ladders_sample_ideal_gas_volumes() -> None:
    """C-Rescale replicas of an ideal gas at their own T and P have <V> = N kT / P.

    The 3N - 3 thermalized DOF give V^(N-1) exp(-PV/kT), i.e. mean volume N kT / P.
    The ladder's pressures fall with temperature, so swaps exchange volumes.
    """
    n_atoms, n_ladders = 16, 128
    gas = ts.SimState(
        positions=10 * torch.rand(n_atoms, 3, dtype=DTYPE),
        masses=torch.full((n_atoms,), 40.0, dtype=DTYPE),
        cell=10 * torch.eye(3, dtype=DTYPE),
        pbc=True,
        atomic_numbers=torch.full((n_atoms,), 18),
    )
    temperatures, pressures = [30.0, 40.0, 53.0], torch.tensor([100.0, 150.0, 180.0])
    ladder, temps = ts.replica_ladder(
        ts.concatenate_states([gas] * n_ladders), temperatures
    )
    ladder.rng = 302
    run: dict[str, Any] = {
        "integrator": ts.parallel_tempering(
            ts.Integrator.npt_crescale_isotropic, exchange_interval=5
        ),
        "temperature": temps,
        "timestep": 0.004,
        "external_pressure": pressures.repeat(n_ladders),
    }
    model = IdealGas()
    state = ts.integrate(
        ladder, model, n_steps=500, tau_p=0.1, isothermal_compressibility=8e-3, **run
    )
    volumes: list[torch.Tensor] = []
    reporter = ts.TrajectoryReporter(
        None, prop_calculators={5: {"V": lambda s: volumes.append(s.volume) or s.volume}}
    )
    state = ts.integrate(state, model, n_steps=3000, trajectory_reporter=reporter, **run)
    mean_volume = torch.stack(volumes).view(len(volumes), n_ladders, 3).mean((0, 1))
    kT = torch.tensor(temperatures, dtype=DTYPE) * MetalUnits.temperature
    expected = n_atoms * kT / (pressures.to(DTYPE) * MetalUnits.pressure)
    rate = exchange_acceptance(state)
    assert rate[~rate.isnan()].min() > 0.3
    torch.testing.assert_close(mean_volume, expected, rtol=0.01, atol=0)


def test_demux_walkers() -> None:
    """Demuxing follows each walker through the replicas."""
    walkers = torch.tensor([[0, 1, 2], [1, 0, 2], [1, 2, 0]])
    values = 10 * walkers[..., None] + torch.arange(2)  # value of walker w: 10 w + j
    demuxed = demux_walkers(values, walkers)
    expected = 10 * torch.arange(3)[None, :, None] + torch.arange(2)
    assert torch.equal(demuxed, expected.expand_as(demuxed))


def test_demuxed_walkers_move_continuously(lj: LennardJonesModel) -> None:
    """Demuxed walker trajectories move smoothly while replicas jump at swaps."""
    ladder, temps = _rattled_ladders([10.0, 12.0, 14.4])
    ladder = ladder[:3]  # the 4-atom ladder
    positions, walkers = [], []
    reporter = ts.TrajectoryReporter(
        None,
        prop_calculators={
            1: {
                "x": lambda s: positions.append(s.positions.view(3, -1, 3)) or s.energy,
                "w": lambda s: walkers.append(replica_walker(s)) or s.energy,
            }
        },
    )
    state = ts.integrate(
        ladder,
        lj,
        integrator=ts.parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=3),
        temperature=temps[:3],
        timestep=0.002,
        n_steps=60,
        trajectory_reporter=reporter,
    )
    assert exchange_acceptance(state)[:2].min() > 0
    length = ladder.cell[0, 0, 0]

    def max_jump(frames: torch.Tensor) -> torch.Tensor:
        step = frames.diff(dim=0)
        return (step - length * torch.round(step / length)).norm(dim=-1).amax()

    per_replica = torch.stack(positions)
    per_walker = demux_walkers(per_replica, torch.stack(walkers))
    assert max_jump(per_walker) < 0.05
    assert max_jump(per_replica) > 0.1


def test_autobatched_ladders_stay_together(lj: LennardJonesModel) -> None:
    """Autobatching runs each ladder in one batch and restores the input order."""
    ladder, temps = ts.replica_ladder(_argon((1, 1, 1), (1, 1, 2), (1, 1, 1)), [10, 20])
    batcher = ts.BinningAutoBatcher(
        model=lj, memory_scales_with="n_atoms", max_memory_scaler=16
    )
    state = ts.integrate(
        ladder,
        lj,
        integrator=ts.parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=2),
        temperature=temps,
        timestep=0.002,
        n_steps=8,
        autobatcher=batcher,
    )
    assert len(batcher.index_bins) == 2
    assert torch.equal(state.atomic_numbers, ladder.atomic_numbers)
    assert torch.equal(state.n_atoms_per_system, ladder.n_atoms_per_system)
    assert torch.equal(state.group_idx, ladder.group_idx)
    assert torch.equal(
        state.system_extras[SystemExtras.REPLICA_ATTEMPTS], torch.tensor([2, 0] * 3)
    )
    walkers = replica_walker(state).view(3, 2).sort(dim=1).values
    assert torch.equal(walkers, torch.tensor([[0, 1]] * 3))


@pytest.mark.parametrize("integrator", NVT_INTEGRATORS)
def test_runs_reproduce_and_resume(
    lj: LennardJonesModel, integrator: ts.Integrator
) -> None:
    """Seeded runs repeat exactly, and two runs of n steps equal one of 2n."""
    ladder, temps = _rattled_ladders([10.0, 12.0, 14.4])
    ladder.rng = 42
    run: dict[str, Any] = {
        "integrator": ts.parallel_tempering(integrator, exchange_interval=10),
        "temperature": temps,
        "timestep": 0.002,
    }
    whole, again = (ts.integrate(ladder, lj, n_steps=30, **run) for _ in range(2))
    halves = ts.integrate(
        ts.integrate(ladder, lj, n_steps=15, **run), lj, n_steps=15, **run
    )
    assert exchange_acceptance(whole).nan_to_num().max() > 0
    for other in (again, halves):
        assert torch.equal(other.positions, whole.positions)
        assert torch.equal(other.momenta, whole.momenta)
        assert other.system_extras.keys() == whole.system_extras.keys()
        for key, value in whole.system_extras.items():
            assert torch.equal(other.system_extras[key], value), key


def _set_charges(state: ts.SimState) -> ts.SimState:
    state.system_extras[SystemExtras.TOTAL_CHARGE] = torch.arange(
        state.n_systems, dtype=DTYPE
    )
    return state


def _fix_first_atom(state: ts.SimState) -> ts.SimState:
    state.constraints = [FixAtoms(atom_idx=[0])]
    return state


def _one_ladder(state: ts.SimState) -> ts.SimState:
    state.group_idx = torch.zeros(state.n_systems, dtype=torch.long)
    return state


@pytest.mark.parametrize(
    ("change", "temperatures", "match"),
    [
        (lambda s: setattr(s, "group_idx", None) or s, None, "at least two replicas"),
        (None, [20.0, 10.0, 30.0, 40.0], "increase strictly"),
        (None, 20.0, "one temperature per replica"),
        (_one_ladder, [10.0, 20.0, 30.0, 40.0], "same atoms"),
        (_set_charges, None, "same total_charge"),
        (_fix_first_atom, None, "constraints"),
    ],
)
def test_invalid_ladders_raise(
    lj: LennardJonesModel, change: Any, temperatures: Any, match: str
) -> None:
    """Ladders that can't exchange raise before the run starts."""
    ladder, temps = ts.replica_ladder(_argon((1, 1, 1), (1, 1, 2)), [10.0, 20.0])
    if change is not None:
        ladder = change(ladder)
    with pytest.raises(ValueError, match=match):
        ts.integrate(
            ladder,
            lj,
            integrator=ts.parallel_tempering(
                ts.Integrator.nvt_langevin, exchange_interval=2
            ),
            temperature=temps if temperatures is None else temperatures,
            timestep=0.002,
            n_steps=1,
        )


@pytest.mark.parametrize(
    ("integrator", "interval", "match"),
    [
        (ts.Integrator.nve, 10, "supports"),
        (ts.Integrator.npt_langevin_isotropic, 10, "supports"),
        (ts.Integrator.npt_crescale_triclinic, 10, "supports"),
        (ts.Integrator.bxd_langevin, 10, "supports"),
        (ts.Integrator.nvt_langevin, 0, "exchange_interval"),
    ],
)
def test_unsupported_settings_raise(
    integrator: ts.Integrator, interval: int, match: str
) -> None:
    """Integrators without a defined exchange and empty intervals raise."""
    with pytest.raises(ValueError, match=match):
        ts.parallel_tempering(integrator, exchange_interval=interval)


def test_resume_rejects_init_settings_and_biases(lj: LennardJonesModel) -> None:
    """A continued run refuses new init settings, and biased models are refused."""
    ladder, temps = _rattled_ladders([10.0, 20.0])
    run: dict[str, Any] = {
        "integrator": ts.parallel_tempering(
            ts.Integrator.nvt_nose_hoover, exchange_interval=2
        ),
        "temperature": temps,
        "timestep": 0.002,
    }
    state = ts.integrate(ladder, lj, n_steps=2, **run)
    with pytest.raises(ValueError, match="continues its run"):
        ts.integrate(state, lj, n_steps=2, chain_length=4, **run)
    biased = SumModel(lj, RMSDBiasModel(0.05, 16.0, update_interval=10))
    with pytest.raises(ValueError, match="history-dependent"):
        ts.integrate(ladder, biased, n_steps=2, **run)


@pytest.mark.parametrize(
    ("lower", "match"),
    [
        ([False, True, False, False], "within one ladder"),
        ([False, False, False, True], "within one ladder"),
        ([True, True, False, False], "overlap"),
    ],
)
def test_exchange_replicas_rejects_invalid_pairs(lower: list[bool], match: str) -> None:
    """Pairs across ladders or sharing a replica raise."""
    state, kT = _pairs(2, (0.01, 0.02), (0.0, 0.0))
    if match == "overlap":
        state.group_idx = torch.zeros(4, dtype=torch.long)
    with pytest.raises(ValueError, match=match):
        exchange_replicas(state, kT, torch.tensor(lower))


def test_replica_ladder_layout() -> None:
    """Ladders repeat each system per temperature, as one group per system."""
    state = _argon((1, 1, 1), (1, 1, 2))
    state.system_extras[SystemExtras.REPLICA_WALKER] = torch.tensor([1, 0])
    ladder, temps = ts.replica_ladder(state, [10.0, 20.0, 30.0])
    assert torch.equal(ladder.group_idx, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert ladder.n_atoms_per_system.tolist() == [4, 4, 4, 8, 8, 8]
    assert temps.tolist() == [10.0, 20.0, 30.0] * 2
    assert SystemExtras.REPLICA_WALKER not in ladder.system_extras
    with pytest.raises(ValueError, match="strictly increasing"):
        ts.replica_ladder(state, [10.0, 10.0])
