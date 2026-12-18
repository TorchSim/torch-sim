"""Tests for parallel tempering (replica exchange MD)."""

import inspect
import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DEVICE, IdealGas
from torch_sim.constraints import FixAtoms
from torch_sim.enhanced_sampling import (
    RMSDBiasModel,
    demux_walkers,
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
)
from torch_sim.enhanced_sampling.replica_exchange import _REPLICA_FIELDS, _exchange
from torch_sim.integrators import MDState
from torch_sim.models.einstein import EinsteinModel
from torch_sim.models.interface import SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.pair_potential import PairForcesModel
from torch_sim.recording import InMemoryRecording, every, in_memory, per_atom, per_system
from torch_sim.recording import quantities as qty
from torch_sim.typing import SystemExtras
from torch_sim.units import MetalUnits


DTYPE = torch.float64
NVT_INTEGRATORS = (
    ts.Integrator.nvt_langevin,
    ts.Integrator.nvt_vrescale,
    ts.Integrator.nvt_nose_hoover,
)


def _columns(recording: InMemoryRecording, name: str) -> torch.Tensor:
    """Samples of a per-system scalar, shape (n_samples, n_systems)."""
    series = [system[name].values for system in recording.results]
    return torch.cat(series, dim=1).to(DEVICE)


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


def _rattled_ladders(
    temperatures: list[float],
    repeats: tuple[tuple[int, int, int], ...] = ((1, 1, 1), (1, 1, 2)),
) -> tuple[ts.SimState, torch.Tensor]:
    """Ladders of argon crystals, by default of 4 and 8 atoms, colder replicas rattled
    further.

    Colder replicas hold higher LJ energies, so a first swap is always accepted.
    """
    ladder, temps = replica_ladder(_argon(*repeats), temperatures)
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
    for key in (SystemExtras.REPLICA_ATTEMPTS, SystemExtras.REPLICA_ACCEPTS):
        state.system_extras[key] = torch.zeros(n_systems, dtype=torch.long)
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
        # pressures 0 and 0.002 eV/Å³ give βP of 0 and 0.1 / Å³: the replica of
        # higher βP holding the larger volume always gives it away, else
        # exp(-Δ(βP) ΔV)
        ((0.01, 0.02), (0.0, 0.0), (1000.0, 1010.0), (0.0, 0.002), 1.0),
        ((0.01, 0.02), (0.0, 0.0), (1010.0, 1000.0), (0.0, 0.002), math.exp(-1.0)),
        # one temperature: only the pressures differ, βP of 0 and 0.1 / Å³ again
        ((0.02, 0.02), (0.0, 1.0), (1010.0, 1000.0), (0.0, 0.002), math.exp(-1.0)),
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
    lower = torch.arange(2 * n_pairs) % 2 == 0
    _exchange(state, kT_tensor, lower, external_pressure, frozenset())
    rate = exchange_acceptance(state)[::2]
    assert torch.isnan(exchange_acceptance(state)[1::2]).all()
    sigma = math.sqrt(max(expected * (1 - expected), 1e-12) / n_pairs)
    assert abs(rate.mean().item() - expected) <= 4 * sigma + 1e-12


@pytest.mark.parametrize("lower_position", [0, 1])
@pytest.mark.parametrize(
    ("integrator", "replica_fields"),
    [
        (ts.Integrator.nvt_langevin, set()),
        (ts.Integrator.nvt_vrescale, set()),
        (ts.Integrator.nvt_nose_hoover, {"chain"}),
        (
            ts.Integrator.npt_crescale_isotropic,
            {
                "isothermal_compressibility",
                "tau_p",
                "initial_cell",
                "initial_cell_inv",
                "initial_volume",
            },
        ),
    ],
)
def test_swap_moves_whole_configurations(
    lj: LennardJonesModel,
    integrator: ts.Integrator,
    replica_fields: set[str],
    lower_position: int,
) -> None:
    """A swap moves configurations with rescaled momenta and leaves replica fields."""
    ladder, temps = _rattled_ladders([10.0, 30.0, 90.0])
    init, _ = parallel_tempering(integrator, exchange_interval=1)
    kT = temps * MetalUnits.temperature
    settings = {"kT": kT, "dt": torch.tensor(0.002)}
    accepted = inspect.signature(init).parameters
    state = init(
        state=ladder, model=lj, **{k: v for k, v in settings.items() if k in accepted}
    )
    # every attribute of the state is classified, so a new one has to be placed here
    # or in replica_fields (mirroring _REPLICA_FIELDS) before swaps carry it along
    index_fields = {
        "system_idx",
        "group_idx",
        "_rng",
        "_streams",
        "_model_output_keys",
    }  # global
    shared = {"atomic_numbers", "masses", "pbc"}  # equal along a ladder
    configuration = {"positions", "momenta", "forces", "cell", "energy", "_model_stress"}
    configuration |= {"stress"} if hasattr(state, "stress") else set()
    scoped = type(state)._get_scoped_attributes()
    assert scoped == index_fields | shared | configuration | replica_fields
    position = torch.arange(state.n_systems) % 3
    # distinct cells, thermostats and barostat settings, so any that moves wrongly
    # shows
    scale = 1 + 0.01 * position.to(DTYPE)
    state.cell = state.cell * scale[:, None, None]
    state.positions = state.positions * scale[state.system_idx, None]
    state.energy, state.forces = lj(state)["energy"], lj(state)["forces"]
    if hasattr(state, "stress"):
        state.stress = lj(state)["stress"]
    for name in replica_fields - {"chain"}:
        value = getattr(state, name)
        factor = 1 + torch.rand(state.n_systems, dtype=DTYPE)
        setattr(state, name, value * factor.view(-1, *[1] * (value.ndim - 1)))
    if "chain" in replica_fields:
        state.chain.momenta = torch.rand_like(state.chain.momenta)
    state.atom_extras["partial_charges"] = torch.rand(state.n_atoms, dtype=DTYPE)
    before = state.clone()
    lower = position == lower_position
    state = _exchange(state, kT, lower, None, _REPLICA_FIELDS[integrator])

    partner = torch.arange(state.n_systems)
    partner[lower] += 1
    partner[lower.roll(1)] -= 1
    atom = torch.cat(
        [torch.nonzero(before.system_idx == sys).squeeze(1) for sys in partner.tolist()]
    )
    assert torch.equal(state.positions, before.positions[atom])
    assert torch.equal(state.partial_charges, before.partial_charges[atom])
    moved = ["cell", "energy", "replica_walker"] + ["stress"] * hasattr(state, "stress")
    moved += ["_model_stress"] * (state._model_stress is not None)
    for name in moved:
        assert torch.equal(getattr(state, name), getattr(before, name)[partner]), name
    # the stored energy, forces and stress are those of the new configurations
    output = lj(state)
    for name in ("energy", "forces", "stress"):
        if hasattr(state, name):
            torch.testing.assert_close(
                getattr(state, name), output[name], rtol=0, atol=1e-12
            )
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
    for name in replica_fields - {"chain"}:
        assert torch.equal(getattr(state, name), getattr(before, name)), name
    if "chain" in replica_fields:
        for name in ("positions", "momenta", "masses", "tau"):
            assert torch.equal(getattr(state.chain, name), getattr(before.chain, name))
    assert torch.equal(state.replica_exchange_attempts, lower.long())
    assert torch.equal(state.replica_exchange_accepts, lower.long())


def test_step_alternates_even_and_odd_pairs_within_ladders(
    lj: LennardJonesModel,
) -> None:
    """Rounds alternate between even and odd pairs and never pair two ladders."""
    ladder, temps = _rattled_ladders([10.0, 30.0, 90.0])
    integrator = parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=2)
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
        attempts.append(state.replica_exchange_attempts.tolist())
        assert torch.equal(state.replica_step, torch.full((6,), n_steps))
    assert attempts == [[0] * 6, [1, 0, 0, 1, 0, 0], [1, 1, 0, 1, 1, 0]]


def test_exchanges_use_the_temperature_of_each_step(lj: LennardJonesModel) -> None:
    """Swaps follow a temperature schedule: equal temperatures accept every swap."""
    ladder, _ = replica_ladder(_argon((1, 1, 1)), [10.0, 1000.0])
    ladder.rng = 1
    pt = parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=1)
    run: dict[str, Any] = {"integrator": pt, "timestep": 0.002}
    # steps 1-3 run at 10 and 1000 K, steps 4-11 at 300 K everywhere
    schedule = torch.tensor([[10.0, 1000.0]] * 3 + [[300.0, 300.0]] * 8)
    first = ts.integrate(ladder, lj, n_steps=3, temperature=schedule[:3], **run)
    state = ts.integrate(ladder, lj, n_steps=11, temperature=schedule, **run)
    # 4 of the 8 steps at 300 K propose the only pair, and all of them swap
    gained = state.replica_exchange_accepts - first.replica_exchange_accepts
    assert gained.tolist() == [4, 0]


def test_einstein_ladders_sample_canonical_distributions() -> None:
    """Langevin replicas of Einstein crystals sample U ~ Gamma(3N/2, kT).

    Checks each replica's mean potential energy and kinetic temperature and the
    acceptance of each pair against independent canonical samples.
    """
    temperatures = [100.0, 130.0, 170.0, 220.0]
    n_ladders, n_atoms = 64, 4
    crystal = _argon((1, 1, 1))
    ladder, temps = replica_ladder(
        ts.concatenate_states([crystal] * n_ladders), temperatures
    )
    ladder.rng = 302
    model = EinsteinModel(ladder, frequencies=10 / MetalUnits.time)
    pt = parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=10)
    run: dict[str, Any] = {"integrator": pt, "temperature": temps, "timestep": 0.01}
    state = ts.integrate(ladder, model, n_steps=500, **run)
    recording = in_memory(every(10, qty.potential_energy, qty.temperature))
    attempts0, accepts0 = state.replica_exchange_attempts, state.replica_exchange_accepts
    state = ts.integrate(state, model, n_steps=3000, trajectory=recording, **run)

    kT = (temps * MetalUnits.temperature).view(n_ladders, -1)
    energies, kinetic_temps = (
        _columns(recording, name) for name in ("potential_energy", "temperature")
    )
    mean_energy = energies.view(len(energies), n_ladders, -1).mean((0, 1))
    expected_energy = 1.5 * n_atoms * kT[0]
    mean_temp = kinetic_temps.view(len(energies), n_ladders, -1).mean((0, 1))
    assert (mean_energy / expected_energy - 1).abs().max() < 0.03
    assert (mean_temp / torch.tensor(temperatures, dtype=DTYPE) - 1).abs().max() < 0.03

    attempts = state.replica_exchange_attempts - attempts0
    accepts = state.replica_exchange_accepts - accepts0
    rate = (accepts.view(n_ladders, -1).sum(0) / attempts.view(n_ladders, -1).sum(0))[:-1]
    gamma = torch.distributions.Gamma(1.5 * n_atoms, 1 / kT[0])
    # manual_seed affects every GPU, so restore all their streams afterward.
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(0)
        samples = gamma.sample((1_000_000,))
    beta = 1 / kT[0]
    log_ratio = (beta[:-1] - beta[1:]) * (samples[:, :-1] - samples[:, 1:])
    expected_rate = log_ratio.exp().clamp(max=1).mean(0)
    assert (rate - expected_rate).abs().max() < 0.04


def test_nose_hoover_replicas_match_plain_runs() -> None:
    """Nosé-Hoover replicas sample the ensemble of a run at their own temperature.

    Compares the mean thermal potential energy of each replica of 16 ladders with
    that of Nosé-Hoover runs without exchanges, and the kinetic temperatures with
    their targets.
    """
    integrator = ts.Integrator.nvt_nose_hoover
    lj = LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2 * 3.405, dtype=DTYPE)
    temperatures = [30.0, 40.0, 53.0]
    crystal = _argon((1, 1, 1))
    lattice_energy = lj(crystal)["energy"]
    ladder, temps = replica_ladder(ts.concatenate_states([crystal] * 16), temperatures)
    ladder.rng = 302
    run: dict[str, Any] = {
        "temperature": temps,
        "timestep": 0.004,
        "chain_steps": 1,
        "sy_steps": 1,
    }
    means, states = [], []
    for integ in (parallel_tempering(integrator, exchange_interval=5), integrator):
        state = ts.integrate(ladder, lj, integrator=integ, n_steps=300, **run)
        recording = in_memory(every(5, qty.potential_energy, qty.temperature))
        state = ts.integrate(
            state, lj, integrator=integ, n_steps=1500, trajectory=recording, **run
        )
        excess = _columns(recording, "potential_energy") - lattice_energy
        samples = torch.stack([excess, _columns(recording, "temperature")], dim=1)
        means.append(samples.view(len(samples), 2, 16, 3).mean((0, 2)))
        states.append(state)
    (pt_excess, pt_temp), (excess, _) = means
    rate = exchange_acceptance(states[0])
    assert rate[~rate.isnan()].min() > 0.3
    torch.testing.assert_close(pt_excess, excess, rtol=0.06, atol=0)
    torch.testing.assert_close(
        pt_temp, torch.tensor(temperatures, dtype=DTYPE), rtol=0.03, atol=0
    )


@pytest.mark.parametrize(
    ("temperatures", "pressures"),
    [([30.0, 40.0, 53.0], [100.0, 150.0, 180.0]), ([40.0] * 3, [100.0, 120.0, 144.0])],
)
def test_crescale_ladders_sample_ideal_gas_volumes(
    temperatures: list[float], pressures: list[float]
) -> None:
    """C-Rescale replicas of an ideal gas at their own T and P have <V> = N kT / P.

    The 3N - 3 thermalized DOF give V^(N-1) exp(-PV/kT), i.e. mean volume N kT / P.
    Swaps exchange volumes between temperature ladders and pressure-only ladders.
    """
    n_atoms, n_ladders = 16, 128
    gas = ts.SimState(
        positions=10 * torch.rand(n_atoms, 3, dtype=DTYPE),
        masses=torch.full((n_atoms,), 40.0, dtype=DTYPE),
        cell=10 * torch.eye(3, dtype=DTYPE),
        pbc=True,
        atomic_numbers=torch.full((n_atoms,), 18),
    )
    ladder, temps = replica_ladder(ts.concatenate_states([gas] * n_ladders), temperatures)
    ladder.rng = 302
    run: dict[str, Any] = {
        "integrator": parallel_tempering(
            ts.Integrator.npt_crescale_isotropic, exchange_interval=5
        ),
        "temperature": temps,
        "timestep": 0.004,
        "external_pressure": torch.tensor(pressures).repeat(n_ladders),
    }
    model = IdealGas()
    state = ts.integrate(
        ladder, model, n_steps=500, tau_p=0.1, isothermal_compressibility=8e-3, **run
    )
    recording = in_memory(every(5, qty.volume))
    state = ts.integrate(state, model, n_steps=3000, trajectory=recording, **run)
    volumes = _columns(recording, "volume")
    mean_volume = volumes.view(len(volumes), n_ladders, 3).mean((0, 1))
    kT = torch.tensor(temperatures, dtype=DTYPE) * MetalUnits.temperature
    expected = n_atoms * kT / (torch.tensor(pressures, dtype=DTYPE) * MetalUnits.pressure)
    rate = exchange_acceptance(state)
    assert rate[~rate.isnan()].min() > 0.3
    torch.testing.assert_close(mean_volume, expected, rtol=0.01, atol=0)


def test_demuxed_walkers_move_continuously(lj: LennardJonesModel) -> None:
    """Demuxed walker trajectories move smoothly while replicas jump at swaps."""
    ladder, temps = _rattled_ladders([10.0, 12.0, 14.4])
    ladder = ladder[:3]  # the 4-atom ladder
    positions = per_atom(lambda state: state.positions, name="positions")
    walker = per_system(lambda state: state.replica_walker, name="walker")
    recording = in_memory(every(1, positions, walker))
    state = ts.integrate(
        ladder,
        lj,
        integrator=parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=3),
        temperature=temps[:3],
        timestep=0.002,
        n_steps=60,
        trajectory=recording,
    )
    assert exchange_acceptance(state)[:2].min() > 0
    length = ladder.cell[0, 0, 0]

    def max_jump(frames: torch.Tensor) -> torch.Tensor:
        step = frames.diff(dim=0)
        return (step - length * torch.round(step / length)).norm(dim=-1).amax()

    per_replica = torch.stack([r["positions"].values for r in recording.results], dim=1)
    per_walker = demux_walkers(per_replica, _columns(recording, "walker").cpu())
    assert max_jump(per_walker) < 0.05
    assert max_jump(per_replica) > 0.1
    # walker ids count within a ladder, so frames of two ladders can't be demuxed
    with pytest.raises(ValueError, match="one ladder at a time"):
        demux_walkers(torch.zeros(1, 4), torch.tensor([[1, 0, 0, 1]]))


def test_autobatched_ladders_stay_together(lj: LennardJonesModel) -> None:
    """Autobatching runs each ladder in one batch and restores the input order."""
    ladder, temps = _rattled_ladders([10.0, 20.0], ((1, 1, 1), (1, 1, 2), (1, 1, 1)))
    batcher = ts.Batching(max_atoms=16).plan(ladder, lj)
    state = ts.integrate(
        ladder,
        lj,
        integrator=parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=2),
        temperature=temps,
        timestep=0.002,
        n_steps=8,
        batching=batcher,
    )
    assert sorted(map(sorted, batcher.batches)) == [[0, 2], [1]]
    assert torch.equal(state.atomic_numbers, ladder.atomic_numbers)
    assert torch.equal(state.n_atoms_per_system, ladder.n_atoms_per_system)
    assert torch.equal(state.group_idx, ladder.group_idx)
    assert torch.equal(state.replica_exchange_attempts, torch.tensor([2, 0] * 3))
    # each ladder's walkers moved with its own accepted swaps
    accepts = state.replica_exchange_accepts.view(3, 2)[:, 0]
    assert bool((accepts > 0).all())
    walkers = torch.stack([accepts % 2, 1 - accepts % 2], dim=1).flatten()
    assert torch.equal(state.replica_walker, walkers)


@pytest.mark.parametrize("integrator", NVT_INTEGRATORS)
def test_runs_reproduce_and_resume(
    lj: LennardJonesModel, integrator: ts.Integrator
) -> None:
    """Seeded runs repeat exactly, and two runs of n steps equal one of 2n."""
    ladder, temps = _rattled_ladders([10.0, 12.0, 14.4])
    ladder.rng = 42
    run: dict[str, Any] = {
        "integrator": parallel_tempering(integrator, exchange_interval=10),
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


def _change_second_replica(name: str, value: Any) -> Callable[[ts.SimState], Any]:
    """Change attribute ``name`` of the second replica's atoms or system to ``value``."""

    def change(state: ts.SimState) -> ts.SimState:
        values = getattr(state, name).clone()
        values[4 if values.shape[0] == state.n_atoms else 1] = value
        setattr(state, name, values)
        return state

    return change


def _one_ladder(state: ts.SimState) -> ts.SimState:
    state.group_idx = torch.zeros(state.n_systems, dtype=torch.long)
    return state


@pytest.mark.parametrize(
    ("change", "temperatures", "match"),
    [
        (lambda s: setattr(s, "group_idx", None) or s, None, "at least two replicas"),
        (None, 20.0, "one temperature per replica"),
        (_one_ladder, [10.0, 20.0, 30.0, 40.0], "same atoms"),
        (_set_charges, None, "same total_charge"),
        (_change_second_replica("atomic_numbers", 36), None, "same atomic_numbers"),
        (_change_second_replica("masses", 80.0), None, "same masses"),
        (_change_second_replica("pbc", value=False), None, "same pbc"),
        (_change_second_replica("cell", 6 * torch.eye(3)), None, "same cell"),
        (_fix_first_atom, None, "constraints"),
    ],
)
def test_invalid_ladders_raise(
    lj: LennardJonesModel, change: Any, temperatures: Any, match: str
) -> None:
    """Ladders that can't exchange raise before the run starts."""
    ladder, temps = replica_ladder(_argon((1, 1, 1), (1, 1, 2)), [10.0, 20.0])
    if change is not None:
        ladder = change(ladder)
    with pytest.raises(ValueError, match=match):
        ts.integrate(
            ladder,
            lj,
            integrator=parallel_tempering(
                ts.Integrator.nvt_langevin, exchange_interval=2
            ),
            temperature=temps if temperatures is None else temperatures,
            timestep=0.002,
            n_steps=1,
        )


@pytest.mark.parametrize(
    ("integrator", "temperatures", "match"),
    [
        (ts.Integrator.nvt_langevin, [20.0, 10.0, 30.0, 40.0], "increase strictly"),
        (ts.Integrator.nvt_langevin, [10.0, 10.0, 30.0, 40.0], "increase strictly"),
        (ts.Integrator.npt_crescale_isotropic, [20.0, 10.0, 30.0, 40.0], "not decrease"),
    ],
)
def test_ladder_temperature_order(
    lj: LennardJonesModel,
    integrator: ts.Integrator,
    temperatures: list[float],
    match: str,
) -> None:
    """Temperatures rise strictly at constant volume and never fall at constant P."""
    ladder, _ = replica_ladder(_argon((1, 1, 1), (1, 1, 2)), [10.0, 20.0])
    npt = integrator == ts.Integrator.npt_crescale_isotropic
    pressure: dict[str, Any] = {"external_pressure": 0.0} if npt else {}
    with pytest.raises(ValueError, match=match):
        ts.integrate(
            ladder,
            lj,
            integrator=parallel_tempering(integrator, exchange_interval=2),
            temperature=temperatures,
            timestep=0.002,
            n_steps=1,
            **pressure,
        )


@pytest.mark.parametrize(
    ("integrator", "interval", "match"),
    [
        (ts.Integrator.nve, 10, "supports"),
        (ts.Integrator.npt_langevin, 10, "supports"),
        (ts.Integrator.npt_crescale_triclinic, 10, "supports"),
        (ts.Integrator.bxd_langevin, 10, "supports"),
        (ts.Integrator.nvt_langevin, 0, "exchange_interval"),
        (ts.Integrator.nvt_langevin, 2.5, "exchange_interval"),
    ],
)
def test_unsupported_settings_raise(
    integrator: ts.Integrator, interval: int, match: str
) -> None:
    """Integrators without a defined exchange and empty intervals raise."""
    with pytest.raises(ValueError, match=match):
        parallel_tempering(integrator, exchange_interval=interval)


def test_resume_rejects_init_settings_and_unsuitable_models(
    lj: LennardJonesModel,
) -> None:
    """A continued run refuses new init settings, and biased or energy-less models
    are refused.
    """
    ladder, temps = _rattled_ladders([10.0, 20.0])
    run: dict[str, Any] = {
        "integrator": parallel_tempering(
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
    # direct pair forces report zero energies, which would accept every swap
    pair_forces = PairForcesModel(lambda dr, _zi, _zj: -dr, cutoff=5.0, dtype=DTYPE)
    with pytest.raises(ValueError, match="potential energy"):
        ts.integrate(ladder, pair_forces, n_steps=2, **run)


def test_replica_ladder_layout() -> None:
    """Ladders repeat each system per temperature, as one group per system."""
    state = _argon((1, 1, 1), (1, 1, 2))
    state.system_extras[SystemExtras.REPLICA_WALKER] = torch.tensor([1, 0])
    state = ts.nvt_langevin_init(state, LennardJonesModel(dtype=DTYPE), kT=0.01)
    ladder, temps = replica_ladder(state, [10.0, 20.0, 30.0])
    assert type(ladder) is ts.SimState  # momenta are sampled at each temperature
    assert torch.equal(ladder.group_idx, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert ladder.n_atoms_per_system.tolist() == [4, 4, 4, 8, 8, 8]
    assert temps.tolist() == [10.0, 20.0, 30.0] * 2
    assert SystemExtras.REPLICA_WALKER not in ladder.system_extras
    with pytest.raises(ValueError, match="non-decreasing"):
        replica_ladder(state, [20.0, 10.0])
    _, level = replica_ladder(state, [10.0, 10.0])  # for pressure ladders
    assert level.tolist() == [10.0] * 4


@pytest.mark.parametrize("offset", [0, 1, 3])
def test_ladder_streams_stay_with_temperature_slots(
    lj: LennardJonesModel, offset: int
) -> None:
    """An exchange due on one ladder leaves other ladders' streams independent."""
    source = _rattled_ladders([10.0, 20.0])[0][:2]
    source.group_idx = None
    source.seed_systems(91)
    ladder, temperatures = replica_ladder(source, [10.0, 20.0])
    assert ladder._streams
    seeds = [gen.initial_seed() for gen in ladder._streams.generators]
    assert len({seed % 2**32 for seed in seeds}) == ladder.n_systems
    init, step = parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=2)
    kT = temperatures * MetalUnits.temperature
    state = init(state=ladder, model=lj, kT=kT)
    state.replica_step[:2] = offset
    solo = state[2:]
    reference = ts.nvt_langevin_step(state.clone(), lj, dt=0.001, kT=kT)
    assert reference._streams
    if offset == 1:  # Step 2 proposes the bottom pair. Step 4 has no odd pair.
        torch.rand((), generator=reference._streams.generators[0], dtype=reference.dtype)
    for batch, target in ((state, kT), (solo, kT[2:])):
        step(state=batch, model=lj, dt=torch.tensor(0.001), kT=target)
    assert state._streams
    assert solo._streams
    assert [gen.initial_seed() for gen in state._streams.generators] == seeds
    for actual, expected in zip(
        state._streams.generators, reference._streams.generators, strict=True
    ):
        assert torch.equal(actual.get_state(), expected.get_state())
    for actual, expected in zip(
        state._streams.generators[2:], solo._streams.generators, strict=True
    ):
        assert torch.equal(actual.get_state(), expected.get_state())


def test_ladder_streams_follow_parents_through_seed_collision() -> None:
    """Reordering parents preserves child streams even when CPU seed keys collide."""
    source = _argon((1, 1, 1), (1, 1, 1))
    # These two parents generate children with identical low 32 bits on CPU.
    source.seed_systems([55284, 22447])
    reversed_source = source[[1, 0]]
    ladder, _ = replica_ladder(source, [100, 200])
    reversed_ladder, _ = replica_ladder(reversed_source, [100, 200])
    assert ladder._streams
    assert reversed_ladder._streams
    seeds = [gen.initial_seed() for gen in ladder._streams.generators]
    reordered = [gen.initial_seed() for gen in reversed_ladder._streams.generators]
    assert len({seed % 2**32 for seed in seeds}) == 4
    assert seeds == reordered[2:] + reordered[:2]
