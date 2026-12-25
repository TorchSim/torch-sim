import io
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.cell import Cell
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.geometry import find_mic
from ase.mep import NEB as ASENEB
from ase.mep.neb import ImprovedTangentMethod, NEBState
from ase.optimize import FIRE
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.transform import Rotation

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, SimulatedGpu
from torch_sim.constraints import Constraint, FixAtoms, FixCom, FixSymmetry
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel, lennard_jones_pair
from torch_sim.models.pair_potential import PairPotentialModel
from torch_sim.recording import frames, to_file
from torch_sim.workflows.neb import (
    cell_deformation_neb_forces,
    interpolate_path,
    neb_forces,
    run_neb,
)


VALLEY_SCALE, VALLEY_CURVE = 5.0, 0.5


class DoubleWellModel(ModelInterface):
    """Curved double well with minima at x = ±1 and a saddle at (0, -VALLEY_CURVE, 0).

    The barrier in eV is a tenth of the atomic number, so bands of different elements
    have different barriers whatever their group or batch position.
    """

    def __init__(self) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, DTYPE
        self._compute_forces, self._compute_stress = True, False

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        x, y, z = state.positions.T
        barrier = state.atomic_numbers.to(DTYPE) / 10
        u = x**2 - 1
        v = y - VALLEY_CURVE * u
        atom_energy = barrier * u**2 + VALLEY_SCALE * v**2 + z**2
        grad_x = 4 * barrier * x * u - 4 * VALLEY_SCALE * VALLEY_CURVE * x * v
        forces = -torch.stack([grad_x, 2 * VALLEY_SCALE * v, 2 * z], dim=1)
        energy = torch.zeros(state.n_systems, device=DEVICE, dtype=DTYPE)
        return {
            "energy": energy.index_add(0, state.system_idx, atom_energy),
            "forces": forces,
        }


def make_state(
    positions: list[list[float]],
    atomic_number: int = 10,
    *,
    pbc: bool = False,
    cell_length: float = 10.0,
    constraints: Sequence[Constraint] = (),
) -> ts.SimState:
    n_atoms = len(positions)
    state = ts.SimState(
        positions=torch.tensor(positions, device=DEVICE, dtype=DTYPE),
        masses=torch.ones(n_atoms, device=DEVICE, dtype=DTYPE),
        cell=torch.eye(3, device=DEVICE, dtype=DTYPE) * cell_length,
        pbc=pbc,
        atomic_numbers=torch.full((n_atoms,), atomic_number, device=DEVICE),
    )
    state.constraints = list(constraints)
    return state


def endpoints(*atomic_numbers: int) -> tuple[ts.SimState, ts.SimState]:
    """Batched endpoints of the double well, one band per atomic number."""
    initial, final = (
        ts.concatenate_states([make_state([[x, 0.0, 0.0]], z) for z in atomic_numbers])
        for x in (-1.0, 1.0)
    )
    return initial, final


def test_interpolate_path_builds_one_group_per_band() -> None:
    """Bands of different sizes are consecutive groups that keep their endpoints."""
    initial = ts.concatenate_states(
        [make_state([[0.0, 0.0, 0.0]]), make_state([[0.0, 1.0, 0.0], [2.0, 0, 0]])]
    )
    final = ts.concatenate_states(
        [make_state([[1.0, 0.0, 0.0]]), make_state([[0.0, 1.0, 3.0], [2.0, 0, 6.0]])]
    )
    for end in (initial, final):  # images are copies, which can't share a stream
        end.seed(0)

    bands = interpolate_path(initial, final, n_images=2)

    assert bands._rng_streams is None
    assert bands.group_idx.tolist() == [0] * 4 + [1] * 4
    assert bands.n_atoms_per_system.tolist() == [1] * 4 + [2] * 4
    # fractions of 1/3 are inexact, so this also checks they are taken in float64
    fractions = torch.tensor([0, 1 / 3, 2 / 3, 1], device=DEVICE, dtype=DTYPE)
    torch.testing.assert_close(bands.positions[:4, 0], fractions, rtol=0, atol=0)
    torch.testing.assert_close(
        bands.positions[4:].view(4, 2, 3)[:, :, 2],
        torch.stack([3 * fractions, 6 * fractions], dim=1),
        rtol=0,
        atol=1e-15,
    )
    # endpoints are copied exactly, not recomputed from the displacement
    assert torch.equal(bands[[0, 4]].positions, initial.positions)
    assert torch.equal(bands[[3, 7]].positions, final.positions)


def test_interpolate_path_ignores_endpoint_groups() -> None:
    """Endpoints grouped for a joint relaxation still give one group per band."""
    initial, final = endpoints(5, 8)
    expected = interpolate_path(initial, final, n_images=2)
    for state in (initial, final):
        state.group_idx = torch.zeros(2, dtype=torch.int64, device=DEVICE)

    bands = interpolate_path(initial, final, n_images=2)

    assert bands.group_idx.tolist() == [0] * 4 + [1] * 4
    assert torch.equal(bands.positions, expected.positions)


SKEWED_CELL = [[5.0, 0, 0], [15.0, 5.0, 0], [0, -10.0, 5.0]]  # rows, not reduced


@pytest.mark.parametrize(
    ("cell", "pbc", "fractional_ends"),
    [
        (np.eye(3) * 10, True, [(0.98, 0, 0), (0.02, 0, 0)]),
        (np.eye(3) * 10, False, [(0.98, 0, 0), (0.02, 0, 0)]),
        # rounding fractional coordinates gives 4.6 and 5.0 A here, ASE 2.5 and 2.3 A
        (SKEWED_CELL, True, [(0.1, 0.2, 0.3), (0.6, 0.7, 0.9)]),
        (SKEWED_CELL, True, [(0, 0, 0), (0.9, 0.1, 0.6)]),
    ],
)
def test_interpolate_path_minimum_image(
    cell: list[list[float]], *, pbc: bool, fractional_ends: list[tuple[float, ...]]
) -> None:
    """Bands follow the shortest periodic image, as ASE's find_mic, in any cell."""
    cell_array = np.asarray(cell)
    initial_pos, final_pos = np.asarray(fractional_ends) @ cell_array
    ends = [
        ts.SimState(
            positions=torch.tensor(pos[None], device=DEVICE, dtype=DTYPE),
            masses=torch.ones(1, device=DEVICE, dtype=DTYPE),
            cell=torch.tensor(cell_array.T, device=DEVICE, dtype=DTYPE),
            pbc=pbc,
            atomic_numbers=torch.tensor([18], device=DEVICE),
        )
        for pos in (initial_pos, final_pos)
    ]

    bands = interpolate_path(*ends, n_images=1)

    expected, _ = find_mic(final_pos - initial_pos, cell_array, pbc=pbc)
    positions = bands.positions.cpu().numpy()
    # the final endpoint becomes the periodic image of final closest to initial
    np.testing.assert_allclose(positions[2] - positions[0], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(positions[1], initial_pos + expected / 2, atol=1e-12)


def test_interpolate_path_propagates_fix_atoms() -> None:
    """Every image of every band fixes the same atoms as its endpoints."""
    fixed = [FixAtoms(atom_idx=torch.tensor([0], device=DEVICE))]
    initial = ts.concatenate_states(
        [make_state([[0, 0, 0], [0, 1, 0]], constraints=fixed) for _ in range(2)]
    )
    final = ts.concatenate_states(
        [make_state([[0, 0, 0], [1, 1, 0]], constraints=fixed) for _ in range(2)]
    )

    bands = interpolate_path(initial, final, n_images=3)

    (constraint,) = bands.constraints
    assert isinstance(constraint, FixAtoms)
    assert sorted(constraint.atom_idx.tolist()) == list(range(0, 20, 2))


def fixed_pair(
    positions: tuple[tuple[float, ...], ...] = ((0, 0, 0), (1, 1, 1)),
    fixed: tuple[int, ...] = (0,),
    **kwargs: Any,
) -> ts.SimState:
    constraints = [FixAtoms(atom_idx=torch.tensor(fixed, device=DEVICE))] if fixed else []
    return make_state([list(pos) for pos in positions], constraints=constraints, **kwargs)


@pytest.mark.parametrize(
    ("final", "n_images", "match"),
    [
        (fixed_pair(), 0, "n_images must be a positive integer"),
        (fixed_pair(), True, "n_images must be a positive integer"),
        (fixed_pair(), 1.5, "n_images must be a positive integer"),
        (fixed_pair(((0, 0, 0), (1, 1, 1), (2, 2, 2))), 1, "same atoms per system"),
        (fixed_pair(atomic_number=18), 1, "same atom types"),
        (fixed_pair(pbc=True), 1, "same PBC"),
        (fixed_pair(cell_length=11.0), 1, "endpoint cells must match"),
        (fixed_pair(fixed=()), 1, "matching constraints"),
        (fixed_pair(fixed=(1,)), 1, "act on the same atoms"),
        (fixed_pair(((0.5, 0, 0), (1, 1, 1))), 1, "Fixed atoms must sit"),
    ],
)
def test_interpolate_path_rejects_invalid_endpoints(
    final: ts.SimState, n_images: object, match: str
) -> None:
    """Endpoints that can't form a fixed-cell band fail fast."""
    with pytest.raises(ValueError, match=match):
        # non-int n_images on purpose
        interpolate_path(fixed_pair(), final, n_images=n_images)  # ty: ignore[invalid-argument-type]


def test_interpolate_path_rejects_fix_com_on_different_systems() -> None:
    """FixCom must hold the same bands at both endpoints."""
    initial, final = endpoints(10, 10)
    initial.constraints, final.constraints = FixCom([0]), FixCom([1])
    with pytest.raises(ValueError, match="same atoms and systems"):
        interpolate_path(initial, final, n_images=1)


def test_interpolate_path_accepts_equivalent_fixed_atoms() -> None:
    """Fixed atoms listed in another order or moved by a lattice vector are the same."""
    initial = fixed_pair(((0, 0, 0), (1, 1, 1)), fixed=(0, 1), pbc=True)
    final = fixed_pair(((10, 0, 0), (1, 1, 1)), fixed=(1, 0), pbc=True)

    bands = interpolate_path(initial, final, n_images=1)

    assert torch.equal(bands.positions[:2], bands.positions[2:4])
    assert torch.equal(bands.positions[:2], bands.positions[4:])


def ase_neb_forces(
    positions: np.ndarray,
    energies: np.ndarray,
    forces: np.ndarray,
    *,
    spring_constant: float,
    climb: bool,
) -> np.ndarray:
    """NEB forces of ASE's improved-tangent NEB for one band, endpoints zero."""
    images = [Atoms(f"Ar{positions.shape[1]}", positions=pos) for pos in positions]
    neb = ASENEB(images, k=spring_constant, climb=climb, method="improvedtangent")
    neb_state = NEBState(neb, images, energies)
    tangent_method = ImprovedTangentMethod(neb)
    neb_forces = np.zeros_like(forces)
    for idx in range(1, len(images) - 1):
        spring_minus, spring_plus = neb_state.spring(idx - 1), neb_state.spring(idx)
        tangent = tangent_method.get_tangent(neb_state, spring_minus, spring_plus, idx)
        tangent /= np.linalg.norm(tangent)
        force_along = np.vdot(forces[idx], tangent)
        if climb and idx == neb_state.imax:
            neb_forces[idx] = forces[idx] - 2 * force_along * tangent
        else:
            spring = spring_plus.nt * spring_plus.k - spring_minus.nt * spring_minus.k
            neb_forces[idx] = forces[idx] - force_along * tangent + spring * tangent
    return neb_forces


@pytest.mark.parametrize("climb", [True, False])
def test_neb_forces_match_ase_per_band(*, climb: bool) -> None:
    """Batched bands of different sizes each get ASE's NEB forces, without cross-talk.

    The first band's highest image is its third, the second band's its first, and
    the energies cover the uphill, downhill, maximum and minimum tangent cases.
    """
    rng = np.random.default_rng(seed=0)
    band_specs = [(2, [0.0, 0.2, 0.7, 0.4, 0.5, 0.1]), (3, [0.3, 0.9, 0.2, 0.25, 0.0])]
    states, energies, forces, expected = [], [], [], []
    for n_atoms, band_energies in band_specs:
        n_systems = len(band_energies)
        positions = rng.normal(size=(n_systems, n_atoms, 3))
        band_forces = rng.normal(size=(n_systems, n_atoms, 3))
        states.extend(make_state(pos.tolist()) for pos in positions)
        energies.append(torch.tensor(band_energies, device=DEVICE, dtype=DTYPE))
        forces.append(torch.tensor(band_forces, device=DEVICE, dtype=DTYPE).view(-1, 3))
        neb = ase_neb_forces(
            positions,
            np.array(band_energies),
            band_forces,
            spring_constant=0.3,
            climb=climb,
        )
        expected.append(torch.tensor(neb, device=DEVICE, dtype=DTYPE).view(-1, 3))
    bands = ts.concatenate_states(states)
    bands.group_idx = torch.tensor([0] * 6 + [1] * 5, device=DEVICE)

    got = neb_forces(
        bands, torch.cat(energies), torch.cat(forces), spring_constant=0.3, climb=climb
    )

    # ASE does the same float64 arithmetic in a different order: a few ulp apart
    torch.testing.assert_close(got, torch.cat(expected), rtol=1e-12, atol=1e-13)


def test_neb_forces_climb_only_last_of_tied_images() -> None:
    """Of two images tied for the highest energy, only the last one climbs, as in ASE."""
    initial, final = endpoints(10)
    bands = interpolate_path(initial, final, n_images=2)
    energy = torch.tensor([0.0, 1.0, 1.0, 0.0], device=DEVICE, dtype=DTYPE)
    forces = torch.tensor(
        [[0.0, 0, 0], [0.3, 0.1, 0], [-0.3, 0.1, 0], [0, 0, 0]],
        device=DEVICE,
        dtype=DTYPE,
    )

    got = neb_forces(bands, energy, forces, spring_constant=0.1, climb=True)

    # tangent along x for both images: the first gets no spring force from equal
    # segments and drops its parallel force, the second inverts its parallel force
    expected = torch.tensor(
        [[0.0, 0, 0], [0, 0.1, 0], [0.3, 0.1, 0], [0, 0, 0]], device=DEVICE, dtype=DTYPE
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("climb", [True, False])
def test_neb_forces_keep_true_forces_where_images_coincide(*, climb: bool) -> None:
    """Coincident images have no tangent, so they keep their true forces, not NaN."""
    initial, _ = endpoints(10)
    bands = interpolate_path(initial, initial, n_images=3)
    energy = torch.tensor([0.0, 0.2, 0.5, 0.1, 0.0], device=DEVICE, dtype=DTYPE)
    forces = torch.randn(5, 3, device=DEVICE, dtype=DTYPE)

    got = neb_forces(bands, energy, forces, spring_constant=0.1, climb=climb)

    assert torch.equal(got[1:4], forces[1:4])
    assert not got[[0, 4]].any()


def test_run_neb_finds_the_saddle_of_every_band() -> None:
    """Climbing images of batched bands reach the analytic saddles and barriers."""
    atomic_numbers = (8, 10, 13)
    initial, final = endpoints(*atomic_numbers)

    result = run_neb(initial, final, DoubleWellModel(), n_images=5, climb=True, fmax=1e-6)

    energy = result.energy.view(3, 7)
    climbers = energy.argmax(dim=1) + 7 * torch.arange(3, device=DEVICE)
    # Force below fmax puts a climber within fmax / curvature (~1e-7 A) of the saddle,
    # where the energy error is second order
    saddles = torch.tensor([[0, -VALLEY_CURVE, 0]] * 3, device=DEVICE, dtype=DTYPE)
    torch.testing.assert_close(result.positions[climbers], saddles, rtol=0, atol=1e-6)
    barriers = torch.tensor(atomic_numbers, device=DEVICE, dtype=DTYPE) / 10
    torch.testing.assert_close(energy.max(dim=1).values, barriers, rtol=0, atol=1e-12)
    assert torch.equal(result[[0, 7, 14]].positions, initial.positions)
    assert torch.equal(result[[6, 13, 20]].positions, final.positions)
    assert ts.system_wise_max_force(result).max() < 1e-6


class ModelCalculator(Calculator):
    """ASE calculator for a TorchSim model."""

    def __init__(self, model: ModelInterface) -> None:
        super().__init__()
        self.implemented_properties = ["energy", "forces"]
        self.model = model

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None
        output = self.model(ts.io.atoms_to_state(self.atoms, DEVICE, DTYPE))
        self.results = {
            "energy": output["energy"].item(),
            "forces": output["forces"].cpu().numpy(),
        }


def ase_neb_positions(
    start: Atoms, end: Atoms, model: ModelInterface, n_images: int, **run_kwargs: Any
) -> np.ndarray:
    """Positions of all images of ASE's climbing-image NEB relaxed with FIRE."""
    images = [start.copy() for _ in range(n_images + 1)] + [end.copy()]
    for image in images:
        image.calc = ModelCalculator(model)
    neb = ASENEB(images, k=0.1, climb=True, method="improvedtangent")
    neb.interpolate(mic=True)
    FIRE(neb, logfile=None).run(**run_kwargs)
    return np.concatenate([image.positions for image in images])


def test_run_neb_matches_ase_neb_with_fire() -> None:
    """Batched bands take the same steps as ASE's NEB with FIRE, band by band."""
    initial, final = endpoints(8, 13)
    n_images, fmax = 4, 1e-3

    result = run_neb(
        initial, final, DoubleWellModel(), n_images=n_images, climb=True, fmax=fmax
    )

    for band_idx, (start, end) in enumerate(
        zip(initial.to_atoms(), final.to_atoms(), strict=True)
    ):
        expected = ase_neb_positions(start, end, DoubleWellModel(), n_images, fmax=fmax)
        band = result[band_idx * (n_images + 2) : (band_idx + 1) * (n_images + 2)]
        # ASE does the same float64 steps in a different summation order
        np.testing.assert_allclose(
            band.positions.cpu().numpy(), expected, rtol=0, atol=1e-12
        )


def test_run_neb_matches_ase_for_a_periodic_vacancy_hop(
    lj_model: LennardJonesModel,
) -> None:
    """A vacancy hop across the boundary of a triclinic cell, with fixed atoms, takes
    the same steps as ASE's NEB."""
    crystal = bulk("Ar", "fcc", a=5.26).repeat((2, 2, 2))
    distances = crystal.get_distances(0, range(len(crystal)), mic=True)
    raw_distances = np.linalg.norm(crystal.positions - crystal.positions[0], axis=1)
    neighbors = np.flatnonzero(np.isclose(distances, distances[1:].min()))
    hopper = neighbors[np.argmax(raw_distances[neighbors])]
    assert raw_distances[hopper] > 1.5 * distances[hopper]  # hops across the boundary
    start, end = crystal.copy(), crystal.copy()
    end.positions[hopper] = crystal.positions[0]
    start, end = start[1:], end[1:]
    end.wrap()
    fixed = [idx for idx in range(len(start)) if idx != hopper - 1][:3]
    for atoms in (start, end):
        atoms.set_constraint(ASEFixAtoms(fixed))
    n_images, fmax, steps = 3, 0.01, 60

    result = run_neb(
        start, end, lj_model, n_images=n_images, climb=True, fmax=fmax, max_steps=steps
    )

    expected = ase_neb_positions(start, end, lj_model, n_images, fmax=fmax, steps=steps)
    # run_neb unwraps the final endpoint to the periodic image closest to the initial
    displacement = result.positions.cpu().numpy() - expected
    fractional = np.linalg.solve(start.cell.array.T, displacement.T).T
    lattice_shift = start.cell.array.T @ np.round(fractional).T
    assert np.abs(lattice_shift).max() > 1  # the unwrapped final endpoint
    # measured max deviation 9e-16: same float64 steps, different summation order
    np.testing.assert_allclose(displacement - lattice_shift.T, 0, rtol=0, atol=1e-12)
    barrier = result.energy.max() - result.energy[0]
    # ASE's barrier too, the fixed atoms raise it from 0.031 eV without constraints
    assert barrier.item() == pytest.approx(0.0825, abs=1e-4)


@pytest.mark.parametrize("optimizer", [ts.Optimizer.fire, ts.Optimizer.gradient_descent])
def test_run_neb_starts_from_relaxed_endpoints(optimizer: ts.Optimizer) -> None:
    """Endpoints relaxed with ts.optimize start the bands like plain SimStates."""
    model = DoubleWellModel()
    initial, final = endpoints(5, 8)
    initial.positions = initial.positions + 0.05
    final.positions = final.positions - 0.05
    relaxed = [
        ts.optimize(
            state,
            model,
            optimizer=optimizer,
            convergence_fn=ts.generate_force_convergence_fn(1e-4),
        )
        for state in (initial, final)
    ]
    plain = [
        ts.SimState(
            positions=state.positions.clone(),
            masses=state.masses,
            cell=state.cell,
            pbc=state.pbc,
            atomic_numbers=state.atomic_numbers,
            system_idx=state.system_idx,
        )
        for state in relaxed
    ]
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "fmax": 1e-3}

    result = run_neb(relaxed[0], relaxed[1], model, **kwargs)

    expected = run_neb(plain[0], plain[1], model, **kwargs)
    assert torch.equal(result.positions, expected.positions)


def test_run_neb_batches_bands_one_after_another() -> None:
    """With room for two bands per batch, each band of five with different barriers
    ends exactly as when run alone, the progress bar counts each system once and the
    result feeds ts.static."""
    model = DoubleWellModel()
    atomic_numbers = (5, 8, 11, 13, 15)
    kwargs: dict[str, Any] = {"n_images": 4, "climb": True, "fmax": 1e-3}
    progress = io.StringIO()
    two_bands_at_a_time = ts.Batching(max_atoms=12)

    in_turn = run_neb(
        *endpoints(*atomic_numbers),
        model,
        batching=two_bands_at_a_time,
        pbar={"file": progress, "disable": False},
        **kwargs,
    )

    # bands share no arithmetic, so neither batching nor order changes a bit
    for band_idx, atomic_number in enumerate(atomic_numbers):
        alone = run_neb(*endpoints(atomic_number), model, **kwargs)
        band = in_turn[list(range(6 * band_idx, 6 * band_idx + 6))]
        assert torch.equal(band.positions, alone.positions), atomic_number
    # counts each of the 30 systems once, not every step a band's endpoints converge
    assert " 30/30 " in progress.getvalue().split("\r")[-1]
    binning = ts.Batching(max_atoms=6)
    energies = [
        props["potential_energy"] for props in ts.static(in_turn, model, batching=binning)
    ]
    assert torch.equal(torch.cat(energies), in_turn.energy)


def test_run_neb_probes_a_model_once(simulated_gpu: SimulatedGpu) -> None:
    """Later calls with the same settings and model reuse what the first found."""
    policy, model = ts.Batching(metric="n_atoms"), DoubleWellModel()
    for idx in range(2):
        simulated_gpu.tried.clear()
        run_neb(*endpoints(8, 10), model, n_images=2, fmax=0.1, batching=policy)
        assert bool(simulated_gpu.tried) == (idx == 0)


def test_run_neb_freezes_converged_bands() -> None:
    """A band stops moving once converged, so batching it with a slower band doesn't
    change its result, and without climbing its images share the path evenly."""
    model = DoubleWellModel()
    kwargs: dict[str, Any] = {"n_images": 4, "fmax": 1e-3, "spring_constant": 1.0}
    alone = run_neb(*endpoints(5), model, **kwargs)
    batched = run_neb(*endpoints(5, 15), model, **kwargs)

    torch.testing.assert_close(batched[:6].positions, alone.positions, rtol=0, atol=1e-14)
    segments = (alone.positions[1:] - alone.positions[:-1]).norm(dim=1)
    # NEB forces below fmax bound the spring force imbalance between segments
    torch.testing.assert_close(segments, segments.mean().expand(5), rtol=2e-3, atol=0)
    # without a climbing image, no image of an even count sits on the saddle
    assert alone.energy.max() < 0.5 - 1e-3


@pytest.mark.parametrize(
    "optimizer_kwargs",
    [
        {"optimizer": ts.Optimizer.fire, "fire_flavor": "ase_fire"},
        {"optimizer": ts.Optimizer.fire, "fire_flavor": "vv_fire"},
        {"optimizer": ts.Optimizer.gradient_descent, "pos_lr": 0.05},
    ],
)
def test_run_neb_keeps_fixed_atoms_and_endpoints(optimizer_kwargs: dict) -> None:
    """Each optimizer moves the free atoms of the images only."""
    fixed = [FixAtoms(atom_idx=torch.tensor([0], device=DEVICE))]
    initial = make_state([[0.0, 0.3, 0.0], [-1.0, 0.0, 0.0]], constraints=fixed)
    final = make_state([[0.0, 0.3, 0.0], [1.0, 0.0, 0.0]], constraints=fixed)

    result = run_neb(
        initial,
        final,
        DoubleWellModel(),
        n_images=3,
        fmax=1e-3,
        max_steps=3000,
        **optimizer_kwargs,
    )

    assert torch.equal(result.positions[::2], initial.positions[:1].expand(5, 3))
    free_ends = torch.stack([initial.positions[1], final.positions[1]])
    assert torch.equal(result.positions[[1, 9]], free_ends)
    assert ts.system_wise_max_force(result).max() < 1e-3
    # the free atom leaves the straight line for the curved valley, y = 0.5 (x² - 1)
    assert result.positions[5, 1].item() == pytest.approx(-0.5, abs=1e-2)


def test_optimize_counts_groups_and_systems_that_ran_out_of_steps() -> None:
    """Bands or systems retired at max_steps are counted in a warning, converged ones
    aren't."""
    model = DoubleWellModel()
    with pytest.warns(
        UserWarning, match=r"^1 of 2 optimizer groups reached the maximum number"
    ):
        run_neb(
            *endpoints(5, 20), model, n_images=3, climb=True, fmax=1e-4, max_steps=100
        )
    initial, _ = endpoints(5, 20, 8)
    initial.positions[:2] += 0.1  # the third system already sits at its minimum
    init_fn, fire_step = ts.OPTIM_REGISTRY[ts.Optimizer.fire]
    # systems stop at max_steps exactly, also when it isn't a multiple of
    # steps_between_swaps or lies below it, and when the systems run one at a time
    for max_steps, steps_between_swaps, per_batch, n_steps in (
        (3, 1, 3, 3),
        (10, 3, 3, 10),
        (3, 100, 3, 3),
        (3, 100, 1, 3 * 3),
    ):
        n_batches_stepped = 0

        def counting_step(**kwargs: Any) -> Any:
            nonlocal n_batches_stepped
            n_batches_stepped += 1
            return fire_step(**kwargs)

        with pytest.warns(
            UserWarning, match=r"^2 of 3 systems reached the maximum number"
        ):
            ts.optimize(
                initial,
                model,
                optimizer=(init_fn, counting_step),
                max_steps=max_steps,
                steps_between_swaps=steps_between_swaps,
                convergence_fn=ts.generate_force_convergence_fn(1e-6),
                batching=ts.Batching(max_atoms=per_batch),
            )
        assert n_batches_stepped == n_steps, (max_steps, steps_between_swaps)


def test_run_neb_reports_every_image(tmp_path: Path) -> None:
    """A trajectory reporter writes one file per image, endpoints included."""
    filenames = [tmp_path / f"image_{idx}.h5" for idx in range(5)]

    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        run_neb(
            *endpoints(10),
            DoubleWellModel(),
            n_images=3,
            max_steps=4,
            trajectory=to_file(filenames, frames(every=1)),
        )

    for filename in filenames:
        with ts.TorchSimTrajectory(filename, mode="r") as traj:
            assert len(traj) == 5


def forceless_model() -> DoubleWellModel:
    model = DoubleWellModel()
    model._compute_forces = False
    return model


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"optimizer": ts.Optimizer.lbfgs}, "FIRE and gradient descent"),
        ({"cell_filter": ts.CellFilter.frechet}, "cell filters"),
        ({"convergence_fn": lambda *_: None}, "set fmax instead"),
        ({"model": forceless_model()}, "model that computes forces"),
        ({"spring_constant": -1.0}, "spring_constant must be finite"),
        ({"spring_constant": float("nan")}, "spring_constant must be finite"),
        ({"fmax": 0.0}, "fmax must be finite and positive"),
        ({"fmax": float("nan")}, "fmax must be finite and positive"),
        ({"fmax": float("inf")}, "fmax must be finite and positive"),
        ({"cell_deformation": True}, "model that computes stress"),
        ({"cell_deformation": True, "fire_flavor": "vv_fire"}, "ase_fire flavor"),
        ({"cell_deformation": True, "scalar_pressure": 0.1}, "scalar_pressure"),
        ({"cell_deformation": True, "cell_filter": "unit"}, "cell filters"),
    ],
)
def test_run_neb_rejects_unsupported_settings(kwargs: dict, match: str) -> None:
    """Quasi-Newton optimizers, cell filters, custom convergence and models without
    forces fail fast."""
    initial, final = endpoints(10)
    initial.pbc = final.pbc = True  # needed by cell_deformation
    defaults: dict[str, Any] = {"initial": initial, "final": final}
    defaults["model"] = DoubleWellModel()
    with pytest.raises(ValueError, match=match):
        run_neb(**(defaults | kwargs), n_images=1)


def make_crystal(cell: np.ndarray, fractional: np.ndarray | list) -> ts.SimState:
    """A crystal of argon from row-vector cell and fractional coordinates."""
    positions = np.asarray(fractional) @ cell
    return ts.SimState(
        positions=torch.tensor(positions, device=DEVICE, dtype=DTYPE),
        masses=torch.ones(len(positions), device=DEVICE, dtype=DTYPE),
        cell=torch.tensor(np.array(cell).T.copy(), device=DEVICE, dtype=DTYPE),
        pbc=True,
        atomic_numbers=torch.full((len(positions),), 18, device=DEVICE),
    )


BCT_BASIS = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]


@pytest.mark.parametrize("translation", [0.1, 0.45])
def test_interpolate_path_deforms_cells(translation: float) -> None:
    """Cells and fractional coordinates are interpolated linearly along the shortest
    displacement, which has no net translation unless atoms are fixed."""
    cells = [np.diag([4.0, 5.0, 6.0]), np.array([[5.0, 0, 0], [1.0, 5.0, 0], [0, 0, 7]])]
    start = np.array([[0.1, 0.1, 0.1], [0.9, 0.5, 0.5], [0.5, 0.9, 0.3]])
    # The second atom crosses the boundary by 0.2. With the larger translation, the
    # atoms are closest to different periodic images.
    displacement = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ends = [
        make_crystal(cells[0], start),
        make_crystal(cells[1], (start + displacement + translation) % 1),
    ]
    centered = displacement - displacement.mean(axis=0)

    bands = interpolate_path(ends[0], ends[1], n_images=3, cell_deformation=True)

    for idx, fraction in enumerate(np.linspace(0, 1, 5)):
        cell = (1 - fraction) * cells[0] + fraction * cells[1]
        image = bands[idx]
        np.testing.assert_allclose(image.row_vector_cell[0].cpu(), cell, atol=1e-14)
        expected = (start + fraction * centered) @ cell
        np.testing.assert_allclose(image.positions.cpu(), expected, atol=1e-13)

    ends[1].positions = torch.tensor(
        (start + displacement) @ cells[1], device=DEVICE, dtype=DTYPE
    )
    for end in ends:
        end.constraints = [FixAtoms(atom_idx=[0])]
    pinned = interpolate_path(ends[0], ends[1], n_images=3, cell_deformation=True)
    np.testing.assert_allclose(
        pinned[4].positions.cpu(), (start + displacement) @ cells[1], atol=1e-13
    )


@pytest.mark.parametrize("handedness", [1, -1])
def test_interpolate_path_rotates_without_mirroring(handedness: int) -> None:
    """Cells get ASE's right-handed standard form, while the lattice and the atoms, which
    form a chiral arrangement, only rotate together."""
    rotations = Rotation.random(2, random_state=0).as_matrix()
    cell = rotations[0] @ np.diag([4.0, 5.0, 6.0]) @ rotations[1]
    cell *= handedness * np.sign(np.linalg.det(cell))
    crystal = make_crystal(cell, np.random.default_rng(0).random((4, 3)))

    band = interpolate_path(crystal, crystal, n_images=1, cell_deformation=True)

    assert crystal.cell_handedness.tolist() == [handedness]
    standard_cell, _ = Cell(handedness * cell).standard_form()
    for row_vector_cell in band.row_vector_cell.cpu():
        np.testing.assert_allclose(row_vector_cell, standard_cell, rtol=0, atol=1e-12)
    rotation = np.linalg.solve(handedness * cell, band.row_vector_cell[0].cpu())
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) > 0
    np.testing.assert_allclose(
        band[0].positions.cpu(), crystal.positions.cpu() @ rotation, atol=1e-12
    )


def altered_crystal(
    length: float, axes: Sequence[int] = (0, 1, 2), **attributes: Any
) -> ts.SimState:
    """A cubic bcc crystal with permuted lattice vectors and other attributes set."""
    crystal = make_crystal(np.eye(3)[list(axes)] * length, BCT_BASIS)
    for name, value in attributes.items():
        setattr(crystal, name, value)
    return crystal


SLAB_PBC = torch.tensor([[True, True, False]], device=DEVICE)
FIELD = {"external_E_field": torch.tensor([[0.0, 0.0, 1.0]], device=DEVICE, dtype=DTYPE)}


@pytest.mark.parametrize(
    ("initial", "final", "match"),
    [
        (
            altered_crystal(4, pbc=SLAB_PBC),
            altered_crystal(5, pbc=SLAB_PBC),
            "fully periodic",
        ),
        (altered_crystal(4), altered_crystal(5, axes=(1, 0, 2)), "same handedness"),
        (altered_crystal(4, axes=(0, 1, 1)), altered_crystal(5), "nonzero volume"),
        (
            # same positions, which are different fractional coordinates
            altered_crystal(4, constraints=FixAtoms(atom_idx=[1])),
            altered_crystal(
                5,
                constraints=FixAtoms(atom_idx=[1]),
                positions=altered_crystal(4).positions,
            ),
            "relative to the cell",
        ),
        (
            altered_crystal(4, axes=(1, 2, 0), _system_extras=FIELD),
            altered_crystal(5, axes=(1, 2, 0), _system_extras=FIELD),
            r"not their \['external_E_field'\]",
        ),
    ],
)
def test_interpolate_path_rejects_invalid_cell_deformations(
    initial: ts.SimState, final: ts.SimState, match: str
) -> None:
    """Endpoints that can't deform into each other, or whose constraints and extras
    can't follow the cell, fail fast."""
    with pytest.raises(ValueError, match=match):
        interpolate_path(initial, final, n_images=1, cell_deformation=True)


def test_interpolate_path_rejects_fixed_symmetry_of_deforming_cells() -> None:
    """The operations that FixSymmetry holds belong to a single cell."""
    pytest.importorskip("moyopy")
    ends = [altered_crystal(length) for length in (4, 5)]
    for end in ends:
        end.constraints = [FixSymmetry.from_state(end)]

    with pytest.raises(ValueError, match="FixSymmetry"):
        interpolate_path(*ends, n_images=1, cell_deformation=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_interpolate_path_accepts_fixed_atoms_despite_rounding(
    dtype: torch.dtype,
) -> None:
    """Fixed atoms stay accepted when rotating their cells rounds their coordinates,
    of which some are close to zero."""
    grid = np.stack(np.meshgrid(*[[0.0, 0.5]] * 3), axis=-1).reshape(-1, 3)
    primitive = 3.6 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    strains = np.random.default_rng(0).normal(scale=0.02, size=(20, 3, 3))
    initial = ts.concatenate_states([make_crystal(primitive, grid) for _ in strains])
    final = ts.concatenate_states(
        [make_crystal(primitive @ (np.eye(3) + strain), grid) for strain in strains]
    )
    ends = [state.to(dtype=dtype) for state in (initial, final)]
    for end in ends:
        end.constraints = [FixAtoms(atom_idx=torch.arange(end.n_atoms, device=DEVICE))]

    bands = interpolate_path(*ends, n_images=1, cell_deformation=True)

    cells = bands.cell[bands.system_idx]
    fractional = torch.linalg.solve(cells, bands.positions).cpu()
    expected = torch.tensor(np.tile(grid, (3 * len(strains), 1)), dtype=dtype)
    torch.testing.assert_close(
        fractional, expected, rtol=0, atol=20 * torch.finfo(dtype).eps
    )


CUTOFF = 6.0


def smooth_lj_pair(dr: torch.Tensor, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
    """Lennard-Jones pair energies that go smoothly to zero at the cutoff, so energies
    stay continuous when atoms cross it in a deforming cell."""
    energy = lennard_jones_pair(dr, zi, zj, sigma=2.5, epsilon=0.1)
    return torch.where(dr < CUTOFF, energy * (1 - (dr / CUTOFF) ** 2) ** 3, 0)


@pytest.fixture(scope="module")
def smooth_lj_model() -> PairPotentialModel:
    return PairPotentialModel(
        pair_fn=smooth_lj_pair,
        cutoff=CUTOFF,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


def random_band(rng: np.random.Generator, n_images: int, n_atoms: int) -> ts.SimState:
    """Random images with upper triangular column-vector cells."""
    images = []
    for _ in range(n_images):
        cell = np.tril(rng.normal(scale=0.3, size=(3, 3))) + 4 * np.eye(3)
        images.append(make_crystal(cell, rng.uniform(size=(n_atoms, 3))))
    band = ts.concatenate_states(images)
    band.group_idx = torch.zeros(n_images, dtype=torch.long, device=DEVICE)
    return band


def test_cell_deformation_forces_are_energy_gradients(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Coincident images have no tangent, so they keep their true forces and stress, the
    energy gradient with respect to strain per volume."""
    n_atoms, strain_step = 3, 1e-5
    fractional = [[0.0, 0.0, 0.0], [0.5, 0.55, 0.0], [0.45, 0.0, 0.5]]
    cell = np.array([[4.2, 0, 0], [0.4, 4.0, 0], [-0.3, 0.5, 4.4]])
    crystal = make_crystal(cell, fractional)
    band = interpolate_path(crystal, crystal, n_images=1, cell_deformation=True)
    output = smooth_lj_model(band)

    forces, stress = cell_deformation_neb_forces(
        band,
        output["energy"],
        output["forces"],
        output["stress"],
        spring_constant=0.1,
        climb=False,
    )

    expected = np.zeros((3, 3))
    for row, col in zip(*np.triu_indices(3), strict=True):
        energies = []
        for sign in (1, -1):
            strain = np.zeros((3, 3))
            strain[row, col] = sign * strain_step
            strained = make_crystal(cell @ (np.eye(3) + strain).T, fractional)
            energies.append(smooth_lj_model(strained)["energy"].item())
        expected[row, col] = (energies[0] - energies[1]) / (2 * strain_step)
    expected /= np.linalg.det(cell)
    assert np.abs(expected).min(initial=1, where=np.triu(np.ones((3, 3))) > 0) > 1e-4
    # central differences have an O(strain_step^2) error
    np.testing.assert_allclose(stress[1].cpu().numpy(), expected, rtol=0, atol=1e-8)
    image_atoms = slice(n_atoms, 2 * n_atoms)
    assert torch.equal(forces[image_atoms], output["forces"][image_atoms])
    assert not stress[[0, 2]].any()


def reference_cell_deformation_forces(
    band: ts.SimState,
    energies: np.ndarray,
    forces: np.ndarray,
    stress: np.ndarray,
    *,
    spring_constant: float,
    climb: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """One band's G-SSNEB forces and stresses, image by image from the equations of
    Sheppard et al., J. Chem. Phys. 136, 074103 (2012), with their row-vector cells and
    ASE's tangents."""
    cells = band.row_vector_cell.cpu().numpy()
    n_images, n_atoms = len(cells), band.n_atoms // len(cells)
    fractional = [
        np.linalg.solve(cell.T, pos.T).T
        for cell, pos in zip(
            cells, band.positions.cpu().numpy().reshape(n_images, n_atoms, 3), strict=True
        )
    ]
    volumes = np.abs(np.linalg.det(cells))
    jacobian = ((volumes[0] + volumes[-1]) / 2 / n_atoms) ** (1 / 3) * n_atoms**0.5
    springs = []
    for idx in range(n_images - 1):
        mean_cell = (cells[idx] + cells[idx + 1]) / 2
        mean_inverse = (np.linalg.inv(cells[idx]) + np.linalg.inv(cells[idx + 1])) / 2
        strain = mean_inverse @ (cells[idx + 1] - cells[idx])
        step = np.vstack(
            [(fractional[idx + 1] - fractional[idx]) @ mean_cell, jacobian * strain]
        )
        springs.append(SimpleNamespace(t=step, nt=np.linalg.norm(step)))
    tangent_method = ImprovedTangentMethod(neb=None)  # which get_tangent doesn't use
    climber = 1 + np.argmax(energies[1:-1])
    neb = np.zeros((n_images, n_atoms + 3, 3))
    for idx in range(1, n_images - 1):
        cell_force = np.tril(-volumes[idx] * stress[idx]) / jacobian
        force = np.vstack([forces[idx], cell_force])
        before, after = springs[idx - 1], springs[idx]
        tangent = tangent_method.get_tangent(
            SimpleNamespace(energies=energies), before, after, idx
        )
        force_along = np.vdot(force, tangent)
        if climb and idx == climber:
            neb[idx] = force - 2 * force_along * tangent
        else:
            spring = spring_constant * (after.nt - before.nt)
            neb[idx] = force + (spring - force_along) * tangent
    neb_stress = -jacobian * neb[:, n_atoms:] / volumes[:, None, None]
    return neb[:, :n_atoms].reshape(-1, 3), neb_stress.transpose(0, 2, 1)


@pytest.mark.parametrize("climb", [True, False])
def test_cell_deformation_neb_forces_match_reference_per_band(*, climb: bool) -> None:
    """Batched bands of different sizes each get the G-SSNEB forces of the paper."""
    rng = np.random.default_rng(seed=0)
    # The second band has its highest energy at an endpoint, which must not climb
    band_specs = [(2, [0.0, 0.2, 0.7, 0.4, 0.5, 0.1]), (3, [0.3, 0.9, 0.2, 0.25, 1.0])]
    bands, energies, forces, stresses, expected = [], [], [], [], []
    for n_atoms, band_energies in band_specs:
        n_images = len(band_energies)
        bands.append(random_band(rng, n_images, n_atoms))
        energies.append(np.array(band_energies))
        forces.append(rng.normal(size=(n_images, n_atoms, 3)))
        stress = rng.normal(scale=0.05, size=(n_images, 3, 3))
        stresses.append(stress + stress.transpose(0, 2, 1))
        expected.append(
            reference_cell_deformation_forces(
                bands[-1],
                energies[-1],
                forces[-1],
                stresses[-1],
                spring_constant=0.3,
                climb=climb,
            )
        )
    batch = ts.concatenate_states(bands)
    assert batch.group_idx.tolist() == [0] * 6 + [1] * 5

    got = cell_deformation_neb_forces(
        batch,
        torch.tensor(np.concatenate(energies), device=DEVICE, dtype=DTYPE),
        torch.tensor(np.vstack([f.reshape(-1, 3) for f in forces]), device=DEVICE),
        torch.tensor(np.concatenate(stresses), device=DEVICE, dtype=DTYPE),
        spring_constant=0.3,
        climb=climb,
    )

    for got_part, expected_part in zip(got, zip(*expected, strict=True), strict=True):
        np.testing.assert_allclose(
            got_part.cpu().numpy(), np.concatenate(expected_part), rtol=0, atol=1e-12
        )


def test_cell_deformation_neb_forces_do_not_depend_on_the_supercell(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Doubling the cells changes neither the forces nor the stresses."""
    band = random_band(np.random.default_rng(seed=0), n_images=5, n_atoms=2)
    cells = band.row_vector_cell.cpu().numpy()
    positions = band.positions.cpu().numpy().reshape(5, 2, 3)
    doubled = ts.concatenate_states(
        [
            make_crystal(
                np.diag([2, 1, 1]) @ cell,
                np.vstack([pos, pos + cell[0]])
                @ np.linalg.inv(np.diag([2, 1, 1]) @ cell),
            )
            for cell, pos in zip(cells, positions, strict=True)
        ]
    )
    doubled.group_idx = band.group_idx.clone()

    results = []
    for state in (band, doubled):
        output = smooth_lj_model(state)
        # random atoms can be close, so scale the huge forces to order one
        scale = output["forces"].abs().max()
        forces, stress = cell_deformation_neb_forces(
            state,
            output["energy"] / output["energy"].abs().max(),
            output["forces"] / scale,
            output["stress"] / scale,
            spring_constant=0.1,
            climb=True,
        )
        n_atoms = state.n_atoms // 5
        results.append((forces.view(5, n_atoms, 3)[:, :2], stress))

    (forces, stress), (doubled_forces, doubled_stress) = results
    assert forces.abs().max() > 0.1
    torch.testing.assert_close(doubled_forces, forces, rtol=0, atol=1e-11)
    torch.testing.assert_close(doubled_stress, stress, rtol=0, atol=1e-11)


ROTATIONS = Rotation.random(2, random_state=0).as_matrix()


@pytest.fixture(scope="module")
def fcc_to_fcc(smooth_lj_model: PairPotentialModel) -> tuple[float, float]:
    """Lattice constant of fcc and barrier per atom of its transition to another fcc
    orientation, where the long axis of its body-centered tetragonal cell changes.

    By symmetry, the two changing axes are equal at the saddle, which is the energy
    minimum among such cells near the path.
    """

    def energy(lengths: list[float]) -> float:
        crystal = make_crystal(np.diag(lengths), BCT_BASIS)
        return smooth_lj_model(crystal)["energy"].item() / 2

    fcc = minimize_scalar(
        lambda a: energy([a, a / 2**0.5, a / 2**0.5]),
        bounds=(3.5, 4.2),
        method="bounded",
        options={"xatol": 1e-10},
    )
    saddle = minimize(
        lambda axes: energy([axes[0], axes[1], axes[0]]),
        x0=[0.86 * fcc.x, 0.75 * fcc.x],
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-14},
    )
    assert saddle.x[0] > saddle.x[1] + 0.1  # not bcc and not the third fcc orientation
    return fcc.x, saddle.fun - fcc.fun


def fcc_to_fcc_endpoints(
    lattice_constant: float,
    lattice_vectors: np.ndarray | list,
    basis: list[list[float]] = BCT_BASIS,
    *,
    rotated: bool = True,
) -> tuple[ts.SimState, ts.SimState]:
    """Endpoints with lattice vectors given in multiples of the tetragonal ones.

    Both ends are rotated differently, and the final one is translated by half a cell,
    where rounding decides the closest periodic image of every atom.
    """
    short, vectors = lattice_constant / 2**0.5, np.array(lattice_vectors)
    fractional = np.array(basis) @ np.linalg.inv(vectors)
    ends = [
        np.diag([lattice_constant, short, short]),
        np.diag([short, short, lattice_constant]),
    ]
    cells = [
        vectors @ end @ (rotation if rotated else np.eye(3))
        for end, rotation in zip(ends, ROTATIONS, strict=True)
    ]
    return make_crystal(cells[0], fractional), make_crystal(cells[1], fractional + 0.5)


DOUBLED_BASIS = [*BCT_BASIS, [1.0, 0.0, 0.0], [1.5, 0.5, 0.5]]
FCC_TO_FCC_CELLS = {
    "tetragonal": (np.eye(3), BCT_BASIS),
    "sheared": ([[1, 1, 0], [0, 1, 0], [1, 0, 1]], BCT_BASIS),
    "left-handed": ([[0, 1, 0], [1, 0, 0], [0, 0, 1]], BCT_BASIS),
    "primitive": ([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]], [[0.0] * 3]),
    "doubled": (np.diag([2, 1, 1]), DOUBLED_BASIS),
}


@pytest.mark.parametrize(
    ("cell_name", "optimizer"),
    [(name, ts.Optimizer.fire) for name in FCC_TO_FCC_CELLS]
    + [("sheared", ts.Optimizer.gradient_descent)],
)
def test_run_neb_finds_the_saddle_of_a_cell_deformation(
    cell_name: str,
    optimizer: ts.Optimizer,
    fcc_to_fcc: tuple[float, float],
    smooth_lj_model: PairPotentialModel,
) -> None:
    """The barrier per atom is exact for any lattice vectors, handedness, orientation,
    origin and supercell of the endpoints."""
    lattice_constant, barrier = fcc_to_fcc
    initial, final = fcc_to_fcc_endpoints(lattice_constant, *FCC_TO_FCC_CELLS[cell_name])
    # an even number of images, so none starts at the saddle by symmetry
    result = run_neb(
        initial,
        final,
        smooth_lj_model,
        n_images=4,
        climb=True,
        cell_deformation=True,
        fmax=1e-4,
        optimizer=optimizer,
        max_steps=3000,
    )

    energy = result.energy / initial.n_atoms
    assert (energy.max() - energy[0]).item() == pytest.approx(barrier, abs=1e-7)
    # rotations and translations change no energies
    assert energy[-1].item() == pytest.approx(energy[0].item(), abs=1e-12)
    assert not result.cell.tril(-1).any()
    assert (result.cell_handedness == 1).all()
    for end, state in ((result[0], initial), (result[-1], final)):
        right_handed = (state.cell_handedness * state.row_vector_cell[0]).cpu().numpy()
        np.testing.assert_allclose(
            end.row_vector_cell[0].cpu(),
            Cell(right_handed).standard_form()[0],
            rtol=0,
            atol=1e-12,
        )
    # fmax applies to the cell forces of G-SSNEB
    output = smooth_lj_model(result)
    _, stress = cell_deformation_neb_forces(
        result,
        output["energy"],
        output["forces"],
        output["stress"],
        spring_constant=0.1,
        climb=True,
    )
    strain_scale = (
        result.volume[[0, -1]].mean() * result.n_atoms_per_system[0] ** 0.5
    ) ** (1 / 3)
    cell_forces = -result.volume[:, None, None] * stress / strain_scale
    torch.testing.assert_close(result.cell_forces, cell_forces, rtol=0, atol=1e-10)


def test_run_neb_batches_cell_deformations(
    fcc_to_fcc: tuple[float, float], smooth_lj_model: PairPotentialModel
) -> None:
    """Bands with different cells, atom counts and settings end as when run alone,
    whether they share a batch or take turns."""
    names = ("sheared", "doubled", "primitive")
    pairs = [
        fcc_to_fcc_endpoints(fcc_to_fcc[0], *FCC_TO_FCC_CELLS[name]) for name in names
    ]
    initial, final = (
        ts.concatenate_states(list(ends)) for ends in zip(*pairs, strict=True)
    )
    kwargs: dict[str, Any] = {
        "n_images": 4,
        "climb": True,
        "cell_deformation": True,
        "fmax": 1e-3,
        "cell_filter": None,  # same as leaving it out
    }
    max_step = torch.tensor([0.05, 0.2, 0.1], device=DEVICE, dtype=DTYPE)
    one_large_band = ts.Batching(max_atoms=24)

    together, in_turn = (
        run_neb(
            initial,
            final,
            smooth_lj_model,
            max_step=max_step,
            batching=batching,
            **kwargs,
        )
        for batching in (None, one_large_band)
    )

    for band_idx, ends in enumerate(pairs):
        alone = run_neb(
            *ends, smooth_lj_model, max_step=max_step[band_idx].item(), **kwargs
        )
        for batched in (together, in_turn):
            band = batched[list(range(6 * band_idx, 6 * band_idx + 6))]
            # batched linear algebra may round differently
            torch.testing.assert_close(band.cell, alone.cell, rtol=0, atol=1e-10)
            torch.testing.assert_close(
                band.positions, alone.positions, rtol=0, atol=1e-10
            )


def test_run_neb_couples_atoms_and_cell(smooth_lj_model: PairPotentialModel) -> None:
    """In a vacancy hop, the cell relaxes around the hopping atom: the climbing image has
    no true forces and stress left, and the barrier drops below the fixed-cell one."""
    crystal = bulk("Ar", "fcc", a=3.87, cubic=True).repeat((2, 2, 2))
    hopper = int(np.argsort(crystal.get_distances(0, range(len(crystal)), mic=True))[1])
    hopped = crystal.copy()
    hopped.positions[hopper] = crystal.positions[0]
    initial, final = (
        ts.optimize(
            ts.initialize_state(atoms[1:], DEVICE, DTYPE),
            smooth_lj_model,
            optimizer=ts.Optimizer.fire,
            cell_filter=ts.CellFilter.unit,
            convergence_fn=ts.generate_force_convergence_fn(
                1e-5, include_cell_forces=True
            ),
        )
        for atoms in (crystal, hopped)
    )
    fmax = 1e-3
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "fmax": fmax}

    result = run_neb(initial, final, smooth_lj_model, cell_deformation=True, **kwargs)

    climber = result[int(result.energy.argmax())]
    assert not torch.allclose(climber.cell, initial.cell, rtol=1e-3)
    output = smooth_lj_model(climber)
    assert output["forces"].norm(dim=1).max() < 2 * fmax
    strain_scale = (initial.volume * initial.n_atoms**0.5) ** (1 / 3)
    cell_force = climber.volume * output["stress"][0] / strain_scale
    assert cell_force.norm(dim=1).max() < 2 * fmax
    barrier = result.energy.max() - result.energy[0]
    final.set_cell(initial.cell, scale_atoms=True)
    fixed_cell = run_neb(initial, final, smooth_lj_model, **kwargs)
    assert 0 < barrier < fixed_cell.energy.max() - fixed_cell.energy[0] - 1e-3


def test_run_neb_keeps_fractional_coordinates_of_fixed_atoms(
    fcc_to_fcc: tuple[float, float], smooth_lj_model: PairPotentialModel
) -> None:
    """Fixed atoms follow the deforming cell at constant fractional coordinates."""
    initial, final = fcc_to_fcc_endpoints(
        fcc_to_fcc[0], np.diag([2, 1, 1]), DOUBLED_BASIS, rotated=False
    )
    fractional = initial.positions @ torch.linalg.inv(initial.row_vector_cell[0])
    final.positions = fractional @ final.row_vector_cell[0]
    # a displaced free atom makes the start asymmetric, so forces act on the fixed atoms
    final.positions[1] += 0.2
    for state in (initial, final):
        state.constraints = [FixAtoms(atom_idx=[3])]

    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        result = run_neb(
            initial,
            final,
            smooth_lj_model,
            n_images=3,
            cell_deformation=True,
            fmax=1e-8,
            max_steps=20,
        )

    moved = result.positions.view(5, 4, 3) @ torch.linalg.inv(result.row_vector_cell)
    torch.testing.assert_close(
        moved[:, 3], fractional[3].expand(5, 3), rtol=0, atol=1e-13
    )
    assert (moved[1:4, 1] - fractional[1]).norm(dim=1).min() > 1e-3
