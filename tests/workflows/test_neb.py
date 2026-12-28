import io
import weakref
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.cell import Cell
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.geometry import find_mic
from ase.mep import NEB as ASENEB
from ase.mep.neb import IDPP, ImprovedTangentMethod, NEBState, idpp_interpolate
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
from torch_sim.typing import StateLike
from torch_sim.workflows import neb
from torch_sim.workflows.neb import (
    cell_deformation_neb_forces,
    interpolate_path,
    neb_forces,
    run_neb,
)


VALLEY_SCALE, VALLEY_CURVE = 5.0, 0.5
BAR = ts.units.MetalUnits.pressure


class DoubleWellModel(ModelInterface):
    """Curved double well with minima at x = ±1 and a saddle at (0, -VALLEY_CURVE, 0).

    The barrier in eV is a tenth of the atomic number, so bands of different elements
    have different barriers whatever their group or batch position.
    """

    conserves_momentum = False  # an external potential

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


def relax_band(
    initial: StateLike,
    final: StateLike,
    model: ModelInterface,
    *,
    n_images: int,
    interpolation: Any = "linear",
    **kwargs: Any,
) -> ts.OptimState:
    """Interpolate bands and relax them with run_neb."""
    bands = interpolate_path(
        ts.initialize_state(initial, model.device, model.dtype),
        ts.initialize_state(final, model.device, model.dtype),
        n_images,
        cell_deformation=kwargs.get("cell_deformation", False),
        remove_translation=model.conserves_momentum,
        interpolation=interpolation,
    )
    return run_neb(bands, model, **kwargs)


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

    bands = interpolate_path(initial, final, n_images=2, remove_translation=False)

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
        # a slab without a third lattice vector, as ASE builds them
        (np.diag([10, 10, 0]), [True, True, False], [(0.98, 0, 0), (0.02, 0, 0)]),
        (np.eye(3) * 10, False, [(0.98, 0, 0), (0.02, 0, 0)]),
        # rounding fractional coordinates gives 4.6 and 5.0 A here, ASE 2.5 and 2.3 A
        (SKEWED_CELL, True, [(0.1, 0.2, 0.3), (0.6, 0.7, 0.9)]),
        (SKEWED_CELL, True, [(0, 0, 0), (0.9, 0.1, 0.6)]),
    ],
)
def test_interpolate_path_minimum_image(
    cell: list[list[float]],
    *,
    pbc: bool | list[bool],
    fractional_ends: list[tuple[float, ...]],
) -> None:
    """Bands follow the shortest periodic image, as ASE's find_mic, in any cell."""
    cell_array = np.asarray(cell, dtype=float)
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

    bands = interpolate_path(*ends, n_images=1, remove_translation=False)

    expected, _ = find_mic(final_pos - initial_pos, cell_array, pbc=pbc)
    positions = bands.positions.cpu().numpy()
    # the final endpoint becomes the periodic image of final closest to initial
    np.testing.assert_allclose(positions[2] - positions[0], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(positions[1], initial_pos + expected / 2, atol=1e-12)


def test_interpolate_path_propagates_fix_atoms() -> None:
    """Every image of every band fixes the same atoms as its endpoints, at exactly the
    same positions even if those of the endpoints differ by rounding."""
    fixed = [FixAtoms(atom_idx=torch.tensor([0], device=DEVICE))]
    initial = ts.concatenate_states(
        [make_state([[0, 0, 0], [0, 1, 0]], constraints=fixed) for _ in range(2)]
    )
    final = ts.concatenate_states(
        [make_state([[5e-5, 0, 0], [1, 1, 0]], constraints=fixed) for _ in range(2)]
    )

    bands = interpolate_path(initial, final, n_images=3)

    (constraint,) = bands.constraints
    assert isinstance(constraint, FixAtoms)
    assert sorted(constraint.atom_idx.tolist()) == list(range(0, 20, 2))
    assert not bands.positions[::2].any()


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
        (fixed_pair(((1e-3, 0, 0), (1, 1, 1))), 1, "Fixed atoms must sit"),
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
    bands = interpolate_path(initial, final, n_images=2, remove_translation=False)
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

    result = relax_band(
        initial, final, DoubleWellModel(), n_images=5, climb=True, force_tol=1e-6
    )

    energy = result.energy.view(3, 7)
    climbers = energy.argmax(dim=1) + 7 * torch.arange(3, device=DEVICE)
    # Forces below 1e-6 put a climber within 1e-6 / curvature (~1e-7 A) of the saddle,
    # where the energy error is second order
    saddles = torch.tensor([[0, -VALLEY_CURVE, 0]] * 3, device=DEVICE, dtype=DTYPE)
    torch.testing.assert_close(result.positions[climbers], saddles, rtol=0, atol=1e-6)
    barriers = torch.tensor(atomic_numbers, device=DEVICE, dtype=DTYPE) / 10
    torch.testing.assert_close(energy.max(dim=1).values, barriers, rtol=0, atol=1e-12)
    assert torch.equal(result[[0, 7, 14]].positions, initial.positions)
    assert torch.equal(result[[6, 13, 20]].positions, final.positions)
    assert ts.system_wise_max_force(result).max() < 1e-6


def test_run_neb_continues_bands_of_different_lengths() -> None:
    """Bands with their own numbers of images first converge without a climbing image,
    then one of each climbs to the saddle."""
    model = DoubleWellModel()
    bands = ts.concatenate_states(
        [
            interpolate_path(*endpoints(number), n_images, remove_translation=False)
            for number, n_images in ((8, 3), (10, 6))
        ]
    )

    settled = run_neb(bands, model, force_tol=0.01)
    result = run_neb(settled, model, climb=True, force_tol=1e-6)

    assert torch.bincount(result.group_idx).tolist() == [5, 8]
    for band_idx, barrier in enumerate((0.8, 1.0)):
        in_band = result.group_idx == band_idx
        assert settled.energy[in_band].max() < barrier + 1e-3
        assert result.energy[in_band].max().item() == pytest.approx(barrier, abs=1e-12)


@pytest.mark.parametrize(
    ("name", "index", "value", "cell_deformation", "match"),
    [
        (
            "group_idx",
            slice(None),
            torch.arange(3),
            False,
            r"Bands \[0, 1, 2\] have no image",
        ),
        ("system_idx", 3, 2, False, "same atoms"),
        ("atomic_numbers", 3, 36, False, "same atoms"),
        ("pbc", 1, False, False, "same atoms and PBC"),
        ("cell", (1, 0, 0), 9.1, False, "different cells"),
        ("positions", (3, 0), -4.8, False, r"bands \[0\] jump to another periodic"),
        ("positions", (3, 0), -4.8, True, r"bands \[0\] jump to another periodic"),
        ("cell", (slice(None), 1, 0), 0.1, True, "upper triangular"),
    ],
)
def test_run_neb_rejects_malformed_bands(
    name: str,
    index: Any,
    value: Any,
    match: str,
    lj_model: LennardJonesModel,
    *,
    cell_deformation: bool,
) -> None:
    """Bands of the user's own need matching images without jumps across the cell."""
    initial, final = (
        make_state([[0, 0, 0], [x_pos, 0, 0]], 18, pbc=True, cell_length=9)
        for x_pos in (4.0, 4.4)
    )
    bands = interpolate_path(initial, final, 1, cell_deformation=cell_deformation)
    assert run_neb(bands, lj_model, force_tol=10).n_groups == 1
    values = getattr(bands, name).clone()
    values[index] = value
    setattr(bands, name, values)
    with pytest.raises(ValueError, match=match):
        run_neb(bands, lj_model, cell_deformation=cell_deformation)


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

    result = relax_band(
        initial, final, DoubleWellModel(), n_images=n_images, climb=True, force_tol=fmax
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

    result = relax_band(
        start,
        end,
        lj_model,
        n_images=n_images,
        climb=True,
        force_tol=fmax,
        max_steps=steps,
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


@pytest.mark.parametrize("pbc", [True, [True, True, False]])
def test_run_neb_ignores_drift_between_endpoints(
    lj_model: LennardJonesModel, *, pbc: bool | list[bool]
) -> None:
    """A rigid shift of the final endpoint costs no energy, so it changes nothing."""
    start = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2))
    start.pbc = pbc
    end = start.copy()
    end.positions[1] = start.positions[0]
    start, end = start[1:], end[1:]
    drifted = end.copy()
    drifted.positions += [0.3, -5.2, 0.4]  # the second one is almost half the cell
    drifted.wrap()

    expected, result = (
        relax_band(start, final, lj_model, n_images=3, climb=True, max_steps=20)
        for final in (end, drifted)
    )

    torch.testing.assert_close(result.positions, expected.positions, rtol=0, atol=1e-10)
    torch.testing.assert_close(result.energy, expected.energy, rtol=0, atol=1e-12)
    net_translation = result[4].positions.mean(dim=0) - result[0].positions.mean(dim=0)
    assert net_translation.abs().max() < 1e-13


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
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "force_tol": 1e-3}

    result = relax_band(relaxed[0], relaxed[1], model, **kwargs)

    expected = relax_band(plain[0], plain[1], model, **kwargs)
    assert torch.equal(result.positions, expected.positions)


def test_run_neb_batches_bands_one_after_another() -> None:
    """With room for two bands per batch, each band of five with different barriers
    ends exactly as when run alone, the progress bar counts each system once and the
    result feeds ts.static."""
    model = DoubleWellModel()
    atomic_numbers = (5, 8, 11, 13, 15)
    kwargs: dict[str, Any] = {"n_images": 4, "climb": True, "force_tol": 1e-3}
    progress = io.StringIO()
    two_bands_at_a_time = ts.Batching(max_atoms=12)

    in_turn = relax_band(
        *endpoints(*atomic_numbers),
        model,
        batching=two_bands_at_a_time,
        pbar={"file": progress, "disable": False},
        **kwargs,
    )

    # bands share no arithmetic, so neither batching nor order changes a bit
    for band_idx, atomic_number in enumerate(atomic_numbers):
        alone = relax_band(*endpoints(atomic_number), model, **kwargs)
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
        relax_band(*endpoints(8, 10), model, n_images=2, force_tol=0.1, batching=policy)
        assert bool(simulated_gpu.tried) == (idx == 0)


def test_run_neb_freezes_converged_bands() -> None:
    """A band stops moving once converged, so batching it with a slower band doesn't
    change its result, and without climbing its images share the path evenly."""
    model = DoubleWellModel()
    kwargs: dict[str, Any] = {"n_images": 4, "force_tol": 1e-3, "spring_constant": 1.0}
    alone = relax_band(*endpoints(5), model, **kwargs)
    batched = relax_band(*endpoints(5, 15), model, **kwargs)

    torch.testing.assert_close(batched[:6].positions, alone.positions, rtol=0, atol=1e-14)
    segments = (alone.positions[1:] - alone.positions[:-1]).norm(dim=1)
    # NEB forces below force_tol bound the spring force imbalance between segments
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

    result = relax_band(
        initial,
        final,
        DoubleWellModel(),
        n_images=3,
        force_tol=1e-3,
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
        relax_band(
            *endpoints(5, 20),
            model,
            n_images=3,
            climb=True,
            force_tol=1e-4,
            max_steps=100,
        )
    initial, _ = endpoints(5, 20, 8)
    initial.positions[:2] += 0.1  # the third system already sits at its minimum
    init_fn, fire_step = ts.OPTIMIZER_REGISTRY[ts.Optimizer.fire]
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
        relax_band(
            *endpoints(10),
            DoubleWellModel(),
            n_images=3,
            max_steps=4,
            trajectory=to_file(filenames, frames(every=1)),
        )

    for filename in filenames:
        with ts.TorchSimTrajectory(filename, mode="r") as traj:
            assert len(traj) == 5


def external_model_with_stress() -> DoubleWellModel:
    """An external potential that claims to compute stress."""
    model = DoubleWellModel()
    model._compute_stress = True
    return model


def forceless_model() -> DoubleWellModel:
    model = DoubleWellModel()
    model._compute_forces = False
    return model


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"optimizer": ts.Optimizer.lbfgs}, "FIRE and gradient descent"),
        ({"cell_filter": ts.CellFilter.frechet}, "cell filters"),
        ({"convergence_fn": lambda *_: None}, "set force_tol instead"),
        ({"trajectory": to_file("a.h5", frames(every=1), mode="a")}, "can't continue"),
        ({"model": forceless_model()}, "model that computes forces"),
        ({"spring_constant": -1.0}, "spring_constant must be finite"),
        ({"spring_constant": float("nan")}, "spring_constant must be finite"),
        ({"force_tol": 0.0}, "force_tol must be finite and positive"),
        ({"force_tol": float("nan")}, "force_tol must be finite and positive"),
        ({"force_tol": float("inf")}, "force_tol must be finite and positive"),
        ({"cell_deformation": True}, "model that computes stress"),
        (
            {"cell_deformation": True, "model": external_model_with_stress()},
            "external potential",
        ),
        *(
            ({"cell_deformation": True, name: 0.1}, name)
            for name in ("cell_factor", "cell_strain", "frechet_method")
        ),
        *(
            (
                dict(zip(("initial", "final"), endpoints(10, 10), strict=True))
                | {"external_pressure": torch.tensor(pressures)},
                err,
            )
            for pressures, err in (
                ([0.0, -0.1], "needs cell_deformation=True"),
                ([0.0, float("nan")], "must be finite"),
                ([0.0] * 3, "external_pressure must have 2 values"),
            )
        ),
        (
            {"final": make_state([[-1.0, 0.0, 0.0]], pbc=True)},
            r"bands \[0\] are the same structure",
        ),
        ({"cell_deformation": True, "cell_filter": "unit"}, "cell filters"),
        ({"interpolation": "cubic"}, "must be 'linear' or 'idpp'"),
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
        relax_band(**(defaults | kwargs), n_images=1)


def make_crystal(
    cell: np.ndarray | list, fractional: np.ndarray | list, **attributes: Any
) -> ts.SimState:
    """A crystal of argon from row-vector cell and fractional coordinates."""
    positions = np.asarray(fractional) @ np.asarray(cell)
    crystal = ts.SimState(
        positions=torch.tensor(positions, device=DEVICE, dtype=DTYPE),
        masses=torch.ones(len(positions), device=DEVICE, dtype=DTYPE),
        cell=torch.tensor(np.array(cell).T.copy(), device=DEVICE, dtype=DTYPE),
        pbc=True,
        atomic_numbers=torch.full((len(positions),), 18, device=DEVICE),
    )
    for name, value in attributes.items():
        setattr(crystal, name, value)
    return crystal


BCT_BASIS = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]


@pytest.mark.parametrize("cell_deformation", [True, False])
def test_interpolate_path_keeps_sliding_layers_together(
    *, cell_deformation: bool
) -> None:
    """Atoms that move together by half a lattice vector take the same of the two equally
    short paths, although the noise of relaxed endpoints makes either one shorter."""
    rng = np.random.default_rng(0)
    slide = np.array([[0.0] * 3] * 6 + [[0.5, 0, 0]] * 3)
    cell = np.diag([5.0, 5.0, 20.0])
    starts = rng.uniform(size=(10, 9, 3))
    initial, final = (
        ts.concatenate_states([make_crystal(cell, frac % 1) for frac in fractional])
        for fractional in (starts, starts + slide)
    )
    noise = 1e-6 * rng.normal(size=final.positions.shape)
    final.positions += torch.tensor(noise, device=DEVICE, dtype=DTYPE)

    bands = interpolate_path(initial, final, 1, cell_deformation=cell_deformation)

    positions = bands.positions.cpu().numpy().reshape(10, 3, 9, 3)
    moved = positions[:, 2] - positions[:, 0]
    np.testing.assert_allclose(
        moved - moved[:, :1], np.tile(slide @ cell, (10, 1, 1)), rtol=0, atol=1e-5
    )


# The shortest image of the second atom's displacement is a different one in the initial
# and in the final cell than in the average cell
SHEARS = [np.array([[4.0, 0, 0], [shear, 4, 0], [0, 0, 6]]) for shear in (1.9, -2.3)]
DEFORMATION = [np.diag([4.0, 5.0, 6.0]), np.array([[5.0, 0, 0], [1, 5, 0], [0, 0, 7]])]


@pytest.mark.parametrize(
    ("cells", "second_atom", "translation"),
    [
        # The second atom crosses the boundary. With the larger translation, the atoms
        # are closest to different periodic images.
        (DEFORMATION, [0.2, 0, 0], 0.1),
        (DEFORMATION, [0.2, 0, 0], 0.45),
        (SHEARS, [0.45, 0.5, 0], 0.1),
    ],
)
def test_interpolate_path_deforms_cells(
    cells: list[np.ndarray], second_atom: list[float], translation: float
) -> None:
    """Cells and fractional coordinates are interpolated linearly along the shortest
    displacement, which has no net translation unless atoms are fixed."""
    start = np.array([[0.1, 0.1, 0.1], [0.9, 0.5, 0.5], [0.5, 0.9, 0.3]])
    displacement = np.array([[0.0] * 3, second_atom, [0.0] * 3])
    centered = displacement - displacement.mean(axis=0)
    first_atom = FixAtoms(atom_idx=[0])
    free, pinned = (
        interpolate_path(
            make_crystal(cells[0], start, constraints=constraints, **FIELD),
            make_crystal(
                cells[1],
                (start + displacement + shift) % 1,
                constraints=constraints,
                **FIELD,  # valid as these cells need no rotation
            ),
            n_images=3,
            cell_deformation=True,
        )
        for constraints, shift in (([], translation), ([first_atom], 0))
    )

    for idx, fraction in enumerate(np.linspace(0, 1, 5)):
        cell = (1 - fraction) * cells[0] + fraction * cells[1]
        np.testing.assert_allclose(free[idx].row_vector_cell[0].cpu(), cell, atol=1e-14)
        for bands, path in ((free, centered), (pinned, displacement)):
            np.testing.assert_allclose(
                bands[idx].positions.cpu(), (start + fraction * path) @ cell, atol=1e-13
            )


@pytest.mark.parametrize("handedness", [1, -1])
def test_interpolate_path_rotates_without_mirroring(handedness: int) -> None:
    """Cells get ASE's right-handed standard form, while the lattice and the atoms, which
    form a chiral arrangement, only rotate together."""
    rotations = Rotation.random(2, random_state=0).as_matrix()
    right_handed = rotations[0] @ np.diag([4.0, 5.0, 6.0]) @ rotations[1]
    fractional = np.random.default_rng(0).random((4, 3))
    crystal = make_crystal(handedness * right_handed, fractional)

    band = interpolate_path(crystal, crystal, n_images=1, cell_deformation=True)

    standard_cell, _ = Cell(right_handed).standard_form()
    rotation = np.linalg.solve(right_handed, standard_cell)
    assert np.linalg.det(rotation) == pytest.approx(1)
    for image in (band[0], band[1], band[2]):
        np.testing.assert_allclose(
            image.row_vector_cell[0].cpu(), standard_cell, atol=1e-12
        )
        np.testing.assert_allclose(
            image.positions.cpu(), crystal.positions.cpu().numpy() @ rotation, atol=1e-12
        )


CUBIC = np.eye(3)
SLAB = {"pbc": torch.tensor([[True, True, False]], device=DEVICE)}
FIELD = {
    "_system_extras": {
        "external_E_field": torch.tensor([[0.0, 0.0, 1.0]], device=DEVICE, dtype=DTYPE)
    }
}
DIPOLES = {"_atom_extras": {"dipoles": torch.ones(2, 3, device=DEVICE, dtype=DTYPE)}}
FIXED_ATOM = {"constraints": FixAtoms(atom_idx=[1])}
IDENTITY_SYMMETRY = {
    "constraints": FixSymmetry([torch.eye(3)[None]], [torch.tensor([[0, 1]])])
}


@pytest.mark.parametrize(
    ("cells", "final_fractional", "attributes", "match"),
    [
        ((4 * CUBIC, 5 * CUBIC), BCT_BASIS, SLAB, "fully periodic"),
        ((4 * CUBIC, 5 * CUBIC[[1, 0, 2]]), BCT_BASIS, {}, "same handedness"),
        ((4 * CUBIC[[0, 1, 1]], 5 * CUBIC), BCT_BASIS, {}, "nonzero volume"),
        # the same positions are different fractional coordinates
        ((4 * CUBIC, 5 * CUBIC), 0.8 * np.array(BCT_BASIS), FIXED_ATOM, "relative to"),
        ((4 * CUBIC, 5 * CUBIC), BCT_BASIS, IDENTITY_SYMMETRY, "FixSymmetry"),
        (
            (4 * CUBIC[[1, 2, 0]], 5 * CUBIC[[1, 2, 0]]),
            BCT_BASIS,
            FIELD,
            r"not their \['external_E_field'\]",
        ),
        (
            (4 * CUBIC[[1, 2, 0]], 5 * CUBIC[[1, 2, 0]]),
            BCT_BASIS,
            DIPOLES,
            r"not their \['dipoles'\]",
        ),
    ],
)
def test_interpolate_path_rejects_invalid_cell_deformations(
    cells: tuple[np.ndarray, np.ndarray],
    final_fractional: np.ndarray | list,
    attributes: dict[str, Any],
    match: str,
) -> None:
    """Endpoints that can't deform into each other, or whose constraints and extras
    can't follow the cell, fail fast, also next to a valid band."""
    initial, final = (
        ts.concatenate_states(
            [
                make_crystal(cell, BCT_BASIS, **attributes),
                make_crystal(invalid_cell, fractional, **attributes),
            ]
        )
        for cell, invalid_cell, fractional in (
            (4 * CUBIC, cells[0], BCT_BASIS),
            (5 * CUBIC, cells[1], final_fractional),
        )
    )
    with pytest.raises(ValueError, match=match):
        interpolate_path(initial, final, n_images=1, cell_deformation=True)


def test_interpolate_path_accepts_fixed_atoms_despite_rounding() -> None:
    """Rotating float32 cells rounds coordinates close to zero, not enough to reject
    fixed atoms."""
    grid = np.stack(np.meshgrid(*[[0.0, 0.5]] * 3), axis=-1).reshape(-1, 3)
    primitive = 3.6 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    strains = np.random.default_rng(0).normal(scale=0.02, size=(20, 3, 3))
    ends = [
        ts.concatenate_states([make_crystal(cell, grid) for cell in cells]).to(
            dtype=torch.float32
        )
        for cells in ([primitive] * 20, primitive @ (np.eye(3) + strains))
    ]
    for end in ends:
        end.constraints = [FixAtoms(atom_idx=torch.arange(end.n_atoms, device=DEVICE))]

    bands = interpolate_path(*ends, n_images=1, cell_deformation=True)

    fractional = torch.linalg.solve(bands.cell[bands.system_idx], bands.positions)
    np.testing.assert_allclose(
        fractional.cpu(), np.tile(grid, (60, 1)), rtol=0, atol=20 * np.finfo("f4").eps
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
        per_atom_stresses=True,  # must not stop relaxed endpoints from rotating
    )


def test_cell_deformation_forces_are_energy_gradients(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Coincident images have no tangent, so they keep their true forces and stress, the
    energy gradient with respect to strain per volume."""
    strain_step = 1e-5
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
        strain = np.zeros((3, 3))
        strain[row, col] = strain_step
        energies = [
            smooth_lj_model(
                make_crystal(cell @ (np.eye(3) + sign * strain).T, fractional)
            )["energy"].item()
            for sign in (1, -1)
        ]
        expected[row, col] = (energies[0] - energies[1]) / (2 * strain_step)
    expected /= np.linalg.det(cell)
    assert np.abs(expected[np.triu_indices(3)]).min() > 1e-4
    # central differences have an O(strain_step^2) error
    np.testing.assert_allclose(stress[1].cpu(), expected, rtol=0, atol=1e-8)
    assert torch.equal(forces[3:6], output["forces"][3:6])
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
    cells, inverses = (
        matrices.cpu().numpy()
        for matrices in (band.row_vector_cell, torch.linalg.inv(band.row_vector_cell))
    )
    n_images, n_atoms = len(cells), band.n_atoms // len(cells)
    fractional = band.positions.cpu().numpy().reshape(n_images, n_atoms, 3) @ inverses
    volumes = np.linalg.det(cells)
    jacobian = ((volumes[0] + volumes[-1]) / 2 / n_atoms) ** (1 / 3) * n_atoms**0.5
    springs = []
    for idx in range(n_images - 1):
        mean_cell = (cells[idx] + cells[idx + 1]) / 2
        mean_inverse = (inverses[idx] + inverses[idx + 1]) / 2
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
    settings: dict[str, Any] = {"spring_constant": 0.3, "climb": climb}
    images, inputs, expected = [], [], []
    for n_atoms, energies in band_specs:
        n_images = len(energies)
        cells = np.tril(rng.normal(scale=0.3, size=(n_images, 3, 3))) + 4 * np.eye(3)
        band = [make_crystal(cell, rng.uniform(size=(n_atoms, 3))) for cell in cells]
        forces = rng.normal(size=(n_images, n_atoms, 3))
        stress = rng.normal(scale=0.05, size=(n_images, 3, 3))
        stress += stress.transpose(0, 2, 1)
        images += band
        inputs.append((np.array(energies), forces.reshape(-1, 3), stress))
        expected.append(
            reference_cell_deformation_forces(
                ts.concatenate_states(band), inputs[-1][0], forces, stress, **settings
            )
        )
    bands = ts.concatenate_states(images)
    bands.group_idx = torch.tensor([0] * 6 + [1] * 5, device=DEVICE)

    got = cell_deformation_neb_forces(
        bands,
        *(
            torch.tensor(np.concatenate(values), device=DEVICE, dtype=DTYPE)
            for values in zip(*inputs, strict=True)
        ),
        **settings,
    )

    for got_part, expected_part in zip(got, zip(*expected, strict=True), strict=True):
        np.testing.assert_allclose(
            got_part.cpu(), np.concatenate(expected_part), rtol=0, atol=1e-12
        )


@pytest.fixture(scope="module", params=[0.0, 0.05], ids=["zero_pressure", "pressure"])
def fcc_to_fcc(
    request: pytest.FixtureRequest, smooth_lj_model: PairPotentialModel
) -> tuple[float, float, float]:
    """Pressure, lattice constant of fcc, and barrier per atom of its transition to
    another fcc orientation, where the long axis of its body-centered tetragonal cell
    changes.

    By symmetry, the two changing axes are equal at the saddle, which is the enthalpy
    minimum among such cells near the path.
    """
    pressure = request.param

    def enthalpy(lengths: list[float]) -> float:
        crystal = make_crystal(np.diag(lengths), BCT_BASIS)
        energy = smooth_lj_model(crystal)["energy"].item()
        return (energy + pressure * np.prod(lengths)) / 2

    fcc = minimize_scalar(
        lambda a: enthalpy([a, a / 2**0.5, a / 2**0.5]),
        bounds=(3.5, 4.2),
        method="bounded",
        options={"xatol": 1e-10},
    )
    saddle = minimize(
        lambda axes: enthalpy([axes[0], axes[1], axes[0]]),
        x0=[0.86 * fcc.x, 0.75 * fcc.x],
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-14},
    )
    assert saddle.x[0] > saddle.x[1] + 0.1  # not bcc and not the third fcc orientation
    return pressure, fcc.x, saddle.fun - fcc.fun


DOUBLED_BASIS = [*BCT_BASIS, [1.0, 0.0, 0.0], [1.5, 0.5, 0.5]]
# lattice vectors in multiples of the tetragonal ones, and atoms
FCC_TO_FCC_CELLS = {
    "sheared": ([[1, 1, 0], [0, 1, 0], [1, 0, 1]], BCT_BASIS),
    "left-handed": ([[0, 1, 0], [1, 0, 0], [0, 0, 1]], BCT_BASIS),
    "primitive": ([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]], [[0.0] * 3]),
    "doubled": (np.diag([2, 1, 1]), DOUBLED_BASIS),
}


def fcc_to_fcc_endpoints(
    lattice_constant: float, cell_name: str, *, rotated: bool = True
) -> tuple[ts.SimState, ts.SimState]:
    """Endpoints in one of ``FCC_TO_FCC_CELLS``.

    Both ends are rotated differently, and the final one is translated by half a cell,
    where rounding decides the closest periodic image of every atom.
    """
    vectors, basis = map(np.array, FCC_TO_FCC_CELLS[cell_name])
    fractional = basis @ np.linalg.inv(vectors)
    long, short = lattice_constant, lattice_constant / 2**0.5
    rotations = Rotation.random(2, random_state=0).as_matrix()
    if not rotated:
        rotations = [np.eye(3)] * 2
    initial, final = (
        make_crystal(vectors @ np.diag(axes) @ rotation, fractional + shift)
        for axes, rotation, shift in zip(
            ([long, short, short], [short, short, long]), rotations, (0, 0.5), strict=True
        )
    )
    return initial, final


@pytest.mark.parametrize(
    ("cell_name", "optimizer", "settings"),
    [
        *((name, ts.Optimizer.fire, {}) for name in FCC_TO_FCC_CELLS),
        # larger steps diverge under pressure, which makes the crystal twice as stiff
        ("sheared", ts.Optimizer.fire, {"fire_flavor": "vv_fire", "dt_max": 0.5}),
        ("primitive", ts.Optimizer.gradient_descent, {"cell_lr": 0.2}),
    ],
)
def test_run_neb_finds_the_saddle_of_a_cell_deformation(
    cell_name: str,
    optimizer: ts.Optimizer,
    settings: dict[str, Any],
    fcc_to_fcc: tuple[float, float, float],
    smooth_lj_model: PairPotentialModel,
) -> None:
    """The enthalpy barrier per atom is exact for any lattice vectors, handedness,
    orientation, origin and supercell of the endpoints."""
    pressure, lattice_constant, barrier = fcc_to_fcc
    initial, final = fcc_to_fcc_endpoints(lattice_constant, cell_name)
    # an even number of images, so none starts at the saddle by symmetry
    result = relax_band(
        initial,
        final,
        smooth_lj_model,
        n_images=4,
        climb=True,
        cell_deformation=True,
        external_pressure=pressure / BAR,
        force_tol=1e-4,
        optimizer=optimizer,
        max_steps=1000,
        **settings,
    )

    enthalpy = (
        result.energy + result.external_pressure * result.volume
    ) / initial.n_atoms
    assert (enthalpy.max() - enthalpy[0]).item() == pytest.approx(barrier, abs=1e-7)
    # rotations and translations change no enthalpies
    assert enthalpy[-1].item() == pytest.approx(enthalpy[0].item(), abs=1e-12)
    # the cells don't rotate, which would count as strain
    assert result.cell.tril(-1).abs().max() < 1e-15
    # force_tol applies to the cell forces of G-SSNEB
    volume, n_atoms = result.volume[[0, -1]].mean(), initial.n_atoms
    strain_scale = volume ** (1 / 3) * n_atoms ** (1 / 6)
    stress = result.stress + result.pressure
    cell_forces = -result.volume[:, None, None] * stress / strain_scale
    torch.testing.assert_close(result.cell_forces, cell_forces, rtol=0, atol=1e-12)
    assert 0 < cell_forces.norm(dim=2).max() < 1e-4


def test_run_neb_batches_cell_deformations(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Bands with different cells, atom counts and settings end as when run alone,
    whether they share a batch or take turns."""
    pairs = [
        fcc_to_fcc_endpoints(3.87, name) for name in ("sheared", "doubled", "primitive")
    ]
    initial, final = (
        ts.concatenate_states(list(ends)) for ends in zip(*pairs, strict=True)
    )
    # With an odd number of images, one is the highest. Rounding would decide which of
    # two images at equal energies climbs.
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "cell_deformation": True}
    kwargs |= {"model": smooth_lj_model, "force_tol": 1e-3, "max_steps": 1000}
    per_band: dict[str, Any] = {
        "max_step": torch.tensor([0.05, 0.2, 0.1], device=DEVICE, dtype=DTYPE),
        "external_pressure": torch.tensor([0.0, 0.01, 0.05], device=DEVICE, dtype=DTYPE)
        / BAR,
    }

    alone = ts.concatenate_states(
        [
            relax_band(
                *ends, **{key: val[idx] for key, val in per_band.items()}, **kwargs
            )
            for idx, ends in enumerate(pairs)
        ]
    )
    for batching in (None, ts.Batching(max_atoms=20)):
        batched = relax_band(initial, final, batching=batching, **per_band, **kwargs)
        # batched linear algebra may round differently
        for name in ("cell", "positions"):
            torch.testing.assert_close(
                getattr(batched, name), getattr(alone, name), rtol=0, atol=1e-10
            )


@pytest.mark.parametrize("batching", [None, ts.Batching(max_atoms=20)])
@pytest.mark.parametrize("cell_deformation", [False, True])
def test_run_neb_evaluates_endpoints_once(
    *, cell_deformation: bool, batching: ts.Batching | None
) -> None:
    """The model sees the endpoints only in the first call for a band, and all its outputs
    still belong to the final structures, except for one of another size that matches the
    number of images by chance."""
    n_evaluated: list[int] = []

    class CountingModel(PairPotentialModel):
        def forward(self, state: ts.SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            n_evaluated.append(state.n_systems)
            radii = state.positions.norm(dim=1)
            extras = {"radii": radii, "size": state.volume * state.n_atoms_per_system}
            extras["scalar"] = radii.sum()
            extras["committee"] = radii.new_zeros(5, state.n_systems)
            return super().forward(state, **kwargs) | extras

    model = CountingModel(
        pair_fn=smooth_lj_pair,
        cutoff=CUTOFF,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )
    pairs = [fcc_to_fcc_endpoints(3.87, name) for name in ("doubled", "primitive")]
    if not cell_deformation:  # move one atom of the doubled cells instead
        pairs = [(state, state.clone()) for state in (pairs[0][0], pairs[0][1])]
        for idx, (_, final) in enumerate(pairs):
            final.positions[0, 2] += 0.2 * (idx + 1)
    ends = [ts.concatenate_states(list(states)) for states in zip(*pairs, strict=True)]

    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        result = relax_band(
            *ends,
            model,
            n_images=3,
            climb=True,
            cell_deformation=cell_deformation,
            force_tol=1e-9,
            max_steps=4,
            batching=batching,
        )

    n_first, n_later = (10, 6) if batching is None else (5, 3)
    assert set(n_evaluated) == {n_first, n_later}
    assert n_evaluated.count(n_first) == 10 // n_first
    expected = model(ts.SimState.from_state(result))
    assert not hasattr(result, "committee")
    # NEB replaces the stress if cells deform
    for name in ("energy", "radii", "size", *(() if cell_deformation else ("stress",))):
        torch.testing.assert_close(
            getattr(result, name), expected[name], rtol=1e-13, atol=1e-13
        )


def test_run_neb_rejects_models_with_fixed_batches(
    smooth_lj_model: PairPotentialModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Models bound to an ordered batch can't evaluate a part of it."""
    monkeypatch.setattr(smooth_lj_model, "requires_fixed_batch", True, raising=False)
    initial, final = fcc_to_fcc_endpoints(3.87, "doubled")
    with pytest.raises(ValueError, match="which PairPotentialModel doesn't support"):
        relax_band(initial, final, smooth_lj_model, n_images=1, cell_deformation=True)


def test_run_neb_splits_calls_that_run_out_of_memory(
    smooth_lj_model: PairPotentialModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bands evaluated in chunks end as when evaluated at once, and still without their
    endpoints."""
    sheared = fcc_to_fcc_endpoints(3.87, "sheared")
    initial, final = (ts.concatenate_states([state] * 4) for state in sheared)
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "cell_deformation": True}
    kwargs |= {"model": smooth_lj_model, "force_tol": 1e-3, "max_steps": 1000}
    expected = relax_band(initial, final, **kwargs)
    forward = smooth_lj_model.forward
    n_evaluated: list[int] = []

    def limited_forward(state: ts.SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        if n_evaluated and state.n_systems > 6:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        n_evaluated.append(state.n_systems)
        return forward(state, **kwargs)

    monkeypatch.setattr(smooth_lj_model, "forward", limited_forward)
    with pytest.warns(UserWarning, match="ran out of memory"):
        result = relax_band(initial, final, **kwargs)

    assert n_evaluated[0] == 20
    assert set(n_evaluated[1:]) <= {3, 6}  # movable images of one or two bands
    for name in ("positions", "cell", "energy", "forces", "cell_forces"):
        torch.testing.assert_close(
            getattr(result, name), getattr(expected, name), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("cell_deformation", [False, True])
def test_run_neb_drops_autograd_graphs(*, cell_deformation: bool) -> None:
    """Models may return an energy that carries a graph, as UMA does. No graph outlives
    the next step."""
    graphs: list[weakref.ref] = []
    n_alive: list[int] = []

    class GraphModel(PairPotentialModel):
        def forward(self, state: ts.SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            n_alive.append(sum(graph() is not None for graph in graphs))
            output = super().forward(state, **kwargs)
            saved = torch.ones_like(output["energy"])
            graphs.append(weakref.ref(saved))
            factor = torch.ones_like(saved, requires_grad=True)
            return output | {"energy": output["energy"] * (factor * saved)}

    model = GraphModel(
        pair_fn=smooth_lj_pair,
        cutoff=CUTOFF,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )
    initial, final = fcc_to_fcc_endpoints(3.87, "doubled")
    if not cell_deformation:
        final = initial.clone()
        final.positions[0, 2] += 0.2
    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        result = relax_band(
            initial,
            final,
            model,
            n_images=3,
            cell_deformation=cell_deformation,
            force_tol=1e-9,
            max_steps=10,
        )

    assert not result.energy.requires_grad
    assert len(n_alive) > 10
    assert max(n_alive) <= 1


def test_run_neb_applies_pressure_like_a_model_that_includes_it() -> None:
    """External pressure gives the bands of a model with the enthalpy as its energy, also
    if it is negative or differs between bands."""

    class EnthalpyModel(PairPotentialModel):
        def forward(self, state: ts.SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            output = super().forward(state, **kwargs)
            eye = torch.eye(3, device=DEVICE, dtype=DTYPE)
            is_first = state.n_atoms_per_system == 2
            pressure = is_first.to(DTYPE) * 0.06 - 0.01
            energy = output["energy"] + pressure * state.volume
            stress = output["stress"] + pressure[:, None, None] * eye
            return output | {"energy": energy, "stress": stress}

    model, enthalpy_model = (
        model_cls(
            pair_fn=smooth_lj_pair,
            cutoff=CUTOFF,
            device=DEVICE,
            dtype=DTYPE,
            compute_forces=True,
            compute_stress=True,
        )
        for model_cls in (PairPotentialModel, EnthalpyModel)
    )
    pressures = torch.tensor([0.05, -0.01], device=DEVICE, dtype=DTYPE)
    pairs = [fcc_to_fcc_endpoints(3.8, name) for name in ("sheared", "doubled")]
    ends = [ts.concatenate_states(list(states)) for states in zip(*pairs, strict=True)]
    kwargs: dict[str, Any] = {"n_images": 3, "climb": True, "cell_deformation": True}

    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        result, expected = (
            relax_band(
                *ends, neb_model, external_pressure=pressure / BAR, max_steps=20, **kwargs
            )
            for neb_model, pressure in ((model, pressures), (enthalpy_model, 0.0))
        )

    for name in ("positions", "cell", "forces", "cell_forces"):
        torch.testing.assert_close(
            getattr(result, name), getattr(expected, name), rtol=0, atol=1e-13
        )


def test_run_neb_results_keep_their_pressure(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Images of a band can be endpoints of new bands and be relaxed further, at the same
    pressure."""
    pressure = 0.05
    initial, final = fcc_to_fcc_endpoints(3.72, "primitive")
    # the pressure of this relaxation has no effect, so it doesn't have to match
    final = ts.optimize(
        final,
        smooth_lj_model,
        optimizer=ts.Optimizer.fire,
        cell_filter=ts.CellFilter.unit,
        cell_strain="constant_volume",
    )
    kwargs: dict[str, Any] = {"model": smooth_lj_model, "n_images": 2, "force_tol": 1e-3}
    kwargs |= {"cell_deformation": True}

    result = relax_band(initial, final, external_pressure=pressure / BAR, **kwargs)
    chained = relax_band(result[0], final, external_pressure=pressure / BAR, **kwargs)
    with pytest.warns(UserWarning, match="maximum number of steps"):
        continued = run_neb(
            result,
            smooth_lj_model,
            cell_deformation=True,
            external_pressure=pressure / BAR,
            max_steps=0,
        )
    relaxed = ts.optimize(
        result[1],
        smooth_lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(1e-5),
    )

    torch.testing.assert_close(chained.energy, result.energy, rtol=0, atol=1e-10)
    for name in ("energy", "cell", "cell_forces"):
        expected = getattr(result, name)
        torch.testing.assert_close(getattr(continued, name), expected, rtol=0, atol=1e-15)
    target = -pressure * torch.eye(3, device=DEVICE, dtype=DTYPE)
    torch.testing.assert_close(relaxed.stress[0], target, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match=r"relaxed at \[80108\.8\d+\] bar, not at"):
        relax_band(result[0], final, **kwargs)
    squeezed = result[0].clone()
    squeezed.pressure.mul_(2)
    with pytest.raises(ValueError, match="relaxed at different pressures"):
        interpolate_path(result[0], squeezed, n_images=1, cell_deformation=True)


def test_run_neb_couples_atoms_and_cell(smooth_lj_model: PairPotentialModel) -> None:
    """In a vacancy hop, the cell relaxes around the hopping atom: the climbing image has
    no true forces and stress left, and the barrier drops below the fixed-cell one."""
    crystal = bulk("Ar", "fcc", a=3.87, cubic=True).repeat((2, 2, 2))
    crystal.rotate(10, "z", rotate_cell=True)
    hopper = int(np.argsort(crystal.get_distances(0, range(len(crystal)), mic=True))[1])
    hopped = crystal.copy()
    hopped.positions[hopper] = crystal.positions[0]
    fmax = 1e-3
    initial, final = (
        ts.optimize(
            ts.initialize_state(atoms[1:], DEVICE, DTYPE),
            smooth_lj_model,
            optimizer=ts.Optimizer.fire,
            cell_filter=ts.CellFilter.unit,
            convergence_fn=ts.generate_force_convergence_fn(fmax),
        )
        for atoms in (crystal, hopped)
    )
    kwargs: dict[str, Any] = {"n_images": 1, "climb": True, "force_tol": fmax}

    result = relax_band(initial, final, smooth_lj_model, cell_deformation=True, **kwargs)

    climber = result[1]
    assert not torch.allclose(climber.cell, result[0].cell, rtol=1e-3)
    output = smooth_lj_model(climber)
    assert output["forces"].norm(dim=1).max() < 2 * fmax
    strain_scale = initial.volume ** (1 / 3) * initial.n_atoms ** (1 / 6)
    cell_force = climber.volume * output["stress"][0] / strain_scale
    assert cell_force.norm(dim=1).max() < 2 * fmax
    final.set_cell(initial.cell, scale_atoms=True)
    fixed_cell = relax_band(initial, final, smooth_lj_model, **kwargs)
    barrier, fixed_barrier = (
        (state.energy[1] - state.energy[0]).item() for state in (result, fixed_cell)
    )
    assert 0 < barrier < fixed_barrier - 1e-3


def test_run_neb_keeps_fractional_coordinates_of_fixed_atoms(
    smooth_lj_model: PairPotentialModel,
) -> None:
    """Fixed atoms follow the deforming cell at constant fractional coordinates."""
    initial, final = fcc_to_fcc_endpoints(3.87, "doubled", rotated=False)
    fractional = initial.positions @ torch.linalg.inv(initial.row_vector_cell[0])
    final.positions = fractional @ final.row_vector_cell[0]
    # a displaced free atom makes the start asymmetric, so forces act on the fixed atoms
    final.positions[1] += 0.2
    for state in (initial, final):
        state.constraints = [FixAtoms(atom_idx=[3])]

    with pytest.warns(UserWarning, match="reached the maximum number of steps"):
        result = relax_band(
            initial,
            final,
            smooth_lj_model,
            n_images=3,
            cell_deformation=True,
            force_tol=1e-8,
            max_steps=20,
        )

    moved = result.positions.view(5, 4, 3) @ torch.linalg.inv(result.row_vector_cell)
    torch.testing.assert_close(
        moved[:, 3], fractional[3].expand(5, 3), rtol=0, atol=1e-13
    )
    assert (moved[1:4, 1] - fractional[1]).norm(dim=1).min() > 1e-3


def as_bands(*bands: tuple[Atoms, Atoms]) -> list[ts.SimState]:
    """The batched initial and final endpoints of bands."""
    return [
        ts.concatenate_states([ts.io.atoms_to_state(end, DEVICE, DTYPE) for end in ends])
        for ends in zip(*bands, strict=True)
    ]


def rotated_ethane() -> tuple[Atoms, Atoms]:
    """Ethane before and after turning one methyl group by 120 degrees.

    Straight lines move its hydrogens to 0.65 Å from each other.
    """
    start = molecule("C2H6", vacuum=5, pbc=True)
    end = start.copy()
    methyl = [2, 3, 4]  # the hydrogens bonded to the first carbon
    turned = end[[0, *methyl]]
    turned.rotate(120, start.positions[1] - start.positions[0], start.positions[0])
    end.positions[methyl] = turned.positions[1:]
    return start, end


def swapped_neighbors(n_repeats: int, seed: int, fixed: list[int]) -> tuple[Atoms, Atoms]:
    """Two atoms of a triclinic argon crystal trade places across its boundary.

    Noise makes periodic images differ in length and the atoms miss each other.
    """
    start = bulk("Ar", "fcc", a=5.26).repeat((2, 3, n_repeats))
    rng = np.random.default_rng(seed)
    start.positions += rng.normal(0, 0.1, start.positions.shape)
    end = start.copy()
    hop = start.get_distance(0, n_repeats, mic=True, vector=True)
    end.positions[[0, n_repeats]] += [hop, -hop]
    movable = np.setdiff1d(range(len(start)), fixed)
    end.positions[movable] += rng.normal(0, 0.1, (len(movable), 3))
    for atoms in (start, end):
        atoms.set_constraint(ASEFixAtoms(fixed))
    end.wrap()
    return start, end


@pytest.mark.parametrize("pbc", [True, [True, True, False], False])
def test_idpp_matches_ase(
    monkeypatch: pytest.MonkeyPatch, *, pbc: bool | list[bool]
) -> None:
    """Images of bands with different sizes and cells, which may deform, have the
    energies and forces of ASE's IDPP calculator."""
    monkeypatch.setattr(neb, "_IDPP_SLICE", 100)
    rng = np.random.default_rng(0)
    square, skewed = (
        np.diag([7.2, 3.6, 3.6]),
        [[7.2, 0, 0], [0.9, 3.6, 0], [-0.4, 0.6, 4]],
    )
    ends = [
        [
            make_crystal(cell, rng.random((n_atoms, 3)))
            for n_atoms, *cells in (
                (5, square, skewed),
                (1, square, square),
                (8, skewed, skewed),
            )
            for cell in (cells[idx],)
        ]
        for idx in (0, 1)
    ]
    n_images = 2
    bands = interpolate_path(
        *map(ts.concatenate_states, ends), n_images, cell_deformation=True
    )
    bands.pbc = pbc
    model = neb._IDPPModel(bands, cell_deformation=True)
    atoms = bands.to_atoms()
    is_image = (
        torch.arange(bands.n_systems, device=DEVICE) % (n_images + 2) % (n_images + 1) > 0
    )
    noise = torch.as_tensor(rng.normal(0, 0.3, bands.positions.shape), device=DEVICE)
    bands.positions += noise * is_image[bands.system_idx, None]

    energies, forces = model.idpp(bands)

    for idx, (image, energy) in enumerate(zip(bands.to_atoms(), energies, strict=True)):
        first = idx - idx % (n_images + 2)
        start, end = (
            atoms[end_idx].get_all_distances(mic=True)
            for end_idx in (first, first + n_images + 1)
        )
        image.calc = IDPP(
            start + (idx - first) / (n_images + 1) * (end - start), mic=True
        )
        assert energy.item() == pytest.approx(image.get_potential_energy(), rel=1e-10)
        np.testing.assert_allclose(
            forces[bands.system_idx == idx].cpu(),
            image.get_forces(),
            rtol=1e-9,
            atol=1e-10,
        )


@pytest.mark.parametrize(
    ("max_pairs", "n_bands_together"),
    [(10_000_000, [3]), (600, [2, 1]), (245, [1, 2]), (1, [1, 1, 1])],
)
def test_idpp_interpolation_matches_ase(
    max_pairs: int, n_bands_together: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each band of a batch takes the same FIRE steps as ASE's idpp_interpolate and stops
    once it converges, however many are relaxed together."""
    monkeypatch.setattr(neb, "_IDPP_MAX_PAIRS", max_pairs)
    monkeypatch.setattr(neb, "_IDPP_NUDGE", 0)  # ASE has none
    model_class, n_bands = neb._IDPPModel, []

    def recording_model(bands: ts.SimState, **kwargs: Any) -> ModelInterface:
        n_bands.append(bands.n_groups)
        return model_class(bands, **kwargs)

    monkeypatch.setattr(neb, "_IDPPModel", recording_model)
    pairs = [
        # Its forces rise above the tolerance again while the last band is relaxed
        swapped_neighbors(2, seed=5, fixed=[]),
        rotated_ethane(),
        swapped_neighbors(1, seed=0, fixed=[3]),
    ]

    bands = interpolate_path(
        *as_bands(*pairs), 4, remove_translation=False, interpolation="idpp"
    )

    assert n_bands == n_bands_together
    for band_idx, (start, end) in enumerate(pairs):
        images = [start.copy() for _ in range(5)] + [end.copy()]
        ase_band = ASENEB(images, k=0.1, method="improvedtangent")
        ase_band.interpolate(mic=True)
        # ASE's default optimizer is MDMin, which TorchSim doesn't have
        idpp_interpolate(ase_band, optimizer=FIRE, mic=True, traj=None, log=None)
        # The final endpoint doesn't move, and may be another periodic image of it
        expected = np.concatenate([image.positions for image in images[:-1]])
        positions = bands[bands.group_idx == band_idx].positions[: len(expected)]
        np.testing.assert_allclose(positions.cpu(), expected, rtol=0, atol=1e-10)


def test_idpp_interpolation_of_deforming_cells() -> None:
    """IDPP keeps atoms apart, wherever they are in the cells, which it doesn't change."""
    start, end = rotated_ethane()
    end.set_cell(end.cell.array * [1.1, 1.0, 0.95], scale_atoms=True)
    linear, idpp = (
        interpolate_path(
            *as_bands((start, end)), 5, cell_deformation=True, interpolation=interpolation
        )
        for interpolation in ("linear", "idpp")
    )
    for atoms in (start, end):
        atoms.set_scaled_positions(atoms.get_scaled_positions(wrap=False) + 0.3)
    shifted = interpolate_path(
        *as_bands((start, end)), 5, cell_deformation=True, interpolation="idpp"
    )

    linear_distance, idpp_distance = (
        neb._IDPPModel(bands, cell_deformation=True).shortest_distance
        for bands in (linear, idpp)
    )
    assert linear_distance.min() < 0.7
    assert idpp_distance.min() > 1.03  # C-H bonds have 1.04 Å in the final cell
    torch.testing.assert_close(idpp.cell, linear.cell, rtol=0, atol=0)
    for system in (0, 6):
        is_end = idpp.system_idx == system
        torch.testing.assert_close(idpp.positions[is_end], linear.positions[is_end])
    shift = 0.3 * idpp.cell.sum(dim=2)[idpp.system_idx]
    torch.testing.assert_close(
        shifted.positions, idpp.positions + shift, rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("cell_deformation", [False, True])
@pytest.mark.parametrize("n_images", [4, 5])
def test_idpp_interpolation_of_colliding_atoms(
    n_images: int, lj_model: LennardJonesModel, *, cell_deformation: bool
) -> None:
    """Atoms that meet head-on, in an image or between two, pass each other, so that NEB
    converges. Fixed atoms and other bands are left alone."""
    crystal = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(2)
    swapped = crystal.copy()
    swapped.positions[[0, 1]] = swapped.positions[[1, 0]]
    # The first atom moves across the second, which is fixed
    before, after = (
        Atoms("Ar2", [[x_pos, 9, 9], [9, 9, 9]], cell=[18] * 3, pbc=True)
        for x_pos in (5, 13)
    )
    for atoms in (before, after):
        atoms.set_constraint(ASEFixAtoms([1]))
    settings: dict[str, Any] = {
        "interpolation": "idpp",
        "cell_deformation": cell_deformation,
    }

    bands = interpolate_path(
        *as_bands(rotated_ethane(), (crystal, swapped), (before, after)),
        n_images,
        **settings,
    )

    ethane, _, across = (bands[bands.group_idx == idx] for idx in range(3))
    alone = interpolate_path(*as_bands(rotated_ethane()), n_images, **settings)
    torch.testing.assert_close(ethane.positions, alone.positions)
    assert (across.positions[1::2] == 9).all()
    shortest = neb._IDPPModel(bands, cell_deformation=cell_deformation).shortest_distance
    assert shortest[n_images + 2 :].min() > 2.3
    relaxed = relax_band(
        *as_bands((crystal, swapped)),
        lj_model,
        n_images=n_images,
        max_steps=150,
        **settings,
    )
    assert relaxed.forces.norm(dim=1).max() < 0.05


def test_idpp_interpolation_rejects_coinciding_atoms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error for atoms on top of each other names their band among all, even if bands
    are relaxed one by one."""
    monkeypatch.setattr(neb, "_IDPP_MAX_PAIRS", 1)
    start = Atoms("He2", [[4, 5, 5], [6, 5, 5]], cell=[10, 10, 10], pbc=True)
    end = Atoms("He2", [[4, 5, 5], [4, 5.05, 5]], cell=[10, 10, 10], pbc=True)
    with pytest.raises(ValueError, match=r"ends of bands \[1\] are closer than 0.1 Å"):
        interpolate_path(
            *as_bands(rotated_ethane(), (start, end)), 3, interpolation="idpp"
        )


def test_run_neb_starts_from_the_idpp_band(lj_model: LennardJonesModel) -> None:
    """run_neb passes interpolation on to interpolate_path."""
    ends = as_bands(rotated_ethane())
    with pytest.warns(UserWarning, match="maximum number of steps"):
        result = relax_band(
            *ends, lj_model, n_images=3, interpolation="idpp", max_steps=0
        )
    expected = interpolate_path(*ends, 3, interpolation="idpp")
    torch.testing.assert_close(result.positions, expected.positions)
