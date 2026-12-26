from collections import Counter
from collections.abc import Callable

import pytest
import torch
from pymatgen.core import Composition

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, assert_same
from torch_sim.models.soft_sphere import SoftSphereModel
from torch_sim.optimizers import CellFireState
from torch_sim.workflows import a2c


@pytest.mark.parametrize(
    ("positions", "cell_length", "expected_min_dist"),
    [
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 10.0, 1.0),
        ([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], 5.0, 0.866025),  # sqrt(3)/2
        # atoms at 2.9 are 0.1 away from the origin across the periodic boundary
        ([[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [0.0, 0.0, 2.9]], 3.0, 0.1),
        ([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]], 5.0, 0.0),  # coincident
    ],
)
def test_min_distance(
    positions: list[list[float]], cell_length: float, expected_min_dist: float
) -> None:
    """Minimum distance between atoms under periodic boundary conditions."""
    min_dist = a2c.min_distance(
        torch.tensor(positions, device=DEVICE, dtype=DTYPE),
        torch.eye(3, device=DEVICE, dtype=DTYPE) * cell_length,
    )
    assert torch.isclose(
        min_dist, torch.tensor(expected_min_dist, device=DEVICE, dtype=DTYPE), atol=1e-5
    )


@pytest.mark.parametrize(
    ("composition_str", "expected_diameter"),
    [
        ("Cu", 2.56),  # metal: 2 * metallic radius
        ("O", 1.2),  # non-metal: 2 * atomic radius
        ("Pb", 3.6),  # no metallic radius: 2 * atomic radius
        ("Kr", 1.76),  # only a calculated radius
        ("Fe2O3", 2.1125),  # multi-element: smallest sum of two ionic radii
        ("FeB", 1.2625),
    ],
)
def test_get_diameter_parametrized(
    composition_str: str, expected_diameter: float
) -> None:
    """Test diameter calculation for various compositions."""
    diameter = a2c.get_diameter(Composition(composition_str))
    assert diameter == pytest.approx(expected_diameter, rel=1e-12)


@pytest.mark.parametrize(
    ("composition_str", "expected", "dtype"),
    [
        ("Cu", [[2.56]], torch.float32),
        # metal and non-metal: sums of atomic radii, the metallic one on the diagonal
        ("Fe2O3", [[2.52, 2.0], [2.0, 1.2]], torch.float32),
        ("CuZr", [[2.56, 2.88], [2.88, 3.2]], torch.float64),  # metallic radii
    ],
)
def test_get_diameter_matrix_parametrized(
    composition_str: str, expected: list[list[float]], dtype: torch.dtype
) -> None:
    """Test diameter matrix calculation with different compositions."""
    matrix = a2c.get_diameter_matrix(
        Composition(composition_str), device=DEVICE, dtype=dtype
    )

    assert matrix.device == DEVICE
    torch.testing.assert_close(
        matrix, torch.tensor(expected, device=DEVICE, dtype=dtype), rtol=1e-6, atol=0
    )


@pytest.mark.parametrize(
    ("composition_str", "cell_length", "shear", "diameter_kwargs", "max_iter"),
    [
        ("Cu4", 5.0, 0.0, {"diameter": 2.5}, 1),
        ("Cu4", 5.0, 0.0, {"diameter": 2.5}, 2),
        ("Fe2O3", 6.0, 0.0, {"diameter": 2.0}, 2),
        ("Cu4", 6.0, 0.0, {"auto_diameter": True}, 3),
        ("Cu20", 6.0, 0.5, {"diameter": 2.5}, 2),  # triclinic cell
    ],
)
def test_random_packed_structure(
    composition_str: str,
    cell_length: float,
    shear: float,
    diameter_kwargs: dict,
    max_iter: int,
) -> None:
    """Overlap minimization starts inside the cell and logs every FIRE step."""
    comp = Composition(composition_str)
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE) * cell_length
    cell[1, 0] = cell[2, 0] = cell[2, 1] = shear * cell_length

    state, log = a2c.random_packed_structure(
        composition=comp,
        cell=cell,
        seed=42,
        max_iter=max_iter,
        device=DEVICE,
        dtype=DTYPE,
        **diameter_kwargs,
    )

    assert state.positions.shape == (comp.num_atoms, 3)
    assert state.positions.device == DEVICE
    assert torch.equal(state.cell[0], cell)
    # the random start fills the cell the state is periodic in
    start = torch.as_tensor(log[0], device=DEVICE)
    start_frac = torch.linalg.solve(cell, start.T).T
    assert 0 <= start_frac.min() < 0.2
    assert 0.8 < start_frac.max() <= 1
    # too few steps to meet the minimum distance criterion early
    assert len(log) == max_iter
    assert state.energy.shape == (1,)
    assert state.atomic_numbers.shape == (comp.num_atoms,)


@pytest.mark.parametrize(
    "packer", [a2c.random_packed_structure, a2c.random_packed_structure_multi]
)
@pytest.mark.parametrize("seed", [1, None])
def test_random_packed_structure_seed(packer: Callable, seed: int | None) -> None:
    """A seed repeats the structure, None draws a new one from the global generator."""
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE) * 5.0
    first, second = (
        packer(
            Composition("Cu4"),
            cell,
            seed=seed,
            auto_diameter=True,
            max_iter=1,
            device=DEVICE,
            dtype=DTYPE,
        )[0].positions
        for _ in range(2)
    )
    assert torch.equal(first, second) == (seed is not None)


@pytest.mark.parametrize(
    "packer", [a2c.random_packed_structure, a2c.random_packed_structure_multi]
)
def test_random_packed_structure_requires_diameter(packer: Callable) -> None:
    """Random packing without a diameter or auto_diameter raises instead of failing."""
    with pytest.raises(ValueError, match="auto_diameter=True"):
        packer(Composition("Cu4"), torch.eye(3, device=DEVICE, dtype=DTYPE) * 5.0)


@pytest.mark.parametrize(
    ("separation", "initial_energy", "final_energy", "expected"),
    [
        (2.0, 0.0, -1.0, True),
        (2.0, -1.0, -1.0, True),  # already at a minimum, energy unchanged
        (2.0, -1.0, -0.9995, True),  # energy went up by less than e_tol
        (2.0, -1.0, -0.5, False),  # energy went up beyond e_tol
        (2.0, 0.0, -10.0, False),  # below e_form_lower_limit
        (1.0, 0.0, -1.0, False),  # atoms closer than fusion_distance
        (0.0, 0.0, -1.0, False),  # atoms at the same position
    ],
    ids=[
        "decreased",
        "unchanged",
        "within-e-tol",
        "beyond-e-tol",
        "too-low",
        "fused",
        "coincident",
    ],
)
def test_valid_subcell(
    *, separation: float, initial_energy: float, final_energy: float, expected: bool
) -> None:
    """valid_subcell accepts relaxed subcells and rejects unphysical ones."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [separation, 0.0, 0.0]], device=DEVICE, dtype=DTYPE
    )
    result = a2c.valid_subcell(
        positions=positions,
        cell=torch.eye(3, device=DEVICE, dtype=DTYPE) * 5.0,
        initial_energy=initial_energy,
        final_energy=final_energy,
        e_tol=0.001,
        e_form_lower_limit=-5.0,
        fe_upper_limit=0.0,
        fusion_distance=1.5,
    )
    assert result is expected


FRAC_POSITIONS = [[0.1] * 3, [0.2] * 3, [0.4] * 3, [0.6] * 3, [0.8] * 3]


@pytest.mark.parametrize(
    ("kwargs", "n_candidates"),
    [
        ({"d_frac": 0.5, "n_min": 1, "n_max": 5}, 15),
        ({"d_frac": 0.5, "n_min": 3, "n_max": 5}, 8),
        ({"d_frac": 0.1, "n_min": 5, "n_max": 10}, 216),
        # took over a minute as a loop over 64 million pairs of corners
        ({"d_frac": 0.05, "n_min": 5, "n_max": 10}, 15**3),
        # higher max_coeff admits more compositions
        ({"d_frac": 0.5, "n_min": 1, "n_max": 5, "max_coeff": 1}, 7),
        ({"d_frac": 0.5, "n_min": 1, "n_max": 5, "max_coeff": 2}, 14),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_get_subcells_to_crystallize(
    kwargs: dict, n_candidates: int, dtype: torch.dtype
) -> None:
    """Subcell candidate count depends on grid spacing, size bounds and max_coeff."""
    if "max_coeff" in kwargs:
        kwargs = kwargs | {"elements": ["Cu", "O"]}
    candidates = a2c.get_subcells_to_crystallize(
        torch.tensor(FRAC_POSITIONS, device=DEVICE, dtype=dtype),
        ["Cu", "Cu", "O", "O", "O"],
        **kwargs,
    )

    assert len(candidates) == n_candidates
    # atoms, lower and upper corner of every subcell, ordered by its corners
    corners = []
    for ids, lower, upper in candidates:
        assert (lower < upper).all()
        inside = [
            all(low <= x <= high for low, x, high in zip(lower, atom, upper, strict=True))
            for atom in torch.tensor(FRAC_POSITIONS, dtype=dtype, device=DEVICE)
        ]
        assert ids.tolist() == [idx for idx, is_in in enumerate(inside) if is_in]
        assert kwargs["n_min"] <= len(ids) <= kwargs["n_max"]
        corners.append(lower.tolist() + upper.tolist())
    assert corners == sorted(corners)
    assert len({tuple(corner) for corner in corners}) == n_candidates


@pytest.mark.parametrize("d_frac", [0, -0.5, 1.5])
def test_subcell_grid_spacing_must_fit_the_cell(d_frac: float) -> None:
    """A spacing larger than the cell leaves no subcells to search."""
    positions = torch.tensor(FRAC_POSITIONS, device=DEVICE, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"must be in \(0, 1\]"):
        a2c.get_subcells_to_crystallize(positions, ["Cu"] * 5, d_frac=d_frac)


@pytest.mark.parametrize(
    ("step", "expected_temp"),
    [
        (0, 1000),  # start: high temperature
        (10, 1000),  # end of equilibration
        (11, 965),  # start of cooling
        (20, 650),  # middle of cooling
        (29, 335),  # almost end of cooling
        (30, 300),  # end of cooling
        (40, 300),  # after cooling
    ],
)
def test_get_target_temperature(step: int, expected_temp: float) -> None:
    """Temperature holds during equilibration, then cools linearly to T_low."""
    temp = a2c.get_target_temperature(
        step, equi_steps=10, cool_steps=20, T_high=1000, T_low=300
    )
    assert abs(temp - expected_temp) < 1.0


@pytest.mark.parametrize("max_iter", [1, 2, 3])
@pytest.mark.parametrize(
    "relax_fn",
    [
        a2c.get_relaxed_structure,
        a2c.get_unit_cell_relaxed_structure,
        a2c.get_frechet_cell_relaxed_structure,
    ],
)
def test_relaxed_structure(relax_fn: Callable, max_iter: int) -> None:
    """Relax a batch of two systems for a few FIRE steps and check the outputs."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]], device=DEVICE, dtype=DTYPE
    )
    model = SoftSphereModel(
        sigma=2.5, epsilon=0.01, device=DEVICE, dtype=DTYPE, compute_stress=True
    )
    system = ts.SimState(
        positions=positions,
        masses=torch.ones(3, device=DEVICE, dtype=DTYPE),
        cell=torch.eye(3, device=DEVICE, dtype=DTYPE) * 5.0,
        pbc=True,
        atomic_numbers=torch.ones(3, device=DEVICE, dtype=torch.long),
    )
    state = ts.concatenate_states([system] * 2)

    relaxed_state, logger, final_energy, final_pressure = relax_fn(
        state=state, model=model, max_iter=max_iter
    )

    assert isinstance(relaxed_state, ts.FireState)
    relaxes_cell = relax_fn is not a2c.get_relaxed_structure
    assert isinstance(relaxed_state, CellFireState) == relaxes_cell
    assert torch.equal(relaxed_state.cell, state.cell) != relaxes_cell
    initial, final = model(state), model(relaxed_state)
    # the log starts at the initial energy and ends one step before the final one
    assert logger["energy"].shape == (max_iter, 2)
    torch.testing.assert_close(logger["energy"][0], initial["energy"])
    assert_same(torch.tensor(final_energy, dtype=DTYPE), final["energy"].cpu())
    assert all(energy < initial["energy"][0].item() for energy in final_energy)
    assert final_pressure == pytest.approx(
        (-final["stress"].diagonal(dim1=1, dim2=2).mean(dim=1)).tolist(), rel=1e-12
    )
    assert set(logger) == ({"energy", "stress"} if relaxes_cell else {"energy"})
    if relaxes_cell:
        torch.testing.assert_close(logger["stress"][0], initial["stress"])


@pytest.mark.parametrize("n_atoms", [5, 10])
def test_subcells_to_structures(n_atoms: int) -> None:
    """Subcells of random positions become fractional structures with 3x3 cells."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    frac_positions = torch.rand((n_atoms, 3), device=DEVICE, generator=generator)
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE) * n_atoms
    species = ["Cu" if idx % 2 == 0 else "O" for idx in range(n_atoms)]
    candidates = a2c.get_subcells_to_crystallize(
        frac_positions, species, d_frac=0.5, n_min=1, n_max=n_atoms
    )

    structures = a2c.subcells_to_structures(candidates, frac_positions, cell, species)

    assert len(structures) == len(candidates) > 0
    for pos, subcell, subcell_species in structures:
        assert pos.shape == (len(subcell_species), 3)
        assert subcell.shape == (3, 3)
        assert set(subcell_species) <= {"Cu", "O"}
        assert torch.all(pos >= 0.0)
        assert torch.all(pos <= 1.0)


def test_subcells_to_structures_scaling() -> None:
    """Positions are rescaled to the subcell bounds and the cell shrinks with them."""
    frac_positions = torch.tensor(
        [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]], device=DEVICE, dtype=DTYPE
    )
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE) * 10.0
    ids = torch.tensor([0, 1], device=DEVICE)
    lower = torch.zeros(3, device=DEVICE, dtype=DTYPE)
    upper = torch.full((3,), 0.25, device=DEVICE, dtype=DTYPE)

    ((subcell_pos, subcell, subcell_species),) = a2c.subcells_to_structures(
        [(ids, lower, upper)], frac_positions, cell, ["Cu", "Cu", "O"]
    )

    # (0.1 - 0) / 0.25 = 0.4 and (0.2 - 0) / 0.25 = 0.8
    expected_pos = torch.tensor([[0.4] * 3, [0.8] * 3], device=DEVICE, dtype=DTYPE)
    assert torch.allclose(subcell_pos, expected_pos)
    assert torch.allclose(subcell, torch.eye(3, device=DEVICE, dtype=DTYPE) * 2.5)
    assert subcell_species == ["Cu", "Cu"]


@pytest.mark.parametrize(
    ("restrict_to_compositions", "expected_counts"),
    [
        # unrestricted, the candidates are 7 Cu3O, 7 O2 and 1 CuO
        (["CuO"], {"CuO": 1}),
        (["Cu3O", "O2"], {"Cu3O": 7, "O2": 7}),
        (["Cu2O", "CuO2"], {}),
    ],
)
def test_get_subcells_with_composition_restrictions(
    restrict_to_compositions: list[str], expected_counts: dict[str, int]
) -> None:
    """Only candidate subcells with a requested composition are kept."""
    frac_positions = torch.tensor(
        [[0.1] * 3, [0.2] * 3, [0.3] * 3, [0.4] * 3, [0.6] * 3, [0.8] * 3],
        device=DEVICE,
        dtype=DTYPE,
    )
    species = ["Cu", "Cu", "Cu", "O", "O", "O"]

    candidates = a2c.get_subcells_to_crystallize(
        frac_positions,
        species,
        d_frac=0.5,
        n_min=1,
        n_max=6,
        restrict_to_compositions=restrict_to_compositions,
    )

    formulas = [
        Composition("".join(species[idx] for idx in ids.tolist())).reduced_formula
        for ids, _, _ in candidates
    ]
    assert Counter(formulas) == expected_counts


def test_get_subcells_to_crystallize_requires_elements_with_max_coeff() -> None:
    """max_coeff without elements fails fast."""
    with pytest.raises(ValueError, match="elements must be provided"):
        a2c.get_subcells_to_crystallize(
            torch.tensor([[0.1, 0.1, 0.1]], device=DEVICE, dtype=DTYPE),
            ["Cu"],
            max_coeff=2,
            elements=None,
        )
