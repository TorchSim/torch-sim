import itertools
import math
import traceback

import pytest
import torch
from ase.build import bulk
from ase.spacegroup import crystal

import torch_sim as ts
from tests.conftest import (
    DEVICE,
    DTYPE,
    MACE_WARNINGS,
    assert_same,
    ignore_import_warnings,
)
from torch_sim.elastic import (
    _equation_matrix,
    calculate_elastic_moduli,
    calculate_elastic_tensor,
    full_3x3_to_voigt_6_stress,
    get_bravais_type,
    get_cart_deformed_cell,
    get_elastic_coeffs,
    get_elastic_tensor_from_coeffs,
    get_elementary_deformations,
    get_strain,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.optimizers import OptimState
from torch_sim.typing import BravaisType
from torch_sim.units import UnitConversion


with ignore_import_warnings(*MACE_WARNINGS) as warning_marks:
    try:
        from mace.calculators.foundations_models import mace_mp

        from torch_sim.models.mace import MaceModel
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
        mace_import_error = traceback.format_exc()
    else:
        mace_import_error = None

pytestmark = warning_marks


def test_calculate_elastic_tensor_requires_full_pbc(
    benzene_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Elastic tensor calculation rejects systems that are not fully periodic."""
    with pytest.raises(ValueError, match="fully periodic"):
        calculate_elastic_tensor(benzene_sim_state, lj_model)


def test_calculate_elastic_tensor_of_a_batch(lj_model: LennardJonesModel) -> None:
    """A batch of plain states gives each system's tensor for its own Bravais type and
    reference pressure, and a float32 state with a float64 model a float32 tensor."""
    cases = [  # the second crystal is compressed, so its reference pressure counts
        (bulk("Ar", "fcc", a=5.26, cubic=True), BravaisType.CUBIC),
        (bulk("Ar", "fcc", a=5.0, cubic=True), BravaisType.TRICLINIC),
        (bulk("Ar", "hcp", a=3.8, c=6.2), BravaisType.HEXAGONAL),
    ]
    states = [ts.initialize_state(atoms, DEVICE, torch.float64) for atoms, _ in cases]
    bravais_types = [bravais_type for _, bravais_type in cases]
    batch = ts.concatenate_states(states)
    batch.seed(0)  # the deformed copies of a system don't share its random stream
    elastic_64 = calculate_elastic_tensor(batch, lj_model, bravais_type=bravais_types)
    with pytest.raises(ValueError, match="exceeds the limit 1 "):
        calculate_elastic_tensor(batch, lj_model, batching=ts.Batching(max_atoms=1))
    assert elastic_64.shape == (3, 6, 6)
    for system_idx, (state, bravais_type) in enumerate(
        zip(states, bravais_types, strict=True)
    ):
        single = calculate_elastic_tensor(state, lj_model, bravais_type=bravais_type)
        # an optimizer state gives the same tensor, its own stress is not used
        opt_state = ts.fire_init(state, lj_model)
        opt_state.stress = opt_state.stress + 1.0
        from_opt_state = calculate_elastic_tensor(
            opt_state, lj_model, bravais_type=bravais_type
        )
        # measured differences are 0, the tolerance allows for a different summation
        # order in the batched model call on entries up to 0.08 eV/A^3
        for tensor in (elastic_64[system_idx : system_idx + 1], from_opt_state):
            torch.testing.assert_close(tensor, single, rtol=0, atol=1e-12)
    assert elastic_64[0].abs().max() > 0.02
    assert (elastic_64[1] - elastic_64[0]).abs().max() > 0.01
    # the moduli of the batch are those of each tensor alone, bit for bit
    moduli = calculate_elastic_moduli(elastic_64)
    assert all(modulus.shape == (3,) for modulus in moduli)
    for system_idx in range(3):
        single_moduli = calculate_elastic_moduli(elastic_64[system_idx])
        for batched, single in zip(moduli, single_moduli, strict=True):
            assert single.shape == ()
            assert torch.equal(batched[system_idx], single)
    # numpy input runs the same operations on the same values
    np_moduli = calculate_elastic_moduli(elastic_64.cpu().numpy())
    for from_numpy, from_tensor in zip(np_moduli, moduli, strict=True):
        assert_same(from_numpy, from_tensor.cpu())
    with pytest.raises(ValueError, match=r"C must have shape \(\.\.\., 6, 6\)"):
        calculate_elastic_moduli(elastic_64[:, :3, :3])

    elastic_32 = calculate_elastic_tensor(
        batch.to(dtype=torch.float32), lj_model, bravais_type=bravais_types
    )
    assert elastic_32.dtype == torch.float32
    # float32 strains: 2.8e-8 max difference measured on entries up to 0.028 eV/A^3
    torch.testing.assert_close(elastic_32[0].double(), elastic_64[0], rtol=0, atol=1e-7)
    with pytest.raises(ValueError, match="rank"):
        calculate_elastic_tensor(
            batch.to(dtype=torch.float32),
            lj_model,
            bravais_type=bravais_types,
            max_strain_normal=1e-10,
        )
    with pytest.raises(ValueError, match="max_strain_shear"):
        calculate_elastic_tensor(batch, lj_model, max_strain_shear=0)
    with pytest.raises(ValueError, match="n_deform must be positive"):
        calculate_elastic_tensor(batch, lj_model, n_deform=0)
    with pytest.raises(ValueError, match="bravais_type must have 3 values, got 2"):
        calculate_elastic_tensor(batch, lj_model, bravais_type=bravais_types[:2])


@pytest.mark.parametrize(
    ("axis", "size", "expected_component"),
    [
        (0, 0.0, 0.0),
        (0, 0.05, 0.05),
        (1, 0.05, 0.05),
        (2, 0.05, 0.05),
        (3, 0.08, 0.04),
        (4, 0.08, 0.04),
        (5, 0.08, 0.04),
    ],
)
def test_get_strain_elementary_deformation(
    cu_sim_state: ts.SimState, axis: int, size: float, expected_component: float
) -> None:
    """A normal deformation gives its strain, a shear half of it, since (u + u^T) / 2."""
    deformed_state = get_cart_deformed_cell(cu_sim_state, axis=axis, size=size)
    strain = get_strain(deformed_state, cu_sim_state)
    expected = torch.zeros(6, device=DEVICE, dtype=DTYPE)
    expected[axis] = expected_component
    torch.testing.assert_close(strain, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    ("deformation", "expected"),
    [
        # hydrostatic expansion
        ([[1.03, 0, 0], [0, 1.03, 0], [0, 0, 1.03]], [0.03, 0.03, 0.03, 0, 0, 0]),
        # asymmetric displacement gradient, u[0, 1] = 0.03 != u[1, 0] = 0
        ([[1.02, 0.03, 0], [0, 1.01, 0], [0, 0, 1]], [0.02, 0.01, 0, 0, 0, 0.015]),
    ],
)
def test_get_strain_general_deformation(
    cu_sim_state: ts.SimState, deformation: list[list[float]], expected: list[float]
) -> None:
    """get_strain returns the symmetrized displacement gradient of a cell deformation."""
    deformation_tensor = torch.tensor(deformation, device=DEVICE, dtype=DTYPE)
    deformed_state = cu_sim_state.clone()
    deformed_state.cell = (cu_sim_state.row_vector_cell[0] @ deformation_tensor).mT[None]
    torch.testing.assert_close(
        get_strain(deformed_state, cu_sim_state),
        torch.tensor(expected, device=DEVICE, dtype=DTYPE),
        atol=1e-12,
        rtol=1e-12,
    )


def test_get_elementary_deformations_strain_consistency(
    cu_sim_state: ts.SimState,
) -> None:
    """Deformations of each triclinic axis give strains dominated by that axis."""
    max_strain_normal, max_strain_shear = 0.02, 0.05
    deformed_states = get_elementary_deformations(
        cu_sim_state,
        n_deform=3,
        max_strain_normal=max_strain_normal,
        max_strain_shear=max_strain_shear,
        bravais_type=BravaisType.TRICLINIC,
    )
    # n_deform=3 strains per axis, minus the zero strain, for all 6 axes
    strains_per_axis = 2
    assert len(deformed_states) == 6 * strains_per_axis

    for def_idx, deformed_state in enumerate(deformed_states):
        strain = get_strain(deformed_state, cu_sim_state)
        axis = def_idx // strains_per_axis
        assert torch.isclose(
            torch.abs(strain[axis]), torch.max(torch.abs(strain)), rtol=1e-10, atol=1e-12
        )
        # shear strain is half the deformation, as the strain tensor is symmetrized
        max_strain = max_strain_normal if axis < 3 else max_strain_shear / 2
        assert torch.abs(strain[axis]) <= max_strain + 1e-12


# Equation matrices of the hand-written stress-strain relations of torch-sim v0.7.0
# for the strains [1, 3, 9, 27, 81, 243], whose sums and doubles are all distinct
@pytest.mark.parametrize(
    ("bravais_type", "expected"),
    [
        (
            BravaisType.CUBIC,
            [[1, 12, 0], [3, 10, 0], [9, 4, 0], [0, 0, 54], [0, 0, 162], [0, 0, 486]],
        ),
        (
            BravaisType.TETRAGONAL,
            [
                [1, 3, 9, 486, 0, 0, 0],
                [3, 1, 9, -486, 0, 0, 0],
                [0, 0, 4, 0, 9, 0, 0],
                [0, 0, 0, 0, 0, 54, 0],
                [0, 0, 0, 0, 0, 162, 0],
                [0, 0, 0, -2, 0, 0, 486],
            ],
        ),
        (
            BravaisType.ORTHORHOMBIC,
            [
                [1, 3, 9, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 3, 9, 0, 0, 0, 0],
                [0, 0, 1, 0, 3, 9, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 54, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 162, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 486],
            ],
        ),
        (
            BravaisType.TRIGONAL,
            [
                [1, 3, 9, 54, 162, 0, 0],
                [3, 1, 9, -54, -162, 0, 0],
                [0, 0, 4, 0, 0, 9, 0],
                [0, 0, 0, -2, -486, 0, 54],
                [0, 0, 0, 486, -2, 0, 162],
                [243, -243, 0, 162, -54, 0, 0],
            ],
        ),
        (
            BravaisType.HEXAGONAL,
            [
                [1, 3, 9, 0, 0],
                [3, 1, 9, 0, 0],
                [0, 0, 4, 9, 0],
                [0, 0, 0, 0, 54],
                [0, 0, 0, 0, 162],
                [243, -243, 0, 0, 0],
            ],
        ),
        (
            BravaisType.MONOCLINIC,
            [
                [1, 3, 9, 162, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 3, 9, 162, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 3, 0, 9, 162, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 54, 486, 0, 0],
                [0, 0, 0, 1, 0, 0, 3, 0, 9, 0, 0, 162, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 54, 0, 486],
            ],
        ),
        (
            BravaisType.TRICLINIC,
            [
                [1, 3, 9, 54, 162, 486, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 3, 9, 54, 162, 486, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 9, 54, 162, 486, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 9, 0, 0, 54, 162, 486, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 9, 0, 0, 54, 0, 162, 486, 0],
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 9, 0, 0, 54, 0, 162, 486],
            ],
        ),
    ],
)
def test_equation_matrices(bravais_type: BravaisType, expected: list[list[int]]) -> None:
    """Each crystal system's equation matrix matches the hand-written one."""
    strains = torch.tensor([1, 3, 9, 27, 81, 243], device=DEVICE, dtype=torch.float64)
    expected_matrix = torch.tensor(expected, device=DEVICE, dtype=torch.float64)
    # integer strains give exact integer entries
    actual = _equation_matrix(strains, bravais_type)
    torch.testing.assert_close(actual, expected_matrix, rtol=0, atol=0)
    batch = torch.stack([strains, torch.zeros_like(strains), -strains])
    expected_batch = torch.stack(
        [expected_matrix, torch.zeros_like(expected_matrix), -expected_matrix]
    )
    assert torch.equal(_equation_matrix(batch, bravais_type), expected_batch)


@pytest.mark.parametrize("bravais_type", list(BravaisType))
def test_get_elastic_coeffs_pressure_correction(
    cu_sim_state: ts.SimState, bravais_type: BravaisType
) -> None:
    """Test that the pressure correction is applied to the right elastic constants."""
    pressure = torch.tensor(1.0, device=DEVICE, dtype=DTYPE, requires_grad=True)
    deformed_states = get_elementary_deformations(cu_sim_state, bravais_type=bravais_type)
    stresses = torch.zeros((len(deformed_states), 6), device=DEVICE, dtype=DTYPE)

    Cij, (Bij, *_) = get_elastic_coeffs(
        cu_sim_state, deformed_states, stresses, pressure, bravais_type
    )
    correction = get_elastic_tensor_from_coeffs(Cij - Bij, bravais_type)

    # C11 = B11 + p, C12 = B12 - p and C44 = B44 + p for every direction, and the
    # constants that couple a shear to another component are unchanged
    expected_correction = torch.zeros((6, 6), device=DEVICE, dtype=DTYPE)
    expected_correction[:3, :3] = -pressure
    expected_correction.diagonal().fill_(pressure)

    # Subtracting the fitted coefficients can cost a few ulps of the unit pressure.
    torch.testing.assert_close(
        correction, expected_correction, rtol=0, atol=8 * torch.finfo(DTYPE).eps
    )
    assert torch.autograd.grad(correction.trace(), pressure)[0].item() == 6


@pytest.mark.parametrize("strains", [[0.005, 0.01], [-0.01, -0.005]])
def test_get_elastic_coeffs_one_sided_strains_under_pressure(
    lj_model: LennardJonesModel, strains: list[float]
) -> None:
    """One-sided strains of a pre-stressed crystal give the same Cij as symmetric ones."""
    compressed = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=0.96 * 5.2764, cubic=True), DEVICE, DTYPE
    )
    pressure = -torch.trace(lj_model(compressed)["stress"][0]) / 3
    assert pressure * UnitConversion.eV_per_Ang3_to_GPa > 0.5  # strongly pre-stressed

    def fit(sizes: list[float]) -> torch.Tensor:
        cells = [
            get_cart_deformed_cell(compressed, axis=axis, size=size)
            for axis in (0, 3)
            for size in sizes
        ]
        stresses = torch.stack(
            [full_3x3_to_voigt_6_stress(lj_model(cell)["stress"][0]) for cell in cells]
        )
        return get_elastic_coeffs(
            compressed, cells, stresses, pressure, BravaisType.CUBIC
        )[0]

    symmetric = fit([-0.01, -0.005, 0.005, 0.01])
    # one-sided fits differ from the central one by O(strain) anharmonicity, ~5% here;
    # the wrong ambient-pressure sign made C11 and C12 off by ~1400%
    torch.testing.assert_close(fit(strains), symmetric, rtol=0.1, atol=0)


@pytest.fixture
def mace_model() -> ModelInterface:
    """Create a MACE model fixture, skipping the tests that use it without MACE."""
    if mace_import_error is not None:
        pytest.skip(f"MACE not installed: {mace_import_error}")
    mace_model = mace_mp(model="medium", default_dtype="float64", return_raw_model=True)
    return MaceModel(
        model=mace_model,
        device=DEVICE,
        dtype=torch.float64,
        compute_forces=True,
        compute_stress=True,
    )


def _relax(state: ts.SimState, model: ModelInterface) -> OptimState:
    """Relax positions and cell to max force < 1e-5 eV/Å and |P| < 0.01 GPa."""
    state = ts.fire_init(
        state=state, model=model, scalar_pressure=0.0, cell_filter=ts.CellFilter.frechet
    )
    for _ in range(300):
        pressure = (
            -torch.trace(state.stress.squeeze()) / 3 * UnitConversion.eV_per_Ang3_to_GPa
        )
        if torch.max(torch.abs(state.forces.squeeze())) < 1e-5 and abs(pressure) < 1e-2:
            break
        state = ts.fire_step(state=state, model=model)
    return state


@pytest.fixture
def sb_hexagonal_sim_state() -> ts.SimState:
    """R-3m antimony in the hexagonal setting."""
    atoms = crystal(
        "Sb", [(0, 0, 0.2336)], spacegroup=166, cellpar=[4.31, 4.31, 11.27, 90, 90, 120]
    )
    return ts.io.atoms_to_state(atoms, DEVICE, DTYPE)


@pytest.mark.parametrize(
    ("sim_state_name", "expected_bravais_type", "atol"),
    [
        ("cu_sim_state", BravaisType.CUBIC, 2e-1),
        ("mg_sim_state", BravaisType.HEXAGONAL, 5e-1),
        ("sb_sim_state", BravaisType.TRIGONAL, 5e-1),
        ("sb_hexagonal_sim_state", BravaisType.TRIGONAL, 5e-1),
        ("tio2_sim_state", BravaisType.TETRAGONAL, 5e-1),
        ("ga_sim_state", BravaisType.ORTHORHOMBIC, 5e-1),
        ("niti_sim_state", BravaisType.MONOCLINIC, 5e-1),
    ],
)
def test_elastic_tensor_symmetries(
    sim_state_name: str,
    mace_model: ModelInterface,
    expected_bravais_type: BravaisType,
    atol: float,
    request: pytest.FixtureRequest,
) -> None:
    """Symmetry-reduced and triclinic elastic tensors agree for each crystal system."""
    state = request.getfixturevalue(sim_state_name)
    assert get_bravais_type(state) == expected_bravais_type, "unrelaxed"
    state = _relax(state, mace_model)
    assert get_bravais_type(state) == expected_bravais_type, "relaxed"

    C_symmetric, C_triclinic = (
        calculate_elastic_tensor(state=state, model=mace_model, bravais_type=bravais)[0]
        * UnitConversion.eV_per_Ang3_to_GPa
        for bravais in (expected_bravais_type, BravaisType.TRICLINIC)
    )
    assert torch.allclose(C_symmetric, C_triclinic, atol=atol), (
        f"Elastic tensor mismatch for {expected_bravais_type} structure:\n"
        f"Difference matrix:\n{C_symmetric - C_triclinic}"
    )


@pytest.mark.parametrize(
    ("sim_state_name", "free_axis", "bravais_type"),
    [
        ("cu_sim_state", None, BravaisType.CUBIC),
        ("mg_sim_state", 2, BravaisType.HEXAGONAL),
        ("tio2_sim_state", 2, BravaisType.TETRAGONAL),
        ("ga_sim_state", None, BravaisType.ORTHORHOMBIC),
        ("niti_sim_state", 1, BravaisType.MONOCLINIC),
    ],
)
def test_bravais_type_of_rotated_crystals(
    sim_state_name: str,
    free_axis: int | None,
    bravais_type: BravaisType,
    request: pytest.FixtureRequest,
) -> None:
    """Elastic tensors have the form of their crystal system only along x, y, z.

    Rotating about the unique axis keeps the form, as do quarter turns of cubic and
    orthorhombic crystals, which swap axes. Other rotations need a full tensor.
    """
    state = request.getfixturevalue(sim_state_name)
    assert get_bravais_type(state) == bravais_type
    for axis, angle in itertools.product(range(3), (0.5, math.pi / 2)):
        generator = torch.zeros(3, 3, dtype=state.dtype, device=state.device)
        row, col = (axis + 1) % 3, (axis + 2) % 3
        generator[row, col], generator[col, row] = -angle, angle
        rotation = torch.matrix_exp(generator)
        rotated = state.clone()
        rotated.cell = rotation @ rotated.cell
        rotated.positions = rotated.positions @ rotation.mT
        swaps_axes = free_axis is None and angle == math.pi / 2
        keeps_form = axis == free_axis or swaps_axes
        expected = bravais_type if keeps_form else BravaisType.TRICLINIC
        assert get_bravais_type(rotated) == expected


def test_copper_elastic_properties(
    mace_model: ModelInterface, cu_sim_state: ts.SimState
) -> None:
    """Test calculation of elastic properties for copper."""
    # The primitive cell's 3-fold axis isn't along z
    primitive = ts.io.atoms_to_state(bulk("Cu", "fcc", a=3.58), DEVICE, DTYPE)
    assert get_bravais_type(primitive) == BravaisType.TRICLINIC

    state = _relax(cu_sim_state, mace_model)
    elastic_tensors = (
        calculate_elastic_tensor(
            state=state, model=mace_model, bravais_type=get_bravais_type(state)
        )
        * UnitConversion.eV_per_Ang3_to_GPa
    )
    elastic_tensor = elastic_tensors[0]
    moduli = calculate_elastic_moduli(elastic_tensors)
    assert all(modulus.shape == (state.n_systems,) for modulus in moduli)
    bulk_modulus, shear_modulus = moduli.bulk[0].item(), moduli.shear[0].item()
    # array input gives the same moduli, up to float64 differences between devices
    np_moduli = calculate_elastic_moduli(elastic_tensors.cpu().numpy())
    torch.testing.assert_close(
        torch.stack(tuple(np_moduli)),
        torch.stack(tuple(moduli)).cpu(),
        rtol=1e-12,
        atol=0,
    )
    # a single tensor gives 0-d moduli
    single = calculate_elastic_moduli(elastic_tensor)
    torch.testing.assert_close(single.bulk, moduli.bulk[0], rtol=1e-12, atol=0)

    expected_elastic_tensor = torch.tensor(
        [
            [171.2151, 130.5025, 130.5025, 0, 0, 0],
            [130.5025, 171.2151, 130.5025, 0, 0, 0],
            [130.5025, 130.5025, 171.2151, 0, 0, 0],
            [0, 0, 0, 70.8029, 0, 0],
            [0, 0, 0, 0, 70.8029, 0],
            [0, 0, 0, 0, 0, 70.8029],
        ],
        device=state.device,
        dtype=state.dtype,
    )
    expected_bulk_modulus, expected_shear_modulus = 144.12, 43.11
    assert torch.allclose(elastic_tensor, expected_elastic_tensor, rtol=1e-2)
    assert abs(bulk_modulus - expected_bulk_modulus) < 1e-2 * expected_bulk_modulus
    assert abs(shear_modulus - expected_shear_modulus) < 1e-2 * expected_shear_modulus
