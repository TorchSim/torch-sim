# ruff: noqa: PT011
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.geometry import wrap_positions as ase_wrap_positions
from ase.neighborlist import neighbor_list
from torch.overrides import TorchFunctionMode

import torch_sim as ts
import torch_sim.transforms as tst
from tests.conftest import DEVICE, DTYPE
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.units import MetalUnits


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        (torch.tensor(2.0), torch.tensor(0.5)),
        (torch.tensor([2.0]), torch.tensor(0.5)),
        (torch.tensor([2.0, 4.0]), torch.tensor([0.5, 0.25])),
        (
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[-2.0, 1.0], [1.5, -0.5]]),
        ),
    ],
    ids=["scalar", "single_element", "vector", "matrix"],
)
def test_inverse_box(box: torch.Tensor, expected: torch.Tensor) -> None:
    """Scalars and vectors are inverted element-wise, matrices by matrix inverse."""
    assert torch.allclose(tst.inverse_box(box), expected)


def test_inverse_box_invalid() -> None:
    """Inverting a 3D tensor raises a ValueError."""
    with pytest.raises(ValueError):
        tst.inverse_box(torch.ones(2, 2, 2))


@pytest.mark.parametrize(
    "pbc", [*list(itertools.product([False, True], repeat=3)), True, False]
)
@pytest.mark.parametrize("pretty_translation", [True, False])
@pytest.mark.parametrize("center", [(0.5, 0.5, 0.5), (0.0, 0.25, 0.9)])
def test_wrap_positions_matches_ase(
    *,
    pbc: bool | list[bool],
    pretty_translation: bool,
    center: tuple[float, float, float],
) -> None:
    torch.manual_seed(42)
    positions = torch.randn(10, 3)
    cell = torch.eye(3) + 0.1 * torch.randn(3, 3)
    torch_result = tst.wrap_positions(
        positions, cell, pbc=pbc, center=center, pretty_translation=pretty_translation
    )
    ase_result = ase_wrap_positions(
        positions.numpy(),
        cell.numpy(),
        pbc=pbc,
        center=center,
        pretty_translation=pretty_translation,
    )

    np.testing.assert_allclose(torch_result.numpy(), ase_result, rtol=1e-6, atol=1e-6)


def test_wrap_positions_basic() -> None:
    """Open axes keep their coordinates, also without a lattice vector."""
    pos = torch.tensor([[-0.1, 1.01, -0.5]], dtype=torch.float64)
    expected = torch.tensor([[0.9, 0.01, -0.5]], dtype=torch.float64)
    for height in (4.0, 0.0):
        cell = torch.diag(torch.tensor([1.0, 1.0, height], dtype=torch.float64))
        wrapped = tst.wrap_positions(pos, cell, pbc=[True, True, False])
        torch.testing.assert_close(wrapped, expected, rtol=1e-6, atol=1e-6)


def test_translate_pretty() -> None:
    coords = torch.tensor([[0.1, 1.2, -0.3], [0.7, 0.8, 0.9]])
    translated = tst.translate_pretty(coords, [True, True, True])
    # differences between coordinates are preserved and coordinates are in [0, 1)
    orig_diff = (coords[1] - coords[0]) % 1.0
    new_diff = (translated[1] - translated[0]) % 1.0
    torch.testing.assert_close(orig_diff, new_diff, rtol=1e-6, atol=1e-6)
    assert torch.all((translated >= 0) & (translated < 1))


def test_pbc_wrap_batched_triclinic() -> None:
    """Batched wrapping of triclinic cells matches wrapping each system on its own."""
    # pbc_wrap_batched takes column-vector cells, wrap_positions row-vector ones
    cell = torch.tensor(
        [
            [[2.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.3, 2.0]],
            [[2.0, 0.0, 0.5], [0.3, 2.0, 0.0], [0.0, 0.0, 2.0]],
        ],
        dtype=torch.float64,
        device=DEVICE,
    )
    positions = torch.tensor(
        [[2.5, 2.5, 2.5], [2.7, 2.7, 2.7]], dtype=torch.float64, device=DEVICE
    )
    wrapped = tst.pbc_wrap_batched(
        positions,
        cell=cell,
        system_idx=torch.tensor([0, 1], device=DEVICE),
        pbc=torch.ones(len(cell), 3, dtype=torch.bool, device=DEVICE),
    )
    for idx in range(2):
        expected = tst.wrap_positions(positions[idx : idx + 1], cell[idx].T)
        assert torch.allclose(wrapped[idx : idx + 1], expected, atol=1e-6)


def test_pbc_wrap_batched_edge_case() -> None:
    """Atoms on the +x and +y cell faces wrap to 0, not to the cell length."""
    cell = torch.stack([torch.eye(3, device=DEVICE) * 2.0] * 2)
    positions = torch.tensor([[2.0, 1.0, 0.5], [1.0, 2.0, 0.5]], device=DEVICE)
    wrapped = tst.pbc_wrap_batched(
        positions,
        cell=cell,
        system_idx=torch.tensor([0, 1], device=DEVICE),
        pbc=torch.ones(len(cell), 3, dtype=torch.bool, device=DEVICE),
    )
    expected = torch.tensor([[0.0, 1.0, 0.5], [1.0, 0.0, 0.5]], device=DEVICE)
    assert torch.allclose(wrapped, expected)


def test_pbc_wrap_batched_invalid_inputs() -> None:
    """pbc_wrap_batched rejects bad dtypes, dims, cell counts and pbc shapes."""
    positions = torch.ones(4, 3, device=DEVICE)
    cell = torch.stack([torch.eye(3, device=DEVICE)] * 2)
    system_idx = torch.tensor([0, 0, 1, 1], device=DEVICE)
    pbc = torch.ones(2, 3, dtype=torch.bool, device=DEVICE)

    with pytest.raises(TypeError, match="floating point"):
        tst.pbc_wrap_batched(positions.long(), cell, system_idx, pbc)
    with pytest.raises(ValueError, match="dimensionality"):
        tst.pbc_wrap_batched(torch.ones(4, 2, device=DEVICE), cell, system_idx, pbc)
    with pytest.raises(ValueError, match="number of cells"):  # 3 cells for 2 systems
        tst.pbc_wrap_batched(positions, torch.cat([cell, cell[:1]]), system_idx, pbc)

    # pbc must have one row per system: shared, flattened and short rows are rejected
    for bad_pbc in (pbc[0], pbc.reshape(-1), pbc[:1]):
        with pytest.raises(ValueError, match=r"pbc must have shape \(2, 3\)"):
            tst.pbc_wrap_batched(positions, cell, system_idx, bad_pbc)


def test_pbc_wrap_batched_multi_atom(si_double_sim_state: ts.SimState) -> None:
    """Atoms moved out of their cubic cells in +x and -y wrap back inside."""
    state = si_double_sim_state
    test_positions = state.positions.clone()
    test_positions[state.system_idx == 0, 0] += state.cell[0, 0, 0].item()
    test_positions[state.system_idx == 1, 1] -= state.cell[0, 1, 1].item()
    wrapped = tst.pbc_wrap_batched(
        test_positions, cell=state.cell, system_idx=state.system_idx, pbc=state.pbc
    )
    for sys_idx in range(2):
        sys_wrapped = wrapped[state.system_idx == sys_idx]
        assert torch.all(sys_wrapped >= 0)
        assert torch.all(sys_wrapped < state.cell[sys_idx].diagonal())


def test_pbc_wrap_batched_preserves_relative_positions(
    si_double_sim_state: ts.SimState,
) -> None:
    """Test that relative positions within each system are preserved after wrapping."""
    state = si_double_sim_state
    original_positions = state.positions.clone()
    # Move all atoms outside the cell, but maintain their relative positions
    test_positions = original_positions + torch.tensor([10.0, 15.0, 20.0], device=DEVICE)
    wrapped = tst.pbc_wrap_batched(
        test_positions, cell=state.cell, system_idx=state.system_idx, pbc=state.pbc
    )

    for sys_idx in range(2):
        system_indices = torch.where(state.system_idx == sys_idx)[0]
        idx_i, idx_j = system_indices[
            torch.triu_indices(len(system_indices), len(system_indices), offset=1)
        ]
        cell_diag = state.cell[sys_idx].diag()
        orig_vec = (original_positions[idx_j] - original_positions[idx_i]) % cell_diag
        wrapped_vec = (wrapped[idx_j] - wrapped[idx_i]) % cell_diag
        assert len(idx_i) > 0
        assert torch.allclose(orig_vec, wrapped_vec, atol=1e-6)


def test_pbc_wrap_batched_and_get_lattice_shifts() -> None:
    """Test that wrapping returns correct positions and integer lattice shifts."""
    cell1 = torch.tensor(
        [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        dtype=torch.float64,
        device=DEVICE,
    )
    cell2 = torch.tensor(
        [[2.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.3, 2.0]],
        dtype=torch.float64,
        device=DEVICE,
    )
    cell = torch.stack([cell1, cell2])
    pbc = torch.tensor([[True, True, True], [True, True, True]], device=DEVICE)
    positions = torch.tensor(
        [[4.0, -1.0, 7.5], [3.0, 2.5, 4.5]],
        dtype=torch.float64,
        device=DEVICE,
    )
    system_idx = torch.tensor([0, 1], device=DEVICE)
    wrapped, shifts = tst.pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell, system_idx, pbc
    )
    assert wrapped.shape == positions.shape
    assert shifts.shape == positions.shape
    reconstructed = wrapped + (shifts.unsqueeze(-1) * cell[system_idx]).sum(dim=1)
    torch.testing.assert_close(reconstructed, positions, atol=1e-10, rtol=0.0)
    assert (shifts[0] != 0).any(), "expected non-zero shifts for displaced atom"


def test_pbc_wrap_batched_and_get_lattice_shifts_singular_cell() -> None:
    """Singular cells and non-periodic systems are left unchanged."""
    cell = torch.zeros(1, 3, 3, dtype=torch.float64, device=DEVICE)
    pbc = torch.tensor([[True, True, True]], device=DEVICE)
    positions = torch.tensor([[5.0, 5.0, 5.0]], dtype=torch.float64, device=DEVICE)
    system_idx = torch.tensor([0], device=DEVICE)
    wrapped, shifts = tst.pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell, system_idx, pbc
    )
    torch.testing.assert_close(wrapped, positions)
    assert (shifts == 0).all()


def test_pbc_wrap_batched_and_get_lattice_shifts_non_periodic() -> None:
    """Non-periodic axes should not be wrapped."""
    cell = torch.eye(3, dtype=torch.float64, device=DEVICE).unsqueeze(0) * 2.0
    pbc = torch.tensor([[True, False, True]], device=DEVICE)
    positions = torch.tensor([[3.0, 5.0, 5.0]], dtype=torch.float64, device=DEVICE)
    system_idx = torch.tensor([0], device=DEVICE)
    wrapped, shifts = tst.pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell, system_idx, pbc
    )
    assert wrapped[0, 0] == 1.0, "periodic x should wrap 3.0 -> 1.0 in cell=2"
    assert wrapped[0, 1] == 5.0, "non-periodic y should stay at 5.0"
    assert wrapped[0, 2] == 1.0, "periodic z should wrap 5.0 -> 1.0 in cell=2"
    assert shifts[0, 0] == 1, "x shift should be 1 (floor(3.0/2.0))"
    assert shifts[0, 1] == 0, "non-periodic y shift should be 0"
    assert shifts[0, 2] == 2, "z shift should be 2 (floor(5.0/2.0))"


@pytest.mark.parametrize("n_pairs", [0, 1, 40])
def test_build_csr_neighbor_list(n_pairs: int) -> None:
    """CSR inputs group pairs by central atom in stable order with matching offsets."""
    n_atoms = 6
    generator = torch.Generator().manual_seed(0)
    mapping = torch.randint(n_atoms, (2, n_pairs), generator=generator)
    shifts = torch.randint(-1, 2, (n_pairs, 3), generator=generator)
    csr_mapping, neighbor_ptr, csr_shifts = tst.build_csr_neighbor_list(
        mapping, shifts, n_atoms
    )
    assert (csr_mapping.dtype, neighbor_ptr.dtype, csr_shifts.dtype) == (torch.int32,) * 3
    assert csr_mapping.shape == (2, n_pairs)
    assert neighbor_ptr.tolist() == [
        0,
        *torch.bincount(mapping[0], minlength=n_atoms).cumsum(0).tolist(),
    ]
    # each atom's pairs appear in their original relative order
    for atom in range(n_atoms):
        orig = mapping[0] == atom
        start, stop = neighbor_ptr[atom].item(), neighbor_ptr[atom + 1].item()
        assert torch.equal(csr_mapping[1, start:stop].long(), mapping[1, orig])
        assert torch.equal(csr_shifts[start:stop].long(), shifts[orig])


@pytest.mark.parametrize(
    ("x", "mask", "placeholder"),
    [
        ([1.0, 2.0, -1.0], [True, True, False], 0.0),
        ([1.0, 2.0, -1.0], [True, False, False], -999.0),
        ([1.0, 2.0, 3.0], [False, False, False], 0.0),
        ([1.0, 2.0, 3.0], [True, True, True], 0.0),
    ],
    ids=["basic", "custom_placeholder", "all_masked", "none_masked"],
)
def test_safe_mask(x: list[float], mask: list[bool], placeholder: float) -> None:
    """safe_mask applies fn where mask is True and fills placeholder elsewhere."""
    x_t, mask_t = torch.tensor(x), torch.tensor(mask)
    result = tst.safe_mask(mask_t, torch.log, x_t, placeholder=placeholder)
    expected = torch.where(mask_t, torch.log(x_t), torch.tensor(placeholder))
    torch.testing.assert_close(result, expected)


def test_safe_mask_shape_mismatch() -> None:
    """safe_mask raises a RuntimeError when input and mask shapes differ."""
    with pytest.raises(RuntimeError):
        tst.safe_mask(torch.tensor([True, False]), torch.log, torch.tensor([1.0, 2, 3]))


@pytest.mark.parametrize(
    ("values", "dtype", "expected"),
    [
        ([1.0, 2.0, 3.0], torch.float32, 6.0),
        ([1.0, 2.0, 3.0], torch.float64, 6.0),
        ([1, 2, 3], torch.int32, 6),
        ([1 + 1j, 2 + 2j], torch.complex64, 3 + 3j),
        ([], torch.float32, 0.0),
    ],
)
def test_high_precision_sum_keeps_dtype(
    values: list[complex], dtype: torch.dtype, expected: complex
) -> None:
    """high_precision_sum sums exactly and returns the input dtype."""
    result = tst.high_precision_sum(torch.tensor(values, dtype=dtype))
    assert result.dtype == dtype
    assert result == torch.tensor(expected, dtype=dtype)


@pytest.mark.parametrize(
    ("x", "dim", "keepdim", "expected"),
    [
        (torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 0, False, torch.tensor([4.0, 6.0])),
        (torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 0, True, torch.tensor([[4.0, 6.0]])),
        (torch.ones(2, 3, 4), (0, 2), False, torch.tensor([8.0, 8.0, 8.0])),
    ],
)
def test_high_precision_sum_dims(
    x: torch.Tensor, dim: int | tuple[int, ...], *, keepdim: bool, expected: torch.Tensor
) -> None:
    """high_precision_sum reduces the given dims, optionally keeping them."""
    result = tst.high_precision_sum(x, dim=dim, keepdim=keepdim)
    assert result.shape == expected.shape
    torch.testing.assert_close(result, expected)


def test_high_precision_sum_numerical_stability() -> None:
    """Small numbers summed with large ones match the float32 rounded result."""
    x = torch.tensor([1e-8, 1e8, 1e-8], dtype=torch.float32)
    result = tst.high_precision_sum(x)
    expected = torch.tensor(1e8 + 2e-8, dtype=torch.float32)
    torch.testing.assert_close(result, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    ("fn", "kwargs", "mid_bound"),
    [(torch.ones_like, {}, 1.0), (lambda dr, scale: scale * dr, {"scale": 2.0}, 3.0)],
    ids=["constant", "with_parameters"],
)
def test_multiplicative_isotropic_cutoff(
    fn: Callable[..., torch.Tensor], kwargs: dict[str, float], mid_bound: float
) -> None:
    """The wrapped fn is unchanged before onset, damped between, zero after cutoff."""
    cutoff_fn = tst.multiplicative_isotropic_cutoff(fn, r_onset=1.0, r_cutoff=2.0)
    result = cutoff_fn(torch.tensor([0.5, 1.5, 2.5]), **kwargs)
    torch.testing.assert_close(result[0], torch.tensor(1.0))
    assert 0.0 < result[1] < mid_bound
    torch.testing.assert_close(result[2], torch.tensor(0.0))

    # radii that float32 rounds keep the precision of float64 distances
    onset, cutoff, dr = 1.7, 2.3, torch.tensor([2.0], dtype=torch.float64)
    cutoff_fn = tst.multiplicative_isotropic_cutoff(torch.ones_like, onset, cutoff)
    numerator = (cutoff**2 - 4) ** 2 * (cutoff**2 + 8 - 3 * onset**2)
    expected = dr.new_tensor([numerator / (cutoff**2 - onset**2) ** 3])
    torch.testing.assert_close(cutoff_fn(dr), expected, rtol=1e-14, atol=0)


def test_multiplicative_isotropic_cutoff_continuity() -> None:
    """Test that the cutoff function is continuous at boundaries."""
    r_onset, r_cutoff = 1.0, 2.0
    cutoff_fn = tst.multiplicative_isotropic_cutoff(lambda dr: dr, r_onset, r_cutoff)
    for boundary in (r_onset, r_cutoff):
        torch.testing.assert_close(
            cutoff_fn(torch.tensor([boundary - 1e-5])),
            cutoff_fn(torch.tensor([boundary + 1e-5])),
            rtol=1e-4,
            atol=1e-5,
        )


def test_multiplicative_isotropic_cutoff_batch() -> None:
    """Test that the cutoff wrapper works with batched inputs."""
    cutoff_fn = tst.multiplicative_isotropic_cutoff(torch.ones_like, 1.0, 2.0)
    result = cutoff_fn(torch.rand(5, 5) * 3.0)
    assert result.shape == (5, 5)
    assert (result <= 1.0).all()
    assert (result >= 0.0).all()


def test_multiplicative_isotropic_cutoff_gradient() -> None:
    """Gradients through the cutoff are finite at the onset, inside and at cutoff."""
    cutoff_fn = tst.multiplicative_isotropic_cutoff(torch.square, 1.0, 2.0)
    points = torch.tensor([1.0, 1.5, 2.0], requires_grad=True)
    grads = torch.autograd.grad(cutoff_fn(points).sum(), points)[0]
    assert grads.isfinite().all()


@pytest.mark.parametrize(
    ("pos", "cell", "expected"),
    [
        (
            [[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[0.25, 0.25, 0.25], [0.5, 0.0, 0.0]],
        ),
        (
            [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
            [[2.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            [[0.5, 0.25, 0.5], [0.0, 0.0, 0.0]],
        ),
    ],
)
def test_get_fractional_coordinates(
    pos: list[list[float]], cell: list[list[float]], expected: list[list[float]]
) -> None:
    """get_fractional_coordinates handles cubic and non-orthogonal cells."""
    frac = tst.get_fractional_coordinates(torch.tensor(pos), torch.tensor(cell))
    torch.testing.assert_close(frac, torch.tensor(expected))


def test_get_fractional_coordinates_batched() -> None:
    """A (1, 3, 3) cell acts like a (3, 3) one, several cells raise."""
    positions = torch.tensor(
        [[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]], device=DEVICE, dtype=DTYPE
    )
    cell_2d = torch.eye(3, device=DEVICE, dtype=DTYPE) * 4.0
    frac_batched = tst.get_fractional_coordinates(positions, cell_2d.unsqueeze(0))
    frac_2d = tst.get_fractional_coordinates(positions, cell_2d)
    assert torch.allclose(frac_batched, frac_2d)
    with pytest.raises(NotImplementedError, match="Multiple system cell tensors"):
        tst.get_fractional_coordinates(positions, torch.stack([cell_2d, cell_2d * 1.25]))


@pytest.mark.parametrize(
    ("dr", "cell", "pbc", "expected"),
    [
        (
            [[1.5, 1.5, 1.5], [-1.5, -1.5, -1.5]],
            torch.eye(3, dtype=DTYPE) * 3.0,
            False,
            [[1.5, 1.5, 1.5], [-1.5, -1.5, -1.5]],
        ),
        (
            [[1.5, 1.5, 1.5], [-1.5, -1.5, -1.5]],
            torch.eye(3, dtype=DTYPE) * 3.0,
            True,
            [[1.5, 1.5, 1.5], [-1.5, -1.5, -1.5]],
        ),
        (
            [[2.2, 0.0, 0.0], [0.0, 2.2, 0.0], [0.0, 0.0, 2.2]],
            torch.eye(3, dtype=DTYPE) * 2.0,
            True,
            [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        ),
        (
            [[2.2, 0.0, 0.0], [0.0, 2.2, 0.0], [0.0, 0.0, 2.2]],
            torch.eye(3, dtype=DTYPE) * 2.0,
            torch.tensor([True, False, True], dtype=torch.bool),
            [[0.2, 0.0, 0.0], [0.0, 2.2, 0.0], [0.0, 0.0, 0.2]],
        ),
        (  # skewed cell where rounding fractional coordinates misses the image
            [[0.931, 0.049, 0.0]],
            torch.tensor(
                [[1.0, 0.9, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE
            ),
            torch.tensor([True, True, False], dtype=torch.bool),
            [[0.031, -0.051, 0.0]],
        ),
        (  # so skewed that the shortest image isn't next to the rounded one
            [[-3.4, -0.6, 0.0]],
            torch.tensor([[1.0, 3.0, 0], [0, 1.0, 0], [0, 0, 1.0]], dtype=DTYPE),
            True,
            [[-0.4, 0.4, 0.0]],
        ),
        (  # a tilted open axis must not count toward the images along x
            [[0.0, 0.0, 15.0], [2.0, 0.0, -15.0]],
            torch.tensor(
                [[3.0, 0.0, 1.2], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], dtype=DTYPE
            ),
            torch.tensor([True, False, False], dtype=torch.bool),
            [[0.0, 0.0, 15.0], [-1.0, 0.0, -15.0]],
        ),
        (  # as ASE builds slabs
            [[2.2, 0.0, 15.0]],
            torch.diag(torch.tensor([2.0, 2.0, 0.0], dtype=DTYPE)),
            torch.tensor([True, True, False], dtype=torch.bool),
            [[0.2, 0.0, 15.0]],
        ),
    ],
)
def test_minimum_image_displacement(
    *,
    dr: list[list[float]],
    cell: torch.Tensor,
    pbc: bool | torch.Tensor,
    expected: list[list[float]],
) -> None:
    """minimum_image_displacement with and without (mixed) PBC and skewed cells."""
    dr_tensor = torch.tensor(dr, dtype=DTYPE)
    cell = torch.as_tensor(cell, dtype=DTYPE)
    # flags may have the shape they have in the state of a single system
    for flags in (pbc, torch.as_tensor(pbc).expand(1, 3)):
        result = tst.minimum_image_displacement(dr=dr_tensor, cell=cell, pbc=flags)
        torch.testing.assert_close(result, torch.tensor(expected, dtype=DTYPE))


@pytest.mark.parametrize("periodic", [False, True])
def test_minimum_image_displacement_batched(*, periodic: bool) -> None:
    """Different boxes, half-box ties and pair dimensions follow the single-cell MIC."""
    cells = torch.stack([torch.eye(3) * side for side in (3, 4, 2)]).double()
    cells[2, 0, 1] = 7  # the same lattice as 1, but not reduced
    dr = cells.new_tensor(
        [
            [[1.5, 1.5, 1.5], [-1.5, -1.5, -1.5]],
            [[3.2, 0, 0], [0, 2.5, 0]],
            [[0, 0, 2.2], [1.47, 0.98, 0]],
        ]
    )
    result = tst.minimum_image_displacement_batched(
        dr, cells, torch.arange(3), pbc=periodic
    )
    expected = torch.stack(
        [
            tst.minimum_image_displacement(dr=disp, cell=cell, pbc=periodic)
            for disp, cell in zip(dr, cells, strict=True)
        ]
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-15)
    if periodic:
        torch.testing.assert_close(
            result[2, 1], dr.new_tensor([-0.53, 0.98, 0]), rtol=0, atol=1e-15
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_half_box_tie(dtype: torch.dtype) -> None:
    """Rounding 1.5 cells to two images must agree with the single-cell path."""
    cell = torch.eye(3, dtype=dtype) * 5.26
    dr = 1.5 * cell
    expected = tst.minimum_image_displacement(dr=dr, cell=cell)
    cells = torch.stack([cell, torch.zeros_like(cell)])
    flags = torch.tensor([[True] * 3, [False] * 3])
    actual = tst.minimum_image_displacement_batched(
        dr.expand(2, -1, -1), cells, torch.arange(2), pbc=flags
    )
    assert torch.equal(actual, torch.stack([expected, dr]))


def test_partial_periodic_displacements() -> None:
    """Open axes never contribute images, even in a tilted or missing box."""
    cells = torch.zeros(3, 3, 3, dtype=torch.float64)
    cells[0] = cells.new_tensor([[1, 0.45, 0], [0, 1.1, 0], [0, 0, 1.2]])
    cells[1, 1, 1] = 3
    dr = cells.new_tensor([[0.2, 11, 0.1], [1.2, 11, 0.1], [2, 3.2, 0], [2, 3, 4]])
    expected = dr.clone()
    expected[1, 0] = 0.2
    expected[2, 1] = 0.2
    pbc = torch.tensor([[True, False, False], [False, True, False], [False] * 3])
    indices = torch.tensor([0, 0, 1, 2])
    actual = tst.minimum_image_displacement_batched(dr, cells, indices, pbc=pbc)
    torch.testing.assert_close(actual, expected, rtol=0, atol=3e-16)
    single = tst.minimum_image_displacement_batched(
        dr[:2], cells[:1], indices[:2], pbc=pbc[0]
    )
    assert torch.equal(single, actual[:2])


def test_invalid_batched_displacements() -> None:
    """Reject invalid vectors, masks, and missing cell assignments."""
    wrap = tst.minimum_image_displacement_batched
    dr, cell, indices = (
        torch.ones(4, 3),
        torch.eye(3)[None],
        torch.zeros(4, dtype=torch.long),
    )
    with pytest.raises(TypeError, match="floating point"):
        wrap(dr.long(), cell, indices)
    with pytest.raises(TypeError, match="integer"):
        wrap(dr, cell, indices.float())
    with pytest.raises(ValueError, match="Expected dr"):
        wrap(dr[:, :2], cell, indices)
    with pytest.raises(ValueError, match="cover every cell"):
        wrap(dr, cell.repeat(2, 1, 1), indices)
    with pytest.raises(ValueError, match="pbc"):
        wrap(dr, cell, indices, pbc=torch.ones(3))


@pytest.mark.parametrize(
    ("positions", "cell", "pbc", "pairs", "shifts", "expected_dr", "expected_distance"),
    [
        (  # No PBC case with specific pair
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            None,
            False,
            (torch.tensor([0]), torch.tensor([1])),
            None,
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([1.0]),
        ),
        (  # PBC case with specific pair
            torch.tensor([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]]),
            torch.eye(3) * 2.0,
            True,
            (torch.tensor([0]), torch.tensor([1])),
            None,
            torch.tensor([[-0.1, 0.0, 0.0]]),
            torch.tensor([0.1]),
        ),
        (  # With explicit shifts
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.eye(3) * 2.0,
            True,
            (torch.tensor([0]), torch.tensor([1])),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[3.0, 0.0, 0.0]]),
            torch.tensor([3.0]),
        ),
        (  # explicit shifts are ignored without PBC
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.eye(3) * 2.0,
            False,
            (torch.tensor([0]), torch.tensor([1])),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([1.0]),
        ),
        (  # all pairs: dr[i, j] = r_j - r_i as for explicit pairs, inf self-distances
            torch.tensor([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]]),
            torch.eye(3) * 2.0,
            True,
            None,
            None,
            torch.tensor([[[0.0, 0, 0], [-0.1, 0, 0]], [[0.1, 0, 0], [0.0, 0, 0]]]),
            torch.tensor([[torch.inf, 0.1], [0.1, torch.inf]]),
        ),
    ],
)
def test_get_pair_displacements(
    *,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: bool,
    pairs: tuple[torch.Tensor, torch.Tensor] | None,
    shifts: torch.Tensor | None,
    expected_dr: torch.Tensor,
    expected_distance: torch.Tensor,
) -> None:
    """get_pair_displacements with and without PBC and with explicit shifts."""
    dr, distances = tst.get_pair_displacements(
        positions=positions, cell=cell, pbc=pbc, pairs=pairs, shifts=shifts
    )

    torch.testing.assert_close(dr, expected_dr)
    torch.testing.assert_close(distances, expected_distance)


@pytest.mark.parametrize(
    ("cell", "pbc", "expected"),
    [
        (torch.eye(3).unsqueeze(0) * 2.0, [[True, True, True]], [[1, 1, 1]]),
        (torch.eye(3).unsqueeze(0) * 2.0, [[True, False, True]], [[1, 0, 1]]),
        (
            torch.stack([torch.eye(3) * 2.0, torch.eye(3) * 4.0]),
            [[True, True, True], [True, True, True]],
            [[1, 1, 1], [1, 1, 1]],
        ),
        (  # skewed: the repeats follow the 0.22 and 0.2 A plane spacings, not |a|, |b|
            torch.tensor([[[2.0, 0.0, 0.0], [1.8, 0.2, 0.0], [0.0, 0.0, 2.0]]]),
            [[True, True, True]],
            [[7, 8, 1]],
        ),
    ],
)
def test_get_number_of_cell_repeats(
    cell: torch.Tensor, pbc: list[list[bool]], expected: list[list[int]]
) -> None:
    """Periodic axes need ceil(cutoff / height) repeats, non-periodic ones none."""
    num_repeats = tst.get_number_of_cell_repeats(1.5, cell, torch.tensor(pbc))
    assert num_repeats.tolist() == expected


@pytest.mark.parametrize(
    ("idx_3d", "expected"),
    [([[0, 0, 0], [1, 2, 3]], [0, 23]), ([[0, 1, 2], [1, 0, 3], [1, 2, 0]], [6, 15, 20])],
)
def test_ravel_unravel_3d(idx_3d: list[list[int]], expected: list[int]) -> None:
    """ravel_3d gives row-major linear indices and unravel_3d inverts it."""
    shape = torch.tensor([2, 3, 4])
    linear_idx = tst.ravel_3d(torch.tensor(idx_3d), shape)
    torch.testing.assert_close(linear_idx, torch.tensor(expected))
    torch.testing.assert_close(tst.unravel_3d(linear_idx, shape), torch.tensor(idx_3d))


@pytest.mark.parametrize(
    ("pos", "mapping", "cell_shifts", "expected"),
    [
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([[0, 0], [1, 2]]),
            None,
            torch.tensor([1.0, 1.0]),
        ),
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            torch.tensor([[0, 0], [1, 1]]),
            torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            torch.tensor([1.0, 3.0]),
        ),
    ],
)
def test_compute_distances_with_cell_shifts(
    pos: torch.Tensor,
    mapping: torch.Tensor,
    cell_shifts: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """compute_distances_with_cell_shifts with and without cell shifts."""
    distances = tst.compute_distances_with_cell_shifts(pos, mapping, cell_shifts)
    torch.testing.assert_close(distances, expected)


def test_compute_cell_shifts_basic() -> None:
    """compute_cell_shifts maps integer shifts to each pair's row-vector lattice."""
    cell = torch.tensor([[2.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    cells = torch.stack([cell, 3 * cell])
    shifts_idx = torch.tensor([[1.0, 0.0, 0.0], [1.0, -1.0, 0.0]])
    cell_shifts = tst.compute_cell_shifts(cells, shifts_idx, torch.tensor([0, 1]))
    expected = torch.tensor([[2.0, 0.5, 0.0], [6.0, -4.5, 0.0]])
    torch.testing.assert_close(cell_shifts, expected, rtol=0, atol=0)


def atoms_to_naive_inputs(
    atoms_list: list[Atoms],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions, row-vector cells, pbc and n_atoms for build_naive_neighborhood."""
    positions = torch.cat(
        [torch.tensor(atoms.positions, dtype=DTYPE) for atoms in atoms_list]
    )
    cell = torch.stack(
        [torch.tensor(atoms.cell.array, dtype=DTYPE) for atoms in atoms_list]
    )
    pbc = torch.tensor([atoms.pbc.tolist() for atoms in atoms_list])
    n_atoms = torch.tensor([len(atoms) for atoms in atoms_list])
    return positions, cell, pbc, n_atoms


@pytest.mark.parametrize("pbc_val", list(itertools.product([False, True], repeat=3)))
@pytest.mark.parametrize("self_interaction", [True, False])
def test_build_naive_neighborhood_mixed_pbc(
    *, self_interaction: bool, pbc_val: tuple[bool, ...], ar_atoms: Atoms
) -> None:
    """build_naive_neighborhood matches ASE distances for every per-axis PBC."""
    atoms = ar_atoms.copy()
    atoms.pbc = pbc_val
    cutoff = 3.0
    positions, cell, pbc, n_atoms = atoms_to_naive_inputs([atoms])
    mapping, system_mapping, shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, cutoff, n_atoms, self_interaction=self_interaction
    )
    cart_shifts = torch.einsum("pi,pij->pj", shifts_idx.to(DTYPE), cell[system_mapping])
    diff = positions[mapping[1]] - positions[mapping[0]] + cart_shifts
    dists = torch.linalg.norm(diff, dim=-1).numpy()
    *_, dist_ref = neighbor_list(
        quantities="ijSd",
        a=atoms,
        cutoff=cutoff,
        self_interaction=self_interaction,
        max_nbins=1e6,
    )
    np.testing.assert_array_equal(
        np.sort(dists),
        np.sort(dist_ref),
        err_msg=f"pbc={pbc_val}: distances do not match ASE reference",
    )

    # Verify no shifts along non-periodic axes
    assert (shifts_idx[:, ~pbc[0]] == 0).all()


def test_build_naive_neighborhood_builds_only_needed_shifts() -> None:
    """A thin cell needs many shifts, which take no memory for the large ones."""
    sizes: list[int] = []

    class RecordSizes(TorchFunctionMode):
        def __torch_function__(  # noqa: PLW3201
            self, func: Callable, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                sizes.append(result.numel())
            return result

    thin, large = torch.tensor([3.0, 10, 10]).diag(), torch.eye(3) * 10
    n_atoms = torch.tensor([4, 4, 4])
    with RecordSizes():
        tst.build_naive_neighborhood(
            torch.rand(12, 3),
            torch.stack([thin, large, large]),
            torch.ones(3, 3, dtype=torch.bool),
            cutoff=5.0,
            n_atoms=n_atoms,
            self_interaction=False,
        )
    # shifts of -2 to 2 along the thin axis and -1 to 1 along the others
    n_rows = 5 * 3 * 3 + 2 * 3**3
    assert max(sizes) == n_rows * 4 * 4 * 3


def test_build_naive_neighborhood_single_atom() -> None:
    """A lone atom has no pairs, or only its zero-shift self pair if requested."""
    positions = torch.tensor([[1.0, 2.0, 3.0]], dtype=DTYPE)
    cell = torch.eye(3, dtype=DTYPE).unsqueeze(0) * 10.0
    pbc = torch.tensor([[True, True, True]], dtype=torch.bool)
    n_atoms = torch.tensor([1], dtype=torch.long)

    # Without self-interaction: no pairs expected
    mapping, system_mapping, _shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, cutoff=3.0, n_atoms=n_atoms, self_interaction=False
    )
    assert mapping.shape[1] == 0
    assert system_mapping.shape[0] == 0

    # With self-interaction: only the zero-shift (0, 0) pair, as images are 10 Å away
    mapping, system_mapping, shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, cutoff=3.0, n_atoms=n_atoms, self_interaction=True
    )
    assert mapping.tolist() == [[0], [0]]
    assert system_mapping.tolist() == [0]
    assert shifts_idx.tolist() == [[0.0, 0.0, 0.0]]

    # Single atom, no PBC, no self-interaction: zero pairs
    pbc_false = torch.tensor([[False, False, False]], dtype=torch.bool)
    mapping, system_mapping, _shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc_false, cutoff=3.0, n_atoms=n_atoms, self_interaction=False
    )
    assert mapping.shape[1] == 0


def test_build_naive_neighborhood_large_disparity(
    ar_atoms: Atoms, si_atoms: Atoms
) -> None:
    """A small cell batched with a large supercell keeps pairs within their system."""
    positions, cell, pbc, n_atoms = atoms_to_naive_inputs(
        [si_atoms, ar_atoms.repeat((3, 3, 3))]
    )
    mapping, system_mapping, shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, 3.0, n_atoms, self_interaction=False
    )
    assert mapping.shape[0] == 2
    assert system_mapping.shape[0] == mapping.shape[1]
    assert shifts_idx.shape == (mapping.shape[1], 3)
    # both atoms of every pair belong to its system (so system_mapping is 0 or 1)
    system_of_atom = torch.repeat_interleave(torch.arange(2), n_atoms)
    assert (system_of_atom[mapping] == system_mapping).all()


def test_build_naive_neighborhood_atom_at_origin() -> None:
    """Test that an atom at exactly [0,0,0] is not masked out as padding."""
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=DTYPE)
    cell = torch.eye(3, dtype=DTYPE).unsqueeze(0) * 5.0
    pbc = torch.tensor([[True, True, True]], dtype=torch.bool)
    n_atoms = torch.tensor([2], dtype=torch.long)

    mapping, _system_mapping, _shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, cutoff=2.0, n_atoms=n_atoms, self_interaction=False
    )
    # Only the (0, 1) and (1, 0) pairs at distance 1.0
    assert sorted(mapping.T.tolist()) == [[0, 1], [1, 0]]


def test_build_naive_neighborhood_mixed_periodic_nonperiodic(
    ar_atoms: Atoms, benzene_atoms: Atoms
) -> None:
    """A non-periodic molecule (dummy cell) batched with a crystal gets exact counts."""
    mol = benzene_atoms.copy()
    mol.cell = [20.0, 20.0, 20.0]  # dummy cell, pbc stays False
    positions, cell, pbc, n_atoms = atoms_to_naive_inputs([mol, ar_atoms])
    _mapping, system_mapping, shifts_idx = tst.build_naive_neighborhood(
        positions, cell, pbc, 5.0, n_atoms, self_interaction=False
    )
    mol_shifts = shifts_idx[system_mapping == 0]
    assert (mol_shifts == 0).all(), "Non-periodic system has non-zero shifts"
    # benzene (12 atoms, non-periodic): 132 pairs within 5 Å
    # Ar FCC cubic (4 atoms, periodic): 48 pairs within 5 Å
    n_benzene = (system_mapping == 0).sum().item()
    n_ar = (system_mapping == 1).sum().item()
    assert n_benzene == 132, f"Benzene: got {n_benzene} pairs, expected 132"
    assert n_ar == 48, f"Ar: got {n_ar} pairs, expected 48"


@pytest.mark.parametrize("n_systems", [1, 2])
def test_build_linked_cell_neighborhood_basic(n_systems: int) -> None:
    """build_linked_cell_neighborhood finds the close pair in each of 1 or 2 systems."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )[: 2 * n_systems]
    cell = (torch.eye(3) * 4.0).repeat(n_systems, 1, 1)
    pbc = torch.ones(n_systems, 3, dtype=torch.bool)
    n_atoms = torch.full((n_systems,), 2)
    mapping, system_mapping, shifts_idx = tst.build_linked_cell_neighborhood(
        positions, cell, pbc, 1.5, n_atoms, self_interaction=False
    )
    assert system_mapping.shape[0] == mapping.shape[1] == shifts_idx.shape[0]
    pairs = {
        (*pair, sys_idx)
        for pair, sys_idx, shift in zip(
            mapping.T.tolist(), system_mapping.tolist(), shifts_idx.tolist(), strict=True
        )
        if shift == [0, 0, 0]
    }
    for sys_idx in range(n_systems):
        first = 2 * sys_idx
        assert {(first, first + 1, sys_idx), (first + 1, first, sys_idx)} <= pairs
    assert torch.equal(mapping[0], mapping[0].sort().values)


@pytest.mark.parametrize(
    "sim_state_name",
    ["ar_double_sim_state", "distorted_fcc_al_conventional_sim_state"],
)
@pytest.mark.parametrize("variable_cell", [False, True], ids=["nvt", "npt"])
def test_unwrap_positions(
    sim_state_name: str,
    *,
    variable_cell: bool,
    request: pytest.FixtureRequest,
    lj_model: LennardJonesModel,
) -> None:
    """unwrap_positions recovers MD paths, without NPT cell-scaling artifacts."""
    sim_state = request.getfixturevalue(sim_state_name)
    dt = torch.tensor(0.001, dtype=DTYPE) * MetalUnits.time
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature
    if variable_cell:
        state = ts.npt_langevin_init(
            state=sim_state, model=lj_model, kT=kT, dt=dt, cell_dof="anisotropic"
        )
        step_fn = ts.npt_langevin_step
        step_kwargs = {"external_pressure": torch.tensor(0.0, dtype=DTYPE, device=DEVICE)}
    else:
        state = ts.nvt_langevin_init(state=sim_state, model=lj_model, kT=kT)
        step_fn, step_kwargs = ts.nvt_langevin_step, {}
    state.positions = tst.pbc_wrap_batched(
        state.positions, state.cell, state.system_idx, state.pbc
    )
    positions = [state.positions.detach().clone()]
    cells = [state.cell.detach().clone()]
    for _step in range(50):
        # ty can't pair each branch's step_fn with its own state type
        state = step_fn(model=lj_model, state=state, dt=dt, kT=kT, **step_kwargs)  # ty: ignore[invalid-argument-type]
        positions.append(state.positions.detach().clone())
        cells.append(state.cell.detach().clone())

    wrapped_positions = torch.stack(
        [
            tst.pbc_wrap_batched(pos, cell, state.system_idx, state.pbc)
            for pos, cell in zip(positions, cells, strict=True)
        ]
    )
    unwrap_cells = torch.stack(cells) if variable_cell else state.cell
    raw = torch.stack(positions)
    # atoms did cross cell boundaries, so unwrapping is not a no-op
    assert (wrapped_positions - raw).abs().max() > 1
    # The barostat scales the never-wrapped positions, so an atom at fractional position s
    # also moves by (h(t + 1) - h(t)) s, which is not a displacement.
    atom_cells = torch.stack(cells)[:, state.system_idx]
    frac = torch.linalg.solve(atom_cells, raw.unsqueeze(-1))
    artifact = (atom_cells.diff(dim=0) @ frac[:-1]).squeeze(-1)
    reference = torch.cat([raw[:1], raw[0] + (raw.diff(dim=0) - artifact).cumsum(0)])
    assert variable_cell == ((reference - raw).abs().max() > 1e-6)
    # measured max error 7e-15, from summing 50 steps of positions up to 10 A
    for path in (wrapped_positions, raw):
        unwrapped = tst.unwrap_positions(path, unwrap_cells, state.system_idx)
        torch.testing.assert_close(unwrapped, reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("pbc", [[True, True, True], [True, True, False]])
@pytest.mark.parametrize("origin", [0.0, 0.125, 3.0])
def test_unwrap_positions_npt_solid(origin: float, pbc: list[bool]) -> None:
    """Atoms vibrating in a breathing cell don't diffuse, on cell faces or off them."""
    n_frames, vibration = 2000, 0.08
    generator = torch.Generator().manual_seed(0)
    sites = torch.cartesian_prod(*[torch.arange(4, dtype=DTYPE) / 4] * 3) + origin
    noise = torch.randn(n_frames, len(sites) * 3 + 1, generator=generator, dtype=DTYPE)
    periodic = torch.tensor([pbc])
    # triclinic, with lattice vectors as columns
    cell = torch.tensor([[14, 3, 1], [0, 13, 2], [0, 0, 15]], dtype=DTYPE)
    cells = cell * torch.where(periodic, 1 + 0.003 * noise[:, :1], 1)[:, None]
    displacements = vibration * noise[:, 1:].reshape(n_frames, -1, 3)
    stored = (cells[:, None] @ sites.unsqueeze(-1)).squeeze(-1) + displacements
    system_idx = torch.zeros(len(sites), dtype=torch.long)
    wrapped = torch.stack(
        [
            tst.pbc_wrap_batched(pos, cell[None], system_idx, periodic)
            for pos, cell in zip(stored, cells, strict=True)
        ]
    )
    for path in (stored, wrapped):
        unwrapped = tst.unwrap_positions(path, cells[:, None], system_idx, pbc=periodic)
        msd = (unwrapped[n_frames // 2 :] - unwrapped[: n_frames // 2]).square()
        expected = 6 * vibration**2
        assert msd.sum(-1).mean().item() == pytest.approx(expected, rel=0.02)


def test_unwrap_positions_invalid_cell_shape() -> None:
    """A single (3, 3) cell without a system axis raises a ValueError."""
    with pytest.raises(ValueError, match="box must have shape"):
        tst.unwrap_positions(torch.zeros(2, 1, 3), torch.eye(3), torch.zeros(1).long())
