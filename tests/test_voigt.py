import numpy as np
import pytest
import torch
from ase.stress import full_3x3_to_voigt_6_stress as ase_full_3x3_to_voigt_6_stress
from ase.stress import voigt_6_to_full_3x3_stress as ase_voigt_6_to_full_3x3_stress

from torch_sim.elastic import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress


VOIGT_CASES = {
    "simple": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "zeros": [0.0] * 6,
    "mixed_signs": [-1.0, 2.0, -3.0, 4.0, -5.0, 6.0],
    "small": [1e-3] * 6,
    "large": [1e3] * 6,
}


@pytest.mark.parametrize("voigt", VOIGT_CASES.values(), ids=VOIGT_CASES)
def test_voigt_to_full_matches_ase_and_roundtrips(voigt: list[float]) -> None:
    """Voigt -> 3x3 matches ASE, is symmetric, and converts back to the input."""
    voigt_torch = torch.tensor(voigt, dtype=torch.float64)
    full = voigt_6_to_full_3x3_stress(voigt_torch)
    np.testing.assert_allclose(full.numpy(), ase_voigt_6_to_full_3x3_stress(voigt))
    assert torch.equal(full, full.mT)
    torch.testing.assert_close(full_3x3_to_voigt_6_stress(full), voigt_torch)


@pytest.mark.parametrize(
    "stress",
    [
        [[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]],
        [[0.0] * 3] * 3,
        [[-1.0, 6.0, -5.0], [6.0, 2.0, -4.0], [-5.0, -4.0, -3.0]],
        [[1e-3] * 3] * 3,
        [[1e3] * 3] * 3,
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],  # non-symmetric
    ],
    ids=["simple", "zeros", "mixed_signs", "small", "large", "non_symmetric"],
)
def test_full_to_voigt_matches_ase(stress: list[list[float]]) -> None:
    """3x3 -> Voigt matches ASE, which averages non-symmetric off-diagonals."""
    voigt = full_3x3_to_voigt_6_stress(torch.tensor(stress, dtype=torch.float64))
    np.testing.assert_allclose(voigt.numpy(), ase_full_3x3_to_voigt_6_stress(stress))


def test_voigt_conversion_known_values() -> None:
    """Hand-checked Voigt order (xx, yy, zz, yz, xz, xy), with off-diagonals averaged."""
    voigt = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    full = torch.tensor([[1.0, 6.0, 5.0], [6.0, 2.0, 4.0], [5.0, 4.0, 3.0]])
    assert torch.equal(voigt_6_to_full_3x3_stress(voigt), full)
    assert torch.equal(full_3x3_to_voigt_6_stress(full), voigt)
    nonsym = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    expected = torch.tensor([1.0, 5.0, 9.0, 7.0, 5.0, 3.0])
    assert torch.equal(full_3x3_to_voigt_6_stress(nonsym), expected)


@pytest.mark.parametrize("batch_shape", [(2,), (2, 3), (4, 2, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_voigt_batch_dimensions(batch_shape: tuple[int, ...], dtype: torch.dtype) -> None:
    """Leading batch dims and dtype are kept, and each element converts on its own."""
    batch_voigt = torch.rand(*batch_shape, 6, dtype=dtype)
    full = voigt_6_to_full_3x3_stress(batch_voigt)
    assert full.shape == (*batch_shape, 3, 3)
    assert full.dtype == dtype
    for idx in np.ndindex(batch_shape):
        torch.testing.assert_close(
            full[idx], voigt_6_to_full_3x3_stress(batch_voigt[idx])
        )
    voigt = full_3x3_to_voigt_6_stress(full)
    assert voigt.shape == (*batch_shape, 6)
    torch.testing.assert_close(voigt, batch_voigt)
    if torch.cuda.is_available():
        assert voigt_6_to_full_3x3_stress(batch_voigt.cuda()).device.type == "cuda"
