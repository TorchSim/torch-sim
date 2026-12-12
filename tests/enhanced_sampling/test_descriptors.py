"""Analytic values and gradients of molecular collective variables."""

import math

import pytest
import torch

from tests.conftest import DEVICE, DTYPE
from torch_sim.enhanced_sampling.descriptors import (
    AngleDescriptor,
    ConcatenatedDescriptor,
    CoordinationNumberDescriptor,
    DihedralDescriptor,
    PairDistanceDescriptor,
)


def test_pair_distance_descriptor() -> None:
    """Check lengths and unit-vector gradients on a 3-4-5 triangle."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]], device=DEVICE)
    descriptor = PairDistanceDescriptor(pairs)
    pairs.zero_()
    dist = descriptor(positions)
    assert torch.equal(dist, positions.new_tensor([3, 4, 5]))
    (grad,) = torch.autograd.grad(dist[2], positions)
    expected = positions.new_tensor([[0, 0, 0], [0.6, -0.8, 0], [-0.6, 0.8, 0]])
    torch.testing.assert_close(grad, expected, rtol=0, atol=torch.finfo(DTYPE).eps)
    assert torch.equal(descriptor(positions.expand(2, -1, -1)), dist.expand(2, -1))


def test_pair_cell() -> None:
    """A fixed cell follows the descriptor's dtype and can be disabled."""
    pair = torch.tensor([[0, 1]])
    cell = 4 * torch.eye(3)
    descriptor = PairDistanceDescriptor(pair, cell=cell).double()
    positions = torch.tensor([[0, 0, 0], [0, 0, 7]], dtype=torch.float64)
    assert descriptor(positions).item() == 1
    assert PairDistanceDescriptor(pair, cell=cell, pbc=False)(positions).item() == 7


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_descriptors(dtype: torch.dtype) -> None:
    """Wrap individual bonds in a skew slab and differentiate every feature."""
    cell = torch.tensor(
        [[[6, 2, 0], [0, 5, 0], [0, 0, 1]]], dtype=dtype, requires_grad=True
    )
    box = {"cell": cell, "pbc": torch.tensor([[True, True, False]])}
    descriptor = ConcatenatedDescriptor(
        PairDistanceDescriptor(torch.tensor([[1, 4]]), **box),
        AngleDescriptor(torch.tensor([[0, 1, 2], [1, 2, 3]]), **box),
        DihedralDescriptor(torch.tensor([[0, 1, 2, 3]]), **box),
        CoordinationNumberDescriptor(
            torch.tensor([0, 1]), torch.tensor([0, 1, 2]), 2, **box
        ),
    ).to(DEVICE, dtype)
    # First four atoms unwrap to (0,1,0), (0,0,0), (2,0,0), (3,1,±1).
    # Atom 4 has fractional x,y < 1/2, but its nearest image is one b-vector back.
    frame = torch.tensor(
        [[6, 1, 0], [0, 0, 0], [4, 5, 0], [-3, 1, 1], [3.5, 2.25, 1]],
        dtype=dtype,
        device=DEVICE,
    )
    reflected = frame.clone()
    reflected[3, 2] = -1
    positions = torch.stack([frame, reflected]).unsqueeze(1)
    expected = frame.new_tensor(
        [
            [
                math.sqrt(10.8125),
                math.pi / 2,
                math.acos(-1 / math.sqrt(3)),
                sign * math.pi / 4,
                64 / 65 + 64 / 189,
                64 / 65 + 0.5,
            ]
            for sign in (1, -1)
        ]
    )
    torch.testing.assert_close(
        descriptor(positions), expected[:, None], rtol=0, atol=4 * torch.finfo(dtype).eps
    )
    assert all(not buffer.requires_grad for buffer in descriptor.buffers())
    if dtype == torch.float64:
        # Central differences at h=1e-6 have an eps/h noise scale around 2e-10.
        assert torch.autograd.gradcheck(
            descriptor, frame.requires_grad_(), eps=1e-6, atol=1e-8, rtol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_degenerate_angles(dtype: torch.dtype) -> None:
    """A straight angle is π, while a missing bond or plane gives NaN."""
    positions = torch.tensor(
        [[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [2.0, 0, 0], [2.0, 1, 0]], dtype=dtype
    )
    angles = AngleDescriptor(torch.tensor([[0, 1, 2], [1, 2, 3]]))(positions)
    # atan2(0, -1) can differ from the nearest float32 to π by one ULP.
    torch.testing.assert_close(
        angles[0],
        positions.new_tensor(math.pi),
        rtol=0,
        atol=2 * torch.finfo(positions.dtype).eps,
    )
    assert angles[1].isnan()
    torsion = DihedralDescriptor(torch.tensor([[0, 1, 2, 4], [4, 2, 1, 0]]))
    assert torsion(positions).isnan().all()
    positions[1] = positions.new_tensor([0.1, 0.2, 0.3])
    positions[2] = 2 * positions[1]
    assert torsion(positions).isnan().all()


@pytest.mark.parametrize(
    ("pairs", "match"),
    [
        (torch.tensor([0, 1]), "n_pairs"),
        (torch.zeros(0, 2), "n_pairs"),
        (torch.zeros(2, 3), "n_pairs"),
        (torch.tensor([[0.2, 0.3]]), "non-negative integer"),
        (torch.tensor([[-1, 2]]), "non-negative integer"),
        (torch.tensor([[0, 1], [2, 2]]), "two different atoms"),
    ],
)
def test_invalid_pairs(pairs: torch.Tensor, match: str) -> None:
    """Reject malformed atom lists before sampling."""
    with pytest.raises(ValueError, match=match):
        PairDistanceDescriptor(pairs)


def test_invalid_descriptors() -> None:
    """Reject ambiguous cells, repeated atoms and invalid coordination scales."""
    pair = torch.tensor([[0, 1]])
    with pytest.raises(ValueError, match="positions"):
        PairDistanceDescriptor(pair)(torch.ones(2, 2))
    with pytest.raises(ValueError, match="cell"):
        PairDistanceDescriptor(pair, cell=torch.eye(3).repeat(2, 1, 1))
    with pytest.raises(ValueError, match="pbc"):
        PairDistanceDescriptor(pair, cell=torch.eye(3), pbc=torch.ones(3))
    with pytest.raises(ValueError, match="distinct"):
        AngleDescriptor(torch.tensor([[0, 1, 0]]))
    with pytest.raises(ValueError, match="distinct"):
        CoordinationNumberDescriptor(pair[0], torch.tensor([1, 1]), 1)
    with pytest.raises(ValueError, match="r0"):
        CoordinationNumberDescriptor(pair[0], pair[0], 0)
    with pytest.raises(ValueError, match="at least one"):
        ConcatenatedDescriptor()
