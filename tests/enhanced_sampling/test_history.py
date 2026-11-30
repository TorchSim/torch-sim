import pytest
import torch

from tests.conftest import DTYPE
from torch_sim.enhanced_sampling.history import History


def _entries(n: int, shape: tuple[int, ...] = (2, 3)) -> list[torch.Tensor]:
    return [torch.full(shape, float(i), dtype=DTYPE) for i in range(n)]


class TestHistory:
    def test_push_grows_then_drops_oldest(self) -> None:
        history = History(capacity=3)
        assert history.is_empty
        assert len(history) == 0
        for value in _entries(5):
            history.push(value)
        stacked = history.stack()
        assert stacked is not None
        assert stacked.shape == (3, 2, 3)
        torch.testing.assert_close(
            stacked[:, 0, 0], torch.tensor([2.0, 3.0, 4.0], dtype=DTYPE)
        )

    def test_shape_mismatch_raises(self) -> None:
        history = History(capacity=3)
        history.push(torch.zeros(2, 3, dtype=DTYPE))
        with pytest.raises(ValueError, match="does not match"):
            history.push(torch.zeros(4, 3, dtype=DTYPE))

    def test_maybe_push_deposits_every_stride_calls(self) -> None:
        history = History(capacity=10, stride=3)
        deposited = [history.maybe_push(value) for value in _entries(7)]
        assert deposited == [False, False, True, False, False, True, False]
        assert len(history) == 2

    def test_reset_clears_entries_and_counter(self) -> None:
        history = History(capacity=10, stride=3)
        history.maybe_push(torch.zeros(2, 3, dtype=DTYPE))  # counter at 1
        history.push(torch.zeros(2, 3, dtype=DTYPE))
        history.reset()
        assert history.is_empty
        # the stride phase restarts: the third call after reset deposits
        deposited = [history.maybe_push(value) for value in _entries(3)]
        assert deposited == [False, False, True]

    def test_state_dict_round_trip(self) -> None:
        history = History(capacity=4, stride=3)
        history.push(torch.zeros(2, 3, dtype=DTYPE))
        history.maybe_push(torch.ones(2, 3, dtype=DTYPE))  # counter at 1, no deposit

        restored = History(capacity=4, stride=3)
        restored.load_state_dict(history.state_dict())
        assert len(restored) == 1
        torch.testing.assert_close(restored.stack(), history.stack())
        # the deposition phase is restored too: calls 2 and 3 complete the stride
        assert [restored.maybe_push(v) for v in _entries(2)] == [False, True]

    def test_state_dict_round_trip_of_empty_history(self) -> None:
        restored = History(capacity=4)
        restored.load_state_dict(History(capacity=4).state_dict())
        assert restored.is_empty

    def test_to_changes_dtype_of_later_pushes(self) -> None:
        history = History(capacity=4, dtype=torch.float64)
        history.push(torch.zeros(2, 3, dtype=torch.float64))
        history.to(torch.float32)
        history.push(torch.ones(2, 3, dtype=torch.float64))
        stacked = history.stack()
        assert stacked is not None
        assert stacked.dtype == torch.float32
        assert stacked.shape == (2, 2, 3)

    @pytest.mark.parametrize(("capacity", "stride"), [(0, 1), (1, 0)])
    def test_rejects_invalid_arguments(self, capacity: int, stride: int) -> None:
        with pytest.raises(ValueError, match="must be >= 1"):
            History(capacity=capacity, stride=stride)
