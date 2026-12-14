"""Shared fixtures for the enhanced-sampling tests."""

import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.trajectory import TrajectoryReporter


PAIRS = torch.tensor([[0, 1], [0, 2], [1, 2]], device=DEVICE)


def _other_device() -> torch.device | None:
    """A device other than DEVICE, or None on a CPU-only machine."""
    if DEVICE.type != "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else None


OTHER_DEVICE = _other_device()
needs_other_device = pytest.mark.skipif(
    OTHER_DEVICE is None, reason="needs a second device"
)


class HarmonicModel(ModelInterface):
    """A bound well around each atom's site, so BXDE keeps finding new maxima."""

    _compute_forces, _compute_stress = True, False
    centers: torch.Tensor

    def __init__(
        self,
        centers: torch.Tensor,
        k: float = 1.0,
        device: torch.device = DEVICE,
        dtype: torch.dtype = DTYPE,
    ) -> None:
        super().__init__()
        self._device, self._dtype = device, dtype
        self.k = float(k)
        self.register_buffer("centers", centers.to(device, dtype, copy=True))
        self.n_calls = 0

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        self.n_calls += 1
        disp = state.positions - self.centers
        e_atom = 0.5 * self.k * disp.pow(2).sum(dim=-1)
        energy = _sum_per_system(e_atom, state.system_idx, state.n_systems)
        return {"energy": energy, "forces": -self.k * disp}


@pytest.fixture
def ethanol_state() -> ts.SimState:
    """Single low-symmetry molecule."""
    return ts.io.atoms_to_state([molecule("CH3CH2OH")], DEVICE, DTYPE)


@pytest.fixture
def water_state() -> ts.SimState:
    """Smallest molecule with a non-trivial pair-distance descriptor."""
    return ts.io.atoms_to_state([molecule("H2O")], DEVICE, DTYPE)


@pytest.fixture
def harmonic_model(ethanol_state: ts.SimState) -> HarmonicModel:
    """Harmonic well centred on the ethanol geometry."""
    return HarmonicModel(ethanol_state.positions, k=2.0)


class RecordingReporter(TrajectoryReporter):
    """In-memory TrajectoryReporter that keeps every reported state and model."""

    def __init__(self) -> None:
        super().__init__(None)
        self.steps: list[int | list[int]] = []
        self.states: list[ts.SimState] = []
        self.models: list[ModelInterface | None] = []

    def report(
        self,
        state: ts.SimState,
        step: int | list[int],
        model: ModelInterface | None = None,
        *,
        force: bool = False,  # noqa: ARG002
    ) -> list[dict[str, torch.Tensor]]:
        self.steps.append(step)
        self.states.append(state.clone())
        self.models.append(model)
        return []


@pytest.fixture
def reporter() -> RecordingReporter:
    """Reporter that records every reported step and state."""
    return RecordingReporter()
