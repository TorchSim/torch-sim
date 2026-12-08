"""Shared fixtures for the enhanced-sampling tests."""

import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.integrators.md import MDState
from torch_sim.models.interface import ModelInterface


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
    """Per-atom harmonic well ``E = 1/2 k sum (x - x0)^2``.

    A bound, stationary potential: the potential energy fluctuates around its
    minimum and keeps producing fresh maxima, so BXDE can ratchet the system
    outward and place a sequence of rising boundaries (unlike an unbound LJ
    cluster, which simply relaxes and never beats its initial energy). It is
    also cheap enough to drive the Loxodynamics loop in a few seconds.
    """

    centers: torch.Tensor

    def __init__(
        self,
        centers: torch.Tensor,
        k: float = 1.0,
        device: torch.device = DEVICE,
        dtype: torch.dtype = DTYPE,
    ) -> None:
        super().__init__()
        self._device = device
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self.k = float(k)
        self.register_buffer("centers", centers.to(device, dtype))
        self.n_calls = 0

    def forward(self, state: ts.SimState, **_kwargs) -> dict[str, torch.Tensor]:
        self.n_calls += 1
        disp = state.positions - self.centers
        e_atom = 0.5 * self.k * disp.pow(2).sum(dim=-1)
        energy = torch.zeros(
            state.n_systems, device=self._device, dtype=self._dtype
        ).index_add(0, state.system_idx, e_atom)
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
    return HarmonicModel(ethanol_state.positions.clone(), k=2.0)


class RecordingReporter:
    """Duck-typed TrajectoryReporter that keeps a copy of every reported state."""

    def __init__(self) -> None:
        self.steps: list[int] = []
        self.states: list[MDState] = []

    def report(self, state: MDState, step: int, _model: ModelInterface) -> None:
        self.steps.append(step)
        self.states.append(state.clone())


@pytest.fixture
def reporter() -> RecordingReporter:
    """Reporter that records every reported step and state."""
    return RecordingReporter()
