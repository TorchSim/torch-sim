"""Shared fixtures for the enhanced-sampling tests."""

from typing import Literal

import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.models.interface import ModelInterface
from torch_sim.trajectory import TrajectoryReporter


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

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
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


def fd_forces(
    model: ModelInterface, state: ts.SimState, delta: float = 1e-5
) -> torch.Tensor:
    """Central-difference forces -dE/dx over every coordinate."""
    forces = torch.zeros_like(state.positions)
    for atom in range(state.n_atoms):
        for coord in range(3):
            shifted = []
            for sign in (1, -1):
                moved = state.clone()
                moved.positions[atom, coord] += sign * delta
                shifted.append(model(moved)["energy"].sum())
            forces[atom, coord] = -(shifted[0] - shifted[1]) / (2 * delta)
    return forces


class RecordingReporter(TrajectoryReporter):
    """In-memory TrajectoryReporter that keeps every reported state and model."""

    def __init__(self) -> None:
        super().__init__(None)
        self.steps: list[int | list[int]] = []
        self.states: list[ts.SimState] = []
        self.models: list[ModelInterface | None] = []

    @property
    def mode(self) -> Literal["r", "w", "a"]:
        """Write mode, which integrate checks for resuming."""
        return "w"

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
