"""Raw predictions from the current evaluation, without another model call."""

from torch_sim.recording._schedule import Quantity as _Quantity
from torch_sim.state import SimState as _SimState


def per_atom(key: str, *, name: str | None = None) -> _Quantity[_SimState]:
    """Select a model-specific atomic prediction, optionally renaming its dataset."""
    return _Quantity(key if name is None else name, "atom", key)


def per_system(key: str, *, name: str | None = None) -> _Quantity[_SimState]:
    """Select a model-specific system prediction, optionally renaming its dataset."""
    return _Quantity(key if name is None else name, "system", key)


energy = per_system("energy")
stress = per_system("stress")
forces = per_atom("forces")
energies = per_atom("energies")
charges = per_atom("charges")
