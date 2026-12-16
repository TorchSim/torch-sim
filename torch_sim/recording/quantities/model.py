"""Raw predictions from the current evaluation, without another model call."""

from torch_sim.recording._schedule import Quantity as _Quantity
from torch_sim.state import SimState as _SimState


def per_atom(key: str, *, name: str | None = None) -> _Quantity[_SimState]:
    """Select a model-specific atomic prediction, optionally renaming its dataset."""
    return _Quantity(name=key if name is None else name, scope="atom", source=key)


def per_system(key: str, *, name: str | None = None) -> _Quantity[_SimState]:
    """Select a model-specific system prediction, optionally renaming its dataset."""
    return _Quantity(name=key if name is None else name, scope="system", source=key)


stress = per_system("stress")
forces = per_atom("forces")
energies = per_atom("energies")
charges = per_atom("charges")
