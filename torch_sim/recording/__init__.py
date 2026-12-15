"""Compose trajectory schedules and open them in a runner or a custom loop.

Example::

    from torch_sim.recording import every, frames, quantities as qty, to_file

    trajectory = to_file(
        "md.h5",
        frames(every=100, velocities=True),
        every(10, qty.kinetic_energy, qty.potential_energy, qty.temperature),
        every(50, qty.center_of_mass, qty.model.stress),
    )
    with trajectory.open() as record:
        for step, state in enumerate(states):
            record(state, step)
"""

from torch_sim.recording import quantities as quantities
from torch_sim.recording._schedule import Quantity as Quantity
from torch_sim.recording._schedule import Schedule as Schedule
from torch_sim.recording._schedule import at as at
from torch_sim.recording._schedule import every as every
from torch_sim.recording._schedule import frames as frames
from torch_sim.recording._schedule import per_atom as per_atom
from torch_sim.recording._schedule import per_system as per_system
from torch_sim.recording._schedule import when as when
from torch_sim.recording._writer import InMemoryRecording as InMemoryRecording
from torch_sim.recording._writer import Recording as Recording
from torch_sim.recording._writer import Series as Series
from torch_sim.recording._writer import in_memory as in_memory
from torch_sim.recording._writer import to_file as to_file
