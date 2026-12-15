"""Propagators for Monte Carlo simulations.

This module provides functionality for performing Monte Carlo simulations,
particularly focused on swap Monte Carlo for atomic systems. It includes
implementations of the Metropolis criterion, swap generation, and utility
functions for handling permutations in batched systems.

The `swap_mc_init` and `swap_mc_step` functions can be used
with `integrate` but if a trajectory is being reported, the
`TorchSimTrajectory.write_state` method must be called with `variable_masses=True`.

Example::

    import torch
    import torch_sim as ts

    rng = torch.Generator(device=initial_state.device).manual_seed(42)
    mc_state = ts.swap_mc_init(initial_state, model)
    for _ in range(1000):
        mc_state = ts.swap_mc_step(mc_state, model, kT=0.1, rng=rng)  # kT in eV
"""

from dataclasses import dataclass, field
from typing import ClassVar

import torch

from torch_sim.constraints import FixAtoms, FixCom, _movable_atoms
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


@dataclass(kw_only=True)
class SwapMCState(SimState):
    """State for Monte Carlo simulations with swap moves.

    This class extends the SimState to include properties specific to Monte Carlo
    simulations, such as the system energy and records of permutations applied
    during the simulation.

    Attributes:
        energy (torch.Tensor): Energy of the system with shape [batch_size]
        last_permutation (torch.Tensor): Last permutation applied to the system,
            with shape [n_atoms], tracking the moves made for analysis or reversal.
            Defaults to the identity permutation. Does not include the shift that
            ``FixCom`` adds to a swap.
    """

    energy: torch.Tensor
    # Empty sentinel, replaced by the identity permutation in __post_init__
    last_permutation: torch.Tensor = field(
        default_factory=lambda: torch.empty(0, dtype=torch.long)
    )

    _atom_attributes: ClassVar[set[str]] = {"last_permutation"}
    _system_attributes: ClassVar[set[str]] = {"energy"}

    def __post_init__(self) -> None:
        """Initialize SwapMCState and set default last_permutation if needed."""
        super().__post_init__()
        if self.last_permutation.numel() == 0:
            self.last_permutation = torch.arange(
                self.n_atoms, device=self.device, dtype=torch.long
            )


def generate_swaps(state: SimState, rng: torch.Generator | None = None) -> torch.Tensor:
    """Generate atom swaps for a given batched system.

    Generates proposed swaps between atoms of different types within the same system.
    The function ensures that swaps only occur between atoms with different atomic
    numbers, neither of them held by ``FixAtoms``.

    Args:
        state (SimState): The simulation state
        rng (torch.Generator | None, optional): Random number generator for
            reproducibility. Defaults to None.

    Returns:
        torch.Tensor: A tensor of proposed swaps with shape [n_systems, 2],
            where each row contains indices of atoms to be swapped

    Raises:
        ValueError: If the state has constraints other than ``FixAtoms`` and ``FixCom``,
            or a system has no two movable atoms of different types
    """
    for constraint in state.constraints:
        if type(constraint) not in {FixAtoms, FixCom}:
            raise ValueError(f"Swap moves cannot satisfy {constraint}")
    movable = _movable_atoms(state)

    system_lengths = state.system_idx.bincount()
    system_starts = system_lengths.cumsum(dim=0) - system_lengths
    # Pad the ragged systems to [n_systems, max_length], masking padding and fixed atoms
    local_idx = torch.arange(int(system_lengths.max()), device=state.device)
    global_idx = (system_starts.unsqueeze(1) + local_idx).clamp(max=state.n_atoms - 1)
    candidates = (local_idx < system_lengths.unsqueeze(1)) & movable[global_idx]
    # Zero the types of atoms that cannot be swapped, so that the highest is a candidate's
    padded_types = state.atomic_numbers[global_idx] * candidates
    highest_type = padded_types.amax(dim=1, keepdim=True)
    unswappable = ~(candidates & (padded_types != highest_type)).any(dim=1)
    if unswappable.any():
        raise ValueError(
            "No two movable atoms of different types to swap in systems "
            f"{unswappable.nonzero().flatten().tolist()}"
        )

    first_index = torch.multinomial(
        candidates.float(), 1, replacement=False, generator=rng
    )
    first_type = padded_types.gather(1, first_index)
    # The second atom must be in the same system with a different type
    weights = (candidates & (padded_types != first_type)).float()
    second_index = torch.multinomial(weights, 1, replacement=False, generator=rng)
    zeroed_swaps = torch.concatenate([first_index, second_index], dim=1)
    return zeroed_swaps + system_starts.unsqueeze(1)


def swaps_to_permutation(swaps: torch.Tensor, n_atoms: int) -> torch.Tensor:
    """Convert atom swap pairs to a full permutation tensor.

    Creates a permutation tensor that represents the result of applying the specified
    swaps to the system.

    Args:
        swaps (torch.Tensor): Tensor of shape [n_swaps, 2] containing pairs of indices
            to swap
        n_atoms (int): Total number of atoms in the system

    Returns:
        torch.Tensor: Permutation tensor of shape [n_atoms] where permutation[i]
            contains the index of the atom that should be moved to position i
    """
    permutation = torch.arange(n_atoms, device=swaps.device)

    for swap in swaps:
        permutation[swap] = permutation[swap.flip(0)]
    return permutation


def metropolis_criterion(
    energy_new: torch.Tensor,
    energy_old: torch.Tensor,
    kT: float,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply the Metropolis acceptance criterion for Monte Carlo moves.

    Determines whether proposed moves should be accepted or rejected based on
    the energy difference and system temperature, following the Boltzmann distribution.

    Args:
        energy_new (torch.Tensor): New energy after proposed move of shape [batch_size]
        energy_old (torch.Tensor): Old energy before proposed move of shape [batch_size]
        kT (float): Temperature of the system in energy units
        rng (torch.Generator | None, optional): Random number generator for
            reproducibility. Defaults to None.

    Returns:
        torch.Tensor: Boolean tensor of shape [batch_size] indicating acceptance (True)
            or rejection (False) for each move

    Notes:
        The acceptance probability follows min(1, exp(-ΔE/kT)) according to the
        standard Metropolis algorithm.
    """
    p_acceptance = torch.clamp(torch.exp(-(energy_new - energy_old) / kT), max=1.0)
    random_values = torch.rand(
        p_acceptance.shape, generator=rng, device=p_acceptance.device
    )
    return random_values < p_acceptance


def swap_mc_init(
    state: SimState,
    model: ModelInterface,
) -> SwapMCState:
    """Initialize a swap Monte Carlo state from input data.

    Creates an initial state for swap Monte Carlo simulations by computing initial
    energy and setting up the permutation tracking. The simulation uses the Metropolis
    criterion to accept or reject proposed swaps based on energy differences.

    Make sure that if the trajectory is being reported, the
    `TorchSimTrajectory.write_state` method is called with `variable_masses=True`.

    Args:
        model: Energy model that takes a SimState and returns a dict containing
            'energy' as a key
        state: The simulation state to initialize from

    Returns:
        SwapMCState: Initialized state for swap Monte Carlo simulation containing
            positions, energy, and permutation tracking

    Example::

        mc_state = swap_mc_init(initial_state, energy_model)
        for _ in range(100):
            mc_state = swap_mc_step(mc_state, energy_model, kT=0.1)
    """
    model_output = model(state)
    mc_state = SwapMCState.from_state(
        state,
        energy=model_output["energy"],
        last_permutation=torch.arange(state.n_atoms, device=state.device),
    )
    mc_state.store_model_extras(model_output)
    return mc_state


def swap_mc_step[T: SwapMCState](
    state: T,
    model: ModelInterface,
    *,
    kT: float,
    rng: torch.Generator | None = None,
) -> T:
    """Perform a single swap Monte Carlo step.

    Proposes atom swaps, evaluates the energy change, and uses the Metropolis
    criterion to determine whether to accept the move. Rejected moves are reversed.
    The energy, the model's extras and, if the state stores them, forces and stress
    are those of the configuration each system ends up in.

    Args:
        model: Energy model that takes a SimState and returns a dict containing
            'energy' as a key
        state: The current Monte Carlo state
        kT: Temperature parameter in energy units
        rng: Optional torch.Generator to drive all randomness for this step.
            Prefer passing a persistent generator across steps for reproducibility.

    Returns:
        SwapMCState: Updated Monte Carlo state after applying the step

    Notes:
        The function handles batched systems and ensures that swaps only occur
        within the same system. Atoms held by ``FixAtoms`` are never swapped. Swapping
        atoms of different mass moves the center of mass, so under ``FixCom`` all movable
        atoms are shifted to move it back. Next to fixed atoms this shift costs energy and
        lowers the acceptance. ``FixAtoms`` alone already keeps a system from drifting.

    Raises:
        ValueError: If :func:`generate_swaps` cannot propose a swap for every system
    """
    permutation = swaps_to_permutation(generate_swaps(state, rng=rng), state.n_atoms)

    positions_old, energies_old = state.positions, state.energy.clone()
    state.set_constrained_positions(positions_old[permutation])
    model_output = model(state)
    energies_new = model_output["energy"]

    accepted = metropolis_criterion(energies_new, energies_old, kT, rng=rng)
    # accepted systems take the swapped positions and the model's outputs for them,
    # rejected ones keep their previous configuration

    def keep_accepted(
        new: torch.Tensor, old: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(mask.view(-1, *[1] * (new.ndim - 1)), new, old)

    atom_accepted = accepted[state.system_idx]
    state.positions = keep_accepted(state.positions, positions_old, atom_accepted)
    unswapped = torch.arange(state.n_atoms, device=state.device)
    state.last_permutation = keep_accepted(permutation, unswapped, atom_accepted)
    state.energy = keep_accepted(energies_new, energies_old, accepted)
    # Mask before caching. Hybrid NVT states retain stress for reporting even
    # though they have no public stress field.
    previous = state.model_outputs
    retained = {"energy": state.energy}
    for key, new in model_output.items():
        if key == "energy" or not isinstance(new, torch.Tensor) or not new.ndim:
            continue
        stored = key in {"forces", "stress"} and key in state.__dataclass_fields__
        old = getattr(state, key) if stored else previous.get(key)
        if old is None or old.shape != new.shape:
            if not accepted.all():
                continue  # no prediction for the rejected systems
            retained[key] = new
        else:
            mask = atom_accepted if new.shape[0] == state.n_atoms else accepted
            retained[key] = keep_accepted(new, old, mask)
        if stored:
            setattr(state, key, retained[key])
    state.store_model_extras(retained)

    return state
