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
            Defaults to the identity permutation.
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
    numbers.

    Args:
        state (SimState): The simulation state
        rng (torch.Generator | None, optional): Random number generator for
            reproducibility. Defaults to None.

    Returns:
        torch.Tensor: A tensor of proposed swaps with shape [n_systems, 2],
            where each row contains indices of atoms to be swapped
    """
    system_lengths = state.system_idx.bincount()
    system_starts = system_lengths.cumsum(dim=0) - system_lengths
    # Pad the ragged systems to [n_systems, max_length], masking the padding
    local_idx = torch.arange(int(system_lengths.max()), device=state.device)
    in_system = local_idx < system_lengths.unsqueeze(1)
    global_idx = (system_starts.unsqueeze(1) + local_idx).clamp(max=state.n_atoms - 1)
    padded_types = state.atomic_numbers[global_idx]

    first_index = torch.multinomial(
        in_system.float(), 1, replacement=False, generator=rng
    )
    first_type = padded_types.gather(1, first_index)
    # The second atom must be in the same system with a different type
    weights = (in_system & (padded_types != first_type)).float()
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
    mc_state = SwapMCState(
        positions=state.positions,
        masses=state.masses,
        cell=state.cell,
        pbc=state.pbc,
        atomic_numbers=state.atomic_numbers,
        system_idx=state.system_idx,
        energy=model_output["energy"],
        _constraints=state.constraints,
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
        within the same system.
    """
    swaps = generate_swaps(state, rng=rng)
    permutation = swaps_to_permutation(swaps, state.n_atoms)
    if not torch.all(state.system_idx == state.system_idx[permutation]):
        raise ValueError("Swaps must be between atoms in the same system")

    energies_old = state.energy.clone()
    state.positions = state.positions[permutation].clone()
    model_output = model(state)
    energies_new = model_output["energy"]

    accepted = metropolis_criterion(energies_new, energies_old, kT, rng=rng)
    rejected_swaps = swaps[~accepted]
    reverse_rejected_swaps = swaps_to_permutation(rejected_swaps, state.n_atoms)
    state.positions = state.positions[reverse_rejected_swaps]

    state.last_permutation = permutation[reverse_rejected_swaps].clone()

    # accepted systems take the model's outputs, rejected ones keep those of their
    # unchanged configuration
    def keep_accepted(
        new: torch.Tensor, old: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(mask.view(-1, *[1] * (new.ndim - 1)), new, old)

    atom_accepted = accepted[state.system_idx]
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
            if rejected_swaps.numel():
                continue  # no prediction for the rejected systems
            retained[key] = new
        else:
            mask = atom_accepted if new.shape[0] == state.n_atoms else accepted
            retained[key] = keep_accepted(new, old, mask)
        if stored:
            setattr(state, key, retained[key])
    state.store_model_extras(retained)

    return state
