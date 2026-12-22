"""Constraints for molecular dynamics simulations.

This module implements constraints inspired by ASE's constraint system,
adapted for the torch-sim framework with support for batched operations
and PyTorch tensors.

The constraints affect degrees of freedom counting and modify forces, momenta,
and positions during MD simulations.
"""

from __future__ import annotations

import copy
import logging
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from itertools import starmap
from typing import TYPE_CHECKING, Self, override

import torch

from torch_sim.math import _sum_per_system
from torch_sim.symmetrize import SymmetryAverage


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch_sim.state import SimState


class Constraint(ABC):
    """Base class for all constraints in torch-sim.

    This is the abstract base class that all constraints must inherit from.
    It defines the interface that constraints must implement to work with
    the torch-sim MD system.
    """

    @abstractmethod
    def get_removed_dof(self, state: SimState) -> torch.Tensor:
        """Get the number of degrees of freedom removed by this constraint.

        Args:
            state: The simulation state

        Returns:
            Number of degrees of freedom removed by this constraint
        """

    @abstractmethod
    def adjust_positions(self, state: SimState, new_positions: torch.Tensor) -> None:
        """Adjust positions to satisfy the constraint.

        This method should modify new_positions in-place to ensure the
        constraint is satisfied.

        Args:
            state: Current simulation state
            new_positions: Proposed new positions to be adjusted
        """

    def adjust_momenta(self, state: SimState, momenta: torch.Tensor) -> None:
        """Adjust momenta to satisfy the constraint.

        This method should modify momenta in-place to ensure the constraint
        is satisfied. By default, it calls adjust_forces with the momenta.

        Args:
            state: Current simulation state
            momenta: Momenta to be adjusted
        """
        # Default implementation: treat momenta like forces
        self.adjust_forces(state, momenta)

    @abstractmethod
    def adjust_forces(self, state: SimState, forces: torch.Tensor) -> None:
        """Adjust forces to satisfy the constraint.

        This method should modify forces in-place to ensure the constraint
        is satisfied.

        Args:
            state: Current simulation state
            forces: Forces to be adjusted
        """

    def adjust_stress(  # noqa: B027
        self, state: SimState, stress: torch.Tensor
    ) -> None:
        """Adjust stress tensor to satisfy the constraint.

        Default is a no-op. Override in subclasses that need stress symmetrization.

        Args:
            state: Current simulation state
            stress: Stress tensor to be adjusted in-place
        """

    def adjust_cell(  # noqa: B027
        self, state: SimState, cell: torch.Tensor
    ) -> None:
        """Adjust cell to satisfy the constraint.

        Default is a no-op. Override in subclasses that need cell symmetrization.

        Args:
            state: Current simulation state
            cell: Cell tensor to be adjusted in-place (column vector convention)
        """

    @abstractmethod
    def select_constraint(
        self, atom_mask: torch.Tensor, system_mask: torch.Tensor
    ) -> Self | None:
        """Update the constraint to account for atom and system masks.

        Args:
            atom_mask: Boolean mask for atoms to keep
            system_mask: Boolean mask for systems to keep
        """

    @abstractmethod
    def split(self, n_atoms_per_system: torch.Tensor) -> list[Self | None]:
        """Split into one constraint per system, with indices that start from 0.

        Args:
            n_atoms_per_system: Number of atoms of every system in the state

        Returns:
            One constraint per system, None for systems it does not act on
        """

    @abstractmethod
    def reindex(self, atom_offset: int, system_offset: int) -> Self:
        """Return a copy with indices shifted to global coordinates.

        Called during state concatenation to adjust indices before merging.

        Args:
            atom_offset: Offset to add to atom indices
            system_offset: Offset to add to system indices
        """

    @classmethod
    @abstractmethod
    def merge(cls, constraints: list[Constraint]) -> Self:
        """Merge multiple already-reindexed constraints into one.

        Constraints must have global (absolute) indices — call ``reindex``
        first. Subclasses override this to handle type-specific data.

        Args:
            constraints: Constraints to merge (all same type, already reindexed)
        """

    @abstractmethod
    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Return a copy with all internal tensors moved to *device*/*dtype*.

        Float tensors are cast to *dtype*; integer/bool tensors are only moved
        to *device*.
        """


def _cumsum_with_zero(tensor: torch.Tensor) -> torch.Tensor:
    """Cumulative sum with a leading zero, e.g. [3, 2, 4] -> [0, 3, 5, 9]."""
    return torch.cat(
        [torch.zeros(1, device=tensor.device, dtype=tensor.dtype), tensor.cumsum(dim=0)]
    )


def _as_index_tensor(
    idx: torch.Tensor | list[int] | None,
    mask: torch.Tensor | list[int] | None,
    kind: str,
) -> torch.Tensor:
    """Validate constraint indices given as indices or a boolean mask.

    Args:
        idx: Indices, a tensor or list of integers
        mask: Boolean mask selecting the indices
        kind: "atom" or "system", for error messages

    Returns:
        The indices as a 1D long tensor

    Raises:
        ValueError: If both indices and mask are provided, or if indices have
            wrong shape/type
    """
    if idx is not None and mask is not None:
        raise ValueError(f"Provide either {kind}_idx or {kind}_mask, not both.")
    if mask is not None:
        idx = torch.where(torch.as_tensor(mask))[0]
    idx = torch.atleast_1d(torch.as_tensor(idx))
    if idx.numel() == 0:  # an empty list becomes float32
        idx = idx.long()
    if idx.ndim != 1:
        raise ValueError(
            f"{kind}_idx has wrong number of dimensions. "
            f"Got {idx.ndim}, expected ndim <= 1"
        )
    if torch.is_floating_point(idx):
        raise ValueError(
            f"Indices must be integers or boolean mask, not dtype={idx.dtype}"
        )
    return idx.long()


def _split_indices(idx: torch.Tensor, sizes: torch.Tensor) -> list[torch.Tensor]:
    """Split indices by the consecutive blocks they fall in, counted from each block.

    Sorts once, so the cost doesn't grow with the number of indices times blocks.

    Args:
        idx: Indices in any order, shape (n_indices,)
        sizes: Number of elements of every block

    Returns:
        The indices within each block, in the order they have in ``idx``
    """
    offsets = _cumsum_with_zero(sizes)
    block_idx = torch.bucketize(idx, offsets[1:], right=True)
    order = torch.argsort(block_idx, stable=True)
    counts = torch.bincount(block_idx, minlength=len(sizes)).tolist()
    # clone, else every block keeps the indices of all blocks alive and copies them
    blocks = (idx - offsets[block_idx])[order].split(counts)
    return [block.clone() for block in blocks]


def _merge_inputs[T: Constraint](cls: type[T], constraints: list[Constraint]) -> list[T]:
    """The constraints of type cls, raising if there are none."""
    matching = [constraint for constraint in constraints if isinstance(constraint, cls)]
    if not matching:
        raise ValueError(f"{cls.__name__}.merge requires at least one {cls.__name__}.")
    return matching


def _mask_constraint_indices(idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cumsum_atom_mask = torch.cumsum(~mask, dim=0)
    new_indices = idx - cumsum_atom_mask[idx]
    mask_indices = torch.where(mask)[0]
    drop_indices = ~torch.isin(idx, mask_indices)
    return new_indices[~drop_indices]


class AtomConstraint(Constraint):
    """Base class for constraints that act on specific atom indices.

    This class provides common functionality for constraints that operate
    on a subset of atoms, identified by their indices.
    """

    def __init__(
        self,
        atom_idx: torch.Tensor | list[int] | None = None,
        atom_mask: torch.Tensor | list[int] | None = None,
    ) -> None:
        """Initialize indexed constraint.

        Args:
            atom_idx: Indices of atoms to constrain. Can be a tensor or list of integers.
            atom_mask: Boolean mask for atoms to constrain.
        """
        self.atom_idx = _as_index_tensor(atom_idx, atom_mask, "atom")

    def _with_idx(self, atom_idx: torch.Tensor) -> Self:
        """Copy with other indices, skipping the checks of __init__ that sync a GPU."""
        new = copy.copy(self)
        new.atom_idx = atom_idx
        return new

    def get_indices(self) -> torch.Tensor:
        """Get the constrained atom indices.

        Returns:
            Tensor of atom indices affected by this constraint
        """
        return self.atom_idx.clone()

    @override
    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Update the constraint to account for atom and system masks.

        Args:
            atom_mask: Boolean mask for atoms to keep
            system_mask: Boolean mask for systems to keep
        """
        indices = _mask_constraint_indices(self.atom_idx, atom_mask)
        return self._with_idx(indices) if len(indices) else None

    @override
    def split(self, n_atoms_per_system: torch.Tensor) -> list[Self | None]:
        """Split into one constraint per system, None where it holds no atoms."""
        return [
            self._with_idx(atom_idx) if len(atom_idx) else None
            for atom_idx in _split_indices(self.atom_idx, n_atoms_per_system)
        ]

    @override
    def reindex(self, atom_offset: int, system_offset: int) -> Self:
        """Return copy with atom indices shifted by atom_offset."""
        return self._with_idx(self.atom_idx + atom_offset)

    @classmethod
    def merge(cls, constraints: list[Constraint]) -> Self:
        """Merge by concatenating already-reindexed atom indices."""
        return cls(torch.cat([c.atom_idx for c in _merge_inputs(cls, constraints)]))

    @override
    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Return a copy with atom indices moved to *device*."""
        return self._with_idx(self.atom_idx.to(device=device))


class SystemConstraint(Constraint):
    """Base class for constraints that act on specific system indices.

    This class provides common functionality for constraints that operate
    on a subset of systems, identified by their indices.
    """

    def __init__(
        self,
        system_idx: torch.Tensor | list[int] | None = None,
        system_mask: torch.Tensor | list[int] | None = None,
    ) -> None:
        """Initialize indexed constraint.

        Args:
            system_idx: Indices of systems to constrain.
                Can be a tensor or list of integers.
            system_mask: Boolean mask for systems to constrain.

        Raises:
            ValueError: If system indices repeat
        """
        self.system_idx = _as_index_tensor(system_idx, system_mask, "system")
        if len(self.system_idx) != len(torch.unique(self.system_idx)):
            raise ValueError("Duplicate system indices found in SystemConstraint.")

    def _with_idx(self, system_idx: torch.Tensor) -> Self:
        """Copy with other indices, skipping the checks of __init__ that sync a GPU."""
        new = copy.copy(self)
        new.system_idx = system_idx
        return new

    @override
    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Update the constraint to account for atom and system masks.

        Args:
            atom_mask: Boolean mask for atoms to keep
            system_mask: Boolean mask for systems to keep
        """
        system_idx = _mask_constraint_indices(self.system_idx, system_mask)
        return self._with_idx(system_idx) if len(system_idx) else None

    @override
    def split(self, n_atoms_per_system: torch.Tensor) -> list[Self | None]:
        """Split into one constraint per system, None where it doesn't act."""
        constrained = set(self.system_idx.tolist())
        return [
            self._with_idx(self.system_idx.new_zeros(1))
            if sys_idx in constrained
            else None
            for sys_idx in range(len(n_atoms_per_system))
        ]

    @override
    def reindex(self, atom_offset: int, system_offset: int) -> Self:
        """Return copy with system indices shifted by system_offset."""
        return self._with_idx(self.system_idx + system_offset)

    @classmethod
    def merge(cls, constraints: list[Constraint]) -> Self:
        """Merge by concatenating already-reindexed system indices."""
        return cls(torch.cat([c.system_idx for c in _merge_inputs(cls, constraints)]))

    @override
    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Return a copy with system indices moved to *device*."""
        return self._with_idx(self.system_idx.to(device=device))


def merge_constraints(
    constraint_lists: Sequence[Sequence[Constraint]],
    num_atoms_per_state: torch.Tensor,
    num_systems_per_state: torch.Tensor | None = None,
) -> list[Constraint]:
    """Merge constraints from multiple states into a single list.

    Each constraint is first reindexed to global coordinates (via ``reindex``),
    then constraints of the same type are merged (via ``merge``).

    Args:
        constraint_lists: List of lists of constraints, one list per state
        num_atoms_per_state: Number of atoms per state
        num_systems_per_state: Number of systems per state. Falls back to 1
            per state if not provided.

    Returns:
        List of merged constraints
    """
    device, dtype = num_atoms_per_state.device, num_atoms_per_state.dtype
    atom_offsets = _cumsum_with_zero(num_atoms_per_state[:-1])
    if num_systems_per_state is None:
        num_systems_per_state = torch.ones(
            len(constraint_lists), device=device, dtype=dtype
        )
    system_offsets = _cumsum_with_zero(num_systems_per_state[:-1])

    # Reindex each constraint to global coordinates, then group by type
    grouped: dict[type[Constraint], list[Constraint]] = defaultdict(list)
    for state_idx, constraint_list in enumerate(constraint_lists):
        a_off = int(atom_offsets[state_idx].item())
        s_off = int(system_offsets[state_idx].item())
        for constraint in constraint_list:
            grouped[type(constraint)].append(constraint.reindex(a_off, s_off))

    return [ctype.merge(cs) for ctype, cs in grouped.items()]


class FixAtoms(AtomConstraint):
    """Constraint that fixes specified atoms in place.

    This constraint prevents the specified atoms from moving by:
    - Resetting their positions to original values
    - Setting their forces to zero
    - Removing 3 degrees of freedom per fixed atom

    Examples:
        Fix atoms with indices [0, 1, 2]:
        >>> constraint = FixAtoms(atom_idx=[0, 1, 2])

        Fix atoms using a boolean mask:
        >>> mask = torch.tensor([True, True, True, False, False])
        >>> constraint = FixAtoms(atom_mask=mask)
    """

    def __init__(
        self,
        atom_idx: torch.Tensor | list[int] | None = None,
        atom_mask: torch.Tensor | list[int] | None = None,
    ) -> None:
        """Initialize FixAtoms constraint and check for duplicate indices."""
        super().__init__(atom_idx=atom_idx, atom_mask=atom_mask)
        if len(self.atom_idx) != len(torch.unique(self.atom_idx)):
            raise ValueError("Duplicate atom indices found in FixAtoms constraint.")

    def get_removed_dof(self, state: SimState) -> torch.Tensor:
        """Each fixed atom removes 3 degrees of freedom (x, y, z motion)."""
        fixed_atoms_per_system = torch.bincount(
            state.system_idx[self.atom_idx], minlength=state.n_systems
        )
        return 3 * fixed_atoms_per_system

    def adjust_positions(self, state: SimState, new_positions: torch.Tensor) -> None:
        """Reset positions of fixed atoms to their current values.

        Args:
            state: Current simulation state
            new_positions: Proposed positions to be adjusted in-place
        """
        new_positions[self.atom_idx] = state.positions[self.atom_idx]

    @override
    def adjust_forces(self, state: SimState, forces: torch.Tensor) -> None:
        """Set forces on fixed atoms to zero.

        Args:
            state: Current simulation state
            forces: Forces to be adjusted in-place
        """
        forces[self.atom_idx] = 0.0

    def __repr__(self) -> str:
        """String representation of the constraint."""
        if len(self.atom_idx) <= 10:
            indices_str = self.atom_idx.tolist()
        else:
            indices_str = f"{self.atom_idx[:5].tolist()}...{self.atom_idx[-5:].tolist()}"
        return f"FixAtoms(indices={indices_str})"


def _movable_atoms(
    state: SimState, constraints: Sequence[Constraint] | None = None
) -> torch.Tensor:
    """Mask of the atoms that FixAtoms does not hold, shape (n_atoms,)."""
    movable = torch.ones(state.n_atoms, dtype=torch.bool, device=state.device)
    for constraint in state.constraints if constraints is None else constraints:
        if isinstance(constraint, FixAtoms):
            movable[constraint.atom_idx] = False
    return movable


class FixCom(SystemConstraint):
    """Constraint that fixes the center of mass of all atoms per system.

    This constraint prevents the center of mass from moving by:
    - Adjusting positions to maintain center of mass position
    - Removing center of mass velocity from momenta
    - Adjusting forces to remove net force
    - Removing 3 degrees of freedom (center of mass translation)

    Only atoms that ``FixAtoms`` does not hold are adjusted. Fixed atoms don't move, so
    the center of mass of the system is fixed if that of its other atoms is, and both
    constraints hold in any order. Custom atom constraints are not taken into account.

    Like ASE's ``FixCom`` it keeps no reference position: every constrained position
    update leaves the center of mass where the state's current positions have it. A cell
    change that scales the atoms, as cell filters and the C-rescale barostats make,
    therefore carries the center of mass along at constant fractional coordinates.
    """

    def get_removed_dof(self, state: SimState) -> torch.Tensor:
        """Fixing the center of mass removes 3 degrees of freedom per system."""
        affected_systems = torch.zeros(
            state.n_systems, dtype=torch.long, device=state.device
        )
        affected_systems[self.system_idx] = 1
        return 3 * affected_systems

    def _ratio_of_sums(
        self, state: SimState, numerator: torch.Tensor, denominator: torch.Tensor
    ) -> torch.Tensor:
        """Per-atom ratio of the sums over each atom's system, 0 if unconstrained."""
        by_system = (state.system_idx, state.n_systems)
        total = _sum_per_system(denominator, *by_system)
        # Without movable atoms both sums are 0 and there is nothing to adjust
        ratio = _sum_per_system(numerator, *by_system) / total.masked_fill(total == 0, 1)
        constrained = torch.zeros_like(ratio)
        constrained[self.system_idx] = ratio[self.system_idx]
        return constrained[state.system_idx]

    def adjust_positions(self, state: SimState, new_positions: torch.Tensor) -> None:
        """Shift the new positions to the center of mass of the state's positions.

        Args:
            state: Current simulation state
            new_positions: Proposed positions to be adjusted in-place
        """
        movable = _movable_atoms(state).unsqueeze(-1)
        masses = state.masses.unsqueeze(-1) * movable
        mass_moments = masses * (state.positions - new_positions)
        com_shift = self._ratio_of_sums(state, mass_moments, masses)
        new_positions += com_shift * movable

    def adjust_momenta(self, state: SimState, momenta: torch.Tensor) -> None:
        """Remove center of mass velocity from momenta.

        Args:
            state: Current simulation state
            momenta: Momenta to be adjusted in-place
        """
        movable = _movable_atoms(state).unsqueeze(-1)
        masses = state.masses.unsqueeze(-1) * movable
        momenta -= self._ratio_of_sums(state, momenta * movable, masses) * masses

    def adjust_forces(self, state: SimState, forces: torch.Tensor) -> None:
        """Remove net force to prevent center of mass acceleration.

        This implements the constraint from Eq. (3) and (7) in
        https://doi.org/10.1021/jp9722824

        Args:
            state: Current simulation state
            forces: Forces to be adjusted in-place
        """
        masses = state.masses.unsqueeze(-1) * _movable_atoms(state).unsqueeze(-1)
        forces -= self._ratio_of_sums(state, forces * masses, masses**2) * masses

    def __repr__(self) -> str:
        """String representation of the constraint."""
        return f"FixCom(system_idx={self.system_idx})"


def count_degrees_of_freedom(
    state: SimState, constraints: list[Constraint] | None = None
) -> torch.Tensor:
    """Count per-system degrees of freedom with compatibility checks.

    This helper computes one DOF value per system. When ``constraints`` are
    supplied, it validates that they are compatible with ``state`` before
    counting.

    Args:
        state: Simulation state
        constraints: Constraints to evaluate. If ``None``, returns unconstrained
            DOF (3 * n_atoms_per_system). Use ``state.get_number_of_degrees_of_freedom()``
            to count with state-attached constraints.

    Returns:
        Degrees of freedom per system as a tensor of shape (n_systems,)
    """
    if constraints is not None:
        validate_constraints(constraints, state)
    return torch.clamp(_dof_per_system(state, constraints), min=0)


def _dof_per_system(
    state: SimState, constraints: list[Constraint] | None = None
) -> torch.Tensor:
    """Compute unconstrained-minus-removed DOF per system."""
    dof_per_system = 3 * state.n_atoms_per_system
    if constraints is not None:
        for constraint in constraints:
            dof_per_system -= constraint.get_removed_dof(state)
        for constraint in constraints:
            if isinstance(constraint, FixSymmetry):  # what others remove as well
                dof_per_system += constraint.shared_dof(state, constraints)
    return dof_per_system


def check_no_index_out_of_bounds(
    indices: torch.Tensor, max_state_indices: int, constraint_name: str
) -> None:
    """Check that constraint indices are within bounds of the state.

    Negative indices are out of bounds too: they would change meaning once the state
    is split or concatenated.
    """
    if len(indices) == 0:
        return
    lowest, highest = torch.stack(indices.aminmax()).tolist()
    if lowest < 0 or highest >= max_state_indices:
        raise ValueError(
            f"Constraint {constraint_name} has indices from {lowest} to {highest}, "
            f"but the state only has indices from 0 to {max_state_indices - 1}"
        )


def validate_constraints(constraints: list[Constraint], state: SimState) -> None:
    """Validate constraints for potential issues and incompatibilities.

    This function checks for:
    1. Overlapping atom indices across multiple constraints
    2. Constraint indices that are out of bounds
    3. Several ``FixCom`` or ``FixSymmetry`` on a system, which don't add up
    4. ``FixSymmetry`` operations for another number of atoms, or that map fixed atoms
       to mobile ones

    Args:
        constraints: List of constraints to validate
        state: SimState to check against

    Raises:
        ValueError: If constraint indices are out of bounds or constraints conflict

    Warns:
        UserWarning: If constraints may lead to unexpected behavior
    """
    atom_idx: list[torch.Tensor] = []
    system_idx: dict[str, list[torch.Tensor]] = defaultdict(list)
    for constraint in constraints:
        name = type(constraint).__name__
        if isinstance(constraint, AtomConstraint):
            check_no_index_out_of_bounds(constraint.atom_idx, state.n_atoms, name)
            atom_idx.append(constraint.atom_idx)
        elif isinstance(constraint, SystemConstraint):
            check_no_index_out_of_bounds(constraint.system_idx, state.n_systems, name)
            if isinstance(constraint, FixCom | FixSymmetry):
                system_idx[name].append(constraint.system_idx)

    # these checks index atoms by all constraints, so all indices must be valid
    for symmetry in [con for con in constraints if isinstance(con, FixSymmetry)]:
        symmetry.check_n_atoms(state)
        if symmetry.do_adjust_positions:  # else atoms may lose their symmetry
            symmetry.check_fixed_atoms(state, constraints)

    for name, indices in system_idx.items():
        if _any_repeats(indices):
            raise ValueError(f"Several {name} constraints act on the same system")
    if _any_repeats(atom_idx):
        msg = (
            "Multiple constraints are acting on the same atoms. "
            "This may lead to unexpected behavior."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        logger.warning(msg)


def _any_repeats(indices: list[torch.Tensor]) -> bool:
    """Whether several constraints, whose own indices are unique, share an index."""
    return len(indices) > 1 and len(torch.cat(indices).unique()) < sum(map(len, indices))


class FixSymmetry(SystemConstraint):
    """Preserve spacegroup symmetry during optimization.

    Symmetrizes forces/momenta as rank-1 tensors and stress/cell deformation
    as rank-2 tensors using the crystal's symmetry operations. Each system in
    a batch can have different symmetry operations.

    Forces and stress are always symmetrized. Position and cell symmetrization
    can be toggled via ``adjust_positions`` and ``adjust_cell``.

    In molecular dynamics, only the displacements that keep the symmetry are degrees of
    freedom. Many crystals have none, as all their atoms sit where symmetry holds them.
    """

    rotations: list[torch.Tensor]
    symm_maps: list[torch.Tensor]
    do_adjust_positions: bool
    do_adjust_cell: bool
    _made_average: SymmetryAverage | None

    def __init__(
        self,
        rotations: list[torch.Tensor],
        symm_maps: list[torch.Tensor],
        system_idx: torch.Tensor | None = None,
        *,
        adjust_positions: bool = True,
        adjust_cell: bool = True,
    ) -> None:
        """Initialize FixSymmetry constraint.

        Args:
            rotations: Rotation tensors per system, each (n_ops, 3, 3).
            symm_maps: Atom mapping tensors per system, each (n_ops, n_atoms).
            system_idx: System indices (defaults to 0..n_systems-1).
            adjust_positions: Whether to symmetrize position displacements.
            adjust_cell: Whether to symmetrize cell/stress adjustments.
        """
        n_systems = len(rotations)
        if len(symm_maps) != n_systems:
            raise ValueError(
                f"rotations and symm_maps length mismatch: "
                f"{n_systems} vs {len(symm_maps)}"
            )
        if system_idx is None:
            device = rotations[0].device if rotations else torch.device("cpu")
            system_idx = torch.arange(n_systems, device=device)
        if len(system_idx) != n_systems:
            raise ValueError(
                f"system_idx length ({len(system_idx)}) != n_systems ({n_systems})"
            )

        super().__init__(system_idx=system_idx)
        self.rotations = rotations
        self.symm_maps = symm_maps
        self.do_adjust_positions = adjust_positions
        self.do_adjust_cell = adjust_cell

    def __setattr__(self, name: str, value: object) -> None:
        """Drop the average made from operations that are replaced."""
        super().__setattr__(name, value)
        if name in {"rotations", "symm_maps"}:
            self._made_average = None

    def _average(self, dtype: torch.dtype) -> SymmetryAverage:
        """The average over the operations of all constrained systems at once.

        Made on first use and kept, also by copies, slices and merged constraints.
        """
        if self._made_average is None:
            operations = zip(self.rotations, self.symm_maps, strict=True)
            self._made_average = SymmetryAverage.join(
                list(starmap(SymmetryAverage.from_operations, operations))
            )
        return self._made_average.to(dtype=dtype)

    def _atom_idx(self, state: SimState, average: SymmetryAverage) -> torch.Tensor:
        """The constrained atoms, in the order of the average."""
        first_atoms = _cumsum_with_zero(state.n_atoms_per_system)[self.system_idx]
        return first_atoms[average.system] + average.local_idx

    @classmethod
    def from_state(
        cls,
        state: SimState,
        symprec: float = 0.01,
        *,
        adjust_positions: bool = True,
        adjust_cell: bool = True,
        refine_symmetry_state: bool = True,
        angle_tolerance: float | None = None,
    ) -> Self:
        """Create from SimState, optionally refining to ideal symmetry first.

        Warning:
            When ``refine_symmetry_state=True`` (default), the input state is
            **mutated in-place** to have ideal symmetric positions and cell.

        Args:
            state: SimState containing one or more systems.
            symprec: Symmetry precision for moyopy.
            adjust_positions: Whether to symmetrize position displacements.
            adjust_cell: Whether to symmetrize cell/stress adjustments.
            refine_symmetry_state: Whether to refine positions/cell to ideal values.
            angle_tolerance: Angle tolerance in radians for moyopy symmetry
                detection. If None, moyopy uses its default behaviour.
        """
        try:
            import moyopy  # noqa: F401
        except ImportError:
            raise ImportError(
                "moyopy required for FixSymmetry: uv pip install moyopy"
            ) from None

        from torch_sim.symmetrize import prep_symmetry, refine_and_prep_symmetry

        rotations, symm_maps = [], []
        cumsum = _cumsum_with_zero(state.n_atoms_per_system)
        tols = {"symprec": symprec, "angle_tolerance": angle_tolerance}

        for sys_idx in range(state.n_systems):
            start, end = cumsum[sys_idx].item(), cumsum[sys_idx + 1].item()
            cell = state.row_vector_cell[sys_idx]
            pos, nums = state.positions[start:end], state.atomic_numbers[start:end]

            if refine_symmetry_state:
                # Single moyopy call: refine + get symmetry ops in one pass
                cell, pos, rots, smap = refine_and_prep_symmetry(cell, pos, nums, **tols)
                state.cell[sys_idx] = cell.mT  # row→column vector convention
                state.positions[start:end] = pos
            else:
                rots, smap = prep_symmetry(cell, pos, nums, **tols)

            rotations.append(rots)
            symm_maps.append(smap)

        return cls(
            rotations,
            symm_maps,
            system_idx=torch.arange(state.n_systems, device=state.device),
            adjust_positions=adjust_positions,
            adjust_cell=adjust_cell,
        )

    def check_n_atoms(self, state: SimState) -> None:
        """Raise a ValueError if the operations are for another number of atoms."""
        n_atoms = state.n_atoms_per_system[self.system_idx].tolist()
        n_mapped = [symm_map.shape[1] for symm_map in self.symm_maps]
        if n_atoms != n_mapped:
            raise ValueError(
                f"FixSymmetry maps {n_mapped} atoms of systems with {n_atoms} atoms"
            )

    def check_fixed_atoms(self, state: SimState, constraints: list[Constraint]) -> None:
        """Raise a ValueError if a symmetry operation maps fixed atoms to mobile ones."""
        if not any(isinstance(constraint, FixAtoms) for constraint in constraints):
            return
        average = self._average(state.dtype)
        is_fixed = ~_movable_atoms(state, constraints)[self._atom_idx(state, average)]
        orbit = average.orbit
        n_fixed = torch.zeros_like(orbit).index_add_(0, orbit, is_fixed.long())
        n_atoms = torch.zeros_like(orbit).index_add_(0, orbit, torch.ones_like(orbit))
        partly_fixed = (n_fixed > 0) & (n_fixed < n_atoms)
        if partly_fixed.any():
            systems = self.system_idx[average.system[partly_fixed]].unique().tolist()
            raise ValueError(
                f"FixSymmetry can't keep the symmetry of systems {systems}, as FixAtoms "
                "fixes atoms that are equivalent to mobile ones. Fix all equivalent "
                "atoms or none."
            )

    def adjust_forces(self, state: SimState, forces: torch.Tensor) -> None:
        """Symmetrize forces according to crystal symmetry."""
        self._symmetrize_rank1(state, forces)

    def adjust_positions(self, state: SimState, new_positions: torch.Tensor) -> None:
        """Symmetrize position displacements (skipped if do_adjust_positions=False)."""
        if not self.do_adjust_positions:
            return
        displacement = new_positions - state.positions
        self._symmetrize_rank1(state, displacement)
        new_positions[:] = state.positions + displacement

    def adjust_stress(self, state: SimState, stress: torch.Tensor) -> None:
        """Symmetrize stress tensor in-place.

        Always runs (like adjust_forces), independent of do_adjust_cell.
        """
        stress[self.system_idx] = self._average(stress.dtype).of_tensors(
            stress[self.system_idx], state.row_vector_cell[self.system_idx]
        )

    def adjust_cell(
        self, state: SimState, cell: torch.Tensor, max_delta_component: float = 0.25
    ) -> None:
        """Symmetrize cell deformation gradient in-place.

        Computes ``F = inv(cell) @ new_cell_row``, symmetrizes ``F - I`` as a
        rank-2 tensor, then reconstructs ``cell @ (sym(F-I) + I)``.

        Per-step deformation is clamped at max_delta_component to avoid
        ill-conditioned symmetrization, matching the ASE FixSymmetry behaviour.

        Args:
            state: Current simulation state.
            cell: Cell tensor (n_systems, 3, 3) in column vector convention.
            max_delta_component: Maximum component of the per-step deformation
                gradient to allow.

        Raises:
            RuntimeError: If deformation gradient contains NaN or Inf.
        """
        if not self.do_adjust_cell:
            return

        identity = torch.eye(3, device=state.device, dtype=state.dtype)
        lattices = state.row_vector_cell[self.system_idx]
        # Per-step deformation: clamp large steps to avoid ill-conditioned
        # symmetrization while still making progress.
        deform_delta = torch.linalg.solve(lattices, cell[self.system_idx].mT) - identity
        max_delta = deform_delta.abs().amax(dim=(1, 2))
        if not (is_finite := max_delta.isfinite()).all():
            raise RuntimeError(
                "FixSymmetry: the deformation gradient isn't finite in systems "
                f"{self.system_idx[~is_finite].tolist()}, "
                "cell may be singular or ill-conditioned."
            )
        shrink = (max_delta_component / max_delta).clamp(max=1)
        sym_delta = self._average(state.dtype).of_tensors(
            deform_delta * shrink[:, None, None], lattices
        )
        cell[self.system_idx] = (lattices @ (sym_delta + identity)).mT

    def _symmetrize_rank1(self, state: SimState, vectors: torch.Tensor) -> None:
        """Symmetrize one vector per atom in-place in each constrained system."""
        average = self._average(vectors.dtype)
        atom_idx = self._atom_idx(state, average)
        lattices = state.row_vector_cell[self.system_idx]
        to_frac = torch.linalg.inv(lattices)[average.system]
        frac = torch.einsum("ni,nij->nj", vectors[atom_idx], to_frac)
        vectors[atom_idx] = torch.einsum(
            "ni,nij->nj", average.of_vectors(frac), lattices[average.system]
        )

    def _count_dof(self, state: SimState, dof: torch.Tensor) -> torch.Tensor:
        """Sum over the constrained atoms' ``dof`` by system, 0 for other systems."""
        average = self._average(state.dtype)
        counts = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
        return counts.index_add_(0, self.system_idx[average.system], dof)

    def get_removed_dof(self, state: SimState) -> torch.Tensor:
        """All but the displacements that keep the symmetry.

        Their number is the trace of the average over all operations: the mean of
        trace(rotation) times the number of atoms that the operation leaves in place.
        """
        return self._count_dof(state, 3 - self._average(state.dtype).orbit_dof)

    def shared_dof(
        self, state: SimState, constraints: Sequence[Constraint]
    ) -> torch.Tensor:
        """Degrees of freedom per system that ``constraints`` remove as well.

        Raises:
            ValueError: If atoms are fixed that are equivalent to mobile ones, as the
                two constraints then undo each other's work in every step
        """
        constraints = list(constraints)
        self.check_fixed_atoms(state, constraints)
        average = self._average(state.dtype)
        is_fixed = ~_movable_atoms(state, constraints)[self._atom_idx(state, average)]
        shared = self._count_dof(state, (3 - average.orbit_dof) * is_fixed)
        for constraint in constraints:
            if isinstance(constraint, FixCom):
                shared += (3 - self.com_dof(state)) * (
                    constraint.get_removed_dof(state) > 0
                )
        return shared

    def com_dof(self, state: SimState) -> torch.Tensor:
        """Directions per system in which its center of mass may move, 3 if any."""
        com_dof = torch.full((state.n_systems,), 3, device=state.device)
        com_dof[self.system_idx] = self._average(state.dtype).com_dof
        return com_dof

    def _replace(
        self,
        rotations: list[torch.Tensor],
        symm_maps: list[torch.Tensor],
        average: SymmetryAverage | None,
        system_idx: torch.Tensor,
    ) -> Self:
        """New constraint with these operations and the same adjust settings."""
        new = self._with_idx(system_idx)
        new.rotations, new.symm_maps = rotations, symm_maps
        new._made_average = average  # noqa: SLF001
        return new

    def to(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        """Return a copy with tensors moved to *device*/*dtype*."""
        moved = super().to(device)
        moved.rotations = [r.to(device=device, dtype=dtype) for r in self.rotations]
        moved.symm_maps = [s.to(device=device) for s in self.symm_maps]
        average = self._made_average
        if average is not None:  # made anew in another dtype, as casts lose digits
            same_dtype = dtype in {None, average.weights.dtype}
            moved._made_average = average.to(device) if same_dtype else None  # noqa: SLF001
        return moved

    @classmethod
    def merge(cls, constraints: list[Constraint]) -> Self:
        """Merge by concatenating rotations, symm_maps, and system indices."""
        fix_sym_constraints = _merge_inputs(cls, constraints)
        if any(
            c.do_adjust_positions != fix_sym_constraints[0].do_adjust_positions
            or c.do_adjust_cell != fix_sym_constraints[0].do_adjust_cell
            for c in fix_sym_constraints[1:]
        ):
            raise ValueError(
                "Cannot merge FixSymmetry constraints with different "
                "adjust_positions/adjust_cell settings"
            )
        average = None
        if any(c._made_average is not None for c in fix_sym_constraints):  # noqa: SLF001
            dtype = fix_sym_constraints[0].rotations[0].dtype
            average = SymmetryAverage.join(
                [c._average(dtype) for c in fix_sym_constraints]  # noqa: SLF001
            )
        return fix_sym_constraints[0]._replace(
            [r for c in fix_sym_constraints for r in c.rotations],
            [s for c in fix_sym_constraints for s in c.symm_maps],
            average,
            torch.cat([c.system_idx for c in fix_sym_constraints]),
        )

    @override
    def select_constraint(
        self,
        atom_mask: torch.Tensor,
        system_mask: torch.Tensor,
    ) -> Self | None:
        """Select constraint for systems matching the mask."""
        keep = torch.where(system_mask)[0]
        mask = torch.isin(self.system_idx, keep)
        if not mask.any():
            return None
        local_idx = mask.nonzero(as_tuple=False).flatten().tolist()
        average = self._made_average and self._made_average.select(mask)
        return self._replace(
            [self.rotations[idx] for idx in local_idx],
            [self.symm_maps[idx] for idx in local_idx],
            average,
            _mask_constraint_indices(self.system_idx[mask], system_mask),
        )

    @override
    def split(self, n_atoms_per_system: torch.Tensor) -> list[Self | None]:
        """Split into one constraint per system, None where it doesn't act."""
        split: list[Self | None] = [None] * len(n_atoms_per_system)
        averages: list[SymmetryAverage | None] = [None] * len(self.rotations)
        if self._made_average is not None:
            averages = list(self._made_average.split())
        for sys_idx, rotations, symm_map, average in zip(
            self.system_idx.tolist(),
            self.rotations,
            self.symm_maps,
            averages,
            strict=True,
        ):
            split[sys_idx] = self._replace(
                [rotations], [symm_map], average, self.system_idx.new_zeros(1)
            )
        return split

    def __repr__(self) -> str:
        """String representation."""
        n_ops = [r.shape[0] for r in self.rotations]
        ops = str(n_ops) if len(n_ops) <= 3 else f"[{n_ops[0]}, ..., {n_ops[-1]}]"
        return (
            f"FixSymmetry(n_systems={len(self.rotations)}, n_ops={ops}, "
            f"adjust_positions={self.do_adjust_positions}, "
            f"adjust_cell={self.do_adjust_cell})"
        )
