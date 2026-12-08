"""The core state representation.

The main SimState class represents atomistic systems with support for batched
operations and conversion to/from various atomistic formats.
"""

import copy
import functools
import importlib
import itertools
import typing
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import torch
from torch._prims_common import DeviceLikeType

import torch_sim as ts
from torch_sim.typing import AtomExtras, PRNGLike, StateLike, SystemExtras


if TYPE_CHECKING:
    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from pymatgen.core import Structure

from torch_sim.constraints import (
    Constraint,
    _dof_per_system,
    merge_constraints,
    validate_constraints,
)


# Canonical model output keys that are handled explicitly by integrators/runners
_CANONICAL_MODEL_KEYS = frozenset({"energy", "forces", "stress"})


def coerce_prng(rng: PRNGLike, device: DeviceLikeType | None) -> torch.Generator:
    """Coerce an int seed or existing Generator into a ``torch.Generator``.

    Args:
        rng: An int seed, an existing ``torch.Generator``, or None to draw a seed
            from torch's global generator.
        device: Target device for the returned generator.

    Returns:
        A ``torch.Generator`` on *device*.
    """
    if isinstance(rng, torch.Generator):
        if rng.device == device:
            return rng
        new_generator = torch.Generator(device=device)
        new_generator.set_state(rng.get_state())
        return new_generator

    if isinstance(rng, int):
        generator = torch.Generator(device=device)
        generator.manual_seed(rng)
        return generator

    if rng is None:
        # Seed from torch's global generator, so torch.manual_seed() controls it
        seed = int(torch.randint(2**62, (1,)))
        return torch.Generator(device=device).manual_seed(seed)

    raise ValueError(f"Invalid rng type: {type(rng)}")


def require_system_idx(system_idx: torch.Tensor | None) -> torch.Tensor:
    """Return non-null system indices or raise with a clear invariant message."""
    if system_idx is None:
        raise RuntimeError("system_idx is set by SimState.__post_init__")
    return system_idx


# Appended to group-layout errors: how to build valid groups from arbitrary labels
_GROUP_LAYOUT_FIX = (
    ". To group systems by arbitrary labels, reorder them first: "
    "`_, groups = torch.unique(labels, return_inverse=True); "
    "order = torch.argsort(groups, stable=True); state = state[order]; "
    "state.group_idx = groups[order]`"
)


def _validate_group_idx(value: torch.Tensor, n_systems: int) -> int:
    """Validate ``group_idx`` and return ``n_groups``.

    Groups are numbered from 0 and each one is a contiguous block of systems, the
    layout that ``concatenate_states`` builds and that batching and splitting rely on.
    """
    if value.shape != (n_systems,):
        raise ValueError(
            f"Group indices must have shape (n_systems={n_systems},), "
            f"got {tuple(value.shape)}"
        )
    if n_systems <= 1:  # the common single-system state needs no step check
        if n_systems == 1 and value.item() != 0:
            raise ValueError("Group indices must be consecutive integers starting from 0")
        return n_systems
    steps = value.diff()
    bad_steps = ((steps < 0) | (steps > 1)).any().long()
    first, last, bad = torch.stack([value[0], value[-1], bad_steps]).tolist()
    if first != 0 or bad:
        raise ValueError(
            "Group indices must be consecutive integers starting from 0, with each "
            "group a contiguous block of systems" + _GROUP_LAYOUT_FIX
        )
    return last + 1


def _is_atom_extra(key: str, leading: int, n_atoms: int, n_systems: int | None) -> bool:
    """Whether an extra with leading dimension ``leading`` is per-atom.

    Ambiguous keys (``n_atoms == n_systems``) default to per-atom, except known
    :class:`SystemExtras` names, e.g. the charge and spin of an isolated atom.
    """
    if leading == n_systems and key in SystemExtras:
        return False
    return leading == n_atoms


def _wrap_init_for_extras(cls: type) -> None:
    """Wrap a dataclass __init__ to route unknown kwargs into extras dicts.

    Unknown tensor kwargs are classified by leading dimension into
    ``_atom_extras`` (leading dim == n_atoms) or ``_system_extras``
    (leading dim == n_systems). When ambiguous (n_atoms == n_systems),
    :func:`_is_atom_extra` decides, matching ``store_model_extras``.
    """
    original_init = cls.__init__
    all_fields = {f.name for f in fields(cls)}

    @functools.wraps(original_init)
    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        sys_extras = kwargs.get("_system_extras")
        if sys_extras is None:
            sys_extras = {}
            kwargs["_system_extras"] = sys_extras
        atom_extras = kwargs.get("_atom_extras")
        if atom_extras is None:
            atom_extras = {}
            kwargs["_atom_extras"] = atom_extras
        positions = kwargs.get("positions")
        cell = kwargs.get("cell")
        n_atoms = positions.shape[0] if positions is not None else None
        # an unbatched (3, 3) cell is a single system
        n_systems = (cell.shape[0] if cell.ndim == 3 else 1) if cell is not None else None
        unknown = [k for k in kwargs if k not in all_fields]
        for key in unknown:
            val = kwargs.pop(key)
            if val is None:
                continue
            if (
                isinstance(val, torch.Tensor)
                and val.ndim > 0
                and n_atoms is not None
                and _is_atom_extra(key, val.shape[0], n_atoms, n_systems)
            ):
                atom_extras[key] = val
            else:
                sys_extras[key] = val
        original_init(self, *args, **kwargs)

    cls.__init__ = _wrapped_init  # type: ignore[assignment]


@dataclass(kw_only=True)  # noqa: PLR0904
class SimState:
    """State representation for atomistic systems with batched operations support.

    Contains the fundamental properties needed to describe an atomistic system:
    positions, masses, unit cell, periodic boundary conditions, and atomic numbers.
    Supports batched operations where multiple atomistic systems can be processed
    simultaneously, managed through system indices.

    States support slicing, cloning, splitting, popping, and movement to other
    data structures or devices. Slicing is supported through fancy indexing,
    e.g. `state[[0, 1, 2]]` will return a new state containing only the first three
    systems. The other operations are available through the `pop`, `split`, `clone`,
    and `to` methods.

    Attributes:
        positions (torch.Tensor): Atomic positions with shape (n_atoms, 3)
        masses (torch.Tensor): Atomic masses with shape (n_atoms,)
        cell (torch.Tensor): Unit cell vectors with shape (n_systems, 3, 3).
            Note that we use a column vector convention, i.e. the cell vectors are
            stored as `[[a1, b1, c1], [a2, b2, c2], [a3, b3, c3]]` as opposed to
            the row vector convention `[[a1, a2, a3], [b1, b2, b3], [c1, c2, c3]]`
            used by ASE.
        pbc (bool | list[bool] | torch.Tensor): indicates periodic boundary
            conditions per system and axis, stored with shape (n_systems, 3).
            A boolean, a list of three booleans, or a tensor of shape (3,) is
            broadcast to all systems.
        atomic_numbers (torch.Tensor): Atomic numbers with shape (n_atoms,)
        system_idx (torch.Tensor): Maps each atom index to its system index.
            Has shape (n_atoms,), must be unique consecutive integers starting from 0.
        group_idx (torch.Tensor): Maps each system index to its optimizer group index.
            Has shape (n_systems,), numbered from 0 with each group a contiguous
            block of systems. Defaults to one group per system.
        constraints (list["Constraint"] | None): List of constraints applied to the
            system. Constraints affect degrees of freedom and modify positions.

    Properties:
        wrap_positions (torch.Tensor): Positions wrapped according to periodic boundary
            conditions
        device (torch.device): Device of the positions tensor
        dtype (torch.dtype): Data type of the positions tensor
        n_atoms (int): Total number of atoms across all systems
        n_systems (int): Number of unique systems in the system

    Notes:
        - positions, masses, and atomic_numbers must have shape (n_atoms, 3).
        - cell must be in the conventional matrix form.
        - system indices must be unique consecutive integers starting from 0.
        - Optimizer groups (`group_idx`): individual cells/frames are indexed by
          ``system_idx``, while ``group_idx`` binds consecutive coupled systems (such
          as the images of a Nudged Elastic Band path) into a single optimizer and
          autobatching unit. Optimizers like FIRE adapt velocities and step sizes
          per group, and autobatchers keep all systems of a group together while
          batching independent groups simultaneously. Gradient descent, BFGS and
          L-BFGS still step each system on its own: a group only converges and
          batches together, so a system that converged early keeps stepping until
          its whole group has. Defaults to one group per system
          (``0..n_systems-1``).

    Examples:
        >>> state = initialize_state(
        ...     [ase_atoms_1, ase_atoms_2, ase_atoms_3], device, dtype
        ... )
        >>> state.n_systems
        3
        >>> new_state = state[[0, 1]]
        >>> new_state.n_systems
        2
        >>> cloned_state = state.clone()
    """

    positions: torch.Tensor
    masses: torch.Tensor
    cell: torch.Tensor
    atomic_numbers: torch.Tensor
    system_idx: torch.Tensor = field(default=None)  # type: ignore[assignment]  # coerced from None by __setattr__
    pbc: torch.Tensor  # coerced from bool/list[bool] by __setattr__
    group_idx: torch.Tensor = field(default=None)  # type: ignore[assignment]  # coerced from None by __setattr__
    _constraints: list["Constraint"] = field(default_factory=list)
    _system_extras: dict[str, torch.Tensor] = field(default_factory=dict)
    _atom_extras: dict[str, torch.Tensor] = field(default_factory=dict)
    _rng: PRNGLike = field(default=None, repr=False)

    if TYPE_CHECKING:

        def __init__(  # noqa: D107
            self,
            *,
            positions: torch.Tensor,
            masses: torch.Tensor,
            cell: torch.Tensor,
            atomic_numbers: torch.Tensor,
            pbc: torch.Tensor | list[bool] | bool,
            system_idx: torch.Tensor | None = None,
            group_idx: torch.Tensor | None = None,
            _constraints: list[Constraint] | None = None,
            _rng: PRNGLike = None,
            **kwargs: Any,
        ) -> None: ...

    _atom_attributes: ClassVar[set[str]] = {
        "positions",
        "masses",
        "atomic_numbers",
        "system_idx",
    }
    _system_attributes: ClassVar[set[str]] = {"cell", "pbc", "group_idx"}
    _group_attributes: ClassVar[set[str]] = set()
    _global_attributes: ClassVar[set[str]] = {"_rng"}

    @property
    def rng(self) -> torch.Generator:
        """Lazily initialized per-state RNG on the state's device."""
        self._rng = coerce_prng(self._rng, self.device)
        return self._rng

    @rng.setter
    def rng(self, value: PRNGLike) -> None:
        self._rng = value

    def __setattr__(self, name: str, value: object) -> None:  # noqa: C901
        """Coerce pbc and system_idx on every assignment.

        Routes writes to existing extras keys back into their extras dict.
        """
        if not name.startswith("_"):
            for extras_attr in ("_system_extras", "_atom_extras"):
                try:
                    extras = object.__getattribute__(self, extras_attr)
                except AttributeError:
                    continue
                if name in extras:
                    if value is not None:
                        extras[name] = value
                    else:
                        del extras[name]
                    return
        if name == "pbc":
            value = torch.as_tensor(
                [value] * 3 if isinstance(value, bool) else value, device=self.device
            )
            if value.dtype != torch.bool:
                raise TypeError(f"pbc must be a boolean tensor, got {value.dtype}")
            # Broadcast a single (3,) row to all systems. pbc is declared after
            # system_idx, so n_systems is available already during __init__.
            if value.shape == (3,) and getattr(self, "system_idx", None) is not None:
                # cell may still be a single (3, 3) matrix until __post_init__
                n_systems = self.cell.shape[0] if self.cell.ndim == 3 else 1
                value = value.unsqueeze(0).expand(n_systems, -1).contiguous()
            if "_n_groups" in self.__dict__:  # after __post_init__
                ts.transforms.check_pbc_shape(value, self.n_systems)
        elif name == "system_idx":
            if value is None:
                if hasattr(self, "positions"):
                    value = torch.zeros(
                        self.n_atoms, device=self.device, dtype=torch.int64
                    )
            elif isinstance(value, torch.Tensor) and value.numel() > 0:
                # atoms must be grouped by system in ascending order: 0, ..., 0, 1, ...
                steps = value.diff()
                if value[0] != 0 or ((steps < 0) | (steps > 1)).any():
                    raise ValueError("System indices must be unique consecutive integers")
        elif name == "group_idx" and (value is not None or "_n_groups" in self.__dict__):
            if value is None:  # back to the default of one group per system
                value = torch.arange(self.n_systems, device=self.device)
            elif not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value, device=self.__dict__["positions"].device)
            if (
                value.is_floating_point()
                or value.is_complex()
                or value.dtype == torch.bool
            ):
                raise TypeError(f"Group indices must be integers, got {value.dtype}")
            value = value.to(dtype=torch.int64)
            # __post_init__ validates the initial value, later assignments here
            if "_n_groups" in self.__dict__:
                n_groups = _validate_group_idx(value, self.n_systems)
                for attr_name in self._group_attributes:
                    attr_val = self.__dict__.get(attr_name)
                    if isinstance(attr_val, torch.Tensor) and len(attr_val) != n_groups:
                        raise ValueError(
                            f"Group attribute '{attr_name}' leading dim must be "
                            f"n_groups={n_groups}, got {attr_val.shape[0]}"
                        )
                object.__setattr__(self, "_n_groups", n_groups)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:  # noqa: C901
        """Initialize the SimState and validate the arguments."""
        # Check that positions, masses and atomic numbers have compatible shapes
        shapes = [
            getattr(self, attr).shape[0]
            for attr in ("positions", "masses", "atomic_numbers")
        ]

        if len(set(shapes)) > 1:
            raise ValueError(
                f"Incompatible shapes: positions {shapes[0]}, "
                f"masses {shapes[1]}, atomic_numbers {shapes[2]}"
            )

        # Get n_systems from system_idx (now guaranteed to be non-None)
        _, counts = torch.unique_consecutive(self.system_idx, return_counts=True)
        n_systems = len(counts)

        if self.cell.ndim != 3:
            self.cell = self.cell.unsqueeze(0)

        if self.cell.shape[-2:] != (3, 3):
            raise ValueError("Cell must have shape (n_systems, 3, 3)")

        if self.cell.shape[0] != n_systems:
            raise ValueError(
                f"Cell must have shape (n_systems={n_systems}, 3, 3), "
                f"got {self.cell.shape}"
            )
        if self.group_idx is None:
            group_idx = torch.arange(n_systems, device=self.device)
            object.__setattr__(self, "group_idx", group_idx)
            n_groups = n_systems
        else:
            n_groups = _validate_group_idx(self.group_idx, n_systems)
        object.__setattr__(self, "_n_groups", n_groups)

        if self.constraints:
            validate_constraints(self.constraints, state=self)

        ts.transforms.check_pbc_shape(self.pbc, n_systems)

        # if devices aren't all the same, raise an error, in a clean way
        devices = {
            attr: getattr(self, attr).device
            for attr in (
                "positions",
                "masses",
                "cell",
                "atomic_numbers",
                "pbc",
                "system_idx",
                "group_idx",
            )
        }
        if len(set(devices.values())) > 1:
            raise ValueError("All tensors must be on the same device")

        # Validate extras shapes and prevent shadowing
        all_attrs = self._get_all_attributes()
        for key, val in self._system_extras.items():
            if key in all_attrs or hasattr(type(self), key):
                raise ValueError(f"System extra '{key}' shadows an existing attribute")
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"System extra '{key}' must be a torch.Tensor")
            if val.shape[0] != n_systems:
                raise ValueError(
                    f"System extra '{key}' leading dim must be "
                    f"n_systems={n_systems}, got {val.shape[0]}"
                )
        for name, val in get_attrs_for_scope(self, "per-group"):
            if not isinstance(val, torch.Tensor):
                continue
            if val.shape[0] != self.n_groups:
                raise ValueError(
                    f"Group attribute '{name}' leading dim must be "
                    f"n_groups={self.n_groups}, got {val.shape[0]}"
                )
        for key, val in self._atom_extras.items():
            if key in all_attrs or hasattr(type(self), key):
                raise ValueError(f"Atom extra '{key}' shadows an existing attribute")
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"Atom extra '{key}' must be a torch.Tensor")
            if val.shape[0] != self.n_atoms:
                raise ValueError(
                    f"Atom extra '{key}' leading dim must be "
                    f"n_atoms={self.n_atoms}, got {val.shape[0]}"
                )

    @classmethod
    def _get_all_attributes(cls) -> set[str]:
        """Get all attributes of the SimState."""
        return (
            cls._atom_attributes
            | cls._system_attributes
            | cls._group_attributes
            | cls._global_attributes
            | {"_constraints", "_system_extras", "_atom_extras"}
        )

    def __getattr__(self, name: str) -> torch.Tensor:
        """Allow attribute-style access to extras dict entries.

        Only called by Python as a fallback after normal lookup (descriptors,
        instance __dict__, class attributes) fails, so real fields like
        ``positions`` and properties like ``n_atoms`` never reach this method.
        The return type is ``torch.Tensor`` because extras dicts only hold tensors.
        """
        # Guard: don't look up private attrs in extras (avoids recursion during init)
        if name.startswith("_"):
            raise AttributeError(name)
        for extras_attr in ("_system_extras", "_atom_extras"):
            try:
                extras = object.__getattribute__(self, extras_attr)
            except AttributeError:
                continue
            if name in extras:
                return extras[name]

        # Raise AttributeError so that Python's getattr(obj, name, default),
        # hasattr(obj, name), and other descriptor-protocol machinery work correctly.
        raise AttributeError(
            f"'{type(self).__name__}' has no attribute or extra '{name}'"
        )

    @property
    def system_extras(self) -> dict[str, torch.Tensor]:
        """The system extras."""
        return self._system_extras

    @property
    def atom_extras(self) -> dict[str, torch.Tensor]:
        """The atom extras."""
        return self._atom_extras

    def has_extras(self, key: str) -> bool:
        """Check if an extras key exists."""
        return key in self._system_extras or key in self._atom_extras

    def store_model_extras(self, model_output: dict[str, torch.Tensor]) -> None:
        """Store non-canonical model outputs into state extras (in-place).

        Any key in *model_output* that is not in ``{"energy", "forces", "stress"}``
        is classified by its leading dimension:

        * ``n_atoms``  → stored in ``_atom_extras``
        * ``n_systems`` → stored in ``_system_extras``
        * otherwise     → skipped (ambiguity or scalar)

        When ``n_atoms == n_systems`` (single-atom systems), the tensor is stored as
        per-atom unless its name is a :class:`SystemExtras` member.

        Args:
            model_output: Full dict returned by ``model.forward()``.
        """
        n_atoms = self.n_atoms
        n_systems = self.n_systems

        for key, val in model_output.items():
            if key in _CANONICAL_MODEL_KEYS:
                continue
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            leading = val.shape[0]
            if _is_atom_extra(key, leading, n_atoms, n_systems):
                self._atom_extras[key] = val
            elif leading == n_systems:
                self._system_extras[key] = val

    @property
    def wrap_positions(self) -> torch.Tensor:
        """Atomic positions with shape (n_atoms, 3), wrapped along periodic directions.

        Positions are returned unwrapped if pbc is False in all directions.
        """
        if not self.pbc.any():
            return self.positions
        return ts.transforms.pbc_wrap_batched(
            self.positions, self.cell, self.system_idx, self.pbc
        )

    @property
    def device(self) -> torch.device:
        """The device where the tensor data is located."""
        return self.positions.device

    @property
    def dtype(self) -> torch.dtype:
        """The data type of the positions tensor."""
        return self.positions.dtype

    @property
    def n_atoms(self) -> int:
        """Total number of atoms in the system across all systems."""
        return self.positions.shape[0]

    @property
    def n_atoms_per_system(self) -> torch.Tensor:
        """Number of atoms per system."""
        return torch.zeros(
            self.n_systems, device=self.device, dtype=torch.int64
        ).index_add(
            0, self.system_idx, torch.ones_like(self.system_idx, dtype=torch.int64)
        )

    @property
    def n_systems(self) -> int:
        """Number of systems in the system."""
        return self.cell.shape[0]

    @property
    def n_groups(self) -> int:
        """Number of optimizer groups in the state."""
        return self.__dict__["_n_groups"]

    @property
    def volume(self) -> torch.Tensor:
        """Volume of the system."""
        return ts.quantities.cell_volume(self.cell)

    @property
    def attributes(self) -> dict[str, Any]:
        """All public attributes of the state."""
        return {attr: getattr(self, attr) for attr in self._get_all_attributes()}

    @property
    def column_vector_cell(self) -> torch.Tensor:
        """Unit cell following the column vector convention."""
        return self.cell

    @column_vector_cell.setter
    def column_vector_cell(self, value: torch.Tensor) -> None:
        """Set the unit cell from value following the column vector convention.

        Args:
            value: The unit cell as a column vector
        """
        self.cell = value

    @property
    def row_vector_cell(self) -> torch.Tensor:
        """Unit cell following the row vector convention."""
        return self.cell.mT

    @row_vector_cell.setter
    def row_vector_cell(self, value: torch.Tensor) -> None:
        """Set the unit cell from value following the row vector convention.

        Args:
            value: The unit cell as a row vector
        """
        self.cell = value.mT

    def set_constrained_positions(self, new_positions: torch.Tensor) -> None:
        """Set the positions and apply constraints if they exist.

        Args:
            new_positions: New positions tensor with shape (n_atoms, 3)
        """
        # Apply constraints if they exist
        for constraint in self.constraints:
            constraint.adjust_positions(self, new_positions)
        self.positions = new_positions

    def set_constrained_cell(
        self,
        new_cell: torch.Tensor,
        scale_atoms: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        """Set the cell, apply constraints, and optionally scale atomic positions.

        Args:
            new_cell: New cell tensor with shape (n_systems, 3, 3)
                in column vector convention
            scale_atoms: Whether to scale atomic positions to preserve
                fractional coordinates. Defaults to False.
        """
        for constraint in self.constraints:
            constraint.adjust_cell(self, new_cell)
        self.set_cell(new_cell, scale_atoms=scale_atoms)

    @property
    def constraints(self) -> list[Constraint]:
        """The constraints for the SimState.

        Returns:
            list["Constraint"]: List of constraints applied to the system.
        """
        return self._constraints

    @constraints.setter
    def constraints(self, constraints: list[Constraint] | Constraint) -> None:
        """Set the constraints for the SimState.

        Args:
            constraints (list["Constraint"] | None): List of constraints to apply.
                If None, no constraints are applied.

        Raises:
            ValueError: If constraints are invalid or span multiple systems
        """
        # check it is a list
        if isinstance(constraints, Constraint):
            constraints = [constraints]

        # Validate new constraints before adding
        validate_constraints(constraints, state=self)

        self._constraints = constraints

    def set_cell(
        self,
        cell: torch.Tensor,
        scale_atoms: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        """Set the unit cell of the system, optionally scaling atomic positions.

        Torch version of ASE Atoms.set_cell.

        Args:
            cell (torch.Tensor): New unit cell with shape (n_systems, 3, 3)
            scale_atoms (bool, optional): Whether to scale atomic positions according to
                the change in cell. Defaults to False.
        """
        if cell.shape != self.cell.shape:
            raise ValueError(
                f"New cell must have shape {self.cell.shape}, got {cell.shape}"
            )
        if scale_atoms:
            M = torch.linalg.solve(self.cell.mT, cell.mT)
            self.positions = torch.bmm(
                self.positions.unsqueeze(1), M[self.system_idx]
            ).squeeze(1)

        self.cell = cell

    def get_number_of_degrees_of_freedom(self) -> torch.Tensor:
        """Calculate degrees of freedom accounting for constraints.

        Returns:
            torch.Tensor: Number of degrees of freedom per system, with shape
                (n_systems,). Each system starts with 3 * n_atoms_per_system degrees
                of freedom, minus any degrees removed by constraints.

        Raises:
            ValueError: If any system has zero or negative degrees of freedom.
                This strict behavior is used by simulation routines that require
                physically valid DOF.
        """
        dof_per_system = _dof_per_system(self, self.constraints)
        # Every system has at least one atom, so only constraints can remove all of
        # its degrees of freedom. Skipping the check otherwise avoids a host sync.
        if self.constraints and (dof_per_system <= 0).any():
            raise ValueError("Degrees of freedom cannot be zero or negative")
        return dof_per_system

    @staticmethod
    def _clone_attr(value: object) -> object:
        """Clone one attribute value, preserving RNG generator state."""
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, torch.Generator):
            cloned_generator = torch.Generator(device=value.device)
            cloned_generator.set_state(value.get_state())
            return cloned_generator
        return copy.deepcopy(value)

    def clone(self) -> Self:
        """Create a deep copy of the SimState.

        Creates a new SimState object with identical but independent tensors,
        allowing modification without affecting the original.

        Returns:
            SimState: A new SimState object with the same properties as the original
        """
        attrs: dict[str, Any] = {
            attr_name: self._clone_attr(attr_value)
            for attr_name, attr_value in self.attributes.items()
        }
        return type(self)(**attrs)

    @classmethod
    def from_state(cls, state: "SimState", **additional_attrs: Any) -> Self:
        """Create a new state from an existing state with additional attributes.

        This method copies attributes from the source state that are valid for the
        target state class, and adds any additional attributes needed. It supports
        upcasting (SimState -> MDState), downcasting (MDState -> SimState), and
        cross-casting (MDState -> OptimState) between state types.

        Args:
            state: Source state to copy base attributes from
            **additional_attrs: Additional attributes required by the target state class

        Returns:
            New state of the target class with copied and additional attributes

        Example:
            >>> from torch_sim.integrators.md import MDState
            >>> md_state = MDState.from_state(
            ...     sim_state,
            ...     energy=model_output["energy"],
            ...     forces=model_output["forces"],
            ...     momenta=torch.zeros_like(sim_state.positions),
            ... )
        """
        attrs: dict[str, Any] = {}
        for attr_name, attr_value in state.attributes.items():
            if attr_name in cls._get_all_attributes():
                attrs[attr_name] = cls._clone_attr(attr_value)

        all_known = cls._get_all_attributes()
        n_atoms = state.n_atoms
        n_systems = state.n_systems
        for key, val in additional_attrs.items():
            if key in all_known:
                attrs[key] = val
            elif isinstance(val, torch.Tensor) and val.ndim > 0:
                leading = val.shape[0]
                if _is_atom_extra(key, leading, n_atoms, n_systems):
                    attrs.setdefault("_atom_extras", {})[key] = val
                elif leading == n_systems:
                    attrs.setdefault("_system_extras", {})[key] = val
                else:
                    raise ValueError(f"Attribute '{key}' has invalid leading dimension")
            else:
                attrs[key] = val

        return cls(**attrs)

    def to_atoms(
        self,
        *,
        system_extras_map: dict[SystemExtras, str] | None = None,
        atom_extras_map: dict[AtomExtras, str] | None = None,
    ) -> list["Atoms"]:
        """Convert the SimState to a list of ASE Atoms objects.

        Args:
            system_extras_map: Map of ``{ts_key: ase_key}`` for system extras.
            atom_extras_map: Map of ``{ts_key: ase_key}`` for atom extras.

        Returns:
            list[Atoms]: A list of ASE Atoms objects, one per system.
        """
        return ts.io.state_to_atoms(
            self, system_extras_map=system_extras_map, atom_extras_map=atom_extras_map
        )

    def to_structures(
        self,
        *,
        system_extras_map: dict[SystemExtras, str] | None = None,
        atom_extras_map: dict[AtomExtras, str] | None = None,
    ) -> list["Structure"]:
        """Convert the SimState to a list of pymatgen Structure objects.

        Args:
            system_extras_map: Map of ``{ts_key: pymatgen_key}`` for system extras.
            atom_extras_map: Map of ``{ts_key: pymatgen_key}`` for atom extras.

        Returns:
            list[Structure]: A list of pymatgen Structure objects, one per system
        """
        return ts.io.state_to_structures(
            self, system_extras_map=system_extras_map, atom_extras_map=atom_extras_map
        )

    def to_phonopy(self) -> list["PhonopyAtoms"]:
        """Convert the SimState to a list of PhonopyAtoms objects.

        Returns:
            list[PhonopyAtoms]: A list of PhonopyAtoms objects, one per system
        """
        return ts.io.state_to_phonopy(self)

    def split(self) -> list[Self]:
        """Split the SimState into a list of single-system SimStates.

        Divides the current state into separate states, each containing a single system,
        preserving all properties appropriately for each system.

        Returns:
            list[SimState]: A list of SimState objects, one per system
        """
        return _split_state(self, by="system")

    def split_groups(self) -> list[Self]:
        """Split the SimState into a list of single-group SimStates.

        Each returned state holds all systems of one optimizer group, with
        ``group_idx`` reset to a single group. With the default single-system groups
        this is equivalent to :meth:`split`.

        Returns:
            list[SimState]: A list of SimState objects, one per group.
        """
        return _split_state(self, by="group")

    def pop(self, system_indices: int | list[int] | slice | torch.Tensor) -> list[Self]:
        """Pop off states with the specified system indices.

        This method modifies the original state object by removing the specified
        systems and returns the removed systems as separate SimState objects.

        Args:
            system_indices (int | list[int] | slice | torch.Tensor): The system indices
                to pop, or a boolean mask of shape (n_systems,)

        Returns:
            list[SimState]: Popped SimState objects, one per system index

        Notes:
            This method modifies the original SimState in-place.
        """
        system_indices = _normalize_system_indices(
            system_indices, self.n_systems, self.device
        )

        # Get the modified state and popped states
        modified_state, popped_states = _pop_states(self, system_indices)

        # Update self atomically from the already-validated modified_state (set-ordered
        # per-attribute setattr would temporarily mismatch cell/group_idx/group attrs).
        self.__dict__.update(modified_state.__dict__)

        return popped_states

    def to(
        self, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> Self:
        """Convert the SimState to a new device and/or data type.

        Args:
            device (torch.device, optional): The target device.
                Defaults to current device.
            dtype (torch.dtype, optional): The target data type.
                Defaults to current dtype.

        Returns:
            SimState: A new SimState with tensors on the specified device and dtype
        """
        return _state_to_device(self, device, dtype)

    def __getitem__(self, system_indices: int | list[int] | slice | torch.Tensor) -> Self:
        """Enable standard Python indexing syntax for slicing batches.

        Args:
            system_indices (int | list[int] | slice | torch.Tensor): The system indices
                to include, or a boolean mask of shape (n_systems,)

        Returns:
            SimState: A new SimState containing only the specified systems
        """
        # TODO: need to document that slicing is supported
        # Reuse the existing slice method
        system_indices = _normalize_system_indices(
            system_indices, self.n_systems, self.device
        )

        return _slice_state(self, system_indices)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Enforce that derived states have no tensor attributes that can also be None.

        This is because torch.concatenate cannot concat between a tensor and a None.

        Also enforce all of child classes's attributes are specified in _atom_attributes,
        _system_attributes, or _global_attributes.
        """
        cls._assert_no_tensor_attributes_can_be_none()
        cls._assert_all_attributes_have_defined_scope()
        super().__init_subclass__(**kwargs)

    @classmethod
    def _assert_no_tensor_attributes_can_be_none(cls) -> None:
        # We need to use get_type_hints to correctly inspect the types

        # exceptions exist because the type hint doesn't actually reflect the real type
        # (since we change their type in the post_init)
        exceptions = {"system_idx", "group_idx"}

        type_hints = typing.get_type_hints(cls)
        for attr_name, attr_type_hint in type_hints.items():
            origin = typing.get_origin(attr_type_hint)
            if attr_name in exceptions:
                continue
            is_union = origin is typing.Union
            if not is_union and origin is not None:
                # For Python 3.10+ `|` syntax, origin is types.UnionType
                # We check by name to be robust against module reloading/patching issues
                is_union = origin.__module__ == "types" and origin.__name__ == "UnionType"
            if is_union:
                args = typing.get_args(attr_type_hint)
                if torch.Tensor in args and type(None) in args:
                    raise TypeError(
                        f"Attribute '{attr_name}' in class '{cls.__name__}' is not "
                        "allowed to be of type 'torch.Tensor | None' because torch.cat "
                        "cannot concatenate between a tensor and a None. Please default "
                        "the tensor with dummy values and track the 'None' case."
                    )

    @classmethod
    def _assert_all_attributes_have_defined_scope(cls) -> None:
        all_defined_attributes = (
            cls._atom_attributes
            | cls._system_attributes
            | cls._group_attributes
            | cls._global_attributes
        )
        # 1) assert that no attribute is defined twice in all_defined_attributes
        duplicates = (
            (cls._atom_attributes & cls._system_attributes)
            | (cls._atom_attributes & cls._group_attributes)
            | (cls._atom_attributes & cls._global_attributes)
            | (cls._system_attributes & cls._group_attributes)
            | (cls._system_attributes & cls._global_attributes)
            | (cls._group_attributes & cls._global_attributes)
        )
        if duplicates:
            raise TypeError(
                f"Attributes {duplicates} are declared multiple times in {cls.__name__} "
                "in _atom_attributes, _system_attributes, or _global_attributes"
            )

        # 2) assert that all attributes are defined in all_defined_attributes
        all_annotations = {}
        for parent_cls in cls.mro():
            if hasattr(parent_cls, "__annotations__"):
                all_annotations.update(parent_cls.__annotations__)

        # Get class namespace attributes (methods, properties, class vars with values)
        class_namespace = vars(cls)
        attributes_to_check = set(class_namespace.keys()) | set(all_annotations.keys())

        for attr_name in attributes_to_check:
            is_special_attribute = attr_name.startswith("__")
            is_private_attribute = attr_name.startswith("_") and not is_special_attribute
            is_property = attr_name in class_namespace and isinstance(
                class_namespace.get(attr_name), property
            )
            is_method = hasattr(cls, attr_name) and callable(getattr(cls, attr_name))
            is_class_variable = (
                # Note: _atom_attributes, _system_attributes, and _global_attributes
                # are all class variables
                typing.get_origin(all_annotations.get(attr_name)) is typing.ClassVar
            )

            if (
                is_special_attribute
                or is_private_attribute
                or is_property
                or is_method
                or is_class_variable
            ):
                continue

            if attr_name not in all_defined_attributes:
                raise TypeError(
                    f"Attribute '{attr_name}' is not defined in {cls.__name__} in any "
                    "of _atom_attributes, _system_attributes, or _global_attributes"
                )


_wrap_init_for_extras(SimState)


@dataclass(kw_only=True)
class DeformGradMixin:
    """Mixin for states that support deformation gradients."""

    reference_cell: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"reference_cell"}

    if TYPE_CHECKING:
        # define this under a TYPE_CHECKING block to avoid it being included in the
        # dataclass __init__ during runtime
        row_vector_cell: torch.Tensor

    @property
    def reference_row_vector_cell(self) -> torch.Tensor:
        """The original unit cell in terms of row vectors."""
        return self.reference_cell.mT

    @reference_row_vector_cell.setter
    def reference_row_vector_cell(self, value: torch.Tensor) -> None:
        """Set the original unit cell in terms of row vectors."""
        self.reference_cell = value.mT

    @staticmethod
    def _deform_grad(
        reference_row_vector_cell: torch.Tensor, row_vector_cell: torch.Tensor
    ) -> torch.Tensor:
        """Calculate the deformation gradient from original cell to current cell.

        Returns:
            The deformation gradient
        """
        return torch.linalg.solve(reference_row_vector_cell, row_vector_cell).transpose(
            -2, -1
        )

    def deform_grad(self) -> torch.Tensor:
        """Calculate the deformation gradient from original cell to current cell.

        Returns:
            The deformation gradient
        """
        return self._deform_grad(self.reference_row_vector_cell, self.row_vector_cell)


def require_full_pbc(state: SimState, feature: str) -> None:
    """Raise if any system is not fully periodic.

    Args:
        state (SimState): The state to validate.
        feature (str): Name of the feature used in the error message.

    Raises:
        ValueError: If any system has a non-periodic axis.
    """
    if not state.pbc.all():
        bad = torch.where(~state.pbc.all(dim=1))[0]
        raise ValueError(
            f"{feature} requires fully periodic systems; systems "
            f"{bad.tolist()} have pbc {state.pbc[bad].tolist()}."
        )


def _normalize_system_indices(
    system_indices: int | Sequence[int] | slice | torch.Tensor,
    n_systems: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize system indices to handle negative indices and different input types.

    Converts various system index representations to a consistent tensor format,
    handling negative indices in the Python style (counting from the end).

    Args:
        system_indices (int | list[int] | slice | torch.Tensor): The system indices to
            normalize
        n_systems (int): Total number of systems in the system
        device (torch.device): Device to place the output tensor on

    Returns:
        torch.Tensor: Normalized system indices as a tensor

    Raises:
        TypeError: If system_indices is of an unsupported type
    """
    if isinstance(system_indices, int):
        # Handle negative integer indexing
        if system_indices < 0:
            system_indices = n_systems + system_indices
        return torch.tensor([system_indices], device=device)
    if isinstance(system_indices, list):  # handled like a tensor of indices or a mask
        system_indices = torch.tensor(system_indices, device=device)
    if isinstance(system_indices, slice):
        # Let PyTorch handle the slice conversion with negative indices
        return torch.arange(n_systems, device=device)[system_indices]
    if isinstance(system_indices, torch.Tensor):
        if system_indices.dtype == torch.bool:  # a mask, e.g. from a convergence check
            if system_indices.shape != (n_systems,):
                raise IndexError(
                    f"Boolean mask must have shape ({n_systems},), "
                    f"got {tuple(system_indices.shape)}"
                )
            return system_indices.to(device=device).nonzero().flatten()
        # Handle negative indices in tensors
        return torch.where(system_indices < 0, n_systems + system_indices, system_indices)
    raise TypeError(f"Unsupported index type: {type(system_indices)}")


def _state_to_device[T: SimState](  # noqa: C901
    state: T, device: torch.device | None = None, dtype: torch.dtype | None = None
) -> T:
    """Convert the SimState to a new device and dtype.

    Creates a new SimState with all tensors moved to the specified device and
    with the specified data type.

    Args:
        state (SimState): The state to convert
        device (torch.device, optional): The target device. Defaults to current device.
        dtype (torch.dtype, optional): The target data type. Defaults to current dtype.

    Returns:
        SimState: A new SimState with tensors on the specified device and dtype
    """
    if device is None:
        device = state.device
    if dtype is None:
        dtype = state.dtype

    attrs = state.attributes
    for attr_name, attr_value in attrs.items():
        if isinstance(attr_value, torch.Tensor):
            if attr_value.is_floating_point() and dtype is not None:
                # also move floating point attributes like forces, velocities, etc.
                # to dtype.
                attrs[attr_name] = attr_value.to(device=device, dtype=dtype)
            else:
                # non-floating attributes like system_idx keep their dtype.
                attrs[attr_name] = attr_value.to(device=device)
        elif isinstance(attr_value, torch.Generator):
            attrs[attr_name] = coerce_prng(attr_value, device)
        else:
            attrs[attr_name] = _map_tensor_fields(
                attr_value,
                lambda t: (
                    t.to(device=device, dtype=dtype)
                    if t.is_floating_point()
                    else t.to(device=device)
                ),
            )

    for extras_key in ("_system_extras", "_atom_extras"):
        if extras_key in attrs and isinstance(attrs[extras_key], dict):
            attrs[extras_key] = {
                k: v.to(device=device) for k, v in attrs[extras_key].items()
            }

    if dtype is not None:
        attrs["atomic_numbers"] = attrs["atomic_numbers"].to(dtype=torch.int)

        # Update floating point extras to new dtype
        for extras_key in ("_system_extras", "_atom_extras"):
            if extras_key in attrs and isinstance(attrs[extras_key], dict):
                attrs[extras_key] = {
                    k: v.to(dtype=dtype) if v.is_floating_point() else v
                    for k, v in attrs[extras_key].items()
                }

    if attrs.get("_constraints"):
        attrs["_constraints"] = [
            c.to(device=device, dtype=dtype) for c in attrs["_constraints"]
        ]

    return type(state)(**attrs)


def detach_state_graph[T: SimState](state: T) -> T:
    """Detach any autograd-graph-carrying tensors on a state, in place.

    Some models return graph-carrying outputs - notably UMA, whose ``energy``
    keeps ``requires_grad=True`` even though its forces are already detached.
    When a converged system is popped out of the running batch and accumulated
    for the remainder of the run, such a tensor pins that swap's *entire*
    forward autograd graph, so live GPU memory grows by roughly one graph per
    finished system until the device fills - independent of the batch size and
    unreclaimable by ``empty_cache`` (it is allocated, not cached). Completed
    states are only ever read for their values, never differentiated, so
    dropping the graph is safe.

    Args:
        state (SimState): State whose grad-carrying tensor attributes are
            detached in place.

    Returns:
        SimState: The same state instance, with grad-carrying tensors detached.
    """
    for attr_name, attr_value in state.attributes.items():
        if torch.is_tensor(attr_value) and attr_value.requires_grad:
            setattr(state, attr_name, attr_value.detach())
    return state


def _map_tensor_fields(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply ``fn`` to each tensor field of a dataclass of per-system tensors.

    Works on dataclasses such as a ``NoseHooverChain``; other values are returned
    unchanged.
    """
    if not is_dataclass(value) or isinstance(value, type):
        return value
    return replace(
        value,
        **{
            f.name: fn(getattr(value, f.name))
            for f in fields(value)
            if isinstance(getattr(value, f.name), torch.Tensor)
        },
    )


def get_attrs_for_scope(
    state: SimState, scope: Literal["per-atom", "per-system", "per-group", "global"]
) -> Generator[tuple[str, Any], None, None]:
    """Get attributes for a given scope.

    Args:
        state (SimState): The state to get attributes for
        scope (Literal["per-atom", "per-system", "per-group", "global"]): Scope to get
            attributes for

    Yields:
        tuple[str, Any]: Attribute names and values
    """
    match scope:
        case "per-atom":
            attr_names = state._atom_attributes  # noqa: SLF001
        case "per-system":
            attr_names = state._system_attributes  # noqa: SLF001
        case "per-group":
            attr_names = state._group_attributes  # noqa: SLF001
        case "global":
            attr_names = state._global_attributes  # noqa: SLF001
        case _:
            raise ValueError(f"Unknown scope: {scope!r}")
    for attr_name in attr_names:
        yield attr_name, getattr(state, attr_name)

    if scope == "per-system":
        yield from state.system_extras.items()
    elif scope == "per-atom":
        yield from state.atom_extras.items()


def _filter_attrs_by_index(  # noqa: C901
    state: SimState,
    atom_indices: torch.Tensor,
    system_indices: torch.Tensor,
) -> dict:
    """Filter attributes by integer atom and system indices.

    Selects subsets of attributes using integer index tensors, preserving the
    order specified by the indices.

    Args:
        state (SimState): The state to filter
        atom_indices (torch.Tensor): Integer indices of atoms to include
        system_indices (torch.Tensor): Integer indices of systems to include

    Returns:
        dict: Filtered attributes with appropriate handling for each scope
    """
    filtered_attrs = dict(get_attrs_for_scope(state, "global"))

    # Build inverse maps: old index → new position in the output.
    # These are used for both constraint remapping and per-atom system_idx.
    atom_remap = torch.empty(state.n_atoms, dtype=torch.long, device=state.device)
    atom_remap[atom_indices] = torch.arange(len(atom_indices), device=state.device)
    if len(system_indices) == 0:
        system_remap = torch.empty(0, device=state.device, dtype=torch.long)
        old_group_indices = torch.empty(0, device=state.device, dtype=torch.long)
        new_group_idx = torch.empty(0, device=state.device, dtype=torch.long)
    else:
        max_idx = int(system_indices.max().item()) + 1
        system_remap = torch.empty(max_idx, device=state.device, dtype=torch.long)
        system_remap[system_indices] = torch.arange(
            len(system_indices), device=state.device
        )
        if state.n_groups == state.n_systems:  # every system is its own group
            old_group_indices = system_indices
            new_group_idx = torch.arange(len(system_indices), device=state.device)
        else:
            old_group_indices, new_group_idx = torch.unique_consecutive(
                state.group_idx[system_indices], return_inverse=True
            )
            if len(torch.unique(old_group_indices)) != len(old_group_indices):
                raise ValueError(
                    "Selected systems interleave optimizer groups, select the systems "
                    "of each group as one contiguous block, or clear the groups first "
                    "with `state.group_idx = None`"
                )

    # select_constraint uses boolean masks (which lose ordering), so we must
    # remap constraint atom_idx / system_idx afterward to match the actual
    # output order given by atom_indices / system_indices.
    atom_mask = torch.zeros(state.n_atoms, dtype=torch.bool, device=state.device)
    atom_mask[atom_indices] = True
    system_mask = torch.zeros(state.n_systems, dtype=torch.bool, device=state.device)
    system_mask[system_indices] = True
    filtered_attrs["_constraints"] = [
        c
        for con in copy.deepcopy(state.constraints)
        if (c := con.select_constraint(atom_mask, system_mask))
    ]
    new_atom_idx = atom_remap[torch.where(atom_mask)[0]]
    new_system_idx = system_remap[torch.where(system_mask)[0]]
    for c in filtered_attrs["_constraints"]:
        if hasattr(c, "atom_idx") and isinstance(c.atom_idx, torch.Tensor):
            c.atom_idx = new_atom_idx[c.atom_idx]
        if hasattr(c, "system_idx") and isinstance(c.system_idx, torch.Tensor):
            c.system_idx = new_system_idx[c.system_idx]

    for name, val in get_attrs_for_scope(state, "per-atom"):
        if name in state.atom_extras:
            continue
        filtered_attrs[name] = (
            system_remap[val[atom_indices]] if name == "system_idx" else val[atom_indices]
        )

    for name, val in get_attrs_for_scope(state, "per-system"):
        if name in state.system_extras:
            continue
        if name == "group_idx":
            filtered_attrs[name] = new_group_idx
        else:
            filtered_attrs[name] = (
                val[system_indices]
                if isinstance(val, torch.Tensor)
                else _map_tensor_fields(val, lambda t: t[system_indices] if t.ndim else t)
            )

    for name, val in get_attrs_for_scope(state, "per-group"):
        filtered_attrs[name] = (
            val[old_group_indices]
            if isinstance(val, torch.Tensor)
            else _map_tensor_fields(val, lambda t: t[old_group_indices] if t.ndim else t)
        )

    filtered_attrs["_system_extras"] = {
        key: val[system_indices] for key, val in state.system_extras.items()
    }
    filtered_attrs["_atom_extras"] = {
        key: val[atom_indices] for key, val in state.atom_extras.items()
    }

    return filtered_attrs


def _split_state[T: SimState](
    state: T, *, by: Literal["system", "group"] = "system"
) -> list[T]:
    """Split a SimState into a list of states, one per system or per optimizer group.

    Args:
        state (SimState): The SimState to split.
        by (Literal["system", "group"]): The granularity to split at.

    Returns:
        list[SimState]: One SimState per system or per group.
    """
    n_atoms_per_system = state.n_atoms_per_system
    if by == "system":
        output_system_sizes = [1] * state.n_systems
        output_atom_sizes = n_atoms_per_system.tolist()
    else:  # groups are contiguous blocks of systems
        output_system_sizes = torch.bincount(
            state.group_idx, minlength=state.n_groups
        ).tolist()
        output_atom_sizes = (
            torch.zeros_like(n_atoms_per_system[: state.n_groups])
            .index_add_(0, state.group_idx, n_atoms_per_system)
            .tolist()
        )
    n_outputs = len(output_system_sizes)
    system_offsets = [0, *itertools.accumulate(output_system_sizes)]

    # system_idx and group_idx restart from 0 in every output
    first_system = torch.tensor(system_offsets[:-1], device=state.device)
    output_of_system = torch.arange(n_outputs, device=state.device).repeat_interleave(
        torch.tensor(output_system_sizes, device=state.device)
    )
    local_system_idx = state.system_idx - first_system[output_of_system][state.system_idx]
    split_per_atom = {"system_idx": torch.split(local_system_idx, output_atom_sizes)}
    for attr_name, attr_value in get_attrs_for_scope(state, "per-atom"):
        if attr_name != "system_idx" and attr_name not in state.atom_extras:
            split_per_atom[attr_name] = torch.split(attr_value, output_atom_sizes)

    # Single systems get the default single group without validating it
    split_per_system = {
        "group_idx": [None] * n_outputs
        if by == "system"
        else torch.zeros_like(state.group_idx).split(output_system_sizes)
    }
    for attr_name, attr_value in get_attrs_for_scope(state, "per-system"):
        if attr_name == "group_idx" or attr_name in state.system_extras:
            continue
        if isinstance(attr_value, torch.Tensor):
            split_per_system[attr_name] = torch.split(attr_value, output_system_sizes)
        else:  # Non-tensor attributes are replicated, but their tensor fields split
            split_per_system[attr_name] = [
                _map_tensor_fields(
                    attr_value,
                    lambda t, start=start, stop=stop: t[start:stop] if t.ndim else t,
                )
                for start, stop in itertools.pairwise(system_offsets)
            ]

    # Each output takes the group row of its first system
    per_group_attrs = list(get_attrs_for_scope(state, "per-group"))
    group_rows = state.group_idx[first_system].tolist() if per_group_attrs else []
    for attr_name, attr_value in per_group_attrs:
        split_per_system[attr_name] = [
            attr_value[row : row + 1]
            if isinstance(attr_value, torch.Tensor)
            else _map_tensor_fields(
                attr_value, lambda t, row=row: t[row : row + 1] if t.ndim else t
            )
            for row in group_rows
        ]

    global_attrs = dict(get_attrs_for_scope(state, "global"))
    split_system_extras = {
        key: torch.split(val, output_system_sizes)
        for key, val in state.system_extras.items()
    }
    split_atom_extras = {
        key: torch.split(val, output_atom_sizes) for key, val in state.atom_extras.items()
    }
    system_atom_offsets = (
        [0, *itertools.accumulate(n_atoms_per_system.tolist())]
        if state.constraints
        else []
    )

    states: list[T] = []
    for out_idx, (start, stop) in enumerate(itertools.pairwise(system_offsets)):
        attrs = {
            **{name: values[out_idx] for name, values in split_per_atom.items()},
            **{name: values[out_idx] for name, values in split_per_system.items()},
            **global_attrs,
            "_system_extras": {
                key: values[out_idx] for key, values in split_system_extras.items()
            },
            "_atom_extras": {
                key: values[out_idx] for key, values in split_atom_extras.items()
            },
            "_constraints": _split_constraints(
                state, range(start, stop), system_atom_offsets
            )
            if state.constraints
            else [],
        }
        states.append(type(state)(**attrs))

    return states


def _select_systems[T: SimState](state: T, system_mask: torch.Tensor) -> T:
    """Copy the systems where ``system_mask`` is True, in their order, as a new state."""
    atom_indices = torch.where(system_mask[state.system_idx])[0]
    system_indices = torch.where(system_mask)[0]
    return type(state)(**_filter_attrs_by_index(state, atom_indices, system_indices))


def _slice_system_range[T: SimState](
    state: T, start: int, stop: int, system_atom_offsets: Sequence[int]
) -> T:
    """Copy the consecutive systems ``start`` to ``stop - 1`` of a state.

    Unlike indexing, the cost depends only on the size of the slice, not the state.

    Args:
        state (SimState): The state to slice.
        start (int): First system of the slice.
        stop (int): System after the last one of the slice.
        system_atom_offsets (Sequence[int]): First atom of every system of
            ``state``, followed by ``n_atoms``.

    Returns:
        SimState: The systems as a new state, with groups numbered from 0.
    """
    atom_start, atom_stop = system_atom_offsets[start], system_atom_offsets[stop]
    first_group, last_group = state.group_idx[[start, stop - 1]].tolist()

    def take(values: Any, first: int, last: int) -> Any:
        if isinstance(values, torch.Tensor):
            return values[first:last].clone()
        return _map_tensor_fields(
            values, lambda t: t[first:last].clone() if t.ndim else t
        )

    attrs: dict[str, Any] = dict(get_attrs_for_scope(state, "global"))
    for name, val in get_attrs_for_scope(state, "per-atom"):
        if name not in state.atom_extras:
            attrs[name] = take(val, atom_start, atom_stop)
    for name, val in get_attrs_for_scope(state, "per-system"):
        if name not in state.system_extras:
            attrs[name] = take(val, start, stop)
    for name, val in get_attrs_for_scope(state, "per-group"):
        attrs[name] = take(val, first_group, last_group + 1)
    attrs["system_idx"] -= start
    attrs["group_idx"] -= first_group
    attrs["_system_extras"] = {
        key: take(val, start, stop) for key, val in state.system_extras.items()
    }
    attrs["_atom_extras"] = {
        key: take(val, atom_start, atom_stop) for key, val in state.atom_extras.items()
    }
    attrs["_constraints"] = (
        _split_constraints(state, range(start, stop), system_atom_offsets)
        if state.constraints
        else []
    )
    return type(state)(**attrs)


def _split_constraints(
    state: SimState, systems: range, system_atom_offsets: list[int]
) -> list[Constraint]:
    """Select the constraints of consecutive systems, relative to their first atom."""
    per_system_constraints = []
    for sys_idx in systems:
        atom_idx = torch.arange(
            system_atom_offsets[sys_idx],
            system_atom_offsets[sys_idx + 1],
            device=state.device,
        )
        per_system_constraints.append(
            [
                sub
                for constraint in state.constraints
                if (sub := constraint.select_sub_constraint(atom_idx, sys_idx))
                is not None
            ]
        )
    if len(per_system_constraints) == 1:
        return per_system_constraints[0]
    # Merge the systems' constraints into one frame, as concatenate_states does
    n_atoms = [system_atom_offsets[idx + 1] - system_atom_offsets[idx] for idx in systems]
    return merge_constraints(
        per_system_constraints,
        torch.tensor(n_atoms, device=state.device),
        torch.ones(len(systems), device=state.device, dtype=torch.int64),
    )


def _pop_states[T: SimState](
    state: T, pop_indices: list[int] | torch.Tensor
) -> tuple[T, list[T]]:
    """Pop off the states with the specified indices.

    Extracts and removes the specified system indices from the state.

    Args:
        state (SimState): The SimState to modify
        pop_indices (list[int] | torch.Tensor): The system indices to extract and remove

    Returns:
        tuple[SimState, list[SimState]]: A tuple containing:
            - The modified original state with specified systems removed
            - A list of the extracted SimStates, one per popped system

    Notes:
        Unlike the pop method, this function does not modify the input state.
    """
    if len(pop_indices) == 0:
        return state, []

    if isinstance(pop_indices, list):
        pop_indices = torch.tensor(pop_indices, device=state.device, dtype=torch.int64)

    # Derive keep/pop atom and system indices
    all_systems = torch.arange(state.n_systems, device=state.device)
    keep_system_indices = all_systems[~torch.isin(all_systems, pop_indices)]
    pop_atom_mask = torch.isin(state.system_idx, pop_indices)
    keep_atom_indices = torch.where(~pop_atom_mask)[0]
    pop_atom_indices = torch.where(pop_atom_mask)[0]

    # Filter attributes for keep and pop states
    keep_attrs = _filter_attrs_by_index(state, keep_atom_indices, keep_system_indices)
    pop_attrs = _filter_attrs_by_index(state, pop_atom_indices, pop_indices)

    # Create the keep state
    keep_state: T = type(state)(**keep_attrs)

    # Create and split the pop state
    pop_state: T = type(state)(**pop_attrs)
    pop_states = _split_state(pop_state)

    return keep_state, pop_states


def _slice_state[T: SimState](state: T, system_indices: list[int] | torch.Tensor) -> T:
    """Slice a substate from the SimState containing only the specified system indices.

    Creates a new SimState containing only the specified systems, preserving
    the requested order. E.g., system_indices=[3, 1, 4] results in original
    systems 3, 1, 4 becoming new systems 0, 1, 2.

    Args:
        state (SimState): The state to slice
        system_indices (list[int] | torch.Tensor): System indices to include in the
            sliced state (order preserved in the result)

    Returns:
        SimState: A new SimState object containing only the specified systems

    Raises:
        ValueError: If system_indices is empty
    """
    if isinstance(system_indices, list):
        system_indices = torch.tensor(
            system_indices, device=state.device, dtype=torch.int64
        )

    if len(system_indices) == 0:
        raise ValueError("system_indices cannot be empty")

    # Build atom indices in requested order (preserves system_indices order)
    system_indices = system_indices.reshape(-1)
    n_atoms_per_system = state.n_atoms_per_system
    first_atom = n_atoms_per_system.cumsum(0) - n_atoms_per_system
    counts = n_atoms_per_system[system_indices]
    # each selected atom's offset from its position in the output
    shift = first_atom[system_indices] - (counts.cumsum(0) - counts)
    atom_indices = torch.repeat_interleave(shift, counts)
    atom_indices += torch.arange(len(atom_indices), device=state.device)

    filtered_attrs = _filter_attrs_by_index(state, atom_indices, system_indices)
    return type(state)(**filtered_attrs)


def _pad_before_tail(
    tensor: torch.Tensor, dim: int, size: int, n_tail: int
) -> torch.Tensor:
    """Zero-pad ``dim`` of ``tensor`` to ``size`` before its last ``n_tail`` entries."""
    pad_shape = list(tensor.shape)
    pad_shape[dim] = size - tensor.shape[dim]
    head, tail = tensor.split([tensor.shape[dim] - n_tail, n_tail], dim=dim)
    return torch.cat([head, tensor.new_zeros(pad_shape), tail], dim=dim)


def concatenate_states[T: SimState](  # noqa: C901, PLR0915
    states: Sequence[T], device: torch.device | None = None
) -> T:
    """Concatenate a list of SimStates into a single SimState.

    Combines multiple states into a single state with multiple systems.
    Global properties are taken from the first state, and per-atom and per-system
    properties are concatenated.

    Args:
        states (Sequence[SimState]): A list of SimState objects to concatenate
        device (torch.device, optional): The device to place the concatenated state on.
            Defaults to the device of the first state.

    Returns:
        SimState: A new SimState containing all input states as separate systems

    Raises:
        ValueError: If states is empty
        TypeError: If not all states are of the same type
    """
    if not states:
        raise ValueError("Cannot concatenate an empty list of states")

    # Get the first state to determine properties
    first_state = states[0]

    # Ensure all states are of the same class
    state_class = type(first_state)
    if not all(isinstance(state, state_class) for state in states):
        raise TypeError("All states must be of the same type")

    # Use the target device or default to the first state's device
    target_device = device or first_state.device

    # Initialize result with global properties from first state
    concatenated = dict(get_attrs_for_scope(first_state, "global"))

    # Pre-allocate lists for tensors to concatenate
    per_atom_tensors = defaultdict(list)
    per_system_tensors = defaultdict(list)
    per_group_tensors = defaultdict(list)
    system_extras_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
    atom_extras_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
    new_system_indices = []
    new_group_indices = []
    system_offset = 0
    group_offset = 0
    num_atoms_per_state = []

    # Process all states in a single pass
    for source_state in states:
        # Move state to target device if needed
        state = (
            source_state
            if source_state.device == target_device
            else source_state.to(target_device)
        )

        # Collect per-atom properties
        for prop, val in get_attrs_for_scope(state, "per-atom"):
            if prop == "system_idx" or prop in state.atom_extras:
                # skip system_idx, it will be handled below
                continue
            per_atom_tensors[prop].append(val)

        # Collect per-system properties
        for prop, val in get_attrs_for_scope(state, "per-system"):
            if prop == "group_idx" or prop in state.system_extras:
                continue
            per_system_tensors[prop].append(val)

        for prop, val in get_attrs_for_scope(state, "per-group"):
            per_group_tensors[prop].append(val)

        # Collect extras
        for key, val in state.system_extras.items():
            system_extras_tensors[key].append(val)
        for key, val in state.atom_extras.items():
            atom_extras_tensors[key].append(val)

        # Update system indices
        num_systems = state.n_systems
        new_indices = state.system_idx + system_offset
        new_system_indices.append(new_indices)
        new_group_indices.append(state.group_idx + group_offset)
        num_atoms_per_state.append(state.n_atoms)

        system_offset += num_systems
        group_offset += state.n_groups

    # Concatenate collected tensors
    for prop, tensors in per_atom_tensors.items():
        # if tensors:
        concatenated[prop] = torch.cat(tensors, dim=0)

    # Get padded attributes if defined on the state class
    padded_attrs = getattr(first_state, "_padded_system_attributes", set())
    # Cell optimizer states keep their cell DOFs after the atom DOFs
    has_cell_dofs = "cell_positions" in first_state._system_attributes  # noqa: SLF001

    for prop, tensors in per_system_tensors.items():  # noqa: PLR1702
        # if tensors:
        if isinstance(tensors[0], torch.Tensor):
            # TODO(AG): Is there a clean way to handle this?
            if prop in padded_attrs:
                # Pad tensors to max size before concatenating
                # Detect tensor shape to determine padding strategy
                first_tensor = tensors[0]
                ndim = first_tensor.ndim

                if ndim == 3:
                    # Shape [S, D, D] required for BFGS hessian
                    # Pad last two dimensions
                    max_size = max(t.shape[-1] for t in tensors)
                    n_tail = 9 if has_cell_dofs else 0
                    padded_tensors = []
                    for tensor in tensors:
                        padded = tensor
                        if padded.shape[-1] < max_size:
                            padded = _pad_before_tail(padded, 1, max_size, n_tail)
                            padded = _pad_before_tail(padded, 2, max_size, n_tail)
                        padded_tensors.append(padded)
                    concatenated[prop] = torch.cat(padded_tensors, dim=0)
                elif ndim == 4:
                    # Shape [S, H, M, 3] required for L-BFGS history
                    # Pad dimension 2 (M) to max, and dimension 1 (H) to max
                    max_m = max(t.shape[2] for t in tensors)  # max atoms dim
                    max_h = max(t.shape[1] for t in tensors)  # max history dim
                    padded_tensors = []
                    for tensor in tensors:
                        s_dim, h_dim, m_dim, last_dim = tensor.shape
                        padded = tensor
                        if h_dim == 0:
                            # Special case: empty history, just create new shape
                            padded = torch.zeros(
                                (s_dim, max_h, max_m, last_dim),
                                device=tensor.device,
                                dtype=tensor.dtype,
                            )
                        elif m_dim < max_m or h_dim < max_h:
                            pad_h = max_h - h_dim
                            # For [S, H, M, 3]: pad M (dim 2) and H (dim 1)
                            # H is padded at the front, so the newest pair stays last
                            n_tail = 3 if has_cell_dofs else 0
                            padded = _pad_before_tail(tensor, 2, max_m, n_tail)
                            padded = torch.nn.functional.pad(
                                padded, (0, 0, 0, 0, pad_h, 0)
                            )
                        padded_tensors.append(padded)
                    concatenated[prop] = torch.cat(padded_tensors, dim=0)
                else:
                    # Unknown shape, just concatenate without padding
                    concatenated[prop] = torch.cat(tensors, dim=0)
            else:
                concatenated[prop] = torch.cat(tensors, dim=0)
        elif is_dataclass(tensors[0]):  # e.g. NoseHooverChain: concatenate its fields
            first = tensors[0]
            concatenated[prop] = replace(
                first,
                **{
                    f.name: torch.cat([getattr(t, f.name) for t in tensors])
                    for f in fields(first)
                    if isinstance(val := getattr(first, f.name), torch.Tensor)
                    and val.ndim
                },
            )
        else:  # Non-tensor attributes, take first one (they should all be identical)
            concatenated[prop] = tensors[0]

    for prop, tensors in per_group_tensors.items():
        concatenated[prop] = (
            torch.cat(tensors, dim=0)
            if isinstance(tensors[0], torch.Tensor)
            else tensors[0]
        )

    # Concatenate system indices
    concatenated["system_idx"] = torch.cat(new_system_indices)
    concatenated["group_idx"] = torch.cat(new_group_indices)

    # Concatenate extras
    concatenated["_system_extras"] = {
        key: torch.cat(tensors, dim=0) for key, tensors in system_extras_tensors.items()
    }
    concatenated["_atom_extras"] = {
        key: torch.cat(tensors, dim=0) for key, tensors in atom_extras_tensors.items()
    }

    # Merge constraints
    constraint_lists = [state.constraints for state in states]
    num_systems_per_state = [state.n_systems for state in states]
    constraints = merge_constraints(
        constraint_lists,
        torch.tensor(num_atoms_per_state, device=target_device),
        torch.tensor(num_systems_per_state, device=target_device),
    )

    # Create a new instance of the same class
    return state_class(**concatenated, _constraints=constraints)


def initialize_state(
    system: StateLike,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> SimState:
    """Initialize state tensors from a atomistic system representation.

    Converts various atomistic system representations (ASE Atoms, pymatgen Structure,
    PhonopyAtoms, or existing SimState) to a SimState object.

    Args:
        system (StateLike): Input system to convert to state tensors
        device (torch.device): Device to create tensors on
        dtype (torch.dtype): Data type for tensor values

    Returns:
        SimState: State representation initialized from input system

    Raises:
        ValueError: If system type is not supported or if list items have inconsistent
        types
    """
    # TODO: create a way to pass velocities from pmg and ase

    if isinstance(system, SimState):
        return system.clone().to(device, dtype)

    if isinstance(system, list | tuple) and all(isinstance(s, SimState) for s in system):
        system: list[SimState] = typing.cast("list[SimState]", system)
        return ts.concatenate_states([state.to(device, dtype) for state in system])

    converters = [
        ("pymatgen.core", "Structure", ts.io.structures_to_state),
        ("ase", "Atoms", ts.io.atoms_to_state),
        ("phonopy.structure.atoms", "PhonopyAtoms", ts.io.phonopy_to_state),
    ]

    # Try each converter
    for module_path, class_name, converter_func in converters:
        try:
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)

            if isinstance(system, cls) or (
                isinstance(system, list | tuple)
                and all(isinstance(s, cls) for s in system)
            ):
                return converter_func(system, device, dtype)
        except ImportError:
            continue

    # remaining code just for informative error
    all_same_type = (
        isinstance(system, list | tuple)
        and all(isinstance(s, type(system[0])) for s in system)
        and system
    )
    if isinstance(system, list | tuple) and not all_same_type:
        raise ValueError(
            f"All items in list must be of the same type, "
            f"found {type(system[0])} and {type(system[1])}"
        )

    system_type = (
        f"list[{type(system[0])}]" if isinstance(system, list | tuple) else type(system)
    )

    raise ValueError(f"Unsupported {system_type=}")
