"""The core state representation.

The main SimState class represents atomistic systems with support for batched
operations and conversion to/from various atomistic formats.
"""

import copy
import functools
import importlib
import itertools
import math
import operator
import types
import typing
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten  # noqa: PLC2701

import torch_sim as ts
from torch_sim.math import _sum_per_system
from torch_sim.typing import Coerced, StateLike, SystemExtras


if TYPE_CHECKING:
    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from pymatgen.core import Structure

from torch_sim.constraints import (
    AtomConstraint,
    Constraint,
    SystemConstraint,
    _dof_per_system,
    merge_constraints,
    validate_constraints,
)


# Canonical model output keys that are handled explicitly by integrators/runners
_CANONICAL_MODEL_KEYS = frozenset({"energy", "forces", "stress"})


# Default of dataclass fields that start as None and are filled in after construction,
# by __setattr__ coercion or an optimizer init function. Typed Any so each field keeps
# the type it has once set.
DEFERRED: Any = None

# SimState class attribute naming the fields of each scope
SCOPE_SETS = {
    "per-atom": "_atom_attributes",
    "per-system": "_system_attributes",
    "per-group": "_group_attributes",
    "global": "_global_attributes",
}


# === Per-system random streams ===
# Philox4x32-10 (Salmon et al., SC'11) on int64 tensors holding 32-bit words: the
# product of two 32-bit words fits a wrapping int64 multiply, its high word is p >> 32
_MASK = 0xFFFFFFFF
_PHILOX_MUL = (0xD2511F53, 0xCD9E8D57)
_PHILOX_WEYL = (0x9E3779B9, 0xBB67AE85)
_CHILD_TAG = 1  # last counter word: 0 for draws, 1 for deriving child streams


def _philox(
    block: torch.Tensor, word: torch.Tensor | int, tag: int, key: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Four random 32-bit words from the counter (block, word, tag) and a 64-bit key."""
    c0, c1 = block & _MASK, (block >> 32) & _MASK
    # a tensor made on the device, since copying an int to it waits for queued work
    c2, c3 = (torch.full_like(block, word) if isinstance(word, int) else word), tag
    k0, k1 = key & _MASK, (key >> 32) & _MASK
    for round_idx in range(10):
        if round_idx:
            k0, k1 = k0 + _PHILOX_WEYL[0], k1 + _PHILOX_WEYL[1]
        p0, p1 = c0 * _PHILOX_MUL[0], c2 * _PHILOX_MUL[1]
        # Only the low 32 bits of the unmasked low products and keys reach the masks
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _MASK,
            p1,
            ((p0 >> 32) ^ c3 ^ k1) & _MASK,
            p0,
        )
    return c0, c1 & _MASK, c2, c3 & _MASK


def _uniform(high: torch.Tensor, low: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Uniforms (k + 1/2) 2^-b strictly inside (0, 1) from the top b bits of two words.

    b is 52 for float64 and 23 for float32, since one more bit rounds the largest to 1.
    """
    if dtype == torch.float64:
        return (((high << 20) | (low >> 12)).to(dtype) + 0.5) * 2.0**-52
    return ((high >> 9).to(dtype) + 0.5) * 2.0**-23


def _child_streams(streams: torch.Tensor, count: int) -> torch.Tensor:
    """``count`` new streams for each of ``streams``, stream by stream.

    Children depend on the parent's position, which stays unchanged.
    """
    key, counter = streams.unbind(1)
    copy_idx = torch.arange(count, device=streams.device)
    low, high, _, _ = _philox(counter[:, None], copy_idx, _CHILD_TAG, key[:, None])
    keys = ((high << 32) | low).reshape(-1)
    return torch.stack((keys, torch.zeros_like(keys)), 1)


def _repeats(keys: torch.Tensor) -> bool:
    """Whether any stream key repeats (torch.unique drops bits of int64 on MPS)."""
    ordered = keys.sort().values
    return bool((ordered[1:] == ordered[:-1]).any())


def _first_atoms(state: "SimState") -> torch.Tensor:
    """Index of the first atom of each system."""
    counts = state.n_atoms_per_system
    return counts.cumsum(0) - counts


def _draw(
    state: "SimState",
    shape: Sequence[int],
    *,
    uniform: bool = False,
    advance: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normals, or uniforms in [0, 1), with one row per atom or per system.

    A seeded state (see ``SimState.seed``) draws each row from its system's stream:
    rows are atoms if ``shape[0]`` is the number of atoms, else systems, and only the
    systems in ``advance``, all by default, move past the values drawn. An unseeded
    state draws from torch's global generator.
    """
    shape = tuple(shape)
    if shape[0] not in {state.n_atoms, state.n_systems}:
        raise ValueError(f"Draws need one row per atom or system, got shape {shape}")
    device = state.device
    if (streams := state._rng_streams) is None:  # noqa: SLF001
        sample = torch.rand if uniform else torch.randn
        return sample(shape, device=device, dtype=state.dtype)
    if state.dtype not in {torch.float32, torch.float64}:  # see _uniform
        raise TypeError(f"Seeded states draw in float32 or float64, not {state.dtype}")
    key, counter = streams.unbind(1)
    if shape[0] == state.n_atoms:
        rows, counts = state.system_idx, state.n_atoms_per_system
        local = torch.arange(state.n_atoms, device=device) - _first_atoms(state)[rows]
    else:
        rows = torch.arange(state.n_systems, device=device)
        counts, local = torch.ones_like(rows), torch.zeros_like(rows)
    width = math.prod(shape[1:])
    n_blocks = (width + 1) // 2  # each block gives two values
    blocks = (counter[rows] + local * n_blocks)[:, None]
    words = _philox(blocks + torch.arange(n_blocks, device=device), 0, 0, key[rows, None])
    first = _uniform(*words[:2], state.dtype)
    second = _uniform(*words[2:], state.dtype)
    if not uniform:  # Box-Muller, using both outputs
        radius = torch.sqrt(-2 * torch.log(first))
        first, second = (
            radius * torch.cos(2 * math.pi * second),
            radius * torch.sin(2 * math.pi * second),
        )
    step = counts * n_blocks if advance is None else counts * n_blocks * advance
    # Assign rather than add in place: split states share the parent's tensor
    state._rng_streams = torch.stack((key, counter + step), 1)  # noqa: SLF001
    values = torch.stack((first, second), -1).reshape(shape[0], -1)
    return values[:, :width].reshape(shape)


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


def _wrap_init_for_extras(cls: "type[SimState]") -> None:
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
        for extras_key in ("_system_extras", "_atom_extras"):
            if kwargs.get(extras_key) is None:
                kwargs[extras_key] = {}
        sys_extras, atom_extras = kwargs["_system_extras"], kwargs["_atom_extras"]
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

    cls.__init__ = _wrapped_init  # ty: ignore[invalid-assignment]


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

    Notes:
        Optimizer groups (`group_idx`): individual cells/frames are indexed by
        ``system_idx``, while ``group_idx`` binds consecutive coupled systems (such
        as the images of a Nudged Elastic Band path) into a single optimizer and
        autobatching unit. Optimizers like FIRE adapt velocities and step sizes
        per group, and batching keeps all systems of a group together while
        batching independent groups simultaneously. Gradient descent, BFGS and
        L-BFGS still step each system on its own: a group only converges and
        batches together, so a system that converged early keeps stepping until
        its whole group has.

    Examples:
        >>> from ase.build import bulk
        >>> atoms = [bulk("Cu"), bulk("Si"), bulk("Fe")]
        >>> state = initialize_state(atoms, torch.device("cpu"), torch.float64)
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
    system_idx: Coerced[torch.Tensor, torch.Tensor | None] = DEFERRED
    pbc: Coerced[torch.Tensor, torch.Tensor | list[bool] | bool]
    group_idx: Coerced[torch.Tensor, torch.Tensor | None] = DEFERRED
    _constraints: list["Constraint"] = field(default_factory=list)
    _system_extras: dict[str, torch.Tensor] = field(default_factory=dict)
    _atom_extras: dict[str, torch.Tensor] = field(default_factory=dict)
    _rng_streams: torch.Tensor = field(default=DEFERRED, repr=False)
    _model_output_keys: frozenset[str] = field(default=frozenset(), repr=False)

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
            _constraints: list[Constraint] = ...,
            **kwargs: Any,
        ) -> None: ...

    _atom_attributes: ClassVar[set[str]] = {
        "positions",
        "masses",
        "atomic_numbers",
        "system_idx",
    }
    _system_attributes: ClassVar[set[str]] = {"cell", "pbc", "group_idx", "_rng_streams"}
    _group_attributes: ClassVar[set[str]] = set()
    _global_attributes: ClassVar[set[str]] = {"_model_output_keys"}
    # per-system and per-group settings whose writes __setattr__ checks
    _sized_attributes: ClassVar[dict[str, str]] = {}

    @property
    def rng(self) -> typing.NoReturn:
        """Raise: a state is seeded with :meth:`seed`."""
        raise AttributeError("SimState has no rng: seed a state with state.seed(42)")

    @rng.setter
    def rng(self, _value: object) -> typing.NoReturn:
        raise AttributeError("SimState has no rng: seed a state with state.seed(42)")

    def seed(self, seed: int | Sequence[int] | None = None) -> None:
        """Give each system its own random stream, which all its random draws follow.

        A seeded system draws the same numbers in any batch, on any device and after
        a restart from a saved state. An integer seeds the systems in their current
        order. One seed per system makes each stream independent of the order. Without
        a seed, one is drawn from torch's global generator. An unseeded state draws
        from that generator directly, which is faster, noticeably so for cheap
        potentials, but depends on the batches and devices of a run. Seeded states
        draw in float32 or float64.
        """
        # integers of any type, such as numpy's or a tensor's
        given: Any = int(torch.randint(2**62, (1,))) if seed is None else seed
        try:
            seeds, count = [operator.index(given)], self.n_systems
        except TypeError:
            seeds, count = [operator.index(val) for val in given], 1
        if len(seeds) * count != self.n_systems:
            raise ValueError("Provide one seed per system")
        # as signed 64-bit integers
        keys = torch.tensor([(val + 2**63) % 2**64 - 2**63 for val in seeds])
        parents = torch.stack((keys, torch.zeros_like(keys)), 1).to(self.device)
        streams = _child_streams(parents, count)
        if _repeats(streams[:, 0]):
            raise ValueError("Provide one distinct seed per system")
        self._rng_streams = streams

    def randn(self, shape: Sequence[int]) -> torch.Tensor:
        """Standard normal numbers on the state's device, in its dtype.

        ``shape[0]`` is the number of atoms or of systems. After :meth:`seed` each
        row comes from the stream of its system, otherwise all come from torch's
        global generator. Integrators and Monte Carlo moves draw their noise here.
        """
        return _draw(self, shape)

    def rand(self, shape: Sequence[int]) -> torch.Tensor:
        """Uniform numbers in [0, 1) on the state's device, drawn like :meth:`randn`."""
        return _draw(self, shape, uniform=True)

    def __setattr__(self, name: str, value: object) -> None:  # noqa: C901
        """Coerce pbc and system_idx on every assignment.

        Routes writes to existing extras keys back into their extras dict.
        """
        if (extras := self._extras_holding(name)) is not None:
            if value is None:
                del extras[name]
            else:
                extras[name] = value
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
                self._check_group_attributes(n_groups)
                object.__setattr__(self, "_n_groups", n_groups)
        elif name == "cell" and "_n_groups" in self.__dict__:
            if not isinstance(value, torch.Tensor) or value.shape != self.cell.shape:
                raise ValueError(f"New cell must have shape {self.cell.shape}")
        elif (scope := self._sized_attributes.get(name)) and (
            "_n_groups" in self.__dict__
        ):
            value = self._sized_value(name, value, scope)
        super().__setattr__(name, value)

    def _sized_value(self, name: str, value: object, scope: str) -> object:
        """Check a per-system or per-group tensor attribute written after init.

        A scalar is broadcast like the value it replaces, and a tensor must have one
        entry per system or group along its leading dim. Tensors keep their dtype.
        Reads only shapes, so it doesn't synchronize with the device.
        """
        n_values = self.cell.shape[0] if scope == "per-system" else self.n_groups
        old = self.__dict__.get(name)
        if not isinstance(old, torch.Tensor):
            if is_dataclass(value):  # e.g. a NoseHooverChain
                for attr in fields(value):
                    tensor = getattr(value, attr.name)
                    if (
                        isinstance(tensor, torch.Tensor)
                        and tensor.ndim
                        and len(tensor) != n_values
                    ):
                        raise ValueError(
                            f"{name}.{attr.name} must have {n_values} entries"
                        )
            return value
        if isinstance(value, torch.Tensor):
            value = value.to(old.device)
        else:
            value = torch.as_tensor(value, dtype=old.dtype, device=old.device)
        if value.ndim == 0:
            return value.expand_as(old).clone()
        if len(value) != n_values:
            raise ValueError(
                f"{name} takes one value {scope.replace('-', ' ')}, so its leading dim "
                f"must be {n_values}, got shape {tuple(value.shape)}"
            )
        if old.ndim == 1 and value.ndim > 1:
            if value.numel() != n_values:
                raise ValueError(f"{name} must have one scalar {scope.replace('-', ' ')}")
            return value.reshape(n_values)
        return value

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

        n_systems = len(torch.unique_consecutive(self.system_idx))
        streams = self._rng_streams
        if streams is not None and (
            streams.shape != (n_systems, 2) or _repeats(streams[:, 0])
        ):
            raise ValueError(
                "Systems need distinct random streams, but copies of a seeded system "
                "share one. Seed the combined state instead, or give each copy a "
                "seed of its own first"
            )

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

        if self._constraints:
            self.constraints = self._constraints

        ts.transforms.check_pbc_shape(self.pbc, n_systems)

        tensor_attrs = "positions masses cell atomic_numbers pbc system_idx group_idx"
        if len({getattr(self, attr).device for attr in tensor_attrs.split()}) > 1:
            raise ValueError("All tensors must be on the same device")

        self._check_group_attributes(n_groups)
        # Validate extras shapes and prevent shadowing
        all_attrs = self._get_all_attributes()
        for kind, extras, size_name, size in (
            ("System", self._system_extras, "n_systems", n_systems),
            ("Atom", self._atom_extras, "n_atoms", self.n_atoms),
        ):
            for key, val in extras.items():
                if key in all_attrs or hasattr(type(self), key):
                    raise ValueError(
                        f"{kind} extra '{key}' shadows an existing attribute"
                    )
                if not isinstance(val, torch.Tensor):
                    raise TypeError(f"{kind} extra '{key}' must be a torch.Tensor")
                if val.shape[:1] != (size,):
                    raise ValueError(
                        f"{kind} extra '{key}' leading dim must be "
                        f"{size_name}={size}, got shape {tuple(val.shape)}"
                    )
                if val.device != self.device:
                    raise ValueError(
                        f"{kind} extra '{key}' is on {val.device}, "
                        f"but the state is on {self.device}"
                    )

    def _check_group_attributes(self, n_groups: int) -> None:
        """Raise if a per-group tensor's leading dim is not ``n_groups``."""
        for name, val in get_attrs_for_scope(self, "per-group"):
            if isinstance(val, torch.Tensor) and val.shape[0] != n_groups:
                raise ValueError(
                    f"Group attribute '{name}' leading dim must be "
                    f"n_groups={n_groups}, got {val.shape[0]}"
                )

    @classmethod
    def _get_scoped_attributes(cls) -> set[str]:
        """Get the attributes listed in any scope set."""
        return set().union(*(getattr(cls, scope) for scope in SCOPE_SETS.values()))

    @classmethod
    def _get_all_attributes(cls) -> set[str]:
        """Get all attributes of the SimState."""
        return cls._get_scoped_attributes() | {
            "_constraints",
            "_system_extras",
            "_atom_extras",
        }

    def __getattr__(self, name: str) -> torch.Tensor:
        """Allow attribute-style access to extras dict entries.

        Only called by Python as a fallback after normal lookup (descriptors,
        instance __dict__, class attributes) fails, so real fields like
        ``positions`` and properties like ``n_atoms`` never reach this method.
        The return type is ``torch.Tensor`` because extras dicts only hold tensors.
        """
        if (extras := self._extras_holding(name)) is not None:
            return extras[name]
        # Raise AttributeError so that Python's getattr(obj, name, default),
        # hasattr(obj, name), and other descriptor-protocol machinery work correctly.
        raise AttributeError(
            f"'{type(self).__name__}' has no attribute or extra '{name}'"
        )

    def _extras_holding(self, name: str) -> dict[str, Any] | None:
        """The extras dict holding public ``name``, or None (also before init)."""
        if not name.startswith("_"):
            for extras_attr in ("_system_extras", "_atom_extras"):
                extras = self.__dict__.get(extras_attr, {})
                if name in extras:
                    return extras
        return None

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

    @property
    def model_outputs(self) -> dict[str, torch.Tensor]:
        """Per-atom and per-system predictions retained from the latest evaluation.

        Input extras and predictions from earlier calls are excluded. Values share
        storage with the state. Optimizers retain the original forces before
        projection, and constant-volume MD can report stress without using it.
        """
        outputs = {}
        for key in self._model_output_keys:
            if key in _CANONICAL_MODEL_KEYS:
                # The raw prediction can differ from the field used for stepping.
                value = self.__dict__.get(f"_model_{key}")
                if value is None:
                    value = self.__dict__.get(key)
            else:
                value = self._atom_extras.get(key, self._system_extras.get(key))
            if value is not None:
                outputs[key] = value
        return outputs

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
        keys = set()
        for key, val in model_output.items():
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            if key in _CANONICAL_MODEL_KEYS:
                keys.add(key)
                continue
            if _is_atom_extra(key, val.shape[0], self.n_atoms, self.n_systems):
                self._system_extras.pop(key, None)
                self._atom_extras[key] = val
            elif val.shape[0] == self.n_systems:
                self._atom_extras.pop(key, None)
                self._system_extras[key] = val
            else:
                continue
            keys.add(key)
        self._model_output_keys = frozenset(keys)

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
        ones = torch.ones_like(self.system_idx, dtype=torch.int64)
        return _sum_per_system(ones, self.system_idx, self.n_systems)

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
        self.cell = value

    @property
    def row_vector_cell(self) -> torch.Tensor:
        """Unit cell following the row vector convention."""
        return self.cell.mT

    @row_vector_cell.setter
    def row_vector_cell(self, value: torch.Tensor) -> None:
        self.cell = value.mT

    def set_constrained_positions(self, new_positions: torch.Tensor) -> None:
        """Set the positions and apply constraints if they exist.

        Args:
            new_positions: New positions tensor with shape (n_atoms, 3)
        """
        for constraint in self.constraints:
            constraint.adjust_positions(self, new_positions)
        self.positions = new_positions

    def set_constrained_cell(
        self, new_cell: torch.Tensor, *, scale_atoms: bool = False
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
        """The constraints applied to the state.

        Change them by assignment, not in place: it validates them and stores copies
        on the state's device and dtype.
        """
        return self._constraints

    @constraints.setter
    def constraints(self, constraints: list[Constraint] | Constraint) -> None:
        if isinstance(constraints, Constraint):
            constraints = [constraints]
        constraints = [con.to(self.device, self.dtype) for con in constraints]
        validate_constraints(constraints, state=self)
        self._constraints = constraints

    def _cell_transform(
        self, old_cell: torch.Tensor, new_cell: torch.Tensor
    ) -> torch.Tensor:
        """Row-vector map that keeps fractional coordinates fixed under a cell change."""
        return torch.linalg.solve(old_cell.mT, new_cell.mT)

    def set_cell(self, cell: torch.Tensor, *, scale_atoms: bool = False) -> None:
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
            old, new = (
                ts.transforms.complete_cell(value.mT, self.pbc).mT
                for value in (self.cell, cell)
            )
            transform = self._cell_transform(old, new)
            self.positions = torch.bmm(
                self.positions.unsqueeze(1), transform[self.system_idx]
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
            stuck = (dof_per_system <= 0).nonzero().flatten().tolist()
            raise ValueError(
                "Degrees of freedom cannot be zero or negative, but constraints remove "
                f"all of them in systems {stuck}"
            )
        return dof_per_system

    @staticmethod
    def _clone_attr(value: object) -> object:
        """Clone one attribute value.

        Tensors are cloned rather than deep-copied, also inside extras and dataclasses:
        a deep copy of a view, as ``split`` returns, copies the memory of all systems.
        """
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, dict):
            return {key: SimState._clone_attr(val) for key, val in value.items()}
        if is_dataclass(value):
            return _map_tensor_fields(value, torch.clone)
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

        Example::

            from torch_sim.integrators.md import MDState

            md_state = MDState.from_state(
                sim_state,
                energy=model_output["energy"],
                forces=model_output["forces"],
                momenta=torch.zeros_like(sim_state.positions),
            )
        """
        all_known = cls._get_all_attributes()
        attrs: dict[str, Any] = {
            name: cls._clone_attr(val)
            for name, val in state.attributes.items()
            if name in all_known
        }
        # unknown tensors become extras, other values go to __init__ as they are
        for key, val in additional_attrs.items():
            if key in all_known or not isinstance(val, torch.Tensor) or val.ndim == 0:
                attrs[key] = val
            elif _is_atom_extra(key, val.shape[0], state.n_atoms, state.n_systems):
                attrs["_atom_extras"][key] = val
            elif val.shape[0] == state.n_systems:
                attrs["_system_extras"][key] = val
            else:
                raise ValueError(f"Attribute '{key}' has invalid leading dimension")
        return cls(**attrs)

    def to_atoms(
        self,
        *,
        system_extras_map: dict[str, str] | None = None,
        atom_extras_map: dict[str, str] | None = None,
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
        system_extras_map: dict[str, str] | None = None,
        atom_extras_map: dict[str, str] | None = None,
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
        system_indices = _normalize_system_indices(
            system_indices, self.n_systems, self.device
        )
        return _slice_state(self, system_indices)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Merge scope sets along the MRO and validate them.

        Subclasses list only the attributes they add to each scope set. Enforce that
        derived states have no tensor attributes that can also be None (torch.cat
        can't concatenate a tensor with None) and that every attribute has a scope.
        """
        for scope in SCOPE_SETS.values():
            merged = set().union(*(vars(base).get(scope, ()) for base in cls.__mro__))
            setattr(cls, scope, merged)
        # Settings only: private caches such as MDState._model_stress may become None
        cls._sized_attributes = {
            name: scope
            for scope in ("per-system", "per-group")
            for name in getattr(cls, SCOPE_SETS[scope])
            if name not in {"cell", "pbc", "group_idx"} and not name.startswith("_")
        }
        cls._assert_no_tensor_attributes_can_be_none()
        cls._assert_all_attributes_have_defined_scope()
        super().__init_subclass__(**kwargs)

    @classmethod
    def _assert_no_tensor_attributes_can_be_none(cls) -> None:
        for attr_name, attr_type_hint in typing.get_type_hints(cls).items():
            if typing.get_origin(attr_type_hint) in {typing.Union, types.UnionType}:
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
        all_defined_attributes = cls._get_scoped_attributes()
        # 1) assert that no attribute is defined twice in all_defined_attributes
        scope_sets = [getattr(cls, scope) for scope in SCOPE_SETS.values()]
        duplicates = set().union(
            *(set_a & set_b for set_a, set_b in itertools.combinations(scope_sets, 2))
        )
        if duplicates:
            raise TypeError(
                f"Attributes {duplicates} are declared multiple times in {cls.__name__} "
                "in _atom_attributes, _system_attributes, or _global_attributes"
            )

        # 2) assert that all public data attributes have a scope
        all_annotations = {}
        for parent_cls in cls.mro():
            all_annotations.update(getattr(parent_cls, "__annotations__", {}))
        class_namespace = vars(cls)
        for attr_name in set(class_namespace) | set(all_annotations):
            needs_scope = not (
                attr_name.startswith("_")
                or isinstance(class_namespace.get(attr_name), property)
                or callable(getattr(cls, attr_name, None))
                or typing.get_origin(all_annotations.get(attr_name)) is typing.ClassVar
            )
            if needs_scope and attr_name not in all_defined_attributes:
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
        self.reference_cell = value.mT

    @staticmethod
    def _deform_grad(
        reference_row_vector_cell: torch.Tensor, row_vector_cell: torch.Tensor
    ) -> torch.Tensor:
        """Deformation gradient from the reference cell to the current cell."""
        return torch.linalg.solve(reference_row_vector_cell, row_vector_cell).mT

    def deform_grad(self) -> torch.Tensor:
        """Deformation gradient from the reference cell to the current cell."""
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
    system_indices: int | list[int] | slice | torch.Tensor,
    n_systems: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert system indices of any supported type to a tensor of non-negative indices.

    Accepts an int, list, slice, index tensor or boolean mask of shape (n_systems,).
    Negative indices count from the end, out-of-range indices raise an IndexError.
    """
    if isinstance(system_indices, int):
        system_indices = [system_indices]
    if isinstance(system_indices, list):  # handled like a tensor of indices or a mask
        system_indices = torch.tensor(system_indices, device=device)
    if isinstance(system_indices, slice):
        return torch.arange(n_systems, device=device)[system_indices]
    if isinstance(system_indices, torch.Tensor):
        if system_indices.dtype == torch.bool:  # a mask, e.g. from a convergence check
            if system_indices.shape != (n_systems,):
                raise IndexError(
                    f"Boolean mask must have shape ({n_systems},), "
                    f"got {tuple(system_indices.shape)}"
                )
            return system_indices.to(device=device).nonzero().flatten()
        system_indices = system_indices.reshape(-1).to(device)
        # checked here since indexing would silently wrap a still-negative index
        if ((system_indices < -n_systems) | (system_indices >= n_systems)).any():
            raise IndexError(
                f"System indices {system_indices.tolist()} out of range for "
                f"{n_systems} systems"
            )
        return system_indices % n_systems if n_systems else system_indices
    raise TypeError(f"Unsupported index type: {type(system_indices)}")


def _state_to_device[T: SimState](
    state: T, device: torch.device | None = None, dtype: torch.dtype | None = None
) -> T:
    """Copy the state to ``device`` and its floating point tensors to ``dtype``."""
    device = state.device if device is None else device
    dtype = state.dtype if dtype is None else dtype

    def move(tensor: torch.Tensor) -> torch.Tensor:
        # floating point tensors like forces take the new dtype, others like
        # system_idx keep theirs
        if tensor.is_floating_point():
            return tensor.to(device=device, dtype=dtype)
        return tensor.to(device=device)

    attrs = state.attributes
    for attr_name, attr_value in attrs.items():
        if isinstance(attr_value, torch.Tensor):
            attrs[attr_name] = move(attr_value)
        elif attr_name in {"_system_extras", "_atom_extras"}:
            attrs[attr_name] = {key: move(val) for key, val in attr_value.items()}
        else:
            attrs[attr_name] = _map_tensor_fields(attr_value, move)
    attrs["atomic_numbers"] = attrs["atomic_numbers"].to(dtype=torch.int)
    return type(state)(**attrs)


def normalized_device(device: torch.device | str) -> torch.device:
    """The device, with an unindexed accelerator resolved to its tensors' index.

    That is the current GPU for ``cuda`` and 0 for others such as ``mps``.
    """
    device = torch.device(device)
    if device.type == "cpu" or device.index is not None:
        return device
    index = torch.cuda.current_device() if device.type == "cuda" else 0
    return torch.device(device.type, index)


def to_device(value: Any, device: torch.device) -> Any:
    """Move the states and tensors in dicts, lists and tuples to ``device``.

    Containers that hold nothing to move stay the same objects, as a callback may share
    them with the caller.
    """
    if isinstance(value, SimState | torch.Tensor):
        return value if value.device == device else value.to(device)
    children, spec = tree_flatten(value, is_leaf=lambda node: node is not value)
    if len(children) == 1 and children[0] is value:  # not a container
        return value
    moved = [to_device(child, device) for child in children]
    if all(map(operator.is_, moved, children)):
        return value
    return tree_unflatten(moved, spec)


def _snapshot_predictions(state: SimState) -> None:
    """Keep predictions before another bin reuses the model's output buffers."""
    # Copy just predictions, not the entire state (e.g. a dense optimizer Hessian).
    for name in (*_CANONICAL_MODEL_KEYS, "_model_forces", "_model_stress"):
        if isinstance(value := vars(state).get(name), torch.Tensor):
            vars(state)[name] = value.clone()
    for extras in (state.atom_extras, state.system_extras):
        for key in extras.keys() & state._model_output_keys:  # noqa: SLF001
            extras[key] = extras[key].clone()


def detach_state_graph[T: SimState](state: T) -> T:
    """Detach any autograd-graph-carrying tensors and extras on a state, in place.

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
    # vars() since only the graph changes, also for settings fixed at initialization
    for tensors in (vars(state), state.atom_extras, state.system_extras):
        for name, value in tensors.items():
            if isinstance(value, torch.Tensor) and value.requires_grad:
                tensors[name] = value.detach()
            elif is_dataclass(value):  # e.g. a NoseHooverChain
                tensors[name] = _map_tensor_fields(value, torch.detach)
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


def _take(value: Any, index: Any) -> Any:
    """Index a tensor, or each non-scalar tensor field of a dataclass of tensors."""
    if isinstance(value, torch.Tensor):
        return value[index]
    return _map_tensor_fields(value, lambda t: t[index] if t.ndim else t)


def _declared_attrs(
    state: SimState, scope: str
) -> Generator[tuple[str, Any], None, None]:
    """Names and values of the dataclass fields of a scope, without extras.

    Yields:
        tuple[str, Any]: Attribute names and values
    """
    if scope not in SCOPE_SETS:
        raise ValueError(f"Unknown scope: {scope!r}")
    for attr_name in getattr(state, SCOPE_SETS[scope]):
        yield attr_name, getattr(state, attr_name)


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
    yield from _declared_attrs(state, scope)
    if scope == "per-system":
        yield from state.system_extras.items()
    elif scope == "per-atom":
        yield from state.atom_extras.items()


def _filter_attrs_by_index(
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
    system_remap = torch.empty(state.n_systems, dtype=torch.long, device=state.device)
    system_remap[system_indices] = torch.arange(len(system_indices), device=state.device)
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
        copy.deepcopy(c)  # so that nothing is shared with the state
        for con in state.constraints
        if (c := con.select_constraint(atom_mask, system_mask))
    ]
    new_atom_idx = atom_remap[torch.where(atom_mask)[0]]
    new_system_idx = system_remap[torch.where(system_mask)[0]]
    for c in filtered_attrs["_constraints"]:
        if isinstance(c, AtomConstraint):
            c.atom_idx = new_atom_idx[c.atom_idx]
        elif isinstance(c, SystemConstraint):
            c.system_idx = new_system_idx[c.system_idx]

    for name, val in _declared_attrs(state, "per-atom"):
        filtered_attrs[name] = val[atom_indices]
    filtered_attrs["system_idx"] = system_remap[filtered_attrs["system_idx"]]

    for name, val in _declared_attrs(state, "per-system"):
        filtered_attrs[name] = _take(val, system_indices)
    filtered_attrs["group_idx"] = new_group_idx

    for name, val in get_attrs_for_scope(state, "per-group"):
        filtered_attrs[name] = _take(val, old_group_indices)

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
        output_atom_sizes = _sum_per_system(
            n_atoms_per_system, state.group_idx, state.n_groups
        ).tolist()
    n_outputs = len(output_system_sizes)
    system_offsets = [0, *itertools.accumulate(output_system_sizes)]

    # system_idx and group_idx restart from 0 in every output
    first_system = torch.tensor(system_offsets[:-1], device=state.device)
    output_of_system = torch.arange(n_outputs, device=state.device).repeat_interleave(
        torch.tensor(output_system_sizes, device=state.device)
    )
    local_system_idx = state.system_idx - first_system[output_of_system][state.system_idx]
    split_per_atom = {"system_idx": torch.split(local_system_idx, output_atom_sizes)}
    for attr_name, attr_value in _declared_attrs(state, "per-atom"):
        if attr_name != "system_idx":
            split_per_atom[attr_name] = torch.split(attr_value, output_atom_sizes)

    # Single systems get the default single group without validating it
    split_per_system = {
        "group_idx": [None] * n_outputs
        if by == "system"
        else torch.zeros_like(state.group_idx).split(output_system_sizes)
    }
    for attr_name, attr_value in _declared_attrs(state, "per-system"):
        if attr_name != "group_idx":
            split_per_system[attr_name] = [
                _take(attr_value, slice(start, stop))
                for start, stop in itertools.pairwise(system_offsets)
            ]

    # Each output takes the group row of its first system
    per_group_attrs = list(get_attrs_for_scope(state, "per-group"))
    group_rows = state.group_idx[first_system].tolist() if per_group_attrs else []
    for attr_name, attr_value in per_group_attrs:
        split_per_system[attr_name] = [
            _take(attr_value, slice(row, row + 1)) for row in group_rows
        ]

    global_attrs = dict(get_attrs_for_scope(state, "global"))
    split_system_extras = {
        key: torch.split(val, output_system_sizes)
        for key, val in state.system_extras.items()
    }
    split_atom_extras = {
        key: torch.split(val, output_atom_sizes) for key, val in state.atom_extras.items()
    }
    system_constraints = _split_constraints(state)

    states: list[T] = []
    for out_idx, (start, stop) in enumerate(itertools.pairwise(system_offsets)):
        attrs: dict[str, Any] = {
            **{name: values[out_idx] for name, values in split_per_atom.items()},
            **{name: values[out_idx] for name, values in split_per_system.items()},
            **global_attrs,
            "_system_extras": {
                key: values[out_idx] for key, values in split_system_extras.items()
            },
            "_atom_extras": {
                key: values[out_idx] for key, values in split_atom_extras.items()
            },
            "_constraints": _join_constraints(
                system_constraints[start:stop], n_atoms_per_system[start:stop]
            ),
        }
        states.append(type(state)(**attrs))

    return states


def _select_systems[T: SimState](state: T, system_mask: torch.Tensor) -> T:
    """Copy the systems where ``system_mask`` is True, in their order, as a new state."""
    atom_indices = torch.where(system_mask[state.system_idx])[0]
    system_indices = torch.where(system_mask)[0]
    return type(state)(**_filter_attrs_by_index(state, atom_indices, system_indices))


def _slice_system_range[T: SimState](
    state: T,
    start: int,
    stop: int,
    system_atom_offsets: Sequence[int],
    system_constraints: Sequence[list[Constraint]],
) -> T:
    """Copy the consecutive systems ``start`` to ``stop - 1`` of a state.

    Unlike indexing, the cost depends only on the size of the slice, not the state.

    Args:
        state (SimState): The state to slice.
        start (int): First system of the slice.
        stop (int): System after the last one of the slice.
        system_atom_offsets (Sequence[int]): First atom of every system of
            ``state``, followed by ``n_atoms``.
        system_constraints (Sequence[list[Constraint]]): Constraints of every system
            of ``state``, from ``_split_constraints``.

    Returns:
        SimState: The systems as a new state, with groups numbered from 0.
    """
    atom_start, atom_stop = system_atom_offsets[start], system_atom_offsets[stop]
    first_group, last_group = state.group_idx[[start, stop - 1]].tolist()

    def take(values: Any, first: int, last: int) -> Any:
        # clone so the slice shares no memory with the state
        sliced = _take(values, slice(first, last))
        if isinstance(sliced, torch.Tensor):
            return sliced.clone()
        return _map_tensor_fields(sliced, torch.clone)

    attrs: dict[str, Any] = dict(get_attrs_for_scope(state, "global"))
    for name, val in _declared_attrs(state, "per-atom"):
        attrs[name] = take(val, atom_start, atom_stop)
    for name, val in _declared_attrs(state, "per-system"):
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
    n_atoms = torch.tensor(system_atom_offsets[start : stop + 1], device=state.device)
    attrs["_constraints"] = _join_constraints(
        system_constraints[start:stop], n_atoms.diff()
    )
    return type(state)(**attrs)


def _split_constraints(state: SimState) -> list[list[Constraint]]:
    """The constraints of every system, with indices relative to the system."""
    per_constraint = [con.split(state.n_atoms_per_system) for con in state.constraints]
    return [
        [sub for split in per_constraint if (sub := split[sys_idx]) is not None]
        for sys_idx in range(state.n_systems)
    ]


def _join_constraints(
    system_constraints: Sequence[list[Constraint]], n_atoms_per_system: torch.Tensor
) -> list[Constraint]:
    """Merge the constraints of consecutive systems, as concatenate_states does."""
    if len(system_constraints) == 1:
        return system_constraints[0]
    if not any(system_constraints):
        return []
    return merge_constraints(system_constraints, n_atoms_per_system)


def _pop_states[T: SimState](state: T, pop_indices: torch.Tensor) -> tuple[T, list[T]]:
    """Split ``state`` into the systems it keeps and one state per popped system.

    Unlike :meth:`SimState.pop`, this does not modify ``state``.
    """
    if len(pop_indices) == 0:
        return state, []

    keep_mask = torch.ones(state.n_systems, dtype=torch.bool, device=state.device)
    keep_mask[pop_indices] = False
    # slicing keeps the order of pop_indices, also when they are not ascending
    popped = _split_state(_slice_state(state, pop_indices))
    return _select_systems(state, keep_mask), popped


def _atom_indices(state: SimState, system_indices: torch.Tensor) -> torch.Tensor:
    """Atom indices of the selected systems in the requested order."""
    counts = state.n_atoms_per_system[system_indices]
    # each selected atom's offset from its position in the output
    shift = _first_atoms(state)[system_indices] - (counts.cumsum(0) - counts)
    atom_indices = torch.repeat_interleave(shift, counts)
    atom_indices += torch.arange(len(atom_indices), device=state.device)
    return atom_indices


def _slice_state[T: SimState](state: T, system_indices: torch.Tensor) -> T:
    """Copy the given systems as a new state, in the order of ``system_indices``.

    E.g. ``system_indices=[3, 1, 4]`` makes systems 3, 1, 4 the new systems 0, 1, 2.
    """
    if len(system_indices) == 0:
        raise ValueError("system_indices cannot be empty")

    atom_indices = _atom_indices(state, system_indices)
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


def _pad_optimizer_tensors(
    tensors: list[torch.Tensor], *, has_cell_dofs: bool
) -> list[torch.Tensor]:
    """Zero-pad per-system optimizer tensors of different sizes to a common shape.

    BFGS Hessians [S, D, D] are padded in both D dims, and L-BFGS histories
    [S, H, M, 3] in M, before the trailing cell DOFs of cell optimizer states. The
    history H is padded at the front, so the newest pair stays last. Tensors of other
    ranks are returned unchanged.
    """
    if tensors[0].ndim == 3:
        size = max(t.shape[-1] for t in tensors)
        n_tail = 9 if has_cell_dofs else 0
        return [
            t
            if t.shape[-1] == size
            else _pad_before_tail(_pad_before_tail(t, 1, size, n_tail), 2, size, n_tail)
            for t in tensors
        ]
    if tensors[0].ndim == 4:
        max_h = max(t.shape[1] for t in tensors)
        max_m = max(t.shape[2] for t in tensors)
        n_tail = 3 if has_cell_dofs else 0
        return [
            t
            if t.shape[1:3] == (max_h, max_m)
            else torch.nn.functional.pad(
                _pad_before_tail(t, 2, max_m, n_tail), (0, 0, 0, 0, max_h - t.shape[1], 0)
            )
            for t in tensors
        ]
    return tensors


def _shared_setting(attr_name: str, values: Sequence[Any]) -> Any:
    """The setting all states to concatenate share, raising if they disagree on it."""
    if attr_name == "_model_output_keys":
        # A prediction is reportable only when every system has a current value.
        return values[0].intersection(*values[1:])
    for value in values[1:]:
        same = (
            torch.equal(value, values[0])
            if isinstance(value, torch.Tensor) and isinstance(values[0], torch.Tensor)
            else value == values[0]
        )
        if not same:
            raise ValueError(
                f"Cannot concatenate states with different {attr_name}: "
                f"{values[0]!r} != {value!r}"
            )
    return values[0]


def _copies[T: SimState](state: T, count: int) -> T:
    """``count`` copies of ``state`` as one state, copy by copy.

    Copies of a seeded state may not share its random streams, so each gets children
    of them.
    """
    streams = state._rng_streams  # noqa: SLF001
    state = copy.copy(state)
    state._rng_streams = DEFERRED  # noqa: SLF001
    copies = concatenate_states([state] * count)
    if streams is not None:
        children = _child_streams(streams, count).view(-1, count, 2)
        copies._rng_streams = children.transpose(0, 1).reshape(-1, 2)  # noqa: SLF001
    return copies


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

    first_state = states[0]
    state_class = type(first_state)
    if not all(type(state) is state_class for state in states):
        raise TypeError("All states must be of the same type")
    target_device = device or first_state.device

    # Global properties come from the first state, so they must agree across states
    concatenated = {
        attr_name: _shared_setting(
            attr_name, [getattr(state, attr_name) for state in states]
        )
        for attr_name, _ in get_attrs_for_scope(first_state, "global")
    }

    per_atom_tensors = defaultdict(list)
    per_system_tensors = defaultdict(list)
    per_group_tensors = defaultdict(list)
    system_extras_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
    atom_extras_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
    system_extras = {key for state in states for key in state.system_extras}
    new_system_indices, new_group_indices = [], []
    system_offset = group_offset = 0

    for source_state in states:
        state = (
            source_state
            if source_state.device == target_device
            else source_state.to(target_device)
        )
        # system_idx, group_idx and extras are handled separately
        for prop, val in _declared_attrs(state, "per-atom"):
            if prop != "system_idx":
                per_atom_tensors[prop].append(val)
        for prop, val in _declared_attrs(state, "per-system"):
            if prop != "group_idx":
                per_system_tensors[prop].append(val)
        for prop, val in get_attrs_for_scope(state, "per-group"):
            per_group_tensors[prop].append(val)
        for key, val in state.system_extras.items():
            system_extras_tensors[key].append(val)
        for key, val in state.atom_extras.items():
            # one-atom systems can't tell the scopes apart, so the others decide
            is_system_extra = (
                state.n_atoms == state.n_systems
                and key in system_extras
                and key not in state.system_extras
            )
            extras = system_extras_tensors if is_system_extra else atom_extras_tensors
            extras[key].append(val)

        new_system_indices.append(state.system_idx + system_offset)
        new_group_indices.append(state.group_idx + group_offset)
        system_offset += state.n_systems
        group_offset += state.n_groups

    for prop, tensors in per_atom_tensors.items():
        concatenated[prop] = torch.cat(tensors, dim=0)

    # Get padded attributes if defined on the state class
    padded_attrs = getattr(first_state, "_padded_system_attributes", set())
    # Cell optimizer states keep their cell DOFs after the atom DOFs. Check the scope
    # set, since hasattr is also true for an extra named cell_positions
    has_cell_dofs = "cell_positions" in getattr(first_state, SCOPE_SETS["per-system"])

    for prop, tensors in per_system_tensors.items():
        if prop == "_model_stress" and any(value is None for value in tensors):
            continue  # optional stress cache, absent when any model omitted stress
        if any(value is None for value in tensors) and any(
            value is not None for value in tensors
        ):
            raise ValueError(f"Cannot concatenate states with and without {prop}")
        if isinstance(tensors[0], torch.Tensor):
            if prop in padded_attrs:
                padded = _pad_optimizer_tensors(tensors, has_cell_dofs=has_cell_dofs)
                concatenated[prop] = torch.cat(padded, dim=0)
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
        else:  # Non-tensor attributes such as the cell filter are shared settings
            concatenated[prop] = _shared_setting(prop, tensors)

    for prop, tensors in per_group_tensors.items():
        concatenated[prop] = (
            torch.cat(tensors, dim=0)
            if isinstance(tensors[0], torch.Tensor)
            else _shared_setting(prop, tensors)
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

    constraints = merge_constraints(
        [state.constraints for state in states],
        torch.tensor([state.n_atoms for state in states], device=target_device),
        torch.tensor([state.n_systems for state in states], device=target_device),
    )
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
        moved = system.to(device, dtype)
        if moved.device == system.device:
            return moved.clone()
        # the move has copied every tensor, except for those that constraints add
        moved._constraints = copy.deepcopy(moved.constraints)  # noqa: SLF001
        return moved

    if isinstance(system, list | tuple) and all(isinstance(s, SimState) for s in system):
        system: list[SimState] = typing.cast("list[SimState]", system)
        return ts.concatenate_states([state.to(device, dtype) for state in system])

    # (module, class, converter): matched against system at runtime via isinstance
    converters: list[tuple[str, str, Callable[..., SimState]]] = [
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
