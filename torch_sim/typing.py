"""Types used across TorchSim."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, Union, get_args, overload

import torch


if TYPE_CHECKING:
    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from pymatgen.core import Structure

    from torch_sim.models.interface import ModelInterface
    from torch_sim.state import SimState


@dataclass(frozen=True)
class ScopeAnnotation:
    """Marks an init or step argument that follows systems, groups or atoms into batches.

    ``value_ndim`` is the ndim of one system's (or group's) value. A value of that ndim
    (or a scalar) is shared by all systems, while one more leading dim holds a value
    per system, e.g. a stress has ``value_ndim=2``, so shape (3, 3) is shared and
    (n_systems, 3, 3) is per system. A leading dim of 1 is shared too. Per-system
    values with ``value_ndim > 0`` are pressures, whose dims have size 3, as
    ``ts.integrate`` checks before opening any trajectory files.
    Per-atom inputs always have one row per atom. Use a global scope for shared
    sequences whose length can coincide with a system or group count.
    """

    scope: Literal["per-system", "per-group", "per-atom", "global"]
    value_ndim: int = 0


# A scalar for all systems (or optimizer groups), or a tensor with one value for each.
# ts.optimize and ts.integrate initialize states in batches and hand each batch its
# own values.
PER_SYSTEM, PER_GROUP = ScopeAnnotation("per-system"), ScopeAnnotation("per-group")
PerAtomArg = Annotated[torch.Tensor, ScopeAnnotation("per-atom")]
PerSystemArg = Annotated[float | torch.Tensor, PER_SYSTEM]
PerGroupArg = Annotated[float | torch.Tensor, PER_GROUP]


def scope_from_annotation(hint: object) -> ScopeAnnotation | None:
    """Return the scope of an annotation, including optional annotations."""
    scopes: set[ScopeAnnotation] = {
        meta
        for meta in getattr(hint, "__metadata__", ())
        if isinstance(meta, ScopeAnnotation)
    }
    for argument in get_args(hint):
        if (scope := scope_from_annotation(argument)) is not None:
            scopes.add(scope)
    if len(scopes) > 1:
        raise TypeError(
            f"Annotation {hint!r} has conflicting scopes {sorted(map(repr, scopes))}"
        )
    return next(iter(scopes), None)


class Coerced[Get, Set]:
    """Annotation for a dataclass field that ``__setattr__`` coerces on assignment.

    Reads have type ``Get``; ``__init__`` and assignments accept ``Set``. Never
    instantiated: the descriptor methods exist only for type checkers.
    """

    if TYPE_CHECKING:

        @overload
        def __get__(self, obj: None, owner: type) -> Self: ...
        @overload
        def __get__(self, obj: object, owner: type) -> Get: ...
        def __get__(self, obj: object, owner: type) -> Any:
            """Return the coerced value, or the descriptor on class access."""

        def __set__(self, obj: object, value: Set) -> None:
            """Accept any value ``__setattr__`` can coerce."""


class AtomExtras(StrEnum):
    """Preferred names for per-atom :class:`~torch_sim.state.SimState` extras.

    Stored in ``SimState._atom_extras``; leading dimension is ``n_atoms``.
    """

    PARTIAL_CHARGES = "partial_charges"
    BORN_EFFECTIVE_CHARGES = "born_effective_charges"
    MAGNETIC_MOMENTS = "magnetic_moments"


class SystemExtras(StrEnum):
    """Preferred names for per-system :class:`~torch_sim.state.SimState` extras.

    Stored in ``SimState._system_extras``; leading dimension is ``n_systems``.
    """

    CHARGE = "charge"  # TOTAL_CHARGE preferred for less ambiguity with partial charges
    SPIN = "spin"  # TOTAL_SPIN preferred
    TOTAL_CHARGE = "total_charge"
    TOTAL_SPIN = "total_spin"
    EXTERNAL_E_FIELD = "external_E_field"
    POLARIZABILITY = "polarizability"
    TOTAL_POLARIZATION = "total_polarization"
    EXTERNAL_H_FIELD = "external_H_field"
    MAGNETIC_SUSCEPTIBILITY = "magnetic_susceptibility"
    TOTAL_MAGNETIZATION = "total_magnetization"
    LOG_FERMI_WALL_ENERGY = "log_fermi_wall_energy"
    RMSD_BIAS_ENERGY = "rmsd_bias_energy"
    RMSD_BIAS_N_REFS = "rmsd_bias_n_refs"
    RMSD_BIAS_DEPOSITED = "rmsd_bias_deposited"
    LOXODYNAMICS_WALL_ENERGY = "loxodynamics_wall_energy"
    LOXODYNAMICS_CV = "loxodynamics_cv"
    REPLICA_WALKER = "replica_walker"
    REPLICA_STEP = "replica_step"
    REPLICA_ATTEMPTS = "replica_exchange_attempts"
    REPLICA_ACCEPTS = "replica_exchange_accepts"


class BravaisType(StrEnum):
    """The seven 3D Bravais lattice types, from highest to lowest symmetry.

    Each type fixes the number of independent elastic constants.
    """

    CUBIC = "cubic"
    HEXAGONAL = "hexagonal"
    TRIGONAL = "trigonal"
    TETRAGONAL = "tetragonal"
    ORTHORHOMBIC = "orthorhombic"
    MONOCLINIC = "monoclinic"
    TRICLINIC = "triclinic"


StateLike = Union[
    "Atoms",
    "Structure",
    "PhonopyAtoms",
    list["Atoms"],
    list["Structure"],
    list["PhonopyAtoms"],
    "SimState",
    list["SimState"],
]

# A model, or a sequence of its replicas, one per device
ModelLike = Union["ModelInterface", Sequence["ModelInterface"]]

# Type alias accepted by coerce_prng
PRNGLike = int | torch.Generator | None

MemoryScaling = Literal["n_atoms_x_density", "n_atoms", "n_edges"]
