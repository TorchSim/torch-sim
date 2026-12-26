"""Input/output utilities for atomistic systems.

This module provides functions for converting between different structural
representations. It includes utilities for converting ASE Atoms objects,
Pymatgen Structures, and PhonopyAtoms objects to SimState objects and vice versa.

The module handles:

* Converting between ASE Atoms and SimState
* Converting between Pymatgen Structure and SimState
* Converting between PhonopyAtoms and SimState
* Batched conversions for multiple structures
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import torch_sim as ts
from torch_sim._duecredit import dcite
from torch_sim.constraints import Constraint, FixAtoms, FixCom, _movable_atoms
from torch_sim.transforms import complete_cell


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from ase import Atoms
    from phonopy.structure.atoms import PhonopyAtoms
    from pymatgen.core import Structure


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _systems(state: ts.SimState) -> Iterator[tuple[int, np.ndarray]]:
    """Yield the index and atom indices of each system in a state."""
    last_atoms = np.cumsum(_numpy(state.n_atoms_per_system))
    yield from enumerate(np.split(np.arange(state.n_atoms), last_atoms[:-1]))


def _extras_of_system(
    state: ts.SimState,
    sys_idx: int,
    atom_idx: np.ndarray,
    system_extras_map: dict[str, str] | None,
    atom_extras_map: dict[str, str] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A system's mapped system and atom extras, keyed by their external names."""
    system_extras = {
        key: _numpy(state.system_extras[ts_key][sys_idx]).copy()
        for ts_key, key in (system_extras_map or {}).items()
        if ts_key in state.system_extras
    }
    atom_extras = {
        key: _numpy(state.atom_extras[ts_key][atom_idx])
        for ts_key, key in (atom_extras_map or {}).items()
        if ts_key in state.atom_extras
    }
    return system_extras, atom_extras


def _warn_left_out(state: ts.SimState, *supported: type[Constraint]) -> None:
    """Warn about constraints that are not of a type the export supports."""
    left_out = {
        type(constraint).__name__
        for constraint in state.constraints
        if not isinstance(constraint, supported)
    }
    if left_out:
        warnings.warn(
            f"Left out constraints that cannot be converted: {sorted(left_out)}",
            skip_file_prefixes=(os.path.dirname(ts.__file__),),
        )


def _gather_extras(
    sources: Sequence[Mapping[str, Any]],
    extras_map: dict[str, str] | None,
    combine: Callable[[list[Any]], np.ndarray],
    device: torch.device | None,
    dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    """Combine the mapped extras that every source holds into tensors."""
    extras: dict[str, torch.Tensor] = {}
    for ts_key, key in (extras_map or {}).items():
        values = [source.get(key) for source in sources]
        if all(value is not None for value in values):
            extras[ts_key] = torch.tensor(combine(values), dtype=dtype, device=device)
    return extras


def _batched_state(
    *,
    positions: list[Any],
    masses: list[Any],
    atomic_numbers: list[Any],
    cells: list[Any],
    pbc: list[Any],
    device: torch.device | None,
    dtype: torch.dtype | None,
    system_props: Sequence[Mapping[str, Any]] = (),
    atom_props: Sequence[Mapping[str, Any]] = (),
    system_extras_map: dict[str, str] | None = None,
    atom_extras_map: dict[str, str] | None = None,
    fixed_axes: Sequence[np.ndarray] = (),
    fixed_com: Sequence[bool] = (),
) -> ts.SimState:
    """Batch per-system arrays (cells as column vectors) into one SimState.

    ``fixed_axes`` masks the axes, shape (n_atoms, 3), along which each system's atoms
    cannot move, ``fixed_com`` the systems whose center of mass cannot move.
    """
    for sys_idx, axes in enumerate(fixed_axes):
        if (axes.any(axis=1) != axes.all(axis=1)).any():
            raise ValueError(
                f"System {sys_idx} has atoms fixed along only some axes, which TorchSim "
                "constraints cannot do. Remove the constraints or selective_dynamics."
            )
    constraints: list[Constraint] = []
    if any(axes.any() for axes in fixed_axes):
        atom_mask = np.concatenate(fixed_axes).all(axis=1)
        constraints.append(FixAtoms(atom_mask=torch.tensor(atom_mask, device=device)))
    if any(fixed_com):
        constraints.append(FixCom(system_mask=torch.tensor(fixed_com, device=device)))
    atoms_per_system = torch.tensor([len(pos) for pos in positions], device=device)
    return ts.SimState(
        positions=torch.tensor(np.concatenate(positions), dtype=dtype, device=device),
        masses=torch.tensor(np.concatenate(masses), dtype=dtype, device=device),
        cell=torch.tensor(np.stack(cells), dtype=dtype, device=device),
        pbc=torch.tensor(np.array(pbc), dtype=torch.bool, device=device),
        atomic_numbers=torch.tensor(
            np.concatenate(atomic_numbers), dtype=torch.int, device=device
        ),
        system_idx=torch.repeat_interleave(
            torch.arange(len(positions), device=device), atoms_per_system
        ),
        _system_extras=_gather_extras(
            system_props, system_extras_map, np.array, device, dtype
        ),
        _atom_extras=_gather_extras(
            atom_props, atom_extras_map, np.concatenate, device, dtype
        ),
        _constraints=constraints,
    )


@dcite(
    "10.1088/1361-648X/aa680e",
    description="ASE: Atomic Simulation Environment",
    path="ase",
)
def state_to_atoms(
    state: ts.SimState,
    *,
    system_extras_map: dict[str, str] | None = None,
    atom_extras_map: dict[str, str] | None = None,
) -> list[Atoms]:
    """Convert a SimState to a list of ASE Atoms objects.

    Args:
        state: Batched state containing positions, cell, and atomic numbers.
        system_extras_map: Map of ``{ts_key: ase_key}`` controlling which
            ``_system_extras`` entries are written to ``atoms.info``.
            ``None`` (default) means no extras are written.
        atom_extras_map: Map of ``{ts_key: ase_key}`` controlling which
            ``_atom_extras`` entries are written to ``atoms.arrays``.
            ``None`` (default) means no extras are written.

    Returns:
        list[Atoms]: ASE Atoms objects, one per system.

    Raises:
        ImportError: If ASE is not installed.

    Notes:
        - Output positions and cell will be in Å
        - Output masses will be in amu
        - MD states carry their atomic momenta into ASE in the same internal units
        - ``FixAtoms`` and ``FixCom`` constraints are converted, the latter to a
          ``FixSubsetCom`` of the movable atoms if there are fixed ones. Others are left
          out with a warning
    """
    try:
        from ase import Atoms
        from ase import constraints as ase_constraints
        from ase.data import chemical_symbols
    except ImportError:
        raise ImportError("ASE is required for state_to_atoms conversion") from None

    positions, masses = _numpy(state.positions), _numpy(state.masses)
    momenta = _numpy(state.momenta) if isinstance(state, ts.MDState) else None
    cell, pbc = _numpy(state.cell), _numpy(state.pbc)
    atomic_numbers = _numpy(state.atomic_numbers)
    _warn_left_out(state, FixAtoms, FixCom)
    fixed_atoms = ~_numpy(_movable_atoms(state))
    fixed_com = {
        sys_idx
        for constraint in state.constraints
        if isinstance(constraint, FixCom)
        for sys_idx in constraint.system_idx.tolist()
    }

    atoms_list = []
    for sys_idx, atom_idx in _systems(state):
        atoms = Atoms(
            symbols=[chemical_symbols[z] for z in atomic_numbers[atom_idx]],
            positions=positions[atom_idx],
            masses=masses[atom_idx],
            momenta=None if momenta is None else momenta[atom_idx],
            cell=cell[sys_idx].T,  # ASE cells hold row vectors
            pbc=tuple(pbc[sys_idx].tolist()),
        )
        system_extras, atom_extras = _extras_of_system(
            state, sys_idx, atom_idx, system_extras_map, atom_extras_map
        )
        atoms.info.update(system_extras)
        atoms.arrays.update(atom_extras)
        fixed = fixed_atoms[atom_idx]
        if sys_idx in fixed_com and not fixed.any():
            atoms.constraints.append(ase_constraints.FixCom())
        elif sys_idx in fixed_com and not fixed.all():
            # The center of mass is fixed if that of the movable atoms is. FixAtoms comes
            # after it, since ASE shifts the positions of all atoms here
            movable_idx = np.flatnonzero(~fixed)
            atoms.constraints.append(ase_constraints.FixSubsetCom(movable_idx))
        if fixed.any():
            atoms.constraints.append(ase_constraints.FixAtoms(mask=fixed))
        atoms_list.append(atoms)
    return atoms_list


@dcite(
    "10.1016/j.commatsci.2012.10.028",
    description="pymatgen: Python Materials Genomics",
    path="pymatgen",
)
def state_to_structures(
    state: ts.SimState,
    *,
    system_extras_map: dict[str, str] | None = None,
    atom_extras_map: dict[str, str] | None = None,
) -> list[Structure]:
    """Convert a SimState to a list of Pymatgen Structure objects.

    Args:
        state (SimState): Batched state containing positions, cell, and atomic numbers
        system_extras_map: Map of ``{ts_key: pymatgen_key}`` controlling which
            ``_system_extras`` entries are written to ``structure.properties``.
            ``None`` (default) means no extras are written.
        atom_extras_map: Map of ``{ts_key: pymatgen_key}`` controlling which
            ``_atom_extras`` entries are written to ``structure.site_properties``.
            ``None`` (default) means no extras are written.

    Returns:
        list[Structure]: Pymatgen Structure objects, one per system

    Raises:
        ImportError: If Pymatgen is not installed

    Notes:
        - Output positions and cell will be in Å
        - ``FixAtoms`` constraints become ``selective_dynamics`` site properties, others
          are left out with a warning
    """
    try:
        from pymatgen.core import Element, Lattice, Structure
    except ImportError:
        raise ImportError(
            "Pymatgen is required for state_to_structures conversion"
        ) from None

    positions, pbc = _numpy(state.positions), _numpy(state.pbc)
    cell = _numpy(complete_cell(state.row_vector_cell, state.pbc))
    atomic_numbers = _numpy(state.atomic_numbers)
    _warn_left_out(state, FixAtoms)
    fixed_atoms = ~_numpy(_movable_atoms(state))

    structures: list[Structure] = []
    for sys_idx, atom_idx in _systems(state):
        struct = Structure(  # lattice rows are vectors
            lattice=Lattice(cell[sys_idx], pbc=tuple(pbc[sys_idx].tolist())),
            species=[Element.from_Z(z) for z in atomic_numbers[atom_idx]],
            coords=positions[atom_idx],
            coords_are_cartesian=True,
        )
        system_extras, atom_extras = _extras_of_system(
            state, sys_idx, atom_idx, system_extras_map, atom_extras_map
        )
        struct.properties.update(system_extras)
        for key, val in atom_extras.items():
            struct.add_site_property(key, val)
        if fixed_atoms[atom_idx].any():
            movable = [[not fixed] * 3 for fixed in fixed_atoms[atom_idx]]
            struct.add_site_property("selective_dynamics", movable)
        structures.append(struct)
    return structures


@dcite(
    "10.1088/1361-648X/aa680e",
    description="ASE: Atomic Simulation Environment",
    path="ase",
)
@dcite(
    "10.1016/j.scriptamat.2015.07.021",
    description="Phonopy: harmonic and quasi-harmonic phonon calculationss",
    path="phonopy",
)
def state_to_phonopy(state: ts.SimState) -> list[PhonopyAtoms]:
    """Convert a SimState to a list of PhonopyAtoms objects.

    Args:
        state (SimState): Batched state containing positions, cell, and atomic numbers

    Returns:
        list[PhonopyAtoms]: PhonopyAtoms objects, one per system

    Raises:
        ImportError: If Phonopy is not installed

    Notes:
        - Output positions and cell will be in Å
        - Output masses will be in amu
        - Constraints are left out with a warning
    """
    try:
        from ase.data import chemical_symbols
        from phonopy.structure.atoms import PhonopyAtoms
    except ImportError:
        raise ImportError("Phonopy is required for state_to_phonopy conversion") from None

    positions, masses = _numpy(state.positions), _numpy(state.masses)
    cell, atomic_numbers = _numpy(state.cell), _numpy(state.atomic_numbers)
    _warn_left_out(state)

    # pbc is not passed since phonopy always assumes it
    # https://github.com/phonopy/phonopy/blob/develop/phonopy/structure/atoms.py#L140
    return [
        PhonopyAtoms(
            symbols=[chemical_symbols[z] for z in atomic_numbers[atom_idx]],
            positions=positions[atom_idx],
            cell=cell[sys_idx].T,  # phonopy cells hold row vectors
            masses=masses[atom_idx],
        )
        for sys_idx, atom_idx in _systems(state)
    ]


@dcite(
    "10.1088/1361-648X/aa680e",
    description="ASE: Atomic Simulation Environment",
    path="ase",
)
def atoms_to_state(
    atoms: Atoms | list[Atoms],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    *,
    system_extras_map: dict[str, str] | None = None,
    atom_extras_map: dict[str, str] | None = None,
) -> ts.SimState:
    """Convert an ASE Atoms object or list of Atoms objects to a SimState.

    Args:
        atoms: Single ASE Atoms object or list of Atoms objects.
        device: Device to create tensors on.
        dtype: Data type for tensors (typically ``torch.float32`` or
            ``torch.float64``).
        system_extras_map: Map of ``{ts_key: ase_key}`` controlling which
            ``atoms.info`` entries are read into ``_system_extras``.
            ``None`` (default) means no extras are read.
        atom_extras_map: Map of ``{ts_key: ase_key}`` controlling which
            ``atoms.arrays`` entries are read into ``_atom_extras``.
            ``None`` (default) means no extras are read.

    Returns:
        SimState: TorchSim SimState object.

    Raises:
        ImportError: If ASE is not installed.
        ValueError: If a constraint has no TorchSim equivalent. ``FixAtoms``,
            ``FixCom``, ``FixSubsetCom`` with all atoms that are not fixed, and atoms
            fixed along all axes by ``FixCartesian`` or ``FixScaled`` do.

    Notes:
        - Input positions and cell should be in Å
        - Input masses should be in amu
    """
    try:
        from ase import Atoms
        from ase import constraints as ase_constraints
    except ImportError:
        raise ImportError("ASE is required for atoms_to_state conversion") from None

    atoms_list = [atoms] if isinstance(atoms, Atoms) else atoms
    fixed_axes = [np.zeros((len(at), 3), dtype=bool) for at in atoms_list]
    fixed_com = [False] * len(atoms_list)
    for sys_idx, at in enumerate(atoms_list):
        # FixSubsetCom last, when all fixed atoms are known
        for constraint in sorted(
            at.constraints, key=lambda con: type(con) is ase_constraints.FixSubsetCom
        ):
            kind = type(constraint)  # not isinstance: FixSubsetCom subclasses FixCom
            if kind is ase_constraints.FixAtoms:
                fixed_axes[sys_idx][constraint.index] = True
            elif kind is ase_constraints.FixCartesian or (
                # a partial FixScaled mask is along cell axes, not Cartesian ones
                kind is ase_constraints.FixScaled and constraint.mask.all()
            ):
                fixed_axes[sys_idx][constraint.index] |= constraint.mask
            elif kind is ase_constraints.FixCom or (
                kind is ase_constraints.FixSubsetCom
                # whether it includes fixed atoms makes no difference
                and set(np.flatnonzero(~fixed_axes[sys_idx].all(axis=1)))
                <= set(np.arange(len(at))[constraint.index])
            ):
                fixed_com[sys_idx] = True
            else:
                raise ValueError(
                    f"Cannot convert the {kind.__name__} constraint of system {sys_idx}. "
                    "Remove it with atoms.set_constraint() and set state.constraints to "
                    "an equivalent from torch_sim.constraints, if there is one."
                )
    return _batched_state(
        positions=[at.positions for at in atoms_list],
        masses=[at.get_masses() for at in atoms_list],
        atomic_numbers=[at.get_atomic_numbers() for at in atoms_list],
        cells=[at.cell.array.T for at in atoms_list],  # ASE cells hold row vectors
        pbc=[at.pbc for at in atoms_list],
        device=device,
        dtype=dtype,
        system_props=[at.info for at in atoms_list],
        atom_props=[at.arrays for at in atoms_list],
        system_extras_map=system_extras_map,
        atom_extras_map=atom_extras_map,
        fixed_axes=fixed_axes,
        fixed_com=fixed_com,
    )


@dcite(
    "10.1016/j.commatsci.2012.10.028",
    description="pymatgen: Python Materials Genomics",
    path="pymatgen",
)
def structures_to_state(
    structure: Structure | list[Structure],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    *,
    system_extras_map: dict[str, str] | None = None,
    atom_extras_map: dict[str, str] | None = None,
) -> ts.SimState:
    """Create a SimState from pymatgen Structure(s).

    Args:
        structure (Structure | list[Structure]): Single Structure or list of
            Structure objects
        device (torch.device): Device to create tensors on
        dtype (torch.dtype): Data type for tensors (typically torch.float32 or
            torch.float64)
        system_extras_map: Map of ``{ts_key: pymatgen_key}`` controlling which
            ``pymatgen.properties`` entries are read into ``_system_extras``.
            ``None`` (default) means no extras are read.
        atom_extras_map: Map of ``{ts_key: pymatgen_key}`` controlling which
            ``pymatgen.site_properties`` entries are read into ``_atom_extras``.
            ``None`` (default) means no extras are read.

    Returns:
        SimState: TorchSim SimState object.

    Raises:
        ImportError: If Pymatgen is not installed
        ValueError: If a structure is disordered or its ``selective_dynamics`` fix a site
            along only some axes. Sites fixed along all axes become ``FixAtoms``.

    Notes:
        - Input positions and cell should be in Å
        - Cell matrix follows ASE convention: [[ax,ay,az],[bx,by,bz],[cx,cy,cz]]
        - Assumes periodic boundary conditions from Structure
    """
    try:
        from pymatgen.core import Structure
    except ImportError:
        raise ImportError(
            "Pymatgen is required for structures_to_state conversion"
        ) from None

    struct_list = [structure] if isinstance(structure, Structure) else structure

    if not all(struct.is_ordered for struct in struct_list):
        raise ValueError("Disordered structures are not supported")

    return _batched_state(
        positions=[struct.cart_coords for struct in struct_list],
        masses=[[site.specie.atomic_mass for site in struct] for struct in struct_list],
        atomic_numbers=[
            [site.specie.number for site in struct] for struct in struct_list
        ],
        cells=[struct.lattice.matrix.T for struct in struct_list],
        pbc=[struct.pbc for struct in struct_list],
        device=device,
        dtype=dtype,
        system_props=[struct.properties for struct in struct_list],
        atom_props=[struct.site_properties for struct in struct_list],
        system_extras_map=system_extras_map,
        atom_extras_map=atom_extras_map,
        # selective_dynamics flags the axes a site can move along, all of them if None
        fixed_axes=[
            np.logical_not(  # raises for flags given as text such as "F"
                [
                    [True] * 3
                    if (axes := site.properties.get("selective_dynamics")) is None
                    else axes
                    for site in struct
                ]
            )
            for struct in struct_list
        ],
    )


@dcite(
    "10.1016/j.scriptamat.2015.07.021",
    description="Phonopy: harmonic and quasi-harmonic phonon calculationss",
    path="phonopy",
)
def phonopy_to_state(
    phonopy_atoms: PhonopyAtoms | list[PhonopyAtoms],
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> ts.SimState:
    """Create state tensors from a PhonopyAtoms object or list of PhonopyAtoms objects.

    Args:
        phonopy_atoms (PhonopyAtoms | list[PhonopyAtoms]): Single PhonopyAtoms object
            or list of PhonopyAtoms objects
        device (torch.device): Device to create tensors on
        dtype (torch.dtype): Data type for tensors (typically torch.float32 or
            torch.float64)

    Returns:
        SimState: TorchSim SimState object.

    Raises:
        ImportError: If Phonopy is not installed

    Notes:
        - Input positions and cell should be in Å
        - Input masses should be in amu
        - PhonopyAtoms does not have pbc attribute for Supercells, assumes True
        - Cell matrix follows ASE convention: [[ax,ay,az],[bx,by,bz],[cx,cy,cz]]
    """
    try:
        from phonopy.structure.atoms import PhonopyAtoms
    except ImportError:
        raise ImportError("Phonopy is required for phonopy_to_state conversion") from None

    phonopy_atoms_list = (
        [phonopy_atoms] if isinstance(phonopy_atoms, PhonopyAtoms) else phonopy_atoms
    )
    return _batched_state(
        positions=[at.positions for at in phonopy_atoms_list],
        masses=[at.masses for at in phonopy_atoms_list],
        atomic_numbers=[at.numbers for at in phonopy_atoms_list],
        cells=[at.cell.T for at in phonopy_atoms_list],
        pbc=[(True, True, True)] * len(phonopy_atoms_list),  # PhonopyAtoms has no pbc
        device=device,
        dtype=dtype,
    )
