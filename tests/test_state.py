import pickle  # noqa: S403
import typing

import numpy as np
import pytest
import torch
import warp as wp
from ase.build import graphene

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, make_left_handed
from torch_sim._philox import philox, to_uniform
from torch_sim.integrators import MDState
from torch_sim.integrators.md import nose_hoover_chain_init
from torch_sim.integrators.npt import NPTLangevinState, NPTNoseHooverState
from torch_sim.integrators.nvt import NVTNoseHooverState, NVTVRescaleState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.monte_carlo import SwapMCState
from torch_sim.optimizers.state import BFGSState, FireState, LBFGSState, OptimState
from torch_sim.state import (
    DeformGradMixin,
    SimState,
    _copies,
    _draw,
    _normalize_system_indices,
    _slice_system_range,
    _split_constraints,
    get_attrs_for_scope,
)


def _fire_settings(n_groups: int, **tensor_kwargs: typing.Any) -> dict[str, typing.Any]:
    """The settings a hand-built FireState needs, as fire_init defaults them."""
    defaults = {
        "dt_max": 1.0,
        "n_min": 5.0,
        "f_inc": 1.1,
        "f_dec": 0.5,
        "alpha_start": 0.1,
        "f_alpha": 0.99,
        "max_step": 0.2,
    }
    settings: dict[str, typing.Any] = {
        name: torch.full((n_groups,), value, **tensor_kwargs)
        for name, value in defaults.items()
    }
    return settings | {"fire_flavor": "ase_fire"}


def _fire_state(state: SimState, n_groups: int, **kwargs: typing.Any) -> ts.FireState:
    """A hand-built FireState of random tensors, with distinct values per group."""
    n_systems = state.n_systems
    tensor_kwargs: dict[str, typing.Any] = {"device": state.device, "dtype": state.dtype}
    return ts.FireState.from_state(
        state,
        forces=torch.randn_like(state.positions),
        energy=torch.randn(n_systems, **tensor_kwargs),
        stress=torch.randn((n_systems, 3, 3), **tensor_kwargs),
        velocities=torch.randn_like(state.positions),
        dt=torch.arange(n_groups, **tensor_kwargs),
        alpha=torch.arange(n_groups, **tensor_kwargs),
        n_pos=torch.arange(n_groups, device=state.device, dtype=torch.int32),
        **_fire_settings(n_groups, **tensor_kwargs),
        **kwargs,
    )


def test_get_attrs_for_scope(si_sim_state: SimState) -> None:
    """Test getting attributes for a scope."""
    per_atom_attrs = dict(get_attrs_for_scope(si_sim_state, "per-atom"))
    assert set(per_atom_attrs) == {"positions", "masses", "atomic_numbers", "system_idx"}
    per_system_attrs = dict(get_attrs_for_scope(si_sim_state, "per-system"))
    assert set(per_system_attrs) == {"cell", "pbc", "group_idx", "_rng_streams"}
    per_group_attrs = dict(get_attrs_for_scope(si_sim_state, "per-group"))
    assert set(per_group_attrs) == set()
    global_attrs = dict(get_attrs_for_scope(si_sim_state, "global"))
    assert set(global_attrs) == {"_model_output_keys"}
    assert global_attrs["_model_output_keys"] == frozenset()


def test_mixed_pbc_batch_operations(
    ar_supercell_sim_state: SimState, benzene_sim_state: SimState
) -> None:
    """Per-system pbc survives concatenation, slicing, splitting, and popping."""
    periodic, molecule = ar_supercell_sim_state, benzene_sim_state
    assert periodic.pbc.shape == (1, 3)
    assert not molecule.pbc.any()

    state = ts.concatenate_states([periodic, molecule])
    assert torch.equal(state.pbc, torch.cat([periodic.pbc, molecule.pbc]))
    assert torch.equal(state[1].pbc, molecule.pbc)

    split = state.split()
    assert torch.equal(split[0].pbc, periodic.pbc)
    assert torch.equal(split[1].pbc, molecule.pbc)

    popped = state.pop(0)
    assert torch.equal(popped[0].pbc, periodic.pbc)
    assert torch.equal(state.pbc, molecule.pbc)


def test_pbc_broadcast_and_assignment(si_double_sim_state: SimState) -> None:
    """Scalar and (3,) pbc inputs broadcast to shape (n_systems, 3)."""
    state = si_double_sim_state
    assert state.pbc.shape == (2, 3)
    assert state.pbc.all()

    state.pbc = [True, False, True]
    assert torch.equal(state.pbc, torch.tensor([[True, False, True]] * 2, device=DEVICE))

    state.pbc = False
    assert state.pbc.shape == (2, 3)
    assert not state.pbc.any()

    # Assignments are validated: one bool row per system
    for bad_pbc in (torch.ones(1, 3), torch.ones(5, 3), torch.ones(6)):
        with pytest.raises(ValueError, match=r"pbc must have shape \(2, 3\)"):
            state.pbc = bad_pbc.bool().to(DEVICE)
    with pytest.raises(TypeError, match="pbc must be a boolean tensor"):
        state.pbc = torch.ones(2, 3, dtype=torch.int64)
    assert not state.pbc.any()  # failed assignments leave pbc unchanged

    # Only (3,) is broadcast; 2D pbc must match (n_systems, 3)
    with pytest.raises(ValueError, match="pbc must have shape"):
        SimState(
            positions=state.positions,
            masses=state.masses,
            cell=state.cell,
            pbc=torch.ones(3, 3, dtype=torch.bool),
            atomic_numbers=state.atomic_numbers,
            system_idx=state.system_idx,
        )


def test_require_full_pbc(
    ar_supercell_sim_state: SimState, benzene_sim_state: SimState
) -> None:
    """require_full_pbc validates per-system pbc."""
    ts.require_full_pbc(ar_supercell_sim_state, "test feature")

    mixed = ts.concatenate_states([ar_supercell_sim_state, benzene_sim_state])
    with pytest.raises(ValueError, match="fully periodic"):
        ts.require_full_pbc(mixed, "test feature")


def test_wrap_positions_mixed_pbc_batch(
    ar_supercell_sim_state: SimState, benzene_sim_state: SimState
) -> None:
    """Wrapping only touches the periodic systems of a mixed batch."""
    state = ts.concatenate_states([ar_supercell_sim_state, benzene_sim_state])
    state.positions = state.positions + 100.0
    wrapped = state.wrap_positions
    n_periodic = ar_supercell_sim_state.n_atoms
    assert not torch.allclose(wrapped[:n_periodic], state.positions[:n_periodic])
    assert torch.equal(wrapped[n_periodic:], state.positions[n_periodic:])

    # A slab whose non-periodic z vector is zero (as ASE builds it) still wraps in
    # x and y and leaves z alone, matching ASE
    slab = graphene(size=(2, 2, 1))
    slab.positions += [50.0, 50.0, 3.0]
    slab_state = ts.io.atoms_to_state(slab, device=DEVICE, dtype=torch.float64)
    expected = slab.copy()
    expected.wrap()
    np.testing.assert_allclose(
        slab_state.wrap_positions.cpu().numpy(), expected.positions, rtol=0, atol=1e-12
    )


def test_slice_remaps_group_idx(
    si_sim_state: SimState,
    si_double_sim_state: SimState,
) -> None:
    """Slicing renumbers groups from 0 and reorders per-group attributes."""
    assert si_double_sim_state.group_idx.tolist() == [0, 1]  # one group per system
    assert si_double_sim_state.n_groups == 2
    assert si_double_sim_state[1].group_idx.tolist() == [0]

    triple = ts.concatenate_states([si_sim_state] * 3)
    triple.group_idx = torch.tensor([0, 1, 1], device=triple.device)
    same_group = triple[[2, 1]]
    assert same_group.group_idx.tolist() == [0, 0]
    assert same_group.n_groups == 1

    fire_triple = _fire_state(triple, n_groups=2)
    reordered = fire_triple[[2, 0]]
    assert reordered.group_idx.tolist() == [0, 1]
    assert reordered.n_groups == 2
    assert reordered.dt.tolist() == [1, 0]
    # resetting group_idx re-checks group attributes against one group per system
    with pytest.raises(ValueError, match="leading dim must be n_groups=3, got 2"):
        fire_triple.group_idx = None


@pytest.mark.parametrize(("start", "stop"), [(0, 1), (1, 3), (2, 4), (0, 5), (4, 5)])
def test_slice_system_range_matches_indexing(
    si_sim_state: SimState, start: int, stop: int
) -> None:
    """Range slicing gives the same state as indexing the same systems."""
    from torch_sim.constraints import FixAtoms

    state = ts.concatenate_states([si_sim_state] * 5)
    device, dtype = state.device, state.dtype
    fire = _fire_state(
        state,
        n_groups=3,
        group_idx=torch.tensor([0, 1, 1, 2, 2], device=device),
        charges=torch.randn(state.n_atoms, device=device, dtype=dtype),
        dipole=torch.randn(5, 3, device=device, dtype=dtype),
    )
    fire.constraints = [FixAtoms(atom_idx=torch.tensor([0, 9, 17, 33], device=device))]
    offsets = [0, *torch.cumsum(fire.n_atoms_per_system, 0).tolist()]
    sliced = _slice_system_range(fire, start, stop, offsets, _split_constraints(fire))
    expected = fire[list(range(start, stop))]
    for name, val in vars(expected).items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(getattr(sliced, name), val), name
    for key in ("_system_extras", "_atom_extras"):
        assert getattr(sliced, key).keys() == getattr(expected, key).keys()
        for extra, val in getattr(expected, key).items():
            assert torch.equal(getattr(sliced, key)[extra], val), extra
    assert len(sliced.constraints) == len(expected.constraints)
    for got, want in zip(sliced.constraints, expected.constraints, strict=True):
        assert isinstance(got, FixAtoms)
        assert isinstance(want, FixAtoms)
        assert torch.equal(got.atom_idx, want.atom_idx)


def test_group_idx_setter_validates_and_rejects_mismatched_group_attrs(
    si_double_sim_state: SimState,
) -> None:
    """group_idx assignments must be contiguous integer blocks matching group attrs."""
    state = si_double_sim_state.clone()
    with pytest.raises(ValueError, match="consecutive integers"):
        state.group_idx = torch.tensor([0, 2], device=state.device)
    with pytest.raises(ValueError, match="consecutive integers"):
        state[0].group_idx = torch.tensor([1], device=state.device)
    with pytest.raises(TypeError, match="Group indices must be integers"):
        state.group_idx = torch.tensor([0.0, 0.7], device=state.device)
    triple = ts.concatenate_states([state, state[0]])
    with pytest.raises(ValueError, match=r"contiguous block of systems.*reorder them"):
        triple.group_idx = torch.tensor([0, 1, 0], device=state.device)
    with pytest.raises(ValueError, match="contiguous block of systems"):
        SimState.from_state(
            triple, group_idx=torch.tensor([1, 1, 0], device=state.device)
        )
    triple.group_idx = torch.tensor([0, 1, 1], device=state.device)
    with pytest.raises(
        ValueError, match=r"interleave optimizer groups.*group_idx = None`$"
    ):
        triple[[1, 0, 2]]
    triple.group_idx = None  # back to one group per system
    assert triple.group_idx.tolist() == [0, 1, 2]
    assert triple.n_groups == 3
    assert triple[[1, 0, 2]].n_groups == 3
    with pytest.raises(ValueError, match="Group indices must have shape"):
        state.group_idx = torch.tensor([0], device=state.device)

    fire_state = _fire_state(state, n_groups=2)
    with pytest.raises(
        ValueError, match=r"Group attribute '.*' leading dim must be n_groups=1, got 2"
    ):
        fire_state.group_idx = torch.tensor([0, 0], device=fire_state.device)


def test_from_state_rejects_unknown_n_groups_sized_tensor(
    si_sim_state: SimState,
) -> None:
    """from_state can't route an unknown n_groups-sized tensor to any extras."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, si_sim_state])
    grouped.group_idx = torch.tensor([0, 0, 1], device=grouped.device)
    with pytest.raises(ValueError, match="invalid leading dimension"):
        SimState.from_state(
            grouped,
            bogus=torch.ones(grouped.n_groups, device=grouped.device),
        )


def test_all_attributes_must_be_specified_in_scopes() -> None:
    """Subclass attributes missing from every scope set raise at class creation."""
    with pytest.raises(
        TypeError, match="'attribute_not_specified_in_scopes' is not"
    ) as exc_info:

        class ChildState(SimState):
            attribute_specified_in_scopes: bool
            attribute_not_specified_in_scopes: bool

            _atom_attributes: typing.ClassVar[set[str]] = {
                "attribute_specified_in_scopes"
            }

    assert "'attribute_specified_in_scopes'" not in str(exc_info.value)


def test_no_duplicate_attributes_in_scopes() -> None:
    """Attributes listed in more than one scope set raise at class creation."""
    with pytest.raises(
        TypeError, match=r"\{'duplicated_attribute'\} are declared multiple times"
    ):

        class ChildState(SimState):
            duplicated_attribute: bool

            _system_attributes: typing.ClassVar[set[str]] = {"duplicated_attribute"}
            _global_attributes: typing.ClassVar[set[str]] = {"duplicated_attribute"}


def test_scope_sets_merge_along_mro() -> None:
    """Subclasses declare only added attributes; parents' scope sets are inherited."""
    sim_state_atom_attrs = set(SimState._atom_attributes)
    # multiple inheritance: CellFireState gets FireState's group attributes
    assert {"dt", "alpha", "n_pos"} <= ts.optimizers.CellFireState._group_attributes
    # mixin: DeformGradMixin's reference_cell reaches CellOptimState
    assert "reference_cell" in ts.optimizers.CellOptimState._system_attributes

    class ChildState(SimState):
        extra: torch.Tensor

        _atom_attributes: typing.ClassVar[set[str]] = {"extra"}

    assert ChildState._atom_attributes == sim_state_atom_attrs | {"extra"}
    assert SimState._atom_attributes == sim_state_atom_attrs  # parent not mutated


@pytest.mark.parametrize(
    ("index", "expected_ids"),
    [
        (1, [1]),
        (-1, [2]),
        ([0, 2], [0, 2]),
        ([2, 0, 1], [2, 0, 1]),
        ([-1, 0], [2, 0]),
        (slice(1, 3), [1, 2]),
        (slice(-2, None), [1, 2]),
        (slice(None, None, 2), [0, 2]),
        (slice(None), [0, 1, 2]),
        (slice(None, None, -1), [2, 1, 0]),
        (torch.tensor(1), [1]),  # 0-dim tensor
        (torch.tensor([-1, 0]), [2, 0]),
        (torch.tensor([1], dtype=torch.uint8), [1]),
        (torch.tensor([False, True, True]), [1, 2]),  # a mask, not the indices 0 and 1
        ([False, True, True], [1, 2]),
    ],
)
def test_state_getitem(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    index: int | list[int] | slice | torch.Tensor,
    expected_ids: list[int],
) -> None:
    """Indexing matches concatenating the selected systems in order."""
    systems = [
        MDState.from_state(
            state,
            momenta=torch.randn_like(state.positions),
            forces=torch.randn_like(state.positions),
            energy=torch.randn(1, dtype=state.dtype, device=state.device),
        )
        for state in (si_sim_state, ar_supercell_sim_state, fe_supercell_sim_state)
    ]
    state = ts.concatenate_states(systems)
    result = state[index]
    expected = ts.concatenate_states([systems[idx] for idx in expected_ids])
    assert type(result) is MDState
    assert result.n_systems == expected.n_systems
    sim_attrs = ("positions", "cell", "atomic_numbers", "masses", "system_idx")
    for attr in (*sim_attrs, "momenta", "forces", "energy"):
        assert torch.equal(getattr(result, attr), getattr(expected, attr)), attr
    assert state.n_systems == 3  # the original is unchanged


@pytest.mark.parametrize(
    "state_names",
    [
        ("si_sim_state", "si_sim_state"),
        ("si_sim_state", "fe_supercell_sim_state"),
        ("si_double_sim_state", "fe_supercell_sim_state"),
    ],
)
@pytest.mark.parametrize("concat_fn", [ts.concatenate_states, ts.initialize_state])
def test_concatenate_states(
    state_names: tuple[str, ...],
    concat_fn: typing.Callable[[list[SimState]], SimState],
    request: pytest.FixtureRequest,
) -> None:
    """Concatenated states stack atoms and offset system_idx, and slice back apart."""
    states = [request.getfixturevalue(name) for name in state_names]
    concatenated = concat_fn(states)
    assert type(concatenated) is SimState

    expected_system_idx = torch.cat(
        [
            state.system_idx + sum(prev.n_systems for prev in states[:idx])
            for idx, state in enumerate(states)
        ]
    )
    assert torch.equal(concatenated.system_idx, expected_system_idx)
    for attr in ("positions", "masses", "atomic_numbers", "cell"):
        expected = torch.cat([getattr(state, attr) for state in states])
        assert torch.equal(getattr(concatenated, attr), expected), attr
    assert concatenated.n_atoms_per_system.tolist() == [
        n_atoms for state in states for n_atoms in state.n_atoms_per_system.tolist()
    ]

    # slicing gets back the original systems
    systems = [system for state in states for system in state.split()]
    assert concatenated.n_systems == len(systems)
    for sys_idx, system in enumerate(systems):
        assert torch.equal(concatenated[sys_idx].positions, system.positions)


@pytest.mark.parametrize("stress_idx", [0, 1])
def test_concatenate_model_predictions(si_sim_state: SimState, stress_idx: int) -> None:
    """Only predictions shared across the full batch can be reported."""
    zeros = torch.zeros_like(si_sim_state.positions)
    state = MDState.from_state(
        si_sim_state, momenta=zeros, forces=zeros, energy=zeros[:1, 0]
    )
    outputs = {"forces": zeros, "energy": state.energy}
    state.store_model_extras(outputs)
    states = [state, state.clone()]
    states[stress_idx].store_model_extras({**outputs, "stress": state.cell})
    assert "stress" in states[stress_idx].model_outputs
    batch = ts.concatenate_states(states)
    assert set(batch.model_outputs) == {"forces", "energy"}
    assert torch.equal(batch.model_outputs["forces"], torch.cat([zeros, zeros]))


def test_concatenate_states_rejects_mixed_types(si_sim_state: SimState) -> None:
    """Subclasses may count DOF differently, so they don't merge with each other."""
    zeros = torch.zeros_like(si_sim_state.positions)
    md_state = ts.integrators.MDState.from_state(
        si_sim_state, momenta=zeros, forces=zeros, energy=zeros[:1, 0]
    )
    nve_state = ts.NVEState.from_state(md_state)
    for states in ([md_state, nve_state], [nve_state, md_state]):
        with pytest.raises(TypeError, match="All states must be of the same type"):
            ts.concatenate_states(states)


@pytest.mark.parametrize(
    "system_idx",
    [
        [1] * 8 + [0] * 8,  # descending
        [0, 1] * 8,  # interleaved
        [0] * 8 + [2] * 8,  # gap
        [1] * 16,  # not starting at 0
    ],
)
def test_invalid_system_idx_raises(
    si_double_sim_state: SimState, system_idx: list[int]
) -> None:
    """Atoms must be grouped by system in ascending order starting at 0."""
    with pytest.raises(ValueError, match="unique consecutive integers"):
        si_double_sim_state.system_idx = torch.tensor(system_idx, device=DEVICE)


@pytest.mark.parametrize("group_idx", [[0, 1, 2], [0, 0, 1], [0, 1, 1], [0, 0, 0]])
def test_split_groups_keeps_each_group_together(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    group_idx: list[int],
) -> None:
    """split_groups returns one state per group with its systems in order."""
    systems = [si_sim_state, ar_supercell_sim_state, fe_supercell_sim_state]
    concatenated = ts.concatenate_states(systems)
    concatenated.group_idx = torch.tensor(group_idx, device=concatenated.device)
    groups = concatenated.split_groups()

    assert [group.n_systems for group in groups] == torch.bincount(
        concatenated.group_idx
    ).tolist()
    assert all(group.n_groups == 1 for group in groups)
    for group in groups:
        assert torch.equal(
            group.system_idx.unique(), torch.arange(group.n_systems, device=DEVICE)
        )
    rejoined = ts.concatenate_states(groups)
    attrs = ("positions", "masses", "cell", "atomic_numbers", "system_idx")
    for attr in (*attrs, "group_idx"):
        assert torch.equal(getattr(rejoined, attr), getattr(concatenated, attr))
    # split() returns the original systems, whatever their groups
    for part, system in zip(concatenated.split(), systems, strict=True):
        for attr in attrs:
            assert torch.equal(getattr(part, attr), getattr(system, attr)), attr


@pytest.mark.parametrize(
    ("fixture_name", "get_positions", "get_cell"),
    [
        ("si_structure", lambda struct: struct.cart_coords, lambda s: s.lattice.matrix),
        ("si_atoms", lambda atoms: atoms.positions, lambda atoms: atoms.cell.array),
        ("si_phonopy_atoms", lambda atoms: atoms.positions, lambda atoms: atoms.cell),
    ],
)
def test_initialize_state_from_external_structures(
    fixture_name: str,
    get_positions: typing.Callable[[typing.Any], np.ndarray],
    get_cell: typing.Callable[[typing.Any], np.ndarray],
    request: pytest.FixtureRequest,
) -> None:
    """Pymatgen, ASE and phonopy structures convert to the same SimState layout."""
    structure = request.getfixturevalue(fixture_name)
    state = ts.initialize_state([structure], DEVICE, torch.float64)
    assert type(state) is SimState
    np.testing.assert_allclose(state.positions.cpu().numpy(), get_positions(structure))
    np.testing.assert_allclose(state.cell[0].mT.cpu().numpy(), get_cell(structure))
    assert state.masses.shape == (len(get_positions(structure)),)


def test_initialize_state_from_state(
    ar_supercell_sim_state: SimState,
    si_double_sim_state: SimState,
    fe_supercell_sim_state: SimState,
) -> None:
    """A SimState passes through, and device and dtype apply to lists of states too."""
    state = ts.initialize_state(ar_supercell_sim_state, DEVICE, torch.float64)
    assert isinstance(state, SimState)
    assert torch.equal(state.positions, ar_supercell_sim_state.positions)
    assert torch.equal(state.cell, ar_supercell_sim_state.cell)

    as_float32 = ts.initialize_state(
        [si_double_sim_state, fe_supercell_sim_state], dtype=torch.float32, device=DEVICE
    )
    assert as_float32.dtype == torch.float32
    assert as_float32.n_systems == 3


@pytest.mark.parametrize(
    ("fixture_names", "error_pattern"),
    [
        ([], "empty list"),
        (["si_atoms", "si_structure"], "All items in list must be of the same type"),
    ],
    ids=["empty", "mixed"],
)
def test_initialize_state_invalid_inputs_raise(
    fixture_names: list[str],
    error_pattern: str,
    request: pytest.FixtureRequest,
) -> None:
    """initialize_state rejects invalid list inputs with clear errors."""
    system_input = [request.getfixturevalue(name) for name in fixture_names]
    with pytest.raises(ValueError, match=error_pattern):
        ts.initialize_state(system_input, DEVICE, torch.float64)


@pytest.mark.parametrize("group_idx", [None, [0, 1, 1]])
def test_state_pop_all_systems(
    si_sim_state: SimState, ar_supercell_sim_state: SimState, group_idx: list | None
) -> None:
    """Popping every system leaves an empty state, with or without groups."""
    state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state, si_sim_state])
    if group_idx is not None:
        state.group_idx = torch.tensor(group_idx, device=state.device)
    popped = state.pop([0, 1, 2])
    assert [p.n_atoms for p in popped] == [8, ar_supercell_sim_state.n_atoms, 8]
    assert (state.n_systems, state.n_atoms) == (0, 0)
    assert state.cell.shape == (0, 3, 3)
    assert state.positions.shape == (0, 3)


@pytest.mark.parametrize(
    ("pop_index", "popped_ids"),
    [
        (1, [1]),
        ([0, 2], [0, 2]),
        ([-1, 1], [2, 1]),
    ],
)
def test_state_pop_method(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    pop_index: int | list[int],
    popped_ids: list[int],
) -> None:
    """pop returns one state per popped system and keeps the rest in place."""
    systems = [si_sim_state, ar_supercell_sim_state, fe_supercell_sim_state]
    state = ts.concatenate_states(systems)
    popped = state.pop(pop_index)
    assert len(popped) == len(popped_ids)
    for popped_state, idx in zip(popped, popped_ids, strict=True):
        assert type(popped_state) is SimState
        assert torch.equal(popped_state.positions, systems[idx].positions)
    kept = ts.concatenate_states(
        [system for idx, system in enumerate(systems) if idx not in popped_ids]
    )
    for attr in ("positions", "masses", "cell", "atomic_numbers", "system_idx"):
        assert torch.equal(getattr(state, attr), getattr(kept, attr)), attr


def test_invalid_system_indices_raise(
    si_double_sim_state: SimState,
) -> None:
    """Masks of a wrong length, tuples and out-of-range indices raise."""
    state = si_double_sim_state
    with pytest.raises(IndexError, match=r"Boolean mask must have shape \(2,\)"):
        _normalize_system_indices(torch.tensor([True]), 2, DEVICE)
    with pytest.raises(TypeError):
        _normalize_system_indices((0, 1), 2, DEVICE)  # ty: ignore[invalid-argument-type]
    # out-of-range indices raise instead of wrapping around to another system
    for bad in (2, -3, [0, 2], torch.tensor([-3], device=state.device)):
        for index_fn in (state.__getitem__, state.clone().pop):
            with pytest.raises(IndexError, match="out of range for 2 systems"):
                index_fn(bad)


class DeformState(SimState, DeformGradMixin):
    """SimState with deformation gradient support."""

    def __init__(self, *, reference_cell: torch.Tensor, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)
        self.reference_cell = reference_cell


def _deform_state(reference_cell: torch.Tensor, cell: torch.Tensor) -> DeformState:
    n_systems, n_atoms = len(cell), 4 * len(cell)
    return DeformState(
        positions=torch.randn(n_atoms, 3, device=DEVICE),
        masses=torch.ones(n_atoms, device=DEVICE),
        cell=cell.to(DEVICE),
        pbc=True,
        atomic_numbers=torch.ones(n_atoms, device=DEVICE, dtype=torch.long),
        system_idx=torch.arange(n_systems, device=DEVICE).repeat_interleave(4),
        reference_cell=reference_cell.to(DEVICE),
    )


@pytest.mark.parametrize(
    ("prop", "cell_attr", "to_prop"),
    [
        ("row_vector_cell", "cell", lambda cell: cell.mT),
        ("column_vector_cell", "cell", lambda cell: cell),
        ("reference_row_vector_cell", "reference_cell", lambda cell: cell.mT),
    ],
)
def test_cell_vector_properties(
    prop: str, cell_attr: str, to_prop: typing.Callable[[torch.Tensor], torch.Tensor]
) -> None:
    """Row vector cells are the transposed column vector cells, for get and set."""
    state = _deform_state(torch.randn(1, 3, 3), torch.randn(1, 3, 3))
    assert torch.equal(getattr(state, prop), to_prop(getattr(state, cell_attr)))
    new_cell = torch.randn(1, 3, 3, device=DEVICE)
    setattr(state, prop, to_prop(new_cell))
    assert torch.equal(getattr(state, cell_attr), new_cell)
    assert torch.equal(getattr(state, prop), to_prop(new_cell))
    with pytest.raises(ValueError, match=cell_attr):
        setattr(state, prop, new_cell.expand(2, 3, 3))


_EYE = torch.eye(3)


@pytest.mark.parametrize(
    ("reference_cell", "cell"),
    [
        (_EYE[None], 2 * _EYE[None]),
        (_EYE[None], torch.tensor([[[2.0, 0.1, 0.0], [0.1, 1.5, 0.0], [0.0, 0.0, 1.8]]])),
        (_EYE.repeat(3, 1, 1), torch.stack([2.0 * _EYE, _EYE, 0.5 * _EYE])),
        (  # non-symmetric reference and cell catch a transposed deformation gradient
            torch.tensor([[[2.0, 0.3, 0.0], [0.0, 1.5, 0.2], [0.1, 0.0, 1.8]]]),
            torch.tensor([[[2.2, 0.1, 0.4], [0.3, 1.4, 0.0], [0.0, 0.5, 1.9]]]),
        ),
    ],
    ids=["uniform", "non-uniform", "batched", "non-symmetric"],
)
def test_deform_grad(reference_cell: torch.Tensor, cell: torch.Tensor) -> None:
    """The deformation gradient maps the reference cell onto the current cell."""
    deform_grad = _deform_state(reference_cell, cell).deform_grad()
    assert deform_grad.shape == cell.shape
    # f32 inputs: measured max residual 3e-8, vs 0.8 for a transposed gradient
    torch.testing.assert_close(
        deform_grad @ reference_cell.to(DEVICE), cell.to(DEVICE), rtol=0, atol=1e-6
    )


def test_derived_classes_trigger_init_subclass() -> None:
    """Derived classes cannot have attributes typed "torch.Tensor | None"."""
    with pytest.raises(
        TypeError, match=r"not allowed to be of type 'torch.Tensor \| None' because"
    ):

        class DerivedState(SimState):
            invalid_attr: torch.Tensor | None = None


def test_state_to_device_no_side_effects(si_sim_state: SimState) -> None:
    """SimState.to() returns a new state and leaves the original unchanged."""
    original_positions = si_sim_state.positions.clone()
    original_dtype, original_device = si_sim_state.dtype, si_sim_state.device
    si_sim_state.seed(3)
    reseeded, streams = si_sim_state.clone(), si_sim_state._rng_streams.clone()
    noise = si_sim_state.clone().randn(original_positions.shape)
    targets = [(original_device, torch.float64)]
    targets.extend(
        (torch.device(device_type), torch.float32)
        for device_type in ("cuda", "mps")
        if getattr(torch, device_type).is_available()
    )
    for device, dtype in targets:
        new_state = si_sim_state.to(device=device, dtype=dtype)
        assert new_state is not si_sim_state
        assert (new_state.device.type, new_state.dtype) == (device.type, dtype)
        assert torch.equal(si_sim_state.positions, original_positions)
        assert si_sim_state.dtype == original_dtype
        assert si_sim_state.device == original_device
        assert torch.equal(si_sim_state._rng_streams, streams)
        # seeded there or here, a state draws the same numbers on any device
        reseeded = reseeded.to(device=device, dtype=dtype)
        reseeded.seed(3)
        for seeded in (new_state, reseeded):
            assert torch.equal(seeded._rng_streams.cpu(), streams.cpu())
            drawn = seeded.randn(original_positions.shape)
            # float32 log, cos and sin differ by a few ulp (4.8e-7 measured on MPS)
            torch.testing.assert_close(drawn, noise.to(drawn), rtol=0, atol=2e-6)


def test_state_set_cell(ti_sim_state: SimState) -> None:
    """set_cell(scale_atoms=True) scales positions like ASE's Atoms.set_cell."""
    for deformation in (
        torch.diag(torch.tensor([3.0, 4.0, 5.0])),
        torch.tensor([[1.0, 0.2, 0.0], [0.1, 1.5, 0.0], [0.0, 0.0, 2.0]]),
    ):
        new_cell = deformation.to(DEVICE, ti_sim_state.dtype) @ ti_sim_state.cell
        ase_atoms = ti_sim_state.to_atoms()[0]
        ti_sim_state.set_cell(new_cell, scale_atoms=True)
        ase_atoms.set_cell(new_cell[0].T.detach().cpu().numpy(), scale_atoms=True)
        assert torch.allclose(
            ti_sim_state.positions.cpu(), torch.from_numpy(ase_atoms.positions)
        )

    # slabs as ASE builds them have no third lattice vector
    slab = ts.io.atoms_to_state(graphene(vacuum=None), DEVICE, DTYPE)
    slab.positions[:, 2] = 1.0
    expected = slab.positions * slab.positions.new_tensor([1.1, 1.1, 1.0])
    slab.set_cell(1.1 * slab.cell, scale_atoms=True)
    torch.testing.assert_close(slab.positions, expected, rtol=1e-14, atol=1e-14)

    # wires only have one, and turn with it by a small angle, whatever its direction
    wire = slab[0]
    wire.pbc = torch.tensor([True, False, False])
    angles = torch.linspace(0, 3.1, 100, dtype=DTYPE, device=DEVICE)
    axes = 5 * torch.stack([angles.cos(), angles.sin(), 0.3 * angles], dim=1)
    trajectory = []
    for axis in axes:
        cell = torch.zeros_like(wire.cell)
        cell[0, :, 0] = axis
        wire.set_cell(cell, scale_atoms=True)
        trajectory.append(wire.positions)
    assert torch.stack(trajectory).diff(dim=0).norm(dim=-1).max() < 0.2


@pytest.mark.parametrize(
    "pbc", [[False, False, False], [True, True, True], [True, False, True]]
)
def test_wrap_positions_pbc(mixed_double_sim_state: SimState, pbc: list[bool]) -> None:
    """wrap_positions undoes each system's lattice shifts along periodic axes only."""
    state = mixed_double_sim_state
    state.pbc = torch.tensor(pbc)
    original_positions = state.wrap_positions
    lattice_vectors = state.row_vector_cell[state.system_idx]
    state.positions = original_positions + lattice_vectors.sum(dim=1)
    # non-periodic axes keep their shift
    expected = original_positions + lattice_vectors[:, ~state.pbc[0]].sum(dim=1)
    assert torch.allclose(state.wrap_positions, expected, atol=1e-5)


def test_clone_of_split_state_holds_only_its_own_memory(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Clones of split states don't copy the other systems along, nor fail on graphs."""
    state = ts.nvt_nose_hoover_init(
        ar_double_sim_state,
        lj_model,
        dt=torch.tensor(0.001, dtype=DTYPE),
        kT=torch.tensor(0.01, dtype=DTYPE),
    )
    weight = torch.ones((), dtype=DTYPE, device=DEVICE, requires_grad=True)
    state.atom_extras["tag"] = weight * state.positions
    state.system_extras["charge"] = weight * state.energy

    part = state.split()[1]
    for copied in (part.clone(), type(part).from_state(part)):
        tensors = {
            "tag": (copied.atom_extras["tag"], part.atom_extras["tag"]),
            "charge": (copied.system_extras["charge"], part.system_extras["charge"]),
            "chain": (copied.chain.momenta, part.chain.momenta),
        }
        for name, (tensor, original) in tensors.items():
            assert torch.equal(tensor, original), name
            n_bytes = tensor.numel() * tensor.element_size()
            assert tensor.untyped_storage().nbytes() == n_bytes, name


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_index_with_tensor_on_another_device(
    ar_double_sim_state: SimState, device: str
) -> None:
    """A state on the CPU can be indexed with a GPU tensor and the other way round."""
    if not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    cpu = torch.device("cpu")
    on_cpu = ar_double_sim_state.to(cpu, torch.float32)
    on_gpu = on_cpu.to(torch.device(device))
    expected = on_cpu[1].positions
    for state, index_device in ((on_cpu, device), (on_gpu, "cpu")):
        for index in (torch.tensor([1]), torch.tensor([False, True])):
            assert torch.equal(state[index.to(index_device)].positions.cpu(), expected)


def test_extras_must_be_on_the_state_device(si_sim_state: SimState) -> None:
    """Extras on another device are rejected instead of failing or crashing later."""
    for scope, size in (
        ("_system_extras", si_sim_state.n_systems),
        ("_atom_extras", si_sim_state.n_atoms),
    ):
        attrs = si_sim_state.attributes
        attrs[scope] = {"tag": torch.zeros(size, device="meta")}
        with pytest.raises(ValueError, match="extra 'tag' is on meta, but the state"):
            SimState(**attrs)


def _subclass_kwargs(state_cls: type[SimState]) -> dict[str, typing.Any]:
    """Minimal fields beyond SimState's for a 4-atom, 1-system state of state_cls."""
    n_atoms, history = 4, 5
    chain = nose_hoover_chain_init(*[torch.ones(1)] * 3, chain_length=3)
    md = {
        "momenta": torch.zeros(n_atoms, 3),
        "energy": torch.zeros(1),
        "forces": torch.zeros(n_atoms, 3),
    }
    optim = {
        "forces": torch.zeros(n_atoms, 3),
        "energy": torch.zeros(1),
        "stress": torch.zeros(1, 3, 3),
    }
    kwargs_by_cls: dict[type[SimState], dict[str, typing.Any]] = {
        SimState: {},
        MDState: md,
        NVTVRescaleState: md,  # no extra fields beyond MDState
        NPTLangevinState: md
        | {
            "stress": torch.zeros(1, 3, 3),
            "alpha": torch.ones(1),
            "cell_alpha": torch.ones(1),
            "b_tau": torch.ones(1),
            "reference_cell": torch.eye(3).unsqueeze(0),
            "cell_positions": torch.zeros(1, 3),
            "cell_velocities": torch.zeros(1, 3),
            "cell_masses": torch.ones(1),
        },
        NVTNoseHooverState: md | {"chain": chain},
        NPTNoseHooverState: md
        | {
            "stress": torch.zeros(1, 3, 3),
            "cell_momentum": torch.zeros(1, 1),
            "cell_mass": torch.ones(1),
            "thermostat": chain,
            "barostat": nose_hoover_chain_init(*[torch.ones(1, 1)] * 3, chain_length=3),
        },
        OptimState: optim,
        FireState: optim
        | {
            "velocities": torch.zeros(n_atoms, 3),
            "dt": torch.tensor([0.01]),
            "alpha": torch.tensor([0.1]),
            "n_pos": torch.tensor([0]),
        }
        | _fire_settings(1),
        BFGSState: optim
        | {
            "hessian": torch.eye(n_atoms * 3).unsqueeze(0),
            "alpha": torch.ones(1),
            "max_step": torch.tensor([0.2]),
        },
        LBFGSState: optim
        | {
            "s_history": torch.zeros(1, history, n_atoms, 3),
            "y_history": torch.zeros(1, history, n_atoms, 3),
            "step_size": torch.tensor([0.1]),
            "alpha": torch.ones(1),
            "max_step": torch.tensor([0.2]),
            "max_history": history,
            "curvature_eps": 1e-12,
        },
        SwapMCState: {
            "energy": torch.zeros(1),
            "last_permutation": torch.arange(n_atoms),
        },
    }
    return kwargs_by_cls[state_cls]


@pytest.mark.parametrize(
    ("state_cls", "pbc"),
    [
        (SimState, True),
        (SimState, False),
        (SimState, [True, True, False]),
        (MDState, True),
        (MDState, [True, True, False]),
        (NVTVRescaleState, True),
        (NPTLangevinState, True),
        (NVTNoseHooverState, True),
        (NPTNoseHooverState, True),
        (OptimState, [True, True, False]),
        (FireState, True),
        (BFGSState, True),
        (LBFGSState, True),
        (SwapMCState, True),
    ],
)
def test_subclass_instantiation_coerces_pbc_and_system_idx(
    state_cls: type[SimState],
    pbc: bool | list[bool],  # noqa: FBT001
) -> None:
    """State classes accept bool/list pbc and a None system_idx and rng, and pickle."""
    state = state_cls(
        positions=torch.randn(4, 3),
        masses=torch.ones(4),
        cell=torch.eye(3),
        atomic_numbers=torch.ones(4, dtype=torch.int),
        pbc=pbc,
        **_subclass_kwargs(state_cls),
    )
    assert isinstance(state.pbc, torch.Tensor)
    assert state.pbc.dtype == torch.bool
    assert state.pbc.tolist() == [[pbc] * 3 if isinstance(pbc, bool) else pbc]
    assert state.system_idx.tolist() == [0] * 4
    # Nose-Hoover states held closures that couldn't be pickled
    assert type(pickle.loads(pickle.dumps(state))) is state_cls  # noqa: S301
    assert state._rng_streams is None  # unseeded, also in subclasses


def test_volume_is_positive_for_left_handed_cell(si_sim_state: SimState) -> None:
    """Volume is positive and handedness-independent."""
    left = make_left_handed(si_sim_state)

    assert torch.det(left.cell).item() < 0
    assert (left.volume > 0).all()
    torch.testing.assert_close(left.volume, si_sim_state.volume)


@pytest.mark.parametrize(
    "via", ["init", "init-unbatched-cell", "store_model_extras", "from_state"]
)
def test_single_atom_system_extras_stay_per_system(via: str) -> None:
    """Charge and spin of single-atom systems are system extras, unlike unknown keys."""
    extras = {
        "charge": torch.tensor([0.0], dtype=torch.float64),
        "spin": torch.tensor([3.0], dtype=torch.float64),
        "custom": torch.tensor([1.0], dtype=torch.float64),
    }
    kwargs: dict[str, typing.Any] = {
        "positions": torch.zeros(1, 3, dtype=torch.float64),
        "masses": torch.ones(1, dtype=torch.float64),
        "cell": 10 * torch.eye(3, dtype=torch.float64)[None],
        "pbc": False,
        "atomic_numbers": torch.tensor([8]),
    }
    if via.startswith("init"):
        if via == "init-unbatched-cell":  # a (3, 3) cell is one system
            kwargs["cell"] = kwargs["cell"][0]
        o_atom = SimState(**kwargs, **extras)
    elif via == "from_state":
        o_atom = SimState.from_state(SimState(**kwargs), **extras)
    else:
        o_atom = SimState(**kwargs)
        o_atom.store_model_extras(extras)
    assert set(o_atom.system_extras) == {"charge", "spin"}
    assert set(o_atom.atom_extras) == {"custom"}
    info = o_atom.to_atoms(system_extras_map={"charge": "charge", "spin": "spin"})[0].info
    assert info == {"charge": 0.0, "spin": 3.0}


@pytest.mark.parametrize(
    ("init_fn", "scope"), [(ts.fire_init, "per group"), (ts.lbfgs_init, "per system")]
)
def test_setting_a_sized_attribute_broadcasts_scalars_and_checks_length(
    ar_double_sim_state: ts.SimState,
    lj_model: ModelInterface,
    init_fn: typing.Callable[..., ts.OptimState],
    scope: str,
) -> None:
    """state.max_step = 0.1 sets it for every group or system, a wrong length raises."""
    state = init_fn(ar_double_sim_state, lj_model)
    n_values = len(state.max_step)
    assert n_values == 2
    for value in (0.1, torch.tensor(0.1, dtype=state.dtype)):
        state.max_step = value
        assert state.max_step.dtype == state.dtype
        assert state.max_step.tolist() == [0.1] * n_values
    for wrong in (torch.full((1,), 0.1), torch.full((3,), 0.1), [0.1, 0.2, 0.3]):
        with pytest.raises(
            ValueError, match=f"max_step takes one value {scope}, so its leading dim"
        ):
            state.max_step = wrong
    column = torch.tensor([[0.1], [0.2]], dtype=state.dtype)
    for right in ([0.1, 0.2], column.flatten(), column):
        state.max_step = right
        assert state.max_step.tolist() == [0.1, 0.2]
    with pytest.raises(ValueError, match="max_step"):
        state.max_step = column.expand(2, 2)
    # A meta tensor stands in for a non-CPU destination without requiring a GPU.
    target = type(state).from_state(state, max_step=state.max_step.to("meta"))
    target.max_step = column.flatten()
    assert target.max_step.device.type == "meta"


def test_draws_of_an_unseeded_state(si_sim_state: SimState) -> None:
    """An unseeded state draws from torch's global generator, as does seed() its seed."""
    state, shape = si_sim_state, si_sim_state.positions.shape
    for draw, reference in ((state.randn, torch.randn), (state.rand, torch.rand)):
        torch.manual_seed(5)
        expected = reference(shape, device=state.device, dtype=state.dtype)
        torch.manual_seed(5)
        assert torch.equal(draw(shape), expected)
    streams = []
    for global_seed in (5, 5, 6):
        torch.manual_seed(global_seed)
        state.seed()
        streams.append(state._rng_streams)
    assert torch.equal(streams[0], streams[1])
    assert not torch.equal(streams[0], streams[2])


@pytest.mark.parametrize(
    ("seed", "same_as"),
    [
        (torch.tensor(5), 5),
        (np.array([3, 9]), [3, 9]),
        (-1, 2**64 - 1),  # seeds are 64 bits wide
    ],
)
def test_seed_takes_any_integers(
    ar_double_sim_state: SimState, seed: typing.Any, same_as: int | list[int]
) -> None:
    """Integers of numpy and torch seed like Python's, one for all systems or one each."""
    ar_double_sim_state.seed(seed)
    streams = ar_double_sim_state._rng_streams
    ar_double_sim_state.seed(same_as)
    assert torch.equal(ar_double_sim_state._rng_streams, streams)


@pytest.mark.parametrize(
    ("seed", "error", "match"),
    [
        ([1], ValueError, "one distinct seed per system"),
        ([4, 4 + 2**64], ValueError, "one distinct seed per system"),
        (1.5, TypeError, "float"),
        ([1.0, 2.0], TypeError, "float"),
    ],
)
def test_seed_rejects_wrong_seeds(
    ar_double_sim_state: SimState, seed: typing.Any, error: type[Exception], match: str
) -> None:
    """Seeds are integers, one for the state or one distinct seed per system."""
    with pytest.raises(error, match=match):
        ar_double_sim_state.seed(seed)


def test_invalid_draws_raise(si_sim_state: SimState) -> None:
    """Draws need one row per atom or system, seeded ones float32 or float64, and the
    attribute that seeded a state before would be set and then ignored.
    """
    half = si_sim_state.to(dtype=torch.float16)
    half.rand((1,))  # torch's generator draws in any dtype
    half.seed(0)
    with pytest.raises(TypeError, match="float32 or float64"):
        half.rand((1,))
    with pytest.raises(ValueError, match="one row per atom or system"):
        si_sim_state.randn((si_sim_state.n_atoms + 1, 3))
    with pytest.raises(AttributeError, match=r"state\.seed\(42\)"):
        setattr(si_sim_state, "rng", 42)  # noqa: B010 (a type error as written)
    with pytest.raises(AttributeError, match=r"state\.seed\(42\)"):
        _ = si_sim_state.rng


@wp.kernel(enable_backward=False)
@typing.no_type_check
def evaluate_philox(
    low: wp.uint64, high: wp.uint64, key: wp.uint64, out: wp.array(dtype=wp.vec4ui)
) -> None:
    """The words of one counter."""
    out[0] = philox(low, high, key)


@wp.kernel(enable_backward=False)
@typing.no_type_check
def evaluate_uniforms(n_bits: int, out: wp.array(dtype=wp.float64)) -> None:
    """The smallest and the largest uniform."""
    none, every = wp.uint32(0), ~wp.uint32(0)
    out[0] = to_uniform(none, none, n_bits)
    out[1] = to_uniform(every, every, n_bits)


@pytest.mark.parametrize(
    ("low", "high", "key", "expected"),
    [  # known-answer vectors of Random123's philox4x32-10
        (
            2**64 - 1,
            2**64 - 1,
            2**64 - 1,
            [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD],
        ),
        (
            0x85A308D3243F6A88,
            0x0370734413198A2E,
            0x299F31D0A4093822,
            [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1],
        ),
    ],
)
def test_philox_known_answers(low: int, high: int, key: int, expected: list[int]) -> None:
    """Philox4x32-10 reproduces the reference outputs."""
    out = wp.empty(1, dtype=wp.vec4ui, device="cpu")
    wp.launch(evaluate_philox, 1, [low, high, key, out], device="cpu")
    assert out.numpy()[0].tolist() == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_seeded_draws_are_standard_and_never_repeat(
    ar_double_sim_state: SimState, dtype: torch.dtype
) -> None:
    """Normals are standard and uniforms even, without reuse across rows or draws."""
    state = ar_double_sim_state.to(dtype=dtype)
    state.seed(3)
    shape = (state.n_atoms, 2000)
    normals = torch.cat([state.randn(shape), state.randn(shape)])  # over 10^5 values
    # Box-Muller makes pairs; standard errors are below 0.005 for all these moments
    assert normals.mean().abs() < 0.015
    covariance = torch.cov(normals.reshape(-1, 2).T).cpu()
    torch.testing.assert_close(covariance, torch.eye(2, dtype=dtype), rtol=0, atol=0.015)
    uniforms = state.rand(shape)
    counts = torch.histc(uniforms, bins=10, min=0, max=1)
    assert ((counts / counts.mean() - 1).abs() < 0.05).all()
    if dtype == torch.float64:  # 23 random bits repeat by chance
        assert len(normals.unique()) == normals.numel()
    # the extreme words stay strictly inside (0, 1), where the logarithm is finite
    extremes = wp.empty(2, dtype=wp.float64, device="cpu")
    n_bits = 52 if dtype == torch.float64 else 23
    wp.launch(evaluate_uniforms, 1, [n_bits, extremes], device="cpu")
    low, high = wp.to_torch(extremes).to(dtype).tolist()
    assert 0 < low < high < 1


def test_streams_follow_systems(ar_double_sim_state: SimState) -> None:
    """A seeded system draws the same numbers in any batch, from its own position."""
    state, shape = ar_double_sim_state, ar_double_sim_state.positions.shape
    state.seed([12, 23])
    before = state._rng_streams.clone()
    noise = state.clone().randn(shape)
    first, second = state.split()
    reordered = torch.cat([noise[state.system_idx == 1], noise[state.system_idx == 0]])
    for candidate in (state[[1, 0]], ts.concatenate_states([second, first])):
        assert torch.equal(candidate.randn(shape), reordered)
    forces, energy = torch.zeros_like(state.positions), torch.zeros(2, device=DEVICE)
    md_state = MDState.from_state(state, momenta=forces, forces=forces, energy=energy)
    assert torch.equal(md_state.randn(shape), noise)
    first.seed(12)
    assert torch.equal(first.randn(first.positions.shape), noise[state.system_idx == 0])
    # none of these draws moved the streams of the state they came from
    assert torch.equal(state._rng_streams, before)
    _draw(state, (2,), uniform=True, advance=torch.tensor([True, False], device=DEVICE))
    assert (state._rng_streams - before).tolist() == [[0, 1], [0, 0]]


def test_copies_of_seeded_systems_get_their_own_streams(
    ar_double_sim_state: SimState,
) -> None:
    """Copies can't share a stream, so the package gives each a child of it."""
    state = ar_double_sim_state
    assert _copies(state, 2)._rng_streams is None
    unseeded = state[0]
    state.seed(0)
    first, second = state.split()
    with pytest.raises(ValueError, match="distinct random streams"):
        ts.concatenate_states([second, second])
    with pytest.raises(ValueError, match="different _rng_streams"):
        ts.concatenate_states([unseeded, second])
    dropped = second.clone()
    dropped.unseed()
    assert ts.concatenate_states([unseeded, dropped, dropped])._rng_streams is None
    copies = _copies(state, 3)
    assert torch.equal(copies.positions, state.positions.repeat(3, 1))
    # copy by copy, each system's children depend on its own stream and position only
    for system, parent in enumerate((first, second)):
        children = _copies(parent, 3)._rng_streams
        assert torch.equal(copies._rng_streams[system::2], children)
        assert not torch.equal(children[:1], parent._rng_streams)
        parent.randn((1,))
        assert not torch.equal(_copies(parent, 3)._rng_streams, children)
