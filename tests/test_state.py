import pickle  # noqa: S403
import typing
from dataclasses import asdict

import numpy as np
import pytest
import torch
from ase.build import graphene

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, make_left_handed
from torch_sim.integrators import MDState
from torch_sim.integrators.md import NoseHooverChain, nose_hoover_chain_init
from torch_sim.integrators.npt import NPTLangevinState, NPTNoseHooverState
from torch_sim.integrators.nvt import NVTNoseHooverState, NVTVRescaleState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.monte_carlo import SwapMCState
from torch_sim.optimizers.state import BFGSState, FireState, LBFGSState, OptimState
from torch_sim.state import (
    DeformGradMixin,
    SimState,
    _child_streams,
    _copies,
    _draw,
    _normalize_system_indices,
    _philox,
    _slice_system_range,
    _split_constraints,
    _uniform,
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
    sliced_second = si_double_sim_state[1]
    assert torch.equal(
        sliced_second.group_idx,
        torch.zeros(1, device=sliced_second.device, dtype=torch.int64),
    )
    assert sliced_second.n_groups == 1

    triple = ts.concatenate_states([si_sim_state, si_sim_state, si_sim_state])
    triple.group_idx = torch.tensor([0, 1, 1], device=triple.device, dtype=torch.int64)
    same_group = triple[[2, 1]]
    assert torch.equal(
        same_group.group_idx,
        torch.tensor([0, 0], device=same_group.device, dtype=torch.int64),
    )
    assert same_group.n_groups == 1

    fire_triple = ts.FireState.from_state(
        triple,
        forces=torch.zeros_like(triple.positions),
        energy=torch.zeros(3, device=triple.device, dtype=triple.dtype),
        stress=torch.zeros((3, 3, 3), device=triple.device, dtype=triple.dtype),
        velocities=torch.zeros_like(triple.positions),
        dt=torch.tensor([10.0, 20.0], device=triple.device, dtype=triple.dtype),
        alpha=torch.tensor([0.1, 0.2], device=triple.device, dtype=triple.dtype),
        n_pos=torch.tensor([1, 2], device=triple.device, dtype=torch.int32),
        **_fire_settings(2, device=triple.device, dtype=triple.dtype),
    )
    reordered = fire_triple[[2, 0]]
    assert torch.equal(
        reordered.group_idx,
        torch.tensor([0, 1], device=reordered.device, dtype=torch.int64),
    )
    assert reordered.n_groups == 2
    assert torch.allclose(
        reordered.dt,
        torch.tensor([20.0, 10.0], device=reordered.device, dtype=reordered.dtype),
    )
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
    n_systems, n_atoms, device, dtype = 5, state.n_atoms, state.device, state.dtype
    fire = ts.FireState.from_state(
        state,
        forces=torch.randn_like(state.positions),
        energy=torch.randn(n_systems, device=device, dtype=dtype),
        stress=torch.randn((n_systems, 3, 3), device=device, dtype=dtype),
        velocities=torch.randn_like(state.positions),
        dt=torch.arange(3, device=device, dtype=dtype),
        alpha=torch.arange(3, device=device, dtype=dtype),
        n_pos=torch.arange(3, device=device, dtype=torch.int32),
        **_fire_settings(3, device=device, dtype=dtype),
        group_idx=torch.tensor([0, 1, 1, 2, 2], device=device),
        charges=torch.randn(n_atoms, device=device, dtype=dtype),
        dipole=torch.randn(n_systems, 3, device=device, dtype=dtype),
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

    fire_state = ts.FireState.from_state(
        state,
        forces=torch.zeros_like(state.positions),
        energy=torch.zeros(2, device=state.device, dtype=state.dtype),
        stress=torch.zeros((2, 3, 3), device=state.device, dtype=state.dtype),
        velocities=torch.zeros_like(state.positions),
        dt=torch.tensor([0.1, 0.1], device=state.device, dtype=state.dtype),
        alpha=torch.tensor([0.1, 0.1], device=state.device, dtype=state.dtype),
        n_pos=torch.zeros(2, device=state.device, dtype=torch.int32),
        **_fire_settings(2, device=state.device, dtype=state.dtype),
    )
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


def test_slice_md_substate(si_double_sim_state: SimState) -> None:
    """Slicing an MDState keeps its type and per-atom and per-system fields."""
    state = MDState(
        **asdict(si_double_sim_state),
        momenta=torch.randn_like(si_double_sim_state.positions),
        energy=torch.zeros((2,), device=si_double_sim_state.device),
        forces=torch.randn_like(si_double_sim_state.positions),
    )
    for system_index in range(2):
        substate = state[system_index]
        assert isinstance(substate, MDState)
        assert substate.positions.shape == (8, 3)
        assert substate.masses.shape == (8,)
        assert substate.cell.shape == (1, 3, 3)
        assert substate.momenta.shape == (8, 3)
        assert substate.forces.shape == (8, 3)
        assert substate.energy.shape == (1,)


@pytest.mark.parametrize(
    ("index", "expected_ids"),
    [
        (1, [1]),
        (-1, [2]),
        ([0, 2], [0, 2]),
        ([2, 0, 1], [2, 0, 1]),
        ([2, 0], [2, 0]),
        (slice(1, 3), [1, 2]),
        (slice(None, None, 2), [0, 2]),
        (slice(None), [0, 1, 2]),
        (torch.tensor(1), [1]),  # 0-dim tensor
        (torch.tensor([-1, 0]), [2, 0]),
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
    systems = [si_sim_state, ar_supercell_sim_state, fe_supercell_sim_state]
    state = ts.concatenate_states(systems)
    result = state[index]
    expected = ts.concatenate_states([systems[idx] for idx in expected_ids])
    assert type(result) is SimState
    assert result.n_systems == expected.n_systems
    for attr in ("positions", "cell", "atomic_numbers", "masses", "system_idx"):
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


def test_split_many_states(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
) -> None:
    """Splitting a concatenated state gives back the original systems."""
    states = [si_sim_state, ar_supercell_sim_state, fe_supercell_sim_state]
    split_states = ts.concatenate_states(states).split()
    for state, sub_state in zip(states, split_states, strict=True):
        assert type(sub_state) is SimState
        for attr in ("positions", "masses", "cell", "atomic_numbers", "system_idx"):
            assert torch.equal(getattr(sub_state, attr), getattr(state, attr)), attr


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
    for attr in ("positions", "cell", "atomic_numbers", "system_idx", "group_idx"):
        assert torch.equal(getattr(rejoined, attr), getattr(concatenated, attr))
    if group_idx == [0, 1, 2]:  # one group per system is the same as split()
        for group, system in zip(groups, concatenated.split(), strict=True):
            assert torch.equal(group.positions, system.positions)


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
        (0, [0]),
        (-1, [2]),
        ([0, 2], [0, 2]),
        ([2, 0], [2, 0]),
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


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        (0, [0]),
        (1, [1]),
        (-1, [1]),
        (-2, [0]),
        ([0, 1], [0, 1]),
        ([0, -1], [0, 1]),
        ([-2, -1], [0, 1]),
        (slice(0, 2), [0, 1]),
        (slice(-2, None), [0, 1]),
        (slice(0, 2, 2), [0]),
        (torch.tensor([0, 1]), [0, 1]),
        (torch.tensor([0, -1]), [0, 1]),
        (torch.tensor([False, True]), [1]),  # a mask, not the indices 0 and 1
    ],
)
def test_normalize_system_indices(
    indices: int | list[int] | slice | torch.Tensor, expected: list[int]
) -> None:
    """Ints, lists, slices and tensors normalize to non-negative index tensors."""
    if isinstance(indices, torch.Tensor):
        indices = indices.to(DEVICE)
    normalized = _normalize_system_indices(indices, 2, DEVICE)
    assert isinstance(normalized, torch.Tensor)
    assert normalized.tolist() == expected


def test_normalize_system_indices_masks_and_errors(
    si_double_sim_state: SimState,
) -> None:
    """Masks select systems; bad masks, tuples and out-of-range indices raise."""
    state = si_double_sim_state
    mask = torch.tensor([False, True], device=state.device)
    assert state[mask].n_systems == 1
    assert state[mask.tolist()].n_systems == 1  # a list of bools is a mask too
    assert len(state.clone().pop(mask)) == 1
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
    streams = si_sim_state._rng_streams.clone()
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
        assert new_state._rng_streams.device.type == device.type
        assert torch.equal(new_state._rng_streams.cpu(), streams.cpu())
        assert torch.equal(si_sim_state._rng_streams, streams)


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


@pytest.mark.parametrize(
    "pbc", [[False, False, False], [True, True, True], [True, False, True]]
)
def test_wrap_positions_pbc(si_sim_state: SimState, pbc: list[bool]) -> None:
    """wrap_positions undoes lattice shifts along periodic axes only."""
    state = si_sim_state.clone()
    state.pbc = torch.tensor(pbc)
    original_positions = state.positions.clone()
    lattice_vectors = state.row_vector_cell[0]
    state.positions = state.positions + lattice_vectors.sum(dim=0)
    # non-periodic axes keep their shift
    expected = original_positions + lattice_vectors[~state.pbc[0]].sum(dim=0)
    assert torch.allclose(state.wrap_positions, expected, atol=1e-5)


def test_wrap_positions_batched(si_double_sim_state: SimState) -> None:
    """Test wrap_positions works with batched systems."""
    state = si_double_sim_state.clone()
    state.pbc = torch.tensor([True, True, True])
    original_positions = state.positions.clone()
    # Shift all positions by one lattice vector (using first system's cell)
    for sys_idx in range(state.n_systems):
        mask = state.system_idx == sys_idx
        lattice_shift = state.row_vector_cell[sys_idx, 0]
        state.positions[mask] = state.positions[mask] + lattice_shift
    wrapped = state.wrap_positions
    assert torch.allclose(wrapped, original_positions, atol=1e-5)


def test_unseeded_draws_follow_the_global_generator(si_sim_state: SimState) -> None:
    """An unseeded state draws from torch's global generator, a seeded one never."""
    state = si_sim_state.clone()
    shape = state.positions.shape
    assert state._rng_streams is None
    for draw, reference in ((state.randn, torch.randn), (state.rand, torch.rand)):
        torch.manual_seed(5)
        expected = reference(shape, device=state.device, dtype=state.dtype)
        torch.manual_seed(5)
        assert torch.equal(draw(shape), expected)
    for seeded in (False, True):  # the same shapes are valid either way
        with pytest.raises(ValueError, match="one row per atom or system"):
            state.randn((state.n_atoms + 1, 3))
        # without a seed, seed() takes one from the global generator
        torch.manual_seed(5)
        state.seed()
        assert seeded or state._rng_streams.shape == (state.n_systems, 2)
    other = si_sim_state.clone()
    torch.manual_seed(5)
    other.seed()
    assert torch.equal(other._rng_streams, state._rng_streams)
    global_state = torch.get_rng_state()
    first = state.randn(shape)
    assert torch.equal(torch.get_rng_state(), global_state)
    assert torch.equal(other.randn(shape), first)
    assert not torch.equal(state.randn(shape), first)  # draws advance the stream
    assert 0 <= state.rand(shape).min() <= state.rand(shape).max() < 1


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


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_seeded_streams_move_between_device_types(
    ar_double_sim_state: SimState, device: str
) -> None:
    """A state seeded on the CPU draws the same numbers on a GPU, and seeding there
    gives the same streams. torch.unique miscounts these 2000 keys on MPS.
    """
    if not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    on_cpu = ts.concatenate_states(
        [ar_double_sim_state.to(torch.device("cpu"), torch.float32)] * 1000
    )
    on_cpu.seed(0)
    on_gpu = on_cpu.to(torch.device(device))
    seeded_there = on_cpu.to(torch.device(device))
    seeded_there.seed(0)
    assert torch.equal(seeded_there._rng_streams.cpu(), on_cpu._rng_streams)
    shape = on_cpu.positions.shape
    # float32 log, cos and sin may differ by a few ulp (4.8e-7 measured on MPS)
    torch.testing.assert_close(
        _draw(on_gpu, shape).cpu(),
        _draw(on_cpu, shape),
        rtol=0,
        atol=2e-6,
    )
    assert torch.equal(on_gpu._rng_streams.cpu(), on_cpu._rng_streams)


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


@pytest.mark.parametrize(
    ("seed", "same_as"),
    [
        (np.int64(5), 5),
        (torch.tensor(5), 5),
        (np.array([3, 9]), [3, 9]),
        (torch.tensor([3, 9]), [3, 9]),
        (-1, 2**64 - 1),  # seeds are 64 bits wide
    ],
)
def test_seed_takes_any_integers(
    ar_double_sim_state: SimState, seed: typing.Any, same_as: int | list[int]
) -> None:
    """Integers of numpy and torch seed like Python's, one for all systems or one each."""
    state, expected = ar_double_sim_state.clone(), ar_double_sim_state.clone()
    state.seed(seed)
    expected.seed(same_as)
    assert torch.equal(state._rng_streams, expected._rng_streams)
    assert state._rng_streams.shape == (2, 2)
    assert len(state._rng_streams[:, 0].unique()) == 2


@pytest.mark.parametrize(
    ("seed", "error", "match"),
    [
        ([1], ValueError, "one seed per system"),
        ([1, 2, 3], ValueError, "one seed per system"),
        ([4, 4], ValueError, "one distinct seed per system"),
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
    # the attribute that seeded a state before would be set and then ignored
    with pytest.raises(AttributeError, match=r"state\.seed\(42\)"):
        setattr(ar_double_sim_state, "rng", 42)  # noqa: B010 (a type error as written)
    assert ar_double_sim_state._rng_streams is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_seeded_draws_need_float32_or_float64(
    ar_double_sim_state: SimState, dtype: torch.dtype
) -> None:
    """Seeded half-precision uniforms would overflow or round to 1, so they raise."""
    state, unseeded = (
        ar_double_sim_state.to(dtype=dtype),
        ar_double_sim_state.to(dtype=dtype),
    )
    state.seed(0)
    for draw in (state.rand, state.randn):
        with pytest.raises(TypeError, match="float32 or float64"):
            draw((state.n_atoms, 3))
    # torch's generator draws in any dtype
    assert 0 <= float(unseeded.rand((state.n_atoms, 3)).max()) < 1


def test_seed_follows_clones_and_derived_states(si_sim_state: SimState) -> None:
    """Clones and states built from a seeded state continue its stream on their own."""
    state = si_sim_state.clone()
    state.seed(42)
    clone = state.clone()
    md_state = MDState.from_state(
        state,
        momenta=torch.zeros_like(state.positions),
        energy=torch.zeros(state.n_systems, device=state.device),
        forces=torch.zeros_like(state.positions),
    )
    streams = state._rng_streams.clone()
    shape = state.positions.shape
    expected = clone.randn(shape)
    assert torch.equal(md_state.randn(shape), expected)
    # drawing from the copies left the source where it was
    assert torch.equal(state._rng_streams, streams)
    assert torch.equal(state.randn(shape), expected)


def _make_nhc(n_systems: int = 1, chain_length: int = 3) -> NoseHooverChain:
    return NoseHooverChain(
        positions=torch.zeros(n_systems, chain_length),
        momenta=torch.zeros(n_systems, chain_length),
        masses=torch.ones(n_systems, chain_length),
        tau=torch.ones(n_systems),
        degrees_of_freedom=torch.tensor([9.0] * n_systems),
    )


def _subclass_kwargs(state_cls: type[SimState]) -> dict[str, typing.Any]:
    """Minimal fields beyond SimState's for a 4-atom, 1-system state of state_cls."""
    n_atoms, history = 4, 5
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
        NVTNoseHooverState: md | {"chain": _make_nhc()},
        NPTNoseHooverState: md
        | {
            "stress": torch.zeros(1, 3, 3),
            "cell_momentum": torch.zeros(1, 1),
            "cell_mass": torch.ones(1),
            "thermostat": _make_nhc(),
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


def _signed(value: int) -> int:
    return (value + 2**63) % 2**64 - 2**63


@pytest.mark.parametrize(
    ("counter", "key", "expected"),
    [  # known-answer vectors of Random123's philox4x32-10
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF,) * 2,
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox_known_answers(
    counter: tuple[int, ...], key: tuple[int, int], expected: tuple[int, ...]
) -> None:
    """Philox4x32-10 on int64 tensors reproduces the reference outputs."""
    block = torch.tensor([_signed(counter[1] << 32 | counter[0])])
    words = _philox(
        block, counter[2], counter[3], torch.tensor([_signed(key[1] << 32 | key[0])])
    )
    assert tuple(int(word) for word in words) == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uniforms_stay_inside_unit_interval(dtype: torch.dtype) -> None:
    """The extreme words give uniforms strictly between 0 and 1."""
    words = torch.tensor([0, 0xFFFFFFFF])
    low, high = _uniform(words, words, dtype).tolist()
    assert 0 < low < high < 1
    assert torch.isfinite(torch.erfinv(2 * _uniform(words, words, dtype) - 1)).all()


def test_stream_draws_are_standard(ar_double_sim_state: SimState) -> None:
    """Normals have zero mean, unit variance and uncorrelated Box-Muller pairs, and
    uniforms fill (0, 1) evenly.
    """
    state = ar_double_sim_state.clone()
    state.seed(3)
    normals = _draw(state, (state.n_atoms, 4000))  # over 10^5 values
    pairs = normals.reshape(-1, 2).T
    # standard errors below 0.003 for the mean and correlation, 0.005 for the std
    assert abs(normals.mean().item()) < 0.015
    assert normals.std().item() == pytest.approx(1, abs=0.02)
    assert abs(torch.corrcoef(pairs)[0, 1].item()) < 0.015
    uniforms = _draw(state, (state.n_atoms, 4000), uniform=True)
    counts = torch.histc(uniforms, bins=10, min=0, max=1)
    assert ((counts / counts.mean() - 1).abs() < 0.05).all()


def test_streams_follow_systems(ar_double_sim_state: SimState) -> None:
    """Streams follow systems through splitting, concatenation, cloning and moves."""
    state = ar_double_sim_state.clone()
    for seeds in ([12, 12], [12, 12 + 2**64]):
        with pytest.raises(ValueError, match="distinct"):
            state.seed(seeds)
    state.seed([12, 23])
    first, second = state.split()
    single = first.clone()
    single.seed(12)
    assert torch.equal(single._rng_streams, first._rng_streams)
    shape = state.positions.shape
    noise = _draw(state.clone(), shape)
    reordered = torch.cat([noise[state.system_idx == 1], noise[state.system_idx == 0]])
    for candidate in (state.clone()[[1, 0]], ts.concatenate_states([second, first])):
        assert torch.equal(_draw(candidate, shape), reordered)
    # a draw from a split system moves only that system's copy of its stream
    before = state._rng_streams.clone()
    _draw(first, first.positions.shape)
    assert torch.equal(state._rng_streams, before)
    _draw(state, (2,), uniform=True, advance=torch.tensor([True, False], device=DEVICE))
    assert torch.equal(
        state._rng_streams[:, 1] - before[:, 1], torch.tensor([1, 0], device=DEVICE)
    )
    assert not torch.equal(_draw(state.clone(), shape), noise)
    children = _child_streams(state._rng_streams, 3)
    assert len(torch.unique(children[:, 0])) == 6
    assert torch.equal(children, _child_streams(state._rng_streams, 3))
    # copies of a system may be evaluated together but not draw the same noise
    with pytest.raises(ValueError, match="distinct random streams"):
        ts.concatenate_states([second, second])
    # the package's own copies get children of the streams, copy by copy
    copies = _copies(state, 3)
    assert copies.n_systems == 6
    assert torch.equal(
        copies._rng_streams.view(3, 2, 2).transpose(0, 1).reshape(-1, 2), children
    )
    assert torch.equal(copies.positions, state.positions.repeat(3, 1))
    assert not torch.equal(_copies(state, 1)._rng_streams, state._rng_streams)
    assert _copies(ar_double_sim_state, 2)._rng_streams is None
    with pytest.raises(ValueError, match="with and without _rng_streams"):
        ts.concatenate_states([ar_double_sim_state[0], second])
