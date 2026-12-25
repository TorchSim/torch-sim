import pytest
import torch
from ase import Atoms

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.state import get_attrs_for_scope
from torch_sim.units import BaseConstant, UnitConversion


def _make_state_with_extras() -> ts.SimState:
    """Build a 2-system, 4-atom state with both extras dicts populated."""
    return ts.SimState(
        positions=torch.randn(4, 3),
        masses=torch.ones(4),
        cell=torch.eye(3).repeat(2, 1, 1),
        pbc=True,
        atomic_numbers=torch.ones(4, dtype=torch.int),
        system_idx=torch.tensor([0, 0, 1, 1]),
        _system_extras={"charge": torch.tensor([1.0, 2.0])},
        _atom_extras={"tags": torch.tensor([10.0, 20.0, 30.0, 40.0])},
    )


def _two_atom_state(**kwargs: object) -> ts.SimState:
    """Build a single-system two-atom state, passing extras through kwargs."""
    return ts.SimState(
        positions=torch.zeros(2, 3),
        masses=torch.ones(2),
        cell=torch.eye(3).unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.tensor([1, 1], dtype=torch.int),
        **kwargs,  # ty: ignore[invalid-argument-type]
    )


class TestExtras:
    def test_system_extras_construction(self) -> None:
        """Extras can be passed at construction time."""
        field = torch.randn(1, 3)
        state = _two_atom_state(external_E_field=field)
        assert torch.equal(state.external_E_field, field)

    def test_atom_extras_construction(self) -> None:
        """Per-atom extras work at construction time."""
        tags = torch.tensor([1.0, 2.0])
        state = _two_atom_state(_atom_extras={"tags": tags})
        assert torch.equal(state.tags, tags)

    def test_getattr_missing_raises_attribute_error(
        self, cu_sim_state: ts.SimState
    ) -> None:
        with pytest.raises(AttributeError, match="nonexistent_key"):
            _ = cu_sim_state.nonexistent_key

    @pytest.mark.parametrize(
        ("extras", "error", "match"),
        [
            (
                {"_system_extras": {"bad": torch.randn(5, 3)}},
                ValueError,
                "leading dim must be n_systems",
            ),
            (
                {"_system_extras": {"bad": torch.tensor(1.0)}},  # 0-dim
                ValueError,
                r"leading dim must be n_systems=1, got shape \(\)",
            ),
            (
                {"_atom_extras": {"bad": torch.randn(999)}},
                ValueError,
                "leading dim must be n_atoms",
            ),
            (
                {"_system_extras": {"bad": "string"}},
                TypeError,
                r"must be a torch\.Tensor",
            ),
            (
                {"_system_extras": {"cell": torch.zeros(1, 3)}},
                ValueError,
                "shadows an existing attribute",
            ),
            (
                {"_atom_extras": {"positions": torch.randn(2, 3)}},
                ValueError,
                "shadows an existing attribute",
            ),
        ],
    )
    def test_construction_rejects_invalid_extras(
        self, extras: dict[str, dict[str, object]], error: type[Exception], match: str
    ) -> None:
        """Wrongly shaped, non-tensor or shadowing extras are rejected."""
        with pytest.raises(error, match=match):
            _two_atom_state(**extras)

    def test_store_model_extras_canonical_keys_not_stored(
        self, si_double_sim_state: ts.SimState
    ) -> None:
        """Canonical keys (energy, forces, stress) must not land in extras."""
        state = si_double_sim_state.clone()
        state.store_model_extras(
            {
                "energy": torch.randn(state.n_systems),
                "forces": torch.randn(state.n_atoms, 3),
                "stress": torch.randn(state.n_systems, 3, 3),
            }
        )
        for key in ("energy", "forces", "stress"):
            assert not state.has_extras(key)

    def test_store_model_extras_per_system(
        self, si_double_sim_state: ts.SimState
    ) -> None:
        """Tensors with leading dim == n_systems go into system_extras."""
        state = si_double_sim_state.clone()
        dipole = torch.randn(state.n_systems, 3)
        state.atom_extras["dipole"] = torch.zeros(state.n_atoms, 3)
        state.store_model_extras(
            {"energy": torch.randn(state.n_systems), "dipole": dipole}
        )
        assert torch.equal(state.dipole, dipole)
        assert "dipole" not in state.atom_extras
        assert state.model_outputs["dipole"] is dipole

    def test_store_model_extras_per_atom(self, si_double_sim_state: ts.SimState) -> None:
        """Tensors with leading dim == n_atoms go into atom_extras."""
        state = si_double_sim_state.clone()
        charges = torch.randn(state.n_atoms)
        density = torch.randn(state.n_atoms, 8)
        state.system_extras["charges"] = torch.zeros(state.n_systems)
        state.store_model_extras(
            {
                "energy": torch.randn(state.n_systems),
                "charges": charges,
                "density_coefficients": density,
            }
        )
        assert torch.equal(state.charges, charges)
        assert "charges" not in state.system_extras
        assert state.model_outputs["charges"] is charges
        assert state.density_coefficients.shape == (state.n_atoms, 8)

    def test_store_model_extras_skips_scalars(
        self, si_double_sim_state: ts.SimState
    ) -> None:
        """0-d tensors and non-Tensor values are silently ignored."""
        state = si_double_sim_state.clone()
        state.store_model_extras(
            {  # ty: ignore[invalid-argument-type]  # non-Tensor value on purpose
                "scalar": torch.tensor(2.5),
                "string": "not a tensor",
            }
        )
        assert not state.has_extras("scalar")
        assert not state.has_extras("string")


class TestExtrasStateOps:
    """Tests for extras propagation through clone/split/concat/filter/to."""

    def test_clone_preserves_extras(self) -> None:
        state = _make_state_with_extras()
        cloned = state.clone()
        assert torch.equal(cloned.charge, state.charge)
        assert torch.equal(cloned.tags, state.tags)
        assert cloned.system_extras is not state.system_extras
        assert cloned.atom_extras is not state.atom_extras
        assert cloned.charge.data_ptr() != state.charge.data_ptr()

    def test_split_preserves_extras(self) -> None:
        state = _make_state_with_extras()
        splits = state.split()
        assert len(splits) == 2
        assert splits[0].charge.item() == 1.0
        assert splits[1].charge.item() == 2.0
        assert torch.equal(splits[0].tags, torch.tensor([10.0, 20.0]))
        assert torch.equal(splits[1].tags, torch.tensor([30.0, 40.0]))

    def test_concatenate_merges_extras(self) -> None:
        s1 = _make_state_with_extras()
        splits = s1.split()
        merged = ts.concatenate_states(splits)
        assert torch.equal(merged.charge, s1.charge)
        assert torch.equal(merged.tags, s1.tags)

    def test_concatenate_one_atom_systems(self) -> None:
        """One-atom systems can't tell the scopes apart, so other states decide."""
        larger, atom = (
            ts.io.atoms_to_state(
                Atoms(f"Ar{n_atoms}", cell=[9] * 3), torch.device("cpu"), torch.float64
            )
            for n_atoms in (2, 1)
        )
        for state, value in ((larger, 1.0), (atom, 2.0)):
            state.store_model_extras({"spread": torch.tensor([value])})
        assert larger.system_extras.keys() == atom.atom_extras.keys() == {"spread"}
        for states in ([larger, atom], [atom, larger]):
            merged = ts.concatenate_states(states)
            assert merged.system_extras["spread"].tolist() == [
                state.spread.item() for state in states
            ]
            assert not merged.atom_extras
        # unless a state has the key in both
        for state in (larger, atom):
            state._system_extras["spread"] = torch.ones(1)
            state._atom_extras["spread"] = torch.zeros(state.n_atoms)
        merged = ts.concatenate_states([atom, larger])
        assert merged.system_extras["spread"].tolist() == [1, 1]
        assert merged.atom_extras["spread"].tolist() == [0, 0, 0]

    @pytest.mark.parametrize(
        ("index", "charge", "tags"),
        [
            (0, [1.0], [10.0, 20.0]),
            (1, [2.0], [30.0, 40.0]),
            ([1, 0], [2.0, 1.0], [30.0, 40.0, 10.0, 20.0]),  # reordered systems
        ],
    )
    def test_filter_by_index_preserves_extras(
        self, index: int | list[int], charge: list[float], tags: list[float]
    ) -> None:
        """Indexing and popping reorder extras along with their systems and atoms."""
        state = _make_state_with_extras()
        sliced = state[index]
        assert sliced.charge.tolist() == charge
        assert sliced.tags.tolist() == tags
        popped = state.pop(index)
        assert [p.charge.item() for p in popped] == charge
        assert [tag for p in popped for tag in p.tags.tolist()] == tags

    def test_to_dtype_converts_extras(self) -> None:
        state = _make_state_with_extras()
        converted = state.to(dtype=torch.float64)
        assert converted.charge.dtype == torch.float64
        assert converted.tags.dtype == torch.float64

    def test_to_dtype_preserves_int_extras(self) -> None:
        state = _two_atom_state(
            _atom_extras={"int_tags": torch.tensor([1, 2], dtype=torch.int)}
        )
        converted = state.to(dtype=torch.float64)
        assert converted._atom_extras["int_tags"].dtype == torch.int


class TestExtrasSetattr:
    """Tests for __setattr__ routing writes into extras dicts."""

    @pytest.mark.parametrize(
        ("key", "new_val"),
        [("charge", torch.tensor([99.0, 100.0])), ("tags", torch.tensor([5.0, 6, 7, 8]))],
    )
    def test_write_existing_extra(self, key: str, new_val: torch.Tensor) -> None:
        """Assigning to a per-system or per-atom extra replaces its value."""
        state = _make_state_with_extras()
        setattr(state, key, new_val)
        assert torch.equal(getattr(state, key), new_val)

    def test_delete_extra_by_setting_none(self) -> None:
        state = _make_state_with_extras()
        state.charge = None
        assert not state.has_extras("charge")

    def test_unknown_attribute_raises(self) -> None:
        """A name that copies of the state would lose is rejected, not set."""
        state = _make_state_with_extras()
        spin = torch.tensor([1.0, 2.0])
        for name in ("spin", "clone"):  # nor can a tensor replace a method
            with pytest.raises(AttributeError, match=rf"system_extras\['{name}'\] = "):
                setattr(state, name, spin)
        state.system_extras["spin"] = spin
        assert torch.equal(state[1].spin, spin[1:])
        state._note = "private names stay free"
        state.row_vector_cell = 2 * state.row_vector_cell  # as do properties

    def test_write_core_attr_unaffected(self) -> None:
        state = _make_state_with_extras()
        new_pos = torch.randn(4, 3)
        state.positions = new_pos
        assert torch.equal(state.positions, new_pos)


class TestExtrasInitRouting:
    """Tests for _wrap_init_for_extras auto-routing of unknown kwargs."""

    def test_atom_sized_kwarg_routes_to_atom_extras(self) -> None:
        n_atoms = 3
        charges = torch.randn(n_atoms)
        state = ts.SimState(
            positions=torch.zeros(n_atoms, 3),
            masses=torch.ones(n_atoms),
            cell=torch.eye(3).unsqueeze(0),
            pbc=True,
            atomic_numbers=torch.ones(n_atoms, dtype=torch.int),
            partial_charges=charges,
        )
        assert state.has_extras("partial_charges")
        assert torch.equal(state.partial_charges, charges)

    def test_none_kwarg_skipped(self) -> None:
        state = _two_atom_state(extra_key=None)
        assert not state.has_extras("extra_key")


class TestExtrasFromState:
    """Tests for from_state routing of unknown additional_attrs."""

    def test_atom_tensor_routes_to_atom_extras(self, si_sim_state: ts.SimState) -> None:
        charges = torch.randn(si_sim_state.n_atoms, device=DEVICE)
        new_state = ts.SimState.from_state(si_sim_state, partial_charges=charges)
        assert "partial_charges" in new_state.atom_extras
        assert torch.equal(new_state.partial_charges, charges)

    def test_system_tensor_routes_to_system_extras(
        self, si_sim_state: ts.SimState
    ) -> None:
        dipole = torch.randn(si_sim_state.n_systems, 3, device=DEVICE)
        new_state = ts.SimState.from_state(si_sim_state, dipole=dipole)
        assert "dipole" in new_state._system_extras
        assert torch.equal(new_state.dipole, dipole)

    def test_invalid_leading_dim_raises(self, si_sim_state: ts.SimState) -> None:
        bad = torch.randn(999, 3)
        with pytest.raises(ValueError, match="invalid leading dimension"):
            ts.SimState.from_state(si_sim_state, bad_tensor=bad)

    def test_source_extras_preserved(self) -> None:
        state = _make_state_with_extras()
        new_state = ts.SimState.from_state(state)
        assert torch.equal(new_state.charge, state.charge)
        assert torch.equal(new_state.tags, state.tags)


class TestExtrasScope:
    """Test that get_attrs_for_scope yields extras."""

    def test_extras_follow_their_scope(self) -> None:
        state = _make_state_with_extras()
        per_system = dict(get_attrs_for_scope(state, "per-system"))
        per_atom = dict(get_attrs_for_scope(state, "per-atom"))
        global_attrs = dict(get_attrs_for_scope(state, "global"))
        assert torch.equal(per_system["charge"], state.charge)
        assert torch.equal(per_atom["tags"], state.tags)
        assert "charge" not in global_attrs
        assert "tags" not in global_attrs


class TestExtrasProperties:
    """Direct tests for system_extras/atom_extras properties and has_extras."""

    def test_extras_properties_and_has_extras(self) -> None:
        state = _make_state_with_extras()
        assert isinstance(state.system_extras, dict)
        assert isinstance(state.atom_extras, dict)
        assert state.system_extras is state._system_extras
        assert state.atom_extras is state._atom_extras
        assert "charge" in state.system_extras
        assert "tags" in state.atom_extras
        assert state.has_extras("charge")
        assert state.has_extras("tags")
        assert not state.has_extras("nonexistent")


class TestUnitsEnum:
    """Smoke tests for BaseConstant/UnitConversion float-enum arithmetic."""

    def test_base_constant_arithmetic(self) -> None:
        assert float(BaseConstant.e) == pytest.approx(1.6021766208e-19)
        assert float(BaseConstant.e) * 2 == pytest.approx(2 * 1.6021766208e-19)
        assert isinstance(BaseConstant.e, float)

    def test_unit_conversion_arithmetic(self) -> None:
        assert UnitConversion.Ang_to_met * 1e10 == pytest.approx(1.0)
        gpa = UnitConversion.eV_per_Ang3_to_GPa
        assert isinstance(gpa, float)
        assert gpa > 100  # ~160.2
        assert isinstance(gpa + 0.0, float)
