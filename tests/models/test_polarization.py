"""Tests for the polarization electric-field correction model."""

import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.models.interface import (
    ModelInterface,
    SerialSumModel,
    validate_model_outputs,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.polarization import UniformPolarizationModel


class DummyPolarResponseModel(ModelInterface):
    def __init__(
        self,
        *,
        include_born_effective_charges: bool = True,
        include_polarizability: bool = True,
        include_total_polarization: bool = True,
    ) -> None:
        super().__init__()
        self.include_born_effective_charges = include_born_effective_charges
        self.include_polarizability = include_polarizability
        self.include_total_polarization = include_total_polarization
        self._device = DEVICE
        self._dtype = DTYPE
        self._compute_forces = True
        self._compute_stress = True

    def forward(self, state: ts.SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        del kwargs
        energy = torch.arange(
            1, state.n_systems + 1, device=state.device, dtype=state.dtype
        )
        forces = (
            torch.arange(state.n_atoms * 3, device=state.device, dtype=state.dtype)
            .reshape(state.n_atoms, 3)
            .div(10.0)
        )
        stress = (
            torch.arange(state.n_systems * 9, device=state.device, dtype=state.dtype)
            .reshape(state.n_systems, 3, 3)
            .div(100.0)
        )
        polarization = (
            torch.arange(state.n_systems * 3, device=state.device, dtype=state.dtype)
            .reshape(state.n_systems, 3)
            .add(0.5)
        )
        output: dict[str, torch.Tensor] = {
            "energy": energy,
            "forces": forces,
            "stress": stress,
        }
        if self.include_total_polarization:
            output["total_polarization"] = polarization
        if self.include_polarizability:
            diag = torch.tensor([1.0, 2.0, 3.0], device=state.device, dtype=state.dtype)
            output["polarizability"] = torch.diag_embed(diag.repeat(state.n_systems, 1))
            output["polarizability"][:, 0, 2] = 0.3  # asymmetric to pin index order
        if self.include_born_effective_charges:
            born_effective_charges = torch.zeros(
                state.n_atoms, 3, 3, device=state.device, dtype=state.dtype
            )
            born_effective_charges[:, 0, 0] = 1.0
            born_effective_charges[:, 1, 1] = 2.0
            born_effective_charges[:, 2, 2] = 3.0
            born_effective_charges[:, 0, 1] = 0.5  # asymmetric to pin index order
            output["born_effective_charges"] = born_effective_charges
        return output


def _with_correction(base_model: ModelInterface) -> SerialSumModel:
    """Chain the base model with a UniformPolarizationModel correction."""
    return SerialSumModel(
        base_model, UniformPolarizationModel(device=DEVICE, dtype=DTYPE)
    )


def test_polarization_model_requires_external_e_field(
    si_double_sim_state: ts.SimState,
) -> None:
    """A missing external_E_field raises."""
    with pytest.raises(ValueError, match="external_E_field"):
        _with_correction(DummyPolarResponseModel())(si_double_sim_state)


def test_polarization_model_applies_linear_response_corrections(
    si_double_sim_state: ts.SimState,
) -> None:
    """Field corrections are added to the base outputs, also on a serialized state."""
    base_model = DummyPolarResponseModel()
    field = torch.tensor(
        [[0.2, -0.1, 0.05], [-0.3, 0.4, 0.1]],
        device=DEVICE,
        dtype=DTYPE,
    )
    state = ts.SimState.from_state(si_double_sim_state, external_E_field=field)

    base_output = base_model(state)
    combined_output = _with_correction(base_model)(state)
    # total polarization is P0 plus alpha times E
    expected_polarization = base_output["total_polarization"] + (
        base_output["polarizability"] @ field[:, :, None]
    ).squeeze(-1)
    expected_energy = base_output["energy"] - torch.einsum(
        "si,si->s", field, base_output["total_polarization"]
    )
    expected_energy = expected_energy - 0.5 * torch.einsum(
        "si,sij,sj->s", field, base_output["polarizability"], field
    )
    # force is E times Z*, indexed [field direction, displacement direction] per atom
    expected_forces = base_output["forces"] + (
        field[state.system_idx][:, None, :] @ base_output["born_effective_charges"]
    ).squeeze(1)

    torch.testing.assert_close(combined_output["energy"], expected_energy)
    torch.testing.assert_close(combined_output["forces"], expected_forces)
    torch.testing.assert_close(
        combined_output["total_polarization"], expected_polarization
    )
    torch.testing.assert_close(combined_output["stress"], base_output["stress"])

    # The correction alone returns the total polarization from serialized extras
    serialized_state = state.clone()
    serialized_state.store_model_extras(base_output)
    correction_output = UniformPolarizationModel(device=DEVICE, dtype=DTYPE)(
        serialized_state
    )
    torch.testing.assert_close(
        correction_output["total_polarization"], expected_polarization
    )

    # outputs keep the graph only with retain_graph, and compute_forces=False drops
    # the force correction
    serialized_state._system_extras["total_polarization"].requires_grad_()
    for retain_graph in (False, True):
        output = UniformPolarizationModel(
            device=DEVICE, dtype=DTYPE, retain_graph=retain_graph, compute_forces=False
        )(serialized_state)
        assert "forces" not in output
        assert output["energy"].requires_grad is retain_graph
        assert output["total_polarization"].requires_grad is retain_graph


@pytest.mark.parametrize(
    "missing", ["born_effective_charges", "total_polarization", "polarizability"]
)
def test_polarization_model_requires_response_extras(
    si_double_sim_state: ts.SimState, missing: str
) -> None:
    """A non-zero field without a required response extra raises."""
    base_model = DummyPolarResponseModel(**{f"include_{missing}": False})
    state = ts.SimState.from_state(
        si_double_sim_state,
        external_E_field=torch.ones(
            si_double_sim_state.n_systems, 3, device=DEVICE, dtype=DTYPE
        ),
    )

    with pytest.raises(ValueError, match=missing):
        _with_correction(base_model)(state)


def test_polarization_model_rejects_non_uniform_field_shape(
    si_double_sim_state: ts.SimState,
) -> None:
    """A per-atom shaped external_E_field raises."""
    state = ts.SimState.from_state(
        si_double_sim_state,
        external_E_field=torch.zeros(
            si_double_sim_state.n_systems, 3, device=DEVICE, dtype=DTYPE
        ),
    )
    state._system_extras["external_E_field"] = torch.zeros(
        state.n_atoms, 3, device=DEVICE, dtype=DTYPE
    )
    model = UniformPolarizationModel(device=DEVICE, dtype=DTYPE)

    with pytest.raises(ValueError, match="shape \\(n_systems, 3\\)"):
        model(state)


@pytest.mark.parametrize("retain_graph", [False, True])
def test_validate_model_outputs_keeps_retain_graph(*, retain_graph: bool) -> None:
    """validate_model_outputs passes on property- and attribute-based retain_graph
    models and leaves the flag as it found it."""

    def add_field(state: ts.SimState) -> ts.SimState:
        field = state.positions.new_zeros(state.n_systems, 3)
        state._system_extras["external_E_field"] = field
        return state

    polarization = UniformPolarizationModel(dtype=DTYPE, device=DEVICE)
    validate_model_outputs(
        polarization, DEVICE, DTYPE, check_detached=True, state_modifier=add_field
    )
    assert polarization.retain_graph is False

    lj_model = LennardJonesModel(dtype=DTYPE, retain_graph=retain_graph, device=DEVICE)
    validate_model_outputs(lj_model, DEVICE, DTYPE, check_detached=True)
    assert lj_model.retain_graph is retain_graph
