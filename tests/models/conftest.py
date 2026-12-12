"""Pytest fixtures and test factories for model testing."""

from __future__ import annotations

import typing

import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.testing import SIMSTATE_GENERATORS, assert_model_calculator_consistency


if typing.TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch_sim.models.interface import ModelInterface
    from torch_sim.state import SimState


def dummy_z(n_pairs: int) -> torch.Tensor:
    """Atomic numbers for pair-function tests that ignore species."""
    return torch.ones(n_pairs, dtype=torch.long)


def finite_strain_stress(
    model: ModelInterface, state: SimState, step: float = 1e-3
) -> torch.Tensor:
    """Central-difference stress dE/dstrain / V of a single-system state."""
    row_cell = state.row_vector_cell[0]
    frac_positions = torch.linalg.solve(row_cell.mT, state.positions.mT).mT
    identity = torch.eye(3, dtype=state.dtype, device=state.device)

    def strained_energy(strain: torch.Tensor) -> torch.Tensor:
        strained_row_cell = row_cell @ (identity + strain)
        strained_state = ts.SimState(
            positions=frac_positions @ strained_row_cell,
            masses=state.masses,
            cell=strained_row_cell.mT.unsqueeze(0),
            pbc=state.pbc,
            atomic_numbers=state.atomic_numbers,
            system_idx=state.system_idx,
        )
        strained_state._atom_extras.update(state._atom_extras)
        return model(strained_state)["energy"][0]

    stress = torch.zeros((3, 3), dtype=state.dtype, device=state.device)
    for idx_i in range(3):
        for idx_j in range(idx_i, 3):
            # symmetric strain: step on the diagonal, step / 2 on each off-diagonal
            strain = torch.zeros_like(stress)
            strain[idx_i, idx_j] += 0.5 * step
            strain[idx_j, idx_i] += 0.5 * step
            energy_diff = strained_energy(strain) - strained_energy(-strain)
            stress[idx_i, idx_j] = stress[idx_j, idx_i] = energy_diff / (
                2 * step * state.volume[0]
            )
    return stress


def finite_difference_forces(
    model: ModelInterface, state: SimState, step: float = 1e-4
) -> torch.Tensor:
    """Central-difference forces -dE/dr of a single-system state."""
    forces = torch.zeros_like(state.positions)
    coords = torch.cartesian_prod(torch.arange(state.n_atoms), torch.arange(3))
    for atom_idx, axis in coords.tolist():
        shift = torch.zeros_like(forces)
        shift[atom_idx, axis] = step
        energy_plus, energy_minus = (
            model(ts.SimState.from_state(state, positions=state.positions + shifted))
            for shifted in (shift, -shift)
        )
        energy_diff = energy_minus["energy"][0] - energy_plus["energy"][0]
        forces[atom_idx, axis] = energy_diff / (2 * step)
    return forces


def make_model_calculator_consistency_test(
    test_name: str,
    model_fixture_name: str,
    calculator_fixture_name: str,
    sim_state_names: tuple[str, ...],
    device: torch.device = DEVICE,
    dtype: torch.dtype = DTYPE,
    energy_rtol: float = 1e-5,
    energy_atol: float = 1e-5,
    force_rtol: float = 1e-5,
    force_atol: float = 1e-5,
    stress_rtol: float = 1e-5,
    stress_atol: float = 1e-5,
) -> Callable[..., None]:
    """Factory function to create model-calculator consistency tests.

    Args:
        test_name: Name of the test (used in the function name)
        model_fixture_name: Name of the model fixture
        calculator_fixture_name: Name of the calculator fixture
        sim_state_names: sim_state fixture names to test
        device: Device to run tests on
        dtype: Data type to use for tests
        energy_rtol: Relative tolerance for energy comparisons
        energy_atol: Absolute tolerance for energy comparisons
        force_rtol: Relative tolerance for force comparisons
        force_atol: Absolute tolerance for force comparisons
        stress_rtol: Relative tolerance for stress comparisons
        stress_atol: Absolute tolerance for stress comparisons

    Returns:
        A pytest test function that can be assigned to a module-level variable
    """

    @pytest.mark.parametrize("sim_state_name", sim_state_names)
    def _model_calculator_consistency_test(
        sim_state_name: str, request: pytest.FixtureRequest
    ) -> None:
        """Test consistency between model and calculator implementations."""
        model = request.getfixturevalue(model_fixture_name)
        calculator = request.getfixturevalue(calculator_fixture_name)

        # Generate sim_state from the generator
        generator = SIMSTATE_GENERATORS[sim_state_name]
        sim_state = generator(device, dtype)

        assert_model_calculator_consistency(
            model=model,
            calculator=calculator,
            sim_state=sim_state,
            energy_rtol=energy_rtol,
            energy_atol=energy_atol,
            force_rtol=force_rtol,
            force_atol=force_atol,
            stress_rtol=stress_rtol,
            stress_atol=stress_atol,
        )

    _model_calculator_consistency_test.__name__ = f"test_{test_name}_consistency"
    return _model_calculator_consistency_test


def make_validate_model_outputs_test(
    model_fixture_name: str,
    device: torch.device = DEVICE,
    dtype: torch.dtype = DTYPE,
    *,
    check_detached: bool = True,
    state_modifiers: Sequence[Callable[[SimState], SimState]] = (),
) -> Callable[..., None]:
    """Factory function to create model output validation tests.

    Runs ``validate_model_outputs`` once per entry in *state_modifiers*, or once
    on the unmodified states if there are none.

    Args:
        model_fixture_name: Name of the model fixture to validate
        device: Device to run validation on
        dtype: Data type to use for validation
        check_detached: Whether to assert output tensors are detached from the
            autograd graph (skipped for models with ``retain_graph=True``).
        state_modifiers: Each callable receives a ``SimState`` and returns a
            (possibly new) ``SimState``.  The full validation suite is run
            once per modifier so that different input edge-cases are
            exercised independently.
    """
    from torch_sim.models.interface import validate_model_outputs

    def test_model_output_validation(request: pytest.FixtureRequest) -> None:
        """Test that a model implementation follows the ModelInterface contract."""
        model: ModelInterface = request.getfixturevalue(model_fixture_name)
        modifiers = state_modifiers or [None]
        for modifier in modifiers:
            validate_model_outputs(
                model,
                device,
                dtype,
                check_detached=check_detached,
                state_modifier=modifier,
            )

    test_model_output_validation.__name__ = f"test_{model_fixture_name}_output_validation"
    return test_model_output_validation
