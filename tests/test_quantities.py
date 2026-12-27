"""Tests for quantities module functions."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from numpy.testing import assert_allclose
from torch import Tensor

from tests.conftest import DEVICE, DTYPE
from torch_sim.quantities import (
    calc_heat_flux,
    calc_instantaneous_pressure_tensor,
    calc_kinetic_energy,
    calc_kT,
    calc_pressure,
    calc_temperature,
    cell_volume,
)
from torch_sim.units import MetalUnits


_FLUX_VELOCITIES = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
_FLUX_STRESS = torch.cat(
    [torch.diag(torch.tensor([1.0, 2.0, 3.0])), torch.zeros(3, 3)], 1
)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, torch.zeros(3), id="total_flux_cancels"),
        pytest.param(
            {"is_virial_only": True}, -torch.tensor([1.0, 4.0, 9.0]), id="virial_only"
        ),
        pytest.param(
            {"system_idx": torch.tensor([0, 0, 1])},
            torch.zeros(2, 3),
            id="batched_cancels",
        ),
        # distinct components: the convective flux minus the full per-atom stress matrix
        # times v, with rows (1 4 5), (4 2 6), (5 6 3) in Voigt and (1 4 5), (7 2 6),
        # (8 9 3) in centroid form
        *(
            pytest.param(
                {
                    "velocities": torch.tensor([[1.0, 10.0, 100.0]]),
                    "energies": torch.ones(1),
                    "stresses": torch.arange(1.0, n_components + 1).unsqueeze(0),
                    "masses": torch.ones(1),
                    "is_centroid_stress": n_components == 9,
                    **extra,
                },
                torch.tensor(flux),
                id=test_id,
            )
            for n_components, extra, flux, test_id in (
                (6, {}, [-540.0, -614.0, -265.0], "voigt_off_diagonal"),
                (  # float32 stresses with float64 velocities promote
                    6,
                    {
                        "velocities": torch.tensor(
                            [[1.0, 10.0, 100.0]], dtype=torch.float64
                        )
                    },
                    [-540.0, -614.0, -265.0],
                    "voigt_mixed_dtype",
                ),
                (9, {}, [-540.0, -617.0, -298.0], "centroid_off_diagonal"),
                (
                    9,
                    {"is_virial_only": True, "system_idx": torch.tensor([0])},
                    [[-541.0, -627.0, -398.0]],
                    "centroid_virial_batched",
                ),
            )
        ),
        pytest.param(
            {
                "momenta": torch.tensor([[1.0, 0.0, 0.0]]),
                "velocities": None,
                "masses": torch.tensor([2.0]),
                "energies": torch.ones(1),
                "stresses": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            },
            torch.zeros(3),
            id="momenta_input_cancels",
        ),
    ],
)
def test_calc_heat_flux(
    kwargs: dict[str, Tensor | bool | None], expected: Tensor
) -> None:
    """Heat flux of systems where convective and virial parts cancel, or virial only."""
    inputs: dict[str, Any] = {
        "momenta": None,
        "masses": torch.ones(3),
        "velocities": _FLUX_VELOCITIES,
        "energies": torch.tensor([1.0, 2.0, 3.0]),
        "stresses": _FLUX_STRESS,
    } | kwargs
    inputs = {
        key: val.to(DEVICE) if isinstance(val, Tensor) else val
        for key, val in inputs.items()
    }
    flux = calc_heat_flux(**inputs)
    assert_allclose(flux.detach().cpu().numpy(), expected.numpy())


@pytest.fixture
def single_system_data() -> dict[str, Tensor]:
    """Two atoms with known kinetic energy and kT."""
    masses = torch.tensor([1.0, 2.0], device=DEVICE, dtype=DTYPE)
    velocities = torch.tensor(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], device=DEVICE, dtype=DTYPE
    )
    momenta = velocities * masses.unsqueeze(-1)
    return {
        "masses": masses,
        "velocities": velocities,
        "momenta": momenta,
        "ke": torch.tensor(13.5, device=DEVICE, dtype=DTYPE),
        "kt": torch.tensor(4.5, device=DEVICE, dtype=DTYPE),
    }


@pytest.fixture
def batched_system_data() -> dict[str, Tensor]:
    """Two systems of two atoms with known kinetic energies and kT."""
    masses = torch.tensor([1.0, 1.0, 2.0, 2.0], device=DEVICE, dtype=DTYPE)
    velocities = torch.tensor(
        [[1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2]], device=DEVICE, dtype=DTYPE
    )
    momenta = velocities * masses.unsqueeze(-1)
    system_idx = torch.tensor([0, 0, 1, 1], device=DEVICE)
    return {
        "masses": masses,
        "velocities": velocities,
        "momenta": momenta,
        "system_idx": system_idx,
        "ke": torch.tensor([3.0, 24.0], device=DEVICE, dtype=DTYPE),
        "kt": torch.tensor([1.0, 8.0], device=DEVICE, dtype=DTYPE),
    }


@pytest.mark.parametrize("input_name", ["velocities", "momenta"])
@pytest.mark.parametrize(
    ("calc_fn", "expected_key", "unit"),
    [
        (calc_kinetic_energy, "ke", 1.0),
        (calc_kT, "kt", 1.0),
        (calc_temperature, "kt", MetalUnits.temperature),  # kT in Kelvin
    ],
)
@pytest.mark.parametrize("data_name", ["single_system_data", "batched_system_data"])
def test_kinetic_quantities(
    data_name: str,
    calc_fn: Callable[..., Tensor],
    expected_key: str,
    unit: float,
    input_name: str,
    request: pytest.FixtureRequest,
) -> None:
    """Kinetic energy, kT and temperature match known values from v or p."""
    data = request.getfixturevalue(data_name)
    kwargs = {"system_idx": data["system_idx"]} if "system_idx" in data else {}
    result = calc_fn(masses=data["masses"], **{input_name: data[input_name]}, **kwargs)
    assert torch.allclose(result, data[expected_key] / unit)


def test_per_system_options(batched_system_data: dict[str, Tensor]) -> None:
    """n_systems pads empty systems with zeros and dof_per_system sets the divisor."""
    kwargs: dict[str, Any] = {
        "masses": batched_system_data["masses"],
        "momenta": batched_system_data["momenta"],
        "system_idx": batched_system_data["system_idx"],
    }
    ke_three_systems = calc_kinetic_energy(**kwargs, n_systems=3)
    expected = torch.tensor([3.0, 24.0, 0.0], device=DEVICE, dtype=DTYPE)
    assert torch.allclose(ke_three_systems, expected)

    # A scalar dof_per_system broadcasts over the systems (default is 6 here)
    kt_scalar_dof = calc_kT(**kwargs, dof_per_system=torch.tensor(4, device=DEVICE))
    assert torch.allclose(kt_scalar_dof, batched_system_data["kt"] * 6 / 4)

    # n_systems with an empty third system: kT = 2 * [3, 24, 0] / [4, 12, 1]
    kt_given_dof = calc_kT(
        **kwargs, dof_per_system=torch.tensor([4, 12, 1], device=DEVICE), n_systems=3
    )
    expected = torch.tensor([1.5, 4.0, 0.0], device=DEVICE, dtype=DTYPE)
    assert torch.allclose(kt_given_dof, expected)


@pytest.mark.parametrize("calc_fn", [calc_kinetic_energy, calc_kT])
def test_per_system_sums_with_unsorted_system_idx(calc_fn: Callable[..., Tensor]) -> None:
    """Per-system reductions must not assume atoms are grouped by system."""
    torch.manual_seed(0)
    system_idx = torch.tensor([1, 0, 1, 2, 0, 2, 1], device=DEVICE)
    masses = torch.rand(7, device=DEVICE, dtype=DTYPE) + 0.5
    velocities = torch.randn(7, 3, device=DEVICE, dtype=DTYPE)

    result = calc_fn(masses=masses, velocities=velocities, system_idx=system_idx)
    expected = torch.stack(
        [
            calc_fn(masses=masses[mask], velocities=velocities[mask])
            for mask in (system_idx == sys_id for sys_id in range(3))
        ]
    )
    assert torch.allclose(result, expected)


@pytest.mark.parametrize("calc_fn", [calc_kinetic_energy, calc_kT])
def test_kinetic_quantities_need_momenta_xor_velocities(
    calc_fn: Callable[..., Tensor], single_system_data: dict[str, Tensor]
) -> None:
    """Passing both or neither of momenta and velocities raises."""
    masses = single_system_data["masses"]
    match = "Must pass either one of momenta or velocities"
    with pytest.raises(ValueError, match=match):
        calc_fn(
            masses=masses,
            momenta=single_system_data["momenta"],
            velocities=single_system_data["velocities"],
        )
    with pytest.raises(ValueError, match=match):
        calc_fn(masses=masses)


def test_cell_volume_handedness_invariant() -> None:
    """Volume is positive and identical for left- and right-handed cells."""
    cell = torch.tensor([[[2.0, 0, 0], [0, 3.0, 0], [0, 0, 4.0]]] * 2)
    cell[1, 2] *= -1  # flip handedness of the second cell
    volumes = cell_volume(cell)
    torch.testing.assert_close(volumes, torch.full((2,), 24.0))
    assert cell_volume(cell[0]).shape == ()


def test_calc_pressure_zero_volume() -> None:
    """Zero-volume systems get no kinetic term; periodic systems keep theirs."""
    stress = torch.diag_embed(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    kinetic_energy = torch.tensor([6.0, 6.0])
    volume = torch.tensor([2.0, 0.0], requires_grad=True)
    pressure = calc_pressure(stress, kinetic_energy, volume)
    # periodic: (2 * 6 / 2 - 6) / 3 = 0; zero volume: -15 / 3 = -5
    torch.testing.assert_close(pressure, torch.tensor([0.0, -5.0]))
    # dP/dV = -2 K / (3 V^2) for the periodic system, zero for the zero-volume one
    (grad,) = torch.autograd.grad(pressure.sum(), volume)
    torch.testing.assert_close(grad, torch.tensor([-1.0, 0.0]))


def test_instantaneous_pressure_tensor_zero_volume() -> None:
    """Zero-volume systems get no kinetic term in the NPT pressure tensor."""
    momenta = torch.tensor([[1.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    stress = torch.diag_embed(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    pressure = calc_instantaneous_pressure_tensor(
        momenta=momenta,
        masses=torch.tensor([2.0, 1.0]),
        system_idx=torch.tensor([0, 1]),
        stress=stress,
        volume=torch.tensor([2.0, 0.0]),
    )
    # periodic: p p^T / (m V) - stress, off-diagonal too; zero volume: -stress
    expected = -stress
    expected[0] += torch.tensor([[0.25, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(pressure, expected)
