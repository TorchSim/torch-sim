"""Tests for the D3DispersionModel wrapper."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, TypedDict

import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, assert_same, make_left_handed
from tests.models.conftest import finite_difference_forces, finite_strain_stress
from torch_sim.models.interface import validate_model_outputs
from torch_sim.neighbors import torchsim_nl


if TYPE_CHECKING:
    from collections.abc import Callable


try:
    from torch_sim.models.dispersion import D3DispersionModel, D3Parameters
except (ImportError, OSError, RuntimeError) as exc:
    pytest.skip(f"nvalchemiops not installed: {exc}", allow_module_level=True)

NeighborList = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _make_d3_params(device: torch.device = DEVICE) -> D3Parameters:
    """Build minimal D3 reference parameters for testing (elements up to Fe=26)."""
    max_z = 26
    mesh = 5
    return D3Parameters(
        rcov=torch.rand(max_z + 1, device=device),
        r4r2=torch.rand(max_z + 1, device=device),
        c6ab=torch.rand(max_z + 1, max_z + 1, mesh, mesh, device=device),
        cn_ref=torch.rand(max_z + 1, max_z + 1, mesh, mesh, device=device),
    )


class BJParams(TypedDict):
    """BJ damping parameters of D3DispersionModel."""

    a1: float
    a2: float
    s8: float
    s6: float


# BJ damping parameters from
# https://github.com/dftd3/simple-dftd3/blob/main/assets/parameters.toml
PBE_BJ = BJParams(a1=0.4289, s8=0.7875, a2=4.4407, s6=1.0)
R2SCAN_BJ = BJParams(a1=0.49484001, s8=0.78981345, a2=5.73083694, s6=1.0)


def _make_spy_nl(seen: list[int | None]) -> Callable[..., NeighborList]:
    """Wrap torchsim_nl to record the max_neighbors each call receives."""

    def spy_nl(
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
        system_idx: torch.Tensor,
        *,
        max_neighbors: int | None = None,
    ) -> NeighborList:
        seen.append(max_neighbors)
        return torchsim_nl(
            positions, cell, pbc, cutoff, system_idx, max_neighbors=max_neighbors
        )

    return spy_nl


@pytest.fixture(params=[PBE_BJ, R2SCAN_BJ], ids=["pbe", "r2scan"])
def d3_model(request: pytest.FixtureRequest) -> D3DispersionModel:
    return D3DispersionModel(
        **request.param,
        d3_params=_make_d3_params(),
        cutoff=12.0,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


def test_d3_forces_and_stress_match_energy_derivatives() -> None:
    """Stress matches dE/dstrain/V (not the virial sign) and forces match -dE/dr."""
    row_cell = torch.tensor(
        [[4.2, 0.3, 0.1], [0.2, 4.8, 0.4], [0.15, 0.35, 5.1]],
        dtype=DTYPE,
        device=DEVICE,
    )
    positions = torch.tensor(
        [[0.4, 0.5, 0.6], [1.9, 1.4, 2.3], [3.1, 2.6, 1.7]],
        dtype=DTYPE,
        device=DEVICE,
    )
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(3, dtype=DTYPE, device=DEVICE),
        cell=row_cell.mT.unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.tensor([6, 8, 14], dtype=torch.int64, device=DEVICE),
    )

    gen = torch.Generator(device=DEVICE).manual_seed(1234)
    n_z, shape = 15, (15, 15, 5, 5)  # elements up to Si=14, 5x5 reference mesh
    rcov = torch.rand(n_z, generator=gen, device=DEVICE) + 0.5
    r4r2 = torch.rand(n_z, generator=gen, device=DEVICE) + 0.5
    c6ab = 20.0 * (torch.rand(shape, generator=gen, device=DEVICE) + 0.1)
    c6ab = 0.5 * (c6ab + c6ab.permute(1, 0, 3, 2))
    cn_ref = 4.0 * torch.rand(shape, generator=gen, device=DEVICE)
    cn_ref = 0.5 * (cn_ref + cn_ref.permute(1, 0, 3, 2))

    make_model = functools.partial(
        D3DispersionModel,
        **PBE_BJ,
        d3_params=D3Parameters(rcov=rcov, r4r2=r4r2, c6ab=c6ab, cn_ref=cn_ref),
        cutoff=6.0,
        device=DEVICE,
        dtype=DTYPE,
    )
    model = make_model(compute_forces=True, compute_stress=True)

    out = model(state)
    torch.testing.assert_close(
        out["stress"][0], finite_strain_stress(model, state), rtol=5e-3, atol=5e-7
    )
    # the float32 D3 kernel leaves ~1e-8 eV energy noise, so a 0.01 A step resolves
    # the ~0.015 eV/A forces to ~5e-7
    forces = finite_difference_forces(model, state, step=1e-2)
    torch.testing.assert_close(out["forces"], forces, rtol=0, atol=2e-6)

    # each output can be switched off on its own
    for flags in ((False, True), (True, False), (False, False)):
        part = make_model(compute_forces=flags[0], compute_stress=flags[1])(state)
        assert ("forces" in part, "stress" in part) == flags
        for key, value in part.items():
            # the kernel sums in float32, in another order on each call on a GPU
            atol = 0 if DEVICE.type == "cpu" else 1e-6 * out[key].abs().max().item()
            assert_same(value, out[key], key, atol=atol)


def test_d3_outputs(d3_model: D3DispersionModel) -> None:
    """D3 models follow the ModelInterface contract."""
    validate_model_outputs(d3_model, DEVICE, DTYPE)


def test_d3_molecular_neighbor_cap_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-periodic states size the neighbor matrix to the largest system, exactly."""
    from ase.build import molecule

    import torch_sim.models.dispersion as dispersion_module

    state = ts.io.atoms_to_state(
        [molecule("H2O"), molecule("C6H6"), molecule("CH3CH2OH")],
        device=DEVICE,
        dtype=DTYPE,
    )
    make_model = functools.partial(
        D3DispersionModel,
        **PBE_BJ,
        d3_params=_make_d3_params(),
        cutoff=50.0,
        device=DEVICE,
        dtype=DTYPE,
    )
    seen: list[int | None] = []
    spy_nl = _make_spy_nl(seen)

    def uncapped_nl(
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
        system_idx: torch.Tensor,
    ) -> NeighborList:
        # A different callable than torchsim_nl, so the model leaves the width alone.
        return torchsim_nl(positions, cell, pbc, cutoff, system_idx)

    capped = make_model(compute_stress=False)
    uncapped = make_model(compute_stress=False, neighbor_list_fn=uncapped_nl)
    monkeypatch.setattr(dispersion_module, "torchsim_nl", spy_nl)
    capped.neighbor_list_fn = spy_nl

    out_capped = capped(state)
    out_uncapped = uncapped(state)

    assert seen == [11]  # benzene, 12 atoms
    torch.testing.assert_close(out_capped["energy"], out_uncapped["energy"])
    torch.testing.assert_close(out_capped["forces"], out_uncapped["forces"])

    # Molecules have no cell volume, so their stress is zero rather than NaN
    stress = make_model(compute_stress=True)(state)["stress"]
    torch.testing.assert_close(stress, torch.zeros_like(stress))


def test_d3_molecular_cap_never_widens_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Systems larger than the bulk-density estimate keep the default width."""
    import torch_sim.models.dispersion as dispersion_module

    seen: list[int | None] = []
    spy_nl = _make_spy_nl(seen)
    monkeypatch.setattr(dispersion_module, "torchsim_nl", spy_nl)
    model = D3DispersionModel(
        **PBE_BJ,
        d3_params=_make_d3_params(),
        cutoff=2.0,  # estimate_max_neighbors(2.0) == 16
        device=DEVICE,
        dtype=DTYPE,
        compute_stress=False,
        neighbor_list_fn=spy_nl,
    )
    n_atoms = 40
    positions = torch.zeros(n_atoms, 3, dtype=DTYPE)
    positions[:, 0] = 1.5 * torch.arange(n_atoms, dtype=DTYPE)
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(n_atoms, dtype=DTYPE),
        cell=torch.zeros(1, 3, 3, dtype=DTYPE),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 6),
        system_idx=torch.zeros(n_atoms, dtype=torch.int64),
    )
    model(state)
    assert seen == [None]


def test_d3_periodic_state_keeps_default_neighbor_width() -> None:
    """Periodic states must not be capped: images add neighbors beyond n_atoms - 1."""
    seen: list[int | None] = []
    model = D3DispersionModel(
        **PBE_BJ,
        d3_params=_make_d3_params(),
        cutoff=12.0,
        device=DEVICE,
        dtype=DTYPE,
        neighbor_list_fn=_make_spy_nl(seen),
    )
    state = ts.SimState(
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=DTYPE),
        masses=torch.ones(2, dtype=DTYPE),
        cell=(4.0 * torch.eye(3, dtype=DTYPE)).unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.tensor([6, 8]),
        system_idx=torch.zeros(2, dtype=torch.int64),
    )
    model(state)
    assert seen == [None]


def test_d3_stress_is_independent_of_cell_handedness(
    d3_model: D3DispersionModel, si_sim_state: ts.SimState
) -> None:
    """The Cartesian D3 stress must not depend on the handedness of the cell."""
    right = d3_model(si_sim_state)
    left = d3_model(make_left_handed(si_sim_state))

    torch.testing.assert_close(left["energy"], right["energy"])
    torch.testing.assert_close(left["forces"], right["forces"])
    torch.testing.assert_close(left["stress"], right["stress"])
