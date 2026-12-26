import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.mep.neb import IDPP

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.workflows._idpp import IDPPModel


def idpp_state(
    image: Atoms, initial: Atoms, final: Atoms, fraction: float
) -> ts.SimState:
    """An image with the extras of IDPPModel."""
    state = ts.io.atoms_to_state(image, DEVICE, DTYPE)
    for name, end in (("initial", initial), ("final", final)):
        end_state = ts.io.atoms_to_state(end, DEVICE, DTYPE)
        state.atom_extras[f"idpp_{name}_positions"] = end_state.positions
        state.system_extras[f"idpp_{name}_cell"] = end_state.cell
    state.system_extras["idpp_fraction"] = torch.tensor(
        [fraction], device=DEVICE, dtype=DTYPE
    )
    return state


def rattled_band(
    cells: tuple[np.ndarray, np.ndarray], *, pbc: bool, seed: int
) -> tuple[Atoms, Atoms, Atoms]:
    """Endpoints and an image of a rattled copper crystal, cell rows as in ASE."""
    rng = np.random.default_rng(seed)
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    fractional = crystal.get_scaled_positions()
    ends = []
    for cell in cells:
        end = Atoms("Cu8", cell=cell, pbc=pbc)
        end.set_scaled_positions(fractional + rng.normal(0, 0.02, fractional.shape))
        ends.append(end)
    image = ends[0].copy()
    image.set_cell((cells[0] + cells[1]) / 2, scale_atoms=True)
    image.positions += rng.normal(0, 0.1, image.positions.shape)
    return image, ends[0], ends[1]


ORTHORHOMBIC = np.diag([7.2, 3.6, 3.6])
# Not symmetric, so a missing transpose of the cell would show
TRICLINIC = np.array([[7.2, 0.0, 0.0], [0.9, 3.6, 0.0], [-0.4, 0.6, 3.8]])


@pytest.mark.parametrize(
    ("cells", "pbc"),
    [
        ((ORTHORHOMBIC, ORTHORHOMBIC), True),
        ((TRICLINIC, TRICLINIC), True),
        ((ORTHORHOMBIC, TRICLINIC), True),
        ((ORTHORHOMBIC, ORTHORHOMBIC), False),
    ],
    ids=["orthorhombic", "triclinic", "deforming", "molecule"],
)
@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_idpp_model_matches_ase(
    cells: tuple[np.ndarray, np.ndarray], *, pbc: bool, fraction: float
) -> None:
    """Energies and forces match ASE's IDPP calculator with the minimum image."""
    image, initial, final = rattled_band(cells, pbc=pbc, seed=0)
    distances = [end.get_all_distances(mic=True) for end in (initial, final)]
    image.calc = IDPP(distances[0] + fraction * (distances[1] - distances[0]), mic=True)

    output = IDPPModel(DEVICE, DTYPE)(idpp_state(image, initial, final, fraction))

    assert output["energy"].item() == pytest.approx(image.get_potential_energy())
    np.testing.assert_allclose(
        output["forces"].cpu(), image.get_forces(), rtol=1e-10, atol=1e-12
    )


def test_idpp_model_batches_systems_of_different_sizes() -> None:
    """Every system of a batch gets the energy and forces it has alone."""
    states = []
    for seed, (n_repeat, cell) in enumerate([(1, ORTHORHOMBIC), (2, TRICLINIC)]):
        image, initial, final = rattled_band((cell, cell), pbc=True, seed=seed)
        repeat = (n_repeat, 1, 1)
        states.append(
            idpp_state(
                image.repeat(repeat), initial.repeat(repeat), final.repeat(repeat), 0.4
            )
        )
    # A lone atom has no pairs
    lone = Atoms("Cu", cell=ORTHORHOMBIC, pbc=True)
    states.append(idpp_state(lone, lone, lone, 0.4))
    model = IDPPModel(DEVICE, DTYPE)

    batched = model(ts.concatenate_states(states))

    alone = [model(state) for state in states]
    for key in ("energy", "forces"):
        torch.testing.assert_close(
            batched[key], torch.cat([output[key] for output in alone])
        )
    assert alone[-1]["energy"].item() == 0


def test_idpp_model_needs_the_endpoints() -> None:
    """Without the extras of the endpoints, there are no targets."""
    state = ts.io.atoms_to_state(bulk("Cu", "fcc", a=3.6, cubic=True), DEVICE, DTYPE)
    with pytest.raises(ValueError, match="idpp_initial_positions"):
        IDPPModel(DEVICE, DTYPE)(state)
