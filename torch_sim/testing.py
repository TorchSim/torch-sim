"""Testing utilities for torch-sim models.

This module provides reusable testing functions and SimState generators that can be
used to validate model implementations. These are designed to work both within
torch-sim's test suite and in external repositories that implement ModelInterface
models.

Example usage in another repo::

    import pytest
    import torch
    from torch_sim.testing import (
        assert_model_calculator_consistency,
        SIMSTATE_GENERATORS,
        CONSISTENCY_SIMSTATES,
    )

    DEVICE = torch.device("cpu")
    DTYPE = torch.float64


    @pytest.mark.parametrize("sim_state_name", CONSISTENCY_SIMSTATES)
    def test_my_model_consistency(sim_state_name, my_model, my_calculator):
        sim_state = SIMSTATE_GENERATORS[sim_state_name](DEVICE, DTYPE)
        assert_model_calculator_consistency(my_model, my_calculator, sim_state)
"""

from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, Final

import torch

import torch_sim as ts
from torch_sim.elastic import full_3x3_to_voigt_6_stress


if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator

    from torch_sim.models.interface import ModelInterface


class ModelTolerance(float, Enum):
    """Named tolerance levels for model tests.

    Centralizes the absolute/relative tolerance values used across model tests,
    spanning model-vs-calculator consistency, autograd-vs-direct force checks,
    neighbor-list equivalence, symmetry, and exact-agreement assertions. Choose
    the loosest level that still catches the regressions you care about.
    """

    COARSE = 1e-3
    VERY_LOOSE = 1e-4
    LOOSE = 5e-5
    STANDARD = 1e-5
    TIGHT = 1e-6
    VERY_TIGHT = 1e-7
    STRICT = 1e-10
    EXACT = 1e-13

    def __repr__(self) -> str:
        """Return a string representation of the tolerance level."""
        return f"{type(self).__name__}.{self.name} ({float(self.value):g})"

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        """Format the tolerance level as a string."""
        if format_spec:
            return float(self.value).__format__(format_spec)
        return self.__repr__()


def _bulk_state(
    device: torch.device | None,
    dtype: torch.dtype | None,
    *args: Any,
    repeat: tuple[int, int, int] = (1, 1, 1),
    **kwargs: Any,
) -> ts.SimState:
    """State of an ``ase.build.bulk`` crystal, optionally repeated into a supercell."""
    from ase.build import bulk

    return ts.io.atoms_to_state(bulk(*args, **kwargs).repeat(repeat), device, dtype)


def _crystal_state(
    device: torch.device | None,
    dtype: torch.dtype | None,
    basis: list[tuple[str, float, float, float]],
    spacegroup: int,
    cellpar: list[float],
) -> ts.SimState:
    """State of an ``ase.spacegroup.crystal`` from (symbol, x, y, z) basis sites."""
    from ase.spacegroup import crystal

    atoms = crystal(
        symbols=[site[0] for site in basis],
        basis=[site[1:] for site in basis],
        spacegroup=spacegroup,
        cellpar=cellpar,
    )
    return ts.io.atoms_to_state(atoms, device, dtype)


def _molecule_state(
    device: torch.device | None,
    dtype: torch.dtype | None,
    xyz: tuple[tuple[str, float, float, float], ...],
) -> ts.SimState:
    """State of a non-periodic molecule from (symbol, x, y, z) rows."""
    from ase import Atoms

    atoms = Atoms(symbols=[row[0] for row in xyz], positions=[row[1:] for row in xyz])
    return ts.io.atoms_to_state(atoms, device, dtype)


def make_cu_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline copper (FCC)."""
    return _bulk_state(device, dtype, "Cu", "fcc", a=3.58, cubic=True)


def make_mg_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline magnesium (HCP)."""
    return _bulk_state(device, dtype, "Mg", "hcp", a=3.17, c=5.14)


def make_sb_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline antimony (rhombohedral)."""
    from ase.build import bulk

    atoms = bulk("Sb", "rhombohedral", a=4.58, alpha=60)
    # Put the 3-fold axis a + b + c along z
    atoms.rotate(atoms.cell.sum(axis=0), "z", rotate_cell=True)
    return ts.io.atoms_to_state(atoms, device, dtype)


def make_ti_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline titanium (HCP)."""
    return _bulk_state(device, dtype, "Ti", "hcp", a=2.94, c=4.64)


def make_tio2_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline TiO2 (rutile)."""
    a, c = 4.60, 2.96
    basis = [("Ti", 0.5, 0.5, 0), ("O", 0.695679, 0.695679, 0.5)]
    return _crystal_state(device, dtype, basis, 136, [a, a, c, 90, 90, 90])


def make_ga_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline Ga (Cmce)."""
    a, b, c = 4.43, 7.60, 4.56
    basis = [("Ga", 0, 0.344304, 0.415401)]
    return _crystal_state(device, dtype, basis, 64, [a, b, c, 90, 90, 90])


def make_niti_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline NiTi (monoclinic)."""
    a, b, c = 2.89, 3.97, 4.83
    alpha, beta, gamma = 90.00, 105.23, 90.00
    basis = [
        ("Ni", 0.369548, 0.25, 0.217074),
        ("Ti", 0.076622, 0.25, 0.671102),
    ]
    return _crystal_state(device, dtype, basis, 11, [a, b, c, alpha, beta, gamma])


def make_si_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create crystalline silicon (diamond)."""
    return _bulk_state(device, dtype, "Si", "diamond", a=5.43, cubic=True)


def make_sio2_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create alpha-quartz SiO2."""
    basis = [("O", 0.413, 0.2711, 0.2172), ("Si", 0.4673, 0, 0.3333)]
    return _crystal_state(
        device, dtype, basis, 152, [4.9019, 4.9019, 5.3988, 90, 90, 120]
    )


def _rattle_sim_state(
    sim_state: ts.SimState, scale: float = 0.1, concentration: float = 1.0
) -> ts.SimState:
    """Displace atoms in random directions by Weibull-distributed distances.

    Large displacements are rare. The displacements are seeded, so the rattled
    generators return the same state on every call, whatever torch's global seed.
    """
    sim_state = sim_state.clone()
    device, dtype = sim_state.device, sim_state.dtype
    rng = torch.Generator(device=device).manual_seed(0)
    shape = sim_state.positions.shape
    directions = torch.randn(shape, device=device, dtype=dtype, generator=rng)
    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    # Weibull via inverse CDF: X = scale * (-ln(U))^(1/concentration)
    uniform = torch.rand(shape[0], device=device, dtype=dtype, generator=rng)
    magnitudes = scale * (-torch.log(uniform)) ** (1.0 / concentration)
    sim_state.positions = sim_state.positions + magnitudes.unsqueeze(-1) * directions
    return sim_state


def make_rattled_si_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create rattled silicon."""
    return _rattle_sim_state(make_si_sim_state(device, dtype))


def make_rattled_sio2_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create rattled alpha-quartz SiO2."""
    return _rattle_sim_state(make_sio2_sim_state(device, dtype))


def make_ar_supercell_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create FCC Argon 2x2x2 supercell."""
    return _bulk_state(device, dtype, "Ar", "fcc", a=5.26, cubic=True, repeat=(2, 2, 2))


def make_rattled_ar_supercell_stretched_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create a rattled FCC Argon supercell with a 5% stretched cell."""
    from ase.build import bulk

    atoms = bulk("Ar", "fcc", a=5.26 * 1.05, cubic=True).repeat([2, 2, 2])
    atoms.rattle(stdev=0.1, seed=0)
    return ts.io.atoms_to_state(atoms, device, dtype)


def make_fe_supercell_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create FCC iron 4x4x4 supercell."""
    return _bulk_state(device, dtype, "Fe", "fcc", a=5.26, cubic=True, repeat=(4, 4, 4))


def make_casio3_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create CaSiO3 (wollastonite)."""
    a, b, c = 7.9258, 7.3202, 7.0653
    alpha, beta, gamma = 90.055, 95.217, 103.426
    basis = [
        ("Ca", 0.19831, 0.42266, 0.76060),
        ("Ca", 0.20241, 0.92919, 0.76401),
        ("Ca", 0.50333, 0.75040, 0.52691),
        ("Si", 0.1851, 0.3875, 0.2684),
        ("Si", 0.1849, 0.9542, 0.2691),
        ("Si", 0.3973, 0.7236, 0.0561),
        ("O", 0.3034, 0.4616, 0.4628),
        ("O", 0.3014, 0.9385, 0.4641),
        ("O", 0.5705, 0.7688, 0.1988),
        ("O", 0.9832, 0.3739, 0.2655),
        ("O", 0.9819, 0.8677, 0.2648),
        ("O", 0.4018, 0.7266, 0.8296),
        ("O", 0.2183, 0.1785, 0.2254),
        ("O", 0.2713, 0.8704, 0.0938),
        ("O", 0.2735, 0.5126, 0.0931),
    ]
    return _crystal_state(device, dtype, basis, 2, [a, b, c, alpha, beta, gamma])


def make_benzene_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create benzene molecule (non-periodic)."""
    from ase.build import molecule

    return ts.io.atoms_to_state(molecule("C6H6"), device, dtype)


def make_pentacene_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create pentacene molecule C22H14 (non-periodic, planar)."""
    import numpy as np
    from ase import Atoms

    a, ch, nrings = 1.40, 1.08, 5
    angles = np.deg2rad([30, 90, 150, 210, 270, 330])
    carbons: list[np.ndarray] = []
    for k in range(nrings):
        xc = k * a * np.sqrt(3)
        for theta in angles:
            pos = np.array([xc + a * np.cos(theta), a * np.sin(theta), 0.0])
            if not any(np.allclose(pos, q, atol=0.05) for q in carbons):
                carbons.append(pos)
    hydrogens: list[np.ndarray] = []
    for k in range(nrings):
        xc = k * a * np.sqrt(3)
        hydrogens.extend((np.array([xc, a + ch, 0.0]), np.array([xc, -a - ch, 0.0])))
    for theta_deg, k in [(150, 0), (210, 0), (30, nrings - 1), (330, nrings - 1)]:
        theta = np.deg2rad(theta_deg)
        xc = k * a * np.sqrt(3)
        cx, cy = xc + a * np.cos(theta), a * np.sin(theta)
        dx, dy = cx - xc, cy
        norm = (dx**2 + dy**2) ** 0.5
        hydrogens.append(np.array([cx + ch * dx / norm, cy + ch * dy / norm, 0.0]))
    symbols = "C" * len(carbons) + "H" * len(hydrogens)
    atoms = Atoms(symbols, positions=carbons + hydrogens)
    return ts.io.atoms_to_state(atoms, device, dtype)


# Aspirin (acetylsalicylic acid, C9H8O4) geometry, planar phenyl ring.
# Coords constructed from ideal bond lengths/angles; suitable for model<->ASE
# consistency checks where exact geometry is not required.
_ASPIRIN_XYZ: Final[tuple[tuple[str, float, float, float], ...]] = (
    ("C", 1.4000, 0.0000, 0.0000),
    ("C", 0.7000, 1.2124, 0.0000),
    ("C", -0.7000, 1.2124, 0.0000),
    ("C", -1.4000, 0.0000, 0.0000),
    ("C", -0.7000, -1.2124, 0.0000),
    ("C", 0.7000, -1.2124, 0.0000),
    ("C", 2.9000, 0.0000, 0.0000),
    ("O", 3.5100, 1.0566, 0.0000),
    ("O", 3.5800, -1.1778, 0.0000),
    ("H", 4.0650, -2.0178, 0.0000),
    ("O", 1.3800, 2.3902, 0.0000),
    ("C", 0.7000, 3.5680, 0.0000),
    ("O", -0.5200, 3.5680, 0.0000),
    ("C", 1.4500, 4.8671, 0.0000),
    ("H", 2.1506, 4.0321, 0.0000),
    ("H", 0.8201, 4.8003, -0.8870),
    ("H", 0.8201, 4.8003, 0.8870),
    ("H", -1.2400, 2.1477, 0.0000),
    ("H", -2.4800, 0.0000, 0.0000),
    ("H", -1.2400, -2.1477, 0.0000),
    ("H", 1.2400, -2.1477, 0.0000),
)


def make_aspirin_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create aspirin (acetylsalicylic acid, C9H8O4) molecule (non-periodic)."""
    return _molecule_state(device, dtype, _ASPIRIN_XYZ)


# Alanine dipeptide (Ac-Ala-NMe, C6H12N2O2): smallest peptide surrogate used as
# a standard benchmark for protein backbone (phi/psi) sampling. Extended (beta)
# conformation built from ideal internal coordinates.
_ALANINE_DIPEPTIDE_XYZ: Final[tuple[tuple[str, float, float, float], ...]] = (
    ("C", 0.0000, 0.0000, 0.0000),
    ("C", 1.5200, 0.0000, 0.0000),
    ("N", 2.1900, -1.1605, 0.0000),
    ("C", 3.6400, -1.1605, 0.0000),
    ("C", 4.4000, -2.4768, 0.0000),
    ("N", 5.7400, -2.4768, 0.0000),
    ("C", 6.4650, -3.7326, 0.0000),
    ("O", 2.1300, 1.0566, 0.0000),
    ("O", 3.7900, -3.5334, 0.0000),
    ("H", 1.6850, -2.0352, 0.0000),
    ("H", 6.2450, -1.6021, 0.0000),
    ("C", 4.0786, -0.4007, 1.2413),
    ("H", 3.9545, -0.6157, -0.8901),
    ("H", -0.3638, 1.0275, 0.0000),
    ("H", -0.3638, -0.5137, -0.8898),
    ("H", -0.3638, -0.5137, 0.8898),
    ("H", 5.7571, -4.5614, 0.0000),
    ("H", 7.0918, -3.7908, -0.8898),
    ("H", 7.0918, -3.7908, 0.8898),
    ("H", 5.0735, -0.7326, 1.5384),
    ("H", 4.1020, 0.6673, 1.0249),
    ("H", 3.3754, -0.5913, 2.0520),
)


def make_alanine_dipeptide_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create alanine dipeptide (Ac-Ala-NMe, C6H12N2O2) (non-periodic).

    Smallest commonly used protein surrogate for testing biomolecular force
    fields; contains two peptide bonds and a chiral alpha-carbon.
    """
    return _molecule_state(device, dtype, _ALANINE_DIPEPTIDE_XYZ)


def make_osn2_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create rhombohedral OsN2."""
    import numpy as np
    from ase import Atoms
    from ase.geometry import cellpar_to_cell

    a = 3.211996
    atoms = Atoms(
        symbols=["Os", "N"],
        scaled_positions=[[0.75, 0.7501, -0.25], [0, 0, 0]],
        cell=np.roll(cellpar_to_cell([a, a, a, 60, 60, 60]), -1, axis=(0, 1)),
        pbc=True,
    )
    return ts.io.atoms_to_state(atoms, device=device, dtype=dtype)


def make_distorted_fcc_al_conventional_sim_state(
    device: torch.device | None = None, dtype: torch.dtype | None = None
) -> ts.SimState:
    """Create a slightly distorted FCC Al conventional cell (4 atoms)."""
    import numpy as np
    from ase.build import bulk

    atoms = bulk("Al", crystalstructure="fcc", a=4.05, cubic=True)
    strain = np.array([[1.0, 0.05, -0.03], [0.04, 1.0, 0.06], [-0.02, 0.03, 1.0]])
    atoms.set_cell(atoms.get_cell() @ strain.T, scale_atoms=True)
    np_rng = np.random.default_rng(seed=42)
    atoms.positions += np_rng.normal(scale=0.01, size=atoms.positions.shape)
    return ts.io.atoms_to_state(atoms, device=device, dtype=dtype)


SimStateGenerator = Callable[[torch.device, torch.dtype], ts.SimState]

SIMSTATE_BULK_GENERATORS: Final[dict[str, SimStateGenerator]] = {
    "cu_sim_state": make_cu_sim_state,
    "mg_sim_state": make_mg_sim_state,
    "sb_sim_state": make_sb_sim_state,
    "tio2_sim_state": make_tio2_sim_state,
    "ga_sim_state": make_ga_sim_state,
    "niti_sim_state": make_niti_sim_state,
    "ti_sim_state": make_ti_sim_state,
    "si_sim_state": make_si_sim_state,
    "rattled_si_sim_state": make_rattled_si_sim_state,
    "sio2_sim_state": make_sio2_sim_state,
    "rattled_sio2_sim_state": make_rattled_sio2_sim_state,
    "ar_supercell_sim_state": make_ar_supercell_sim_state,
    "rattled_ar_supercell_stretched_sim_state": (
        make_rattled_ar_supercell_stretched_sim_state
    ),
    "fe_supercell_sim_state": make_fe_supercell_sim_state,
    "casio3_sim_state": make_casio3_sim_state,
    "osn2_sim_state": make_osn2_sim_state,
    "distorted_fcc_al_conventional_sim_state": (
        make_distorted_fcc_al_conventional_sim_state
    ),
}

SIMSTATE_MOLECULE_GENERATORS: Final[dict[str, SimStateGenerator]] = {
    "benzene_sim_state": make_benzene_sim_state,
    "pentacene_sim_state": make_pentacene_sim_state,
    "aspirin_sim_state": make_aspirin_sim_state,
    "alanine_dipeptide_sim_state": make_alanine_dipeptide_sim_state,
}

SIMSTATE_GENERATORS: Final[dict[str, SimStateGenerator]] = {
    **SIMSTATE_BULK_GENERATORS,
    **SIMSTATE_MOLECULE_GENERATORS,
}

# Generator names, e.g. for pytest.mark.parametrize
CONSISTENCY_SIMSTATES: Final[tuple[str, ...]] = tuple(SIMSTATE_GENERATORS.keys())


def assert_model_calculator_consistency(
    model: "ModelInterface",
    calculator: "Calculator",
    sim_state: ts.SimState,
    energy_rtol: float = ModelTolerance.STANDARD,
    energy_atol: float = ModelTolerance.STANDARD,
    force_rtol: float = ModelTolerance.STANDARD,
    force_atol: float = ModelTolerance.STANDARD,
    stress_rtol: float = ModelTolerance.STANDARD,
    stress_atol: float = ModelTolerance.STANDARD,
) -> None:
    """Assert consistency between model and calculator implementations.

    This function validates that a ModelInterface implementation produces
    the same results as an ASE Calculator implementation for a given
    simulation state. It compares energies, forces, and optionally stresses.

    Args:
        model: ModelInterface instance to test
        calculator: ASE Calculator instance to compare against
        sim_state: Simulation state to test with
        energy_rtol: Relative tolerance for energy comparisons
        energy_atol: Absolute tolerance for energy comparisons
        force_rtol: Relative tolerance for force comparisons
        force_atol: Absolute tolerance for force comparisons
        stress_rtol: Relative tolerance for stress comparisons
        stress_atol: Absolute tolerance for stress comparisons

    Raises:
        AssertionError: If model and calculator results don't match within tolerances
    """
    atoms = ts.io.state_to_atoms(sim_state)[0]
    atoms.calc = calculator

    model_results = model(sim_state)

    calc_forces = torch.tensor(
        atoms.get_forces(apply_constraint=False),
        device=sim_state.positions.device,
        dtype=model_results["forces"].dtype,
    )

    torch.testing.assert_close(
        model_results["energy"].item(),
        atoms.get_potential_energy(),
        rtol=energy_rtol,
        atol=energy_atol,
    )
    torch.testing.assert_close(
        model_results["forces"],
        calc_forces,
        rtol=force_rtol,
        atol=force_atol,
    )

    if "stress" in model_results:
        calc_stress = torch.tensor(
            atoms.get_stress(apply_constraint=False),
            device=sim_state.positions.device,
            dtype=model_results["stress"].dtype,
        ).unsqueeze(0)

        torch.testing.assert_close(
            full_3x3_to_voigt_6_stress(model_results["stress"]),
            calc_stress,
            rtol=stress_rtol,
            atol=stress_atol,
            equal_nan=True,
        )
