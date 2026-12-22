"""Calculation of elastic properties of crystals.

Primary Sources and References for Crystal Elasticity.

- Landau, L.D. & Lifshitz, E.M. "Theory of Elasticity" (Volume 7 of Course of
  Theoretical Physics)

- Teodosiu, C. (1982) "Elastic Models of Crystal Defects"

Review Articles:

- Mouhat, F., & Coudert, F. X. (2014).
  "Necessary and sufficient elastic stability conditions in various crystal systems"
  Physical Review B, 90(22), 224104

Online Resources:
- Materials Project Documentation
  https://docs.materialsproject.org/methodology/elasticity/
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np
import torch

import torch_sim as ts
from torch_sim._multi_device import as_replicas
from torch_sim.autobatching import Batching, BatchPlan
from torch_sim.state import SimState, require_full_pbc
from torch_sim.typing import BravaisType, ModelLike


@dataclass
class DeformationRule:
    """Defines rules for applying deformations based on crystal symmetry.

    This class specifies which axes to deform and how to handle symmetry
    constraints when calculating elastic properties.

    Attributes:
        axes: List of indices indicating which strain components to consider
            for the specific crystal symmetry, following Voigt notation:
            [0=xx, 1=yy, 2=zz, 3=yz, 4=xz, 5=xy]
        n_constants: Number of independent elastic constants of the crystal system
    """

    axes: list[int]
    n_constants: int


def get_bravais_type(  # noqa: PLR0911
    state: SimState, length_tol: float = 1e-3, angle_tol: float = 0.1
) -> BravaisType:
    """Check and return the crystal system of a structure.

    This function determines the crystal system by analyzing the lattice
    parameters and angles without using spglib. A hexagonal lattice is checked
    for a trigonal space group when moyopy is available. Crystals whose axes don't lie
    along x, y, z as their type's elastic tensor assumes are treated as triclinic.

    Args:
        state: SimState object representing the crystal structure
        length_tol: Tolerance for floating-point comparisons of lattice lengths
        angle_tol: Tolerance for floating-point comparisons of lattice angles in degrees

    Returns:
        BravaisType: StrEnum value
    """
    row_vector_cell = state.row_vector_cell.squeeze()
    a, b, c = torch.linalg.norm(row_vector_cell, dim=1)

    # Get cell angles in degrees
    alpha = torch.rad2deg(
        torch.arccos(torch.dot(row_vector_cell[1], row_vector_cell[2]) / (b * c))
    )
    beta = torch.rad2deg(
        torch.arccos(torch.dot(row_vector_cell[0], row_vector_cell[2]) / (a * c))
    )
    gamma = torch.rad2deg(
        torch.arccos(torch.dot(row_vector_cell[0], row_vector_cell[1]) / (a * b))
    )

    # The equation matrices of symmetric crystals assume lattice vectors along x, y, z
    cosines = row_vector_cell.diagonal().abs() / torch.stack([a, b, c])
    along_x, along_y, along_z = (
        torch.rad2deg(torch.arccos(cosines.clamp(max=1))) < angle_tol
    ).tolist()

    # Cubic: a = b = c, alpha = beta = gamma = 90°
    if (
        abs(a - b) < length_tol
        and abs(b - c) < length_tol
        and abs(alpha - 90) < angle_tol
        and abs(beta - 90) < angle_tol
        and abs(gamma - 90) < angle_tol
    ):
        aligned = along_x and along_y and along_z
        return BravaisType.CUBIC if aligned else BravaisType.TRICLINIC

    # Hexagonal: a = b ≠ c, alpha = beta = 90°, gamma = 120°
    if (
        abs(a - b) < length_tol
        and abs(alpha - 90) < angle_tol
        and abs(beta - 90) < angle_tol
        and abs(gamma - 120) < angle_tol
    ):
        if not along_z:
            return BravaisType.TRICLINIC
        # Trigonal crystals can share this lattice; tell them apart by space group
        try:
            from torch_sim.symmetrize import get_symmetry_datasets

            space_group = get_symmetry_datasets(state, symprec=length_tol)[0].number
        except ImportError:
            return BravaisType.HEXAGONAL
        if 143 <= space_group <= 167:
            return BravaisType.TRIGONAL
        return BravaisType.HEXAGONAL

    # Tetragonal: a = b ≠ c, alpha = beta = gamma = 90°
    if (
        abs(a - b) < length_tol
        and abs(a - c) > length_tol
        and abs(alpha - 90) < angle_tol
        and abs(beta - 90) < angle_tol
        and abs(gamma - 90) < angle_tol
    ):
        return BravaisType.TETRAGONAL if along_z else BravaisType.TRICLINIC

    # Orthorhombic: a ≠ b ≠ c, alpha = beta = gamma = 90°
    if (
        abs(alpha - 90) < angle_tol  # noqa: PLR0916
        and abs(beta - 90) < angle_tol
        and abs(gamma - 90) < angle_tol
        and abs(a - b) > length_tol
        and (abs(b - c) > length_tol or abs(a - c) > length_tol)
    ):
        aligned = along_x and along_y and along_z
        return BravaisType.ORTHORHOMBIC if aligned else BravaisType.TRICLINIC

    # Monoclinic: a ≠ b ≠ c, alpha = gamma = 90°, beta ≠ 90°
    if (
        abs(alpha - 90) < angle_tol
        and abs(gamma - 90) < angle_tol
        and abs(beta - 90) > angle_tol
    ):
        return BravaisType.MONOCLINIC if along_y else BravaisType.TRICLINIC

    # Trigonal/Rhombohedral: a = b = c, alpha = beta = gamma ≠ 90°
    if (
        abs(a - b) < length_tol
        and abs(b - c) < length_tol
        and abs(alpha - beta) < angle_tol
        and abs(beta - gamma) < angle_tol
        and abs(alpha - 90) > angle_tol
    ):
        # the trigonal equation matrix assumes the 3-fold axis, a + b + c, lies along z
        axis = row_vector_cell.sum(dim=0)
        tilt = torch.rad2deg(torch.atan2(torch.linalg.norm(axis[:2]), axis[2].abs()))
        return BravaisType.TRIGONAL if tilt < angle_tol else BravaisType.TRICLINIC

    # Triclinic: a ≠ b ≠ c, alpha ≠ beta ≠ gamma ≠ 90°
    return BravaisType.TRICLINIC


def _equation_matrix(strains: torch.Tensor, bravais_type: BravaisType) -> torch.Tensor:
    """Equation matrix of the stress-strain relation for one crystal system.

    The stress σ = C ε' is linear in the independent elastic constants, so the column
    of constant k is C(e_k) ε', with C(e_k) the elastic tensor of the unit vector e_k
    and ε' = [εxx, εyy, εzz, 2εyz, 2εxz, 2εxy] the engineering strain.

    Args:
        strains: Strain components [εxx, εyy, εzz, εyz, εxz, εxy], shape (..., 6)
        bravais_type: Crystal system that relates the constants to the full tensor

    Returns:
        torch.Tensor: Shape (..., 6, n_constants), with columns in the order
            of the constants in ``get_elastic_tensor_from_coeffs``
    """
    strains = torch.as_tensor(strains)
    if strains.shape[-1:] != (6,):
        raise ValueError("Strains tensor must have shape (..., 6)")
    engineering_strain = torch.cat([strains[..., :3], 2 * strains[..., 3:]], dim=-1)
    n_constants = _DEFORMATION_RULES[bravais_type].n_constants
    unit_coeffs = torch.eye(n_constants, dtype=strains.dtype, device=strains.device)
    basis = torch.stack(
        [get_elastic_tensor_from_coeffs(coeffs, bravais_type) for coeffs in unit_coeffs]
    )
    return torch.einsum("...j,kij->...ik", engineering_strain, basis)


# Strain axes to deform and number of independent elastic constants of each system
_DEFORMATION_RULES: dict[BravaisType, DeformationRule] = {
    BravaisType.CUBIC: DeformationRule([0, 3], 3),
    BravaisType.HEXAGONAL: DeformationRule([0, 2, 3, 5], 5),
    BravaisType.TRIGONAL: DeformationRule([0, 1, 2, 3, 4, 5], 7),
    BravaisType.TETRAGONAL: DeformationRule([0, 2, 3, 5], 7),
    BravaisType.ORTHORHOMBIC: DeformationRule([0, 1, 2, 3, 4, 5], 9),
    BravaisType.MONOCLINIC: DeformationRule([0, 1, 2, 3, 4, 5], 13),
    BravaisType.TRICLINIC: DeformationRule([0, 1, 2, 3, 4, 5], 21),
}


# Voigt index -> (row, col) of the 3x3 tensor: xx, yy, zz, yz, xz, xy
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def get_cart_deformed_cell(state: SimState, axis: int = 0, size: float = 1.0) -> SimState:
    """Deform a unit cell and scale atomic positions accordingly.

    Args:
        state: SimState containing positions, mass, and cell
        axis: Direction of deformation:
            - 0,1,2 for x,y,z cartesian deformations
            - 3,4,5 for yz,xz,xy shear deformations
        size: Deformation magnitude

    Returns:
        SimState: New state with deformed cell and scaled positions

    Raises:
        ValueError: If axis is not in range [0-5]
        ValueError: If cell is not a 3x3 tensor
        ValueError: If positions is not a (n_atoms, 3) tensor
    """
    row_vector_cell = state.row_vector_cell.squeeze()
    positions = state.positions
    if not (0 <= axis <= 5):
        raise ValueError("Axis must be between 0 and 5")
    if row_vector_cell.shape != (3, 3):
        raise ValueError("Cell must be a 3x3 tensor")
    if positions.shape[-1] != 3:
        raise ValueError("Positions must have shape (n_atoms, 3)")

    row, col = _VOIGT_PAIRS[axis]
    L = torch.eye(3, dtype=state.dtype, device=state.device)
    L[row, col] += size

    frac_coords = torch.matmul(positions, torch.linalg.inv(row_vector_cell))
    new_cell = torch.matmul(row_vector_cell, L)

    new_state = state.clone()
    new_state.row_vector_cell = new_cell.unsqueeze(0)
    new_state.positions = torch.matmul(frac_coords, new_cell)
    return new_state


def get_elementary_deformations(
    state: SimState,
    n_deform: int = 5,
    max_strain_normal: float = 0.01,
    max_strain_shear: float = 0.06,
    bravais_type: BravaisType | None = None,
) -> list[SimState]:
    """Generate elementary deformations for elastic tensor calculation.

    Creates a series of deformed structures based on the crystal symmetry. The
    deformations are limited to non-equivalent axes of the crystal as determined by its
    Bravais lattice type.

    Args:
        state: SimState containing the base structure to be deformed
        n_deform: Number of deformations per non-equivalent axis
        max_strain_normal: Maximum deformation magnitude
        max_strain_shear: Maximum deformation magnitude
        bravais_type: BravaisType enum specifying the crystal system. If None,
                     defaults to lowest symmetry (triclinic)

    Returns:
        list[SimState]: Deformed structures

    Notes:
        - For normal strains (axes 0,1,2), deformations range from -max_strain_normal to
          +max_strain_normal
        - For shear strains (axes 3,4,5), deformations range from -max_strain_shear to
          +max_strain_shear
        - Deformation axes are:
            0,1,2: x,y,z cartesian deformations
            3,4,5: yz,xz,xy shear deformations
    """
    if n_deform < 1:
        raise ValueError(f"n_deform must be positive, got {n_deform}")
    for name, magnitude in (
        ("max_strain_normal", max_strain_normal),
        ("max_strain_shear", max_strain_shear),
    ):
        if not math.isfinite(magnitude) or magnitude <= 0:
            raise ValueError(f"{name} must be finite and positive, got {magnitude}")
    axes = _DEFORMATION_RULES[bravais_type or BravaisType.TRICLINIC].axes
    deformed_states = []
    for axis in axes:
        max_strain = max_strain_normal if axis < 3 else max_strain_shear
        # Symmetric strains around zero, skipping zero strain
        strains = torch.linspace(
            -max_strain, max_strain, n_deform, device=state.device, dtype=state.dtype
        )
        deformed_states += [
            get_cart_deformed_cell(state=state, axis=axis, size=strain)
            for strain in strains[strains != 0]
        ]
    return deformed_states


def get_strain(
    deformed_state: SimState, reference_state: SimState | None = None
) -> torch.Tensor:
    """Calculate strain tensor in Voigt notation.

    Computes the strain tensor as a 6-component vector following Voigt notation.
    The calculation is performed relative to a reference (undeformed) state.

    Args:
        deformed_state: SimState containing the deformed configuration
        reference_state: Optional reference (undeformed) state. If None,
            uses deformed_state as reference.

    Returns:
        torch.Tensor: 6-component strain vector [εxx, εyy, εzz, εyz, εxz, εxy]
            following Voigt notation

    Notes:
        The strain is computed as ε = (u + u^T)/2 where u = M^(-1)ΔM,
        with M being the cell matrix and ΔM the cell difference.

        Voigt notation mapping:
        - ε[0] = εxx = u[0,0]
        - ε[1] = εyy = u[1,1]
        - ε[2] = εzz = u[2,2]
        - ε[3] = εyz = u[2,1]
        - ε[4] = εxz = u[2,0]
        - ε[5] = εxy = u[1,0]
    """
    if reference_state is None:
        reference_state = deformed_state
    deformed_cell = deformed_state.row_vector_cell.squeeze()
    reference_cell = reference_state.row_vector_cell.squeeze()

    # Displacement gradient u = M^(-1)ΔM, symmetrized to ε = (u + u^T)/2 by the
    # conversion to Voigt notation
    u = torch.linalg.inv(reference_cell) @ (deformed_cell - reference_cell)
    return full_3x3_to_voigt_6_stress(u)


def voigt_6_to_full_3x3_stress(stress_voigt: torch.Tensor) -> torch.Tensor:
    """Convert a 6-component stress vector in Voigt notation to a 3x3 matrix.

    Args:
        stress_voigt: Tensor of shape (..., 6) containing stress components
                     [σxx, σyy, σzz, σyz, σxz, σxy] in Voigt notation

    Returns:
        torch.Tensor: Of shape (..., 3, 3) containing the full stress matrix
    """
    voigt_idx = torch.tensor([[0, 5, 4], [5, 1, 3], [4, 3, 2]])  # of each (row, col)
    return stress_voigt[..., voigt_idx.to(stress_voigt.device)]


def full_3x3_to_voigt_6_stress(stress: torch.Tensor) -> torch.Tensor:
    """Form a 6 component stress vector in Voigt notation from a 3x3 matrix.

    Args:
        stress: Tensor of shape (..., 3, 3) containing stress components

    Returns:
        torch.Tensor: 6-component stress vector [σxx, σyy, σzz, σyz, σxz, σxy]
                     following Voigt notation
    """
    stress = (stress + stress.mT) / 2  # ensure the tensor is symmetric
    rows, cols = zip(*_VOIGT_PAIRS, strict=True)
    return stress[..., rows, cols]


_PRESSURE_CORRECTIONS = {
    BravaisType.CUBIC: (-1, 1, -1),
    BravaisType.HEXAGONAL: (-1, 1, 1, -1, -1),
    BravaisType.TRIGONAL: (-1, 1, 1, 0, 0, -1, -1),
    BravaisType.TETRAGONAL: (-1, 1, 1, 0, -1, -1, -1),
    BravaisType.ORTHORHOMBIC: (-1, 1, 1, -1, 1, -1, -1, -1, -1),
    BravaisType.MONOCLINIC: (-1, 1, 1, 0, -1, 1, 0, -1, 0, -1, 0, -1, -1),
    # Upper triangle in row order.
    BravaisType.TRICLINIC: tuple(
        -1 if row == col else int(col < 3) for row in range(6) for col in range(row, 6)
    ),
}


def get_elastic_coeffs(
    state: SimState,
    deformed_states: list[SimState],
    stresses: torch.Tensor,
    base_pressure: torch.Tensor,
    bravais_type: BravaisType = BravaisType.TRICLINIC,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Calculate elastic tensor from stress-strain relationships.

    Computes the elastic tensor by fitting stress-strain relations to a set of
    linear equations built from crystal symmetry and deformation data.

    Args:
        state: SimState containing reference structure
        deformed_states: List of deformed SimStates with calculated stresses
        stresses: Tensor of shape (n_states, 6) containing stress components for each
                 state
        base_pressure: Reference pressure of the base state, -tr(sigma) / 3, positive
            under compression
        bravais_type (BravaisType): Crystal system. Defaults to Triclinic (lowest
            symmetry).

    Returns:
        tuple containing:
        - torch.Tensor: Cij elastic constants
        - tuple containing:
            - torch.Tensor: Bij Birch coefficients
            - torch.Tensor: Residuals from least squares fit
            - torch.Tensor: Rank of solution
            - torch.Tensor: Singular values

    Notes:
        The elastic tensor is calculated as Cij = Bij - P, where:
        - Bij are the Birch coefficients from least squares fitting
        - P is a pressure-dependent correction specific to each symmetry

        Stress and strain are related by: σᵢ = Σⱼ Cᵢⱼ εⱼ
    """
    strains = [
        get_strain(deformed, reference_state=state) for deformed in deformed_states
    ]

    # Remove the ambient stress, -P on the diagonal, so that stresses are relative to
    # the reference state
    corrected_stresses = stresses.clone()
    corrected_stresses[:, :3] += base_pressure

    # Stack the equation matrices of all deformations into one least squares problem
    eq_matrix = _equation_matrix(torch.stack(strains), bravais_type).flatten(0, 1)
    stress_vector = corrected_stresses.reshape(-1)
    Bij, residuals, rank, singular_values = torch.linalg.lstsq(eq_matrix, stress_vector)
    # CUDA's gels driver assumes full column rank and does not report it.
    if not rank.numel():
        rank = torch.linalg.matrix_rank(eq_matrix)

    # Calculate elastic constants with pressure correction. Each vector follows the
    # column order of the equation matrix: -p for C11, C22, C33, C44, C55 and C66,
    # +p for C12, C13 and C23, and 0 for every other constant.
    signs = Bij.new_tensor(_PRESSURE_CORRECTIONS[bravais_type])
    Cij = Bij - base_pressure * signs

    return Cij, (Bij, residuals, rank, singular_values)


def get_elastic_tensor_from_coeffs(  # noqa: C901, PLR0915
    Cij: torch.Tensor,
    bravais_type: BravaisType,
) -> torch.Tensor:
    """Convert the symmetry-reduced elastic constants to full 6x6 elastic tensor.

    Args:
        Cij: Tensor containing independent elastic constants for the given symmetry
        bravais_type: Crystal system determining the symmetry rules

    Returns:
        torch.Tensor: Full 6x6 elastic tensor with all components

    Notes:
        The mapping follows Voigt notation where:
        1 = xx, 2 = yy, 3 = zz, 4 = yz, 5 = xz, 6 = xy

        The number of independent constants varies by symmetry:
        - Cubic: 3 (C11, C12, C44)
        - Hexagonal: 5 (C11, C12, C13, C33, C44)
        - Trigonal: 7 (C11, C12, C13, C14, C15, C33, C44)
        - Tetragonal: 7 (C11, C12, C13, C16, C33, C44, C66)
        - Orthorhombic: 9 (C11, C12, C13, C22, C23, C33, C44, C55, C66)
        - Monoclinic: 13 constants (C11, C12, C13, C15, C22, C23, C25, C33,
            C35, C44, C46, C55, C66)
        - Triclinic: 21 constants
    """
    C = torch.zeros((6, 6), dtype=Cij.dtype, device=Cij.device)

    if bravais_type == BravaisType.TRICLINIC:
        if len(Cij) != 21:
            raise ValueError(
                f"Triclinic symmetry requires 21 independent constants, "
                f"but got {len(Cij)}"
            )
        idx = 0
        for i in range(6):
            for j in range(i, 6):
                C[i, j] = C[j, i] = Cij[idx]
                idx += 1

    elif bravais_type == BravaisType.CUBIC:
        C11, C12, C44 = Cij
        diag = torch.stack([C11, C11, C11, C44, C44, C44])
        C.diagonal().copy_(diag)
        C[0, 1] = C[1, 0] = C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C12

    elif bravais_type == BravaisType.HEXAGONAL:
        C11, C12, C13, C33, C44 = Cij
        C.diagonal().copy_(torch.stack([C11, C11, C33, C44, C44, (C11 - C12) / 2]))
        C[0, 1] = C[1, 0] = C12
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C13

    elif bravais_type == BravaisType.TRIGONAL:
        C11, C12, C13, C14, C15, C33, C44 = Cij
        C.diagonal().copy_(torch.stack([C11, C11, C33, C44, C44, (C11 - C12) / 2]))
        C[0, 1] = C[1, 0] = C12
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C13
        C[0, 3] = C[3, 0] = C14
        C[0, 4] = C[4, 0] = C15
        C[1, 3] = C[3, 1] = -C14
        C[1, 4] = C[4, 1] = -C15
        C[3, 5] = C[5, 3] = -C15
        C[4, 5] = C[5, 4] = C14

    elif bravais_type == BravaisType.TETRAGONAL:
        C11, C12, C13, C16, C33, C44, C66 = Cij
        C.diagonal().copy_(torch.stack([C11, C11, C33, C44, C44, C66]))
        C[0, 1] = C[1, 0] = C12
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C13
        C[0, 5] = C[5, 0] = C16
        C[1, 5] = C[5, 1] = -C16

    elif bravais_type == BravaisType.ORTHORHOMBIC:
        C11, C12, C13, C22, C23, C33, C44, C55, C66 = Cij
        C.diagonal().copy_(torch.stack([C11, C22, C33, C44, C55, C66]))
        C[0, 1] = C[1, 0] = C12
        C[0, 2] = C[2, 0] = C13
        C[1, 2] = C[2, 1] = C23

    elif bravais_type == BravaisType.MONOCLINIC:
        C11, C12, C13, C15, C22, C23, C25, C33, C35, C44, C46, C55, C66 = Cij
        C.diagonal().copy_(torch.stack([C11, C22, C33, C44, C55, C66]))
        C[0, 1] = C[1, 0] = C12
        C[0, 2] = C[2, 0] = C13
        C[0, 4] = C[4, 0] = C15
        C[1, 2] = C[2, 1] = C23
        C[1, 4] = C[4, 1] = C25
        C[2, 4] = C[4, 2] = C35
        C[3, 5] = C[5, 3] = C46

    return C


def calculate_elastic_tensor(
    state: SimState,
    model: ModelLike,
    *,
    bravais_type: BravaisType | Sequence[BravaisType] = BravaisType.TRICLINIC,
    max_strain_normal: float = 0.01,
    max_strain_shear: float = 0.06,
    n_deform: int = 5,
    batching: Literal["auto"] | Batching | BatchPlan | None = "auto",
    pbar: bool | dict[str, Any] = False,
) -> torch.Tensor:
    """Calculate the elastic tensors of the systems of a state.

    The stresses of every system's deformed cells and of its undeformed reference
    come from one batched static calculation, so ``state`` can be any ``SimState``
    and needs no stress of its own.

    Args:
        state: SimState containing the reference structures, usually relaxed ones
        model: Model to use for stress calculation, or one ``ProcessModel`` per device
        bravais_type: Bravais type of the structures, or one per system. It sets the
            deformations applied and the symmetry the fit imposes. The default
            triclinic fit is valid for every crystal. :func:`get_bravais_type` detects
            a type from the lattice alone, so check that the atomic basis shares the
            lattice symmetry before relying on it.
        max_strain_normal: Maximum normal strain
        max_strain_shear: Maximum shear strain
        n_deform: Number of deformations
        batching: As for :func:`torch_sim.static`. Pass ``Batching`` to plan after
            generating the deformations.
            A fixed ``BatchPlan`` must cover all undeformed references first,
            followed by each system's ``get_elementary_deformations`` in input
            order. A plan for ``state`` alone omits the deformations.
        pbar: Show a progress bar. If True, displays default progress bar.
            If a dict, passed as kwargs to tqdm. Defaults to False.

    Returns:
        torch.Tensor: Elastic tensors in Voigt notation, shape (n_systems, 6, 6)
    """
    require_full_pbc(state, "Elastic tensor calculation")
    if not as_replicas(model)[0].compute_stress:
        raise ValueError("Model must compute stress for elastic tensor calculation")
    n_systems = state.n_systems
    if isinstance(bravais_type, str):
        bravais_types = [BravaisType(bravais_type)] * n_systems
    else:
        bravais_types = [BravaisType(system_type) for system_type in bravais_type]
    if len(bravais_types) != n_systems:
        raise ValueError(
            f"bravais_type must have {n_systems} values, got {len(bravais_types)}"
        )

    # plain states: optimizer or MD attributes play no role in the static calculation,
    # and neither do random streams, which the deformed copies of a system would share
    systems = SimState.from_state(state, _rng_streams=None).split()
    deformations = [
        get_elementary_deformations(
            system,
            n_deform=n_deform,
            max_strain_normal=max_strain_normal,
            max_strain_shear=max_strain_shear,
            bravais_type=system_type,
        )
        for system, system_type in zip(systems, bravais_types, strict=True)
    ]

    # Stresses of all references and deformations from one batched static calculation
    properties_list = ts.static(
        system=ts.concatenate_states([*systems, *itertools.chain(*deformations)]),
        model=model,
        batching=batching,
        pbar=pbar,
    )
    # static runs on the model's device and dtype, the fit on the state's
    stresses = torch.stack([props["stress"].squeeze() for props in properties_list]).to(
        device=state.device, dtype=state.dtype
    )

    elastic_tensors = []
    n_done = n_systems
    for system_idx, (system, system_type) in enumerate(
        zip(systems, bravais_types, strict=True)
    ):
        n_deformations = len(deformations[system_idx])
        deformed_stresses = full_3x3_to_voigt_6_stress(
            stresses[n_done : n_done + n_deformations]
        )
        n_done += n_deformations
        ref_pressure = -torch.trace(stresses[system_idx]) / 3
        C_ij, (_, _, rank, _) = get_elastic_coeffs(
            system, deformations[system_idx], deformed_stresses, ref_pressure, system_type
        )
        if rank < C_ij.numel():
            raise ValueError(
                f"Elastic fit for system {system_idx} has rank {int(rank)}, expected "
                f"{C_ij.numel()}. Increase the strain magnitudes or use float64."
            )
        elastic_tensors.append(get_elastic_tensor_from_coeffs(C_ij, system_type))
    return torch.stack(elastic_tensors)


class ElasticModuli(NamedTuple):
    """Voigt-Reuss-Hill averaged elastic moduli, each of shape ``C.shape[:-2]``."""

    bulk: torch.Tensor  # K_VRH, in the elastic tensor's units
    shear: torch.Tensor  # G_VRH, in the elastic tensor's units
    poisson: torch.Tensor  # Poisson's ratio v_VRH, dimensionless
    pugh: torch.Tensor  # Pugh's ratio K_VRH / G_VRH, dimensionless


def calculate_elastic_moduli(C: torch.Tensor | np.ndarray) -> ElasticModuli:
    """Calculate elastic moduli from elastic tensors.

    Args:
        C: Elastic tensors in Voigt notation, shape (..., 6, 6), e.g. the
            (n_systems, 6, 6) of :func:`calculate_elastic_tensor` or a single (6, 6)

    Returns:
        ElasticModuli: Bulk and shear modulus, Poisson's and Pugh's ratio, each of
            shape (...), e.g. (n_systems,), or 0-d for a single tensor
    """
    C = torch.as_tensor(C)
    if C.shape[-2:] != (6, 6):
        raise ValueError(f"C must have shape (..., 6, 6), got {tuple(C.shape)}")
    C11, C22, C33 = C[..., 0, 0], C[..., 1, 1], C[..., 2, 2]
    C12, C23, C31 = C[..., 0, 1], C[..., 1, 2], C[..., 2, 0]
    C44, C55, C66 = C[..., 3, 3], C[..., 4, 4], C[..., 5, 5]

    S = torch.linalg.inv(C)  # compliance tensor
    S11, S22, S33 = S[..., 0, 0], S[..., 1, 1], S[..., 2, 2]
    S12, S23, S31 = S[..., 0, 1], S[..., 1, 2], S[..., 2, 0]
    S44, S55, S66 = S[..., 3, 3], S[..., 4, 4], S[..., 5, 5]

    # Voigt averaging (upper bound)
    K_V = (1 / 9) * ((C11 + C22 + C33) + 2 * (C12 + C23 + C31))
    G_V = (1 / 15) * ((C11 + C22 + C33) - (C12 + C23 + C31) + 3 * (C44 + C55 + C66))

    # Reuss averaging (lower bound)
    K_R = 1 / ((S11 + S22 + S33) + 2 * (S12 + S23 + S31))
    G_R = 15 / (4 * (S11 + S22 + S33) - 4 * (S12 + S23 + S31) + 3 * (S44 + S55 + S66))

    # Voigt-Reuss-Hill averages
    K_VRH = (K_V + K_R) / 2
    G_VRH = (G_V + G_R) / 2
    v_VRH = (3 * K_VRH - 2 * G_VRH) / (6 * K_VRH + 2 * G_VRH)
    return ElasticModuli(K_VRH, G_VRH, v_VRH, K_VRH / G_VRH)
