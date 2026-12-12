"""Soft sphere potential model.

V(r) = ε/α * (1 - r/σ)^α  for r < σ,  else 0
"""

from __future__ import annotations

import functools
from collections.abc import Callable  # noqa: TC003

import torch

from torch_sim.models.pair_potential import PairPotentialModel
from torch_sim.neighbors import torchsim_nl


def soft_sphere_pair(
    dr: torch.Tensor,
    zi: torch.Tensor,  # noqa: ARG001
    zj: torch.Tensor,  # noqa: ARG001
    *,
    sigma: torch.Tensor | float = 1.0,
    epsilon: torch.Tensor | float = 1.0,
    alpha: torch.Tensor | float = 2.0,
) -> torch.Tensor:
    """Soft-sphere repulsive pair energy (zero beyond sigma).

    V(r) = ε/α * (1 - r/σ)^α  for r < σ,  else 0

    Args:
        dr: Pairwise distances, shape [n_pairs].
        zi: Atomic numbers of first atoms (unused).
        zj: Atomic numbers of second atoms (unused).
        sigma: Interaction diameter / cutoff. Defaults to 1.0.
        epsilon: Energy scale. Defaults to 1.0.
        alpha: Repulsion exponent. Defaults to 2.0.

    Returns:
        Pair energies, shape [n_pairs].
    """
    within_cutoff = dr < sigma
    base = torch.where(within_cutoff, 1.0 - dr / sigma, torch.ones_like(dr))
    energy = epsilon / alpha * base.pow(alpha)
    return torch.where(within_cutoff, energy, torch.zeros_like(energy))


def soft_sphere_pair_force(
    dr: torch.Tensor,
    zi: torch.Tensor,  # noqa: ARG001
    zj: torch.Tensor,  # noqa: ARG001
    *,
    sigma: torch.Tensor | float = 1.0,
    epsilon: torch.Tensor | float = 1.0,
    alpha: torch.Tensor | float = 2.0,
) -> torch.Tensor:
    """Soft-sphere pair force magnitude, F(r) = (ε/σ) (1 - r/σ)^(α-1) for r < σ, else 0.

    Args match :func:`soft_sphere_pair`.
    """
    force = (epsilon / sigma) * (1.0 - (dr / sigma)).pow(alpha - 1)
    return torch.where(dr < sigma, force, torch.zeros_like(force))


class MultiSoftSpherePairFn(torch.nn.Module):
    """Species-dependent soft-sphere pair energy function.

    Holds per-species-pair parameter matrices and looks up sigma, epsilon, and alpha
    for each interacting pair via their atomic numbers.  Pass an instance to
    :class:`PairPotentialModel`.

    Example::

        fn = MultiSoftSpherePairFn(
            atomic_numbers=torch.tensor([18, 36]),  # Ar and Kr
            sigma_matrix=torch.tensor([[3.4, 3.6], [3.6, 3.7]]),
            epsilon_matrix=torch.tensor([[0.01, 0.012], [0.012, 0.014]]),
        )
        model = PairPotentialModel(pair_fn=fn, cutoff=float(fn.sigma_matrix.max()))
    """

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        sigma_matrix: torch.Tensor,
        epsilon_matrix: torch.Tensor,
        alpha_matrix: torch.Tensor | None = None,
    ) -> None:
        """Initialize species-dependent soft-sphere parameters.

        Args:
            atomic_numbers: 1-D tensor of the unique atomic numbers present, used to
                map ``zi``/``zj`` to row/column indices. Shape: [n_species].
            sigma_matrix: Symmetric matrix of interaction diameters. Shape:
                [n_species, n_species].
            epsilon_matrix: Symmetric matrix of energy scales. Shape:
                [n_species, n_species].
            alpha_matrix: Symmetric matrix of repulsion exponents. If None, defaults
                to 2.0 for all pairs. Shape: [n_species, n_species].
        """
        super().__init__()
        n = len(atomic_numbers)
        if sigma_matrix.shape != (n, n):
            raise ValueError(f"sigma_matrix must have shape ({n}, {n})")
        if epsilon_matrix.shape != (n, n):
            raise ValueError(f"epsilon_matrix must have shape ({n}, {n})")
        if alpha_matrix is not None and alpha_matrix.shape != (n, n):
            raise ValueError(f"alpha_matrix must have shape ({n}, {n})")

        self.atomic_numbers: torch.Tensor
        self.register_buffer("atomic_numbers", atomic_numbers)
        self.sigma_matrix = sigma_matrix
        self.epsilon_matrix = epsilon_matrix
        self.alpha_matrix = (
            alpha_matrix if alpha_matrix is not None else torch.full_like(sigma_matrix, 2)
        )
        max_z = int(atomic_numbers.max().item()) + 1
        z_to_idx = torch.zeros(max_z, dtype=torch.long, device=atomic_numbers.device)
        z_to_idx[atomic_numbers.long()] = torch.arange(n, device=atomic_numbers.device)
        self.z_to_idx: torch.Tensor
        self.register_buffer("z_to_idx", z_to_idx)

    def forward(
        self, dr: torch.Tensor, zi: torch.Tensor, zj: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-pair soft-sphere energies using species lookup.

        Args:
            dr: Pairwise distances, shape [n_pairs].
            zi: Atomic numbers of first atoms, shape [n_pairs].
            zj: Atomic numbers of second atoms, shape [n_pairs].

        Returns:
            Pair energies, shape [n_pairs].
        """
        for z in (zi, zj):
            if not (known := torch.isin(z, self.atomic_numbers)).all():
                raise ValueError(
                    f"No soft-sphere parameters for atomic numbers "
                    f"{z[~known].unique().tolist()}, only for "
                    f"{self.atomic_numbers.tolist()}"
                )
        idx_i, idx_j = self.z_to_idx[zi], self.z_to_idx[zj]
        return soft_sphere_pair(
            dr,
            zi,
            zj,
            sigma=self.sigma_matrix[idx_i, idx_j],
            epsilon=self.epsilon_matrix[idx_i, idx_j],
            alpha=self.alpha_matrix[idx_i, idx_j],
        )


class SoftSphereModel(PairPotentialModel):
    """Soft-sphere repulsive pair potential model.

    Convenience subclass that fixes the pair function to :func:`soft_sphere_pair`
    so the caller only needs to supply ``sigma``, ``epsilon``, and ``alpha``.

    Example::

        model = SoftSphereModel(
            sigma=3.405,
            epsilon=0.0104,
            alpha=2.0,
            compute_forces=True,
        )
        results = model(sim_state)
    """

    def __init__(
        self,
        sigma: float = 1.0,
        epsilon: float = 1.0,
        alpha: float = 2.0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        *,
        compute_forces: bool = True,
        compute_stress: bool = False,
        per_atom_energies: bool = False,
        per_atom_stresses: bool = False,
        neighbor_list_fn: Callable = torchsim_nl,
        cutoff: float | None = None,
        retain_graph: bool = False,
    ) -> None:
        """Initialize the soft sphere model.

        Args:
            sigma: Effective particle diameter. Defaults to 1.0.
            epsilon: Energy scale parameter. Defaults to 1.0.
            alpha: Repulsion exponent. Defaults to 2.0.
            device: Device for computations. Defaults to CPU.
            dtype: Floating-point dtype. Defaults to torch.float64.
            compute_forces: Whether to compute atomic forces. Defaults to True.
            compute_stress: Whether to compute the stress tensor. Defaults to False.
            per_atom_energies: Whether to return per-atom energies. Defaults to False.
            per_atom_stresses: Whether to return per-atom stresses. Defaults to False.
            neighbor_list_fn: Neighbor-list constructor. Defaults to torchsim_nl.
            cutoff: Interaction cutoff. Defaults to sigma.
            retain_graph: Keep computation graph for differentiable simulation.
        """
        self.sigma = sigma
        self.epsilon = epsilon
        self.alpha = alpha

        pair_fn = functools.partial(
            soft_sphere_pair, sigma=sigma, epsilon=epsilon, alpha=alpha
        )
        super().__init__(
            pair_fn=pair_fn,
            cutoff=cutoff if cutoff is not None else sigma,
            device=device,
            dtype=dtype,
            compute_forces=compute_forces,
            compute_stress=compute_stress,
            per_atom_energies=per_atom_energies,
            per_atom_stresses=per_atom_stresses,
            neighbor_list_fn=neighbor_list_fn,
            reduce_to_half_list=True,
            retain_graph=retain_graph,
        )


class SoftSphereMultiModel(PairPotentialModel):
    """Multi-species soft-sphere potential model.

    Uses :class:`MultiSoftSpherePairFn` internally
    to look up per-species-pair parameters from matrices.

    Example::

        model = SoftSphereMultiModel(
            atomic_numbers=torch.tensor([18, 36]),
            sigma_matrix=torch.tensor([[1.0, 0.8], [0.8, 0.6]]),
            epsilon_matrix=torch.tensor([[1.0, 0.5], [0.5, 2.0]]),
            compute_forces=True,
        )
        results = model(sim_state)
    """

    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        sigma_matrix: torch.Tensor | float = 1.0,
        epsilon_matrix: torch.Tensor | float = 1.0,
        alpha_matrix: torch.Tensor | float = 2.0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        *,
        compute_forces: bool = True,
        compute_stress: bool = False,
        per_atom_energies: bool = False,
        per_atom_stresses: bool = False,
        neighbor_list_fn: Callable = torchsim_nl,
        cutoff: float | None = None,
        retain_graph: bool = False,
    ) -> None:
        """Initialize the multi-species soft sphere model.

        Args:
            atomic_numbers: Atomic numbers of atoms in the system. May contain
                duplicates; only the sorted unique values are used to define
                species and determine matrix dimensions.
            sigma_matrix: Symmetric matrix of interaction diameters.
                Shape [n_species, n_species]; a float applies to all pairs.
                Defaults to 1.0.
            epsilon_matrix: Symmetric matrix of energy scales.
                Shape [n_species, n_species]; a float applies to all pairs.
                Defaults to 1.0.
            alpha_matrix: Symmetric matrix of repulsion exponents.
                Shape [n_species, n_species]; a float applies to all pairs.
                Defaults to 2.0.
            device: Device for computations. Defaults to CPU.
            dtype: Floating-point dtype. Defaults to torch.float64.
            compute_forces: Whether to compute atomic forces. Defaults to True.
            compute_stress: Whether to compute the stress tensor. Defaults to False.
            per_atom_energies: Whether to return per-atom energies. Defaults to False.
            per_atom_stresses: Whether to return per-atom stresses. Defaults to False.
            neighbor_list_fn: Neighbor-list constructor. Defaults to torchsim_nl.
            cutoff: Interaction cutoff. Defaults to max of sigma_matrix.
            retain_graph: Keep computation graph for differentiable simulation.
        """
        unique_z = torch.unique(atomic_numbers).long()  # sorted
        self.n_species = n_species = len(unique_z)
        model_device = device or torch.device("cpu")

        def as_matrix(value: torch.Tensor | float) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                return value.to(dtype=dtype, device=model_device)
            shape = (n_species, n_species)
            return torch.full(shape, value, dtype=dtype, device=model_device)

        pair_fn = MultiSoftSpherePairFn(  # validates the matrix shapes
            atomic_numbers=unique_z.to(device=model_device),
            sigma_matrix=as_matrix(sigma_matrix),
            epsilon_matrix=as_matrix(epsilon_matrix),
            alpha_matrix=as_matrix(alpha_matrix),
        )
        self.sigma_matrix = pair_fn.sigma_matrix
        self.epsilon_matrix = pair_fn.epsilon_matrix
        self.alpha_matrix = pair_fn.alpha_matrix
        for matrix_name in ("sigma_matrix", "epsilon_matrix", "alpha_matrix"):
            matrix = getattr(self, matrix_name)
            if not torch.allclose(matrix, matrix.T):
                raise ValueError(f"{matrix_name} is not symmetric")

        super().__init__(
            pair_fn=pair_fn,
            cutoff=cutoff or float(self.sigma_matrix.detach().max()),
            device=device,
            dtype=dtype,
            compute_forces=compute_forces,
            compute_stress=compute_stress,
            per_atom_energies=per_atom_energies,
            per_atom_stresses=per_atom_stresses,
            neighbor_list_fn=neighbor_list_fn,
            reduce_to_half_list=True,
            retain_graph=retain_graph,
        )
