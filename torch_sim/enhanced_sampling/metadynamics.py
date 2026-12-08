"""Bias potentials for RMSD metadynamics.

Two composable biases from Grimme's RMSD metadynamics (10.1021/acs.jctc.9b00143):
a static log-Fermi confining wall and a history-dependent Gaussian bias on the
RMSD to earlier structures. Both are
:class:`~torch_sim.models.interface.ModelInterface` subclasses, so they layer
onto any model through :class:`~torch_sim.models.interface.SumModel`::

    bias = RMSDBiasModel(k_push=0.5, alpha=1.5, update_interval=1000)
    biased_model = SumModel(mace_model, bias)

Parameters use TorchSim's units (eV, Angstrom). To reuse xtb/CREST inputs given
in Hartree and Bohr, multiply energies by ``UnitConversion.Hartree_to_eV`` and
inverse squared lengths by ``UnitConversion.Ang_to_Bohr ** 2``.

Notes:
    Both biases act on the raw Cartesian positions and ignore the cell, so they
    suit molecules and clusters (TorchSim's NVT integrators never wrap
    positions). They contribute no stress.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from torch_sim.models.interface import ModelInterface


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch_sim.state import SimState


class LogFermiWallModel(ModelInterface):
    """Spherical confining wall with a log-Fermi profile.

    Each atom feels ``k_wall * log(1 + exp(beta * (r - radius)))``, where ``r``
    is its distance from the wall center. The penalty is negligible inside the
    radius and turns linear outside, so the inward force saturates at
    ``k_wall * beta`` instead of diverging. xtb uses the same form with
    ``k_wall = kB * T`` and defaults of T = 300 K (0.026 eV) and
    beta = 6/Bohr (11.3/Angstrom).

    Args:
        radius: Wall radius in Angstrom, a positive scalar shared by all
            systems or one value per system.
        k_wall: Wall strength in eV, positive, scalar or per system.
        beta: Wall steepness in 1/Angstrom, positive, scalar or per system.
        center: Wall center in Angstrom with shape [3] (shared) or
            [n_systems, 3]. Defaults to the origin, as xtb's ``center=zero``
            default; pass the center of mass for xtb's ``center=mass``.
        energy_label: Extra output key that also carries this wall's energy, so
            it survives SumModel and lands on the state (e.g.
            ``state.log_fermi_wall_energy``). Defaults to "log_fermi_wall_energy".
        device: Device for computations. Defaults to CPU.
        dtype: Floating-point dtype. Defaults to torch.float64.
    """

    def __init__(
        self,
        radius: float | Sequence[float] | torch.Tensor,
        *,
        k_wall: float | Sequence[float] | torch.Tensor,
        beta: float | Sequence[float] | torch.Tensor,
        center: torch.Tensor | Sequence[float] | Sequence[Sequence[float]] | None = None,
        energy_label: str = "log_fermi_wall_energy",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the log-Fermi wall."""
        super().__init__()
        self._device = device or torch.device("cpu")
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self.radius = _positive(radius, "radius", device, dtype)
        self.k_wall = _positive(k_wall, "k_wall", device, dtype)
        self.beta = _positive(beta, "beta", device, dtype)
        center = torch.as_tensor(
            [0.0, 0.0, 0.0] if center is None else center, device=device, dtype=dtype
        )
        if center.shape[-1:] != (3,) or center.ndim not in {1, 2}:
            raise ValueError(
                f"center must have shape [3] or [n_systems, 3], got {center.shape}"
            )
        self.center = center.reshape(-1, 3)
        self.energy_label = energy_label

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return wall energies [n_systems] and analytic forces [n_atoms, 3]."""
        n_systems, system_idx = state.n_systems, state.system_idx
        center = _per_system(self.center.to(state.positions), n_systems, "center")
        center = center[system_idx]
        radius, k_wall, beta = (
            _per_system(param.to(state.positions), n_systems, name)[system_idx]
            for param, name in (
                (self.radius, "radius"),
                (self.k_wall, "k_wall"),
                (self.beta, "beta"),
            )
        )
        dvec = state.positions - center
        dist = dvec.norm(dim=-1)
        arg = beta * (dist - radius)
        # log(1 + exp(arg)) without softplus's linear switch at arg > 20, which
        # makes the energy jump by k_wall * log1p(exp(-20)) ~ 2e-9 * k_wall
        atom_energy = k_wall * torch.logaddexp(arg, torch.zeros_like(arg))
        energy = dist.new_zeros(n_systems).index_add(0, system_idx, atom_energy)
        # dV/dr = k_wall * beta * sigmoid(arg); an atom at the center feels no force
        d_energy_d_dist = k_wall * beta * torch.sigmoid(arg)
        forces = -(d_energy_d_dist / dist.clamp_min(1e-12)).unsqueeze(-1) * dvec
        return {"energy": energy, "forces": forces, self.energy_label: energy}


def _positive(
    values: float | Sequence[float] | torch.Tensor,
    name: str,
    device: torch.device | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``values`` as a 1D tensor, checking that all are positive."""
    tensor = torch.as_tensor(values, device=device, dtype=dtype).reshape(-1)
    if not (tensor > 0).all():
        raise ValueError(f"{name} must be positive, got {tensor.tolist()}")
    return tensor


def _per_system(values: torch.Tensor, n_systems: int, name: str) -> torch.Tensor:
    """Expand a shared or per-system parameter [1 or n_systems, ...] to n_systems."""
    if len(values) not in {1, n_systems}:
        raise ValueError(f"{name} has {len(values)} values for {n_systems} systems")
    return values.expand(n_systems, *values.shape[1:])


def _centered(
    positions: torch.Tensor, system_idx: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Subtract each system's centroid from its atoms' positions."""
    sums = positions.new_zeros(len(counts), 3).index_add(0, system_idx, positions)
    return positions - (sums / counts.unsqueeze(-1))[system_idx]


def _kabsch(
    current: torch.Tensor, refs: torch.Tensor, system_idx: torch.Tensor, n_systems: int
) -> torch.Tensor:
    """Proper rotations that best align centered ``current`` onto each reference.

    Args:
        current: Centered positions [n_atoms, 3].
        refs: Centered references [n_refs, n_atoms, 3].
        system_idx: System index of each atom [n_atoms].
        n_systems: Number of systems.

    Returns:
        Rotations [n_refs, n_systems, 3, 3] with ``rot @ current ~ refs``.
    """
    outer = current.unsqueeze(-1) * refs.unsqueeze(-2)  # [n_refs, n_atoms, 3, 3]
    cov = outer.new_zeros(len(refs), n_systems, 3, 3).index_add(1, system_idx, outer)
    u_mat, _, vh_mat = torch.linalg.svd(cov)
    v_mat = vh_mat.mT
    # flip the axis of the smallest singular value if the optimum is a reflection;
    # the triple product avoids linalg.det, which falls back to the CPU on MPS
    rot = v_mat @ u_mat.mT
    det = torch.linalg.vecdot(torch.linalg.cross(rot[..., 0], rot[..., 1]), rot[..., 2])
    ones = torch.ones_like(det)
    v_mat = v_mat * torch.stack([ones, ones, det], dim=-1).unsqueeze(-2)
    return v_mat @ u_mat.mT


class RMSDBiasModel(ModelInterface):
    """History-dependent Gaussian bias on the RMSD to earlier structures.

    Each system feels ``E = sum_i k_push * exp(-alpha * RMSD_i^2)``, where
    ``RMSD_i^2`` is the mean over biased atoms of the squared displacement from
    stored reference ``i`` after removing translation and the best rotation
    (Kabsch). As references accumulate along a trajectory, the bias fills the
    visited basins and pushes the dynamics toward new structures.

    The first call stores the current structure as the only reference and
    returns the bias there, ``k_push`` with zero forces. Every later call
    evaluates the bias and then, unless ``update_interval`` is None, deposits
    the current structure on every ``update_interval``-th call, keeping the
    newest ``n_refs`` references.
    TorchSim integrators call the model once per step plus once at
    initialization, so calls count MD steps. The references belong to the
    first batch's biased atoms (their systems and atomic numbers): :meth:`reset`
    before reusing the model on another batch, and do not use it with
    autobatching, which re-chunks systems between calls.

    Forces come from autograd with the Kabsch rotation held fixed. Where the
    optimal rotation is unique, its derivative does not contribute (envelope
    theorem) and the forces are exact. Keeping the SVD out of the backward pass
    also keeps them finite where it is not: for a structure of three or more
    atoms on an exact line, any rotation about the line is optimal, the RMSD
    has a kink and the forces are one of its one-sided slopes. Any bend
    removes the kink.

    Args:
        k_push: Gaussian height in eV, a scalar shared by all systems or one
            value per system (e.g. replicas run under different settings, as in
            the CREST iMTD schedule).
        alpha: Gaussian width in 1/Angstrom^2, positive, scalar or per system
            like ``k_push``.
        n_refs: Maximum number of stored references. Defaults to 10.
        update_interval: Deposit a reference every this many calls after the
            seeding call, or None to keep only the seeding reference (a static
            bias). References should be far apart in time: deposited every
            step, they trail the trajectory by a few steps and the bias mostly
            pushes the system along its current velocity. CREST deposits
            roughly every picosecond.
        atom_mask: Boolean mask [n_atoms] over the batch's atoms selecting the
            biased atoms; every system needs at least two. Unselected atoms feel
            no bias. Defaults to all atoms.
        energy_label: Extra output key that also carries this bias's energy.
            Defaults to "rmsd_bias_energy".
        device: Device for computations. Defaults to CPU.
        dtype: Floating-point dtype. Defaults to torch.float64.

    Attributes:
        refs: Centered references [n_stored, n_biased_atoms, 3], or None
            before the first call. Saved with ``state_dict`` together with
            ``n_calls``, so a restarted run continues the same bias.
        n_calls: Calls since seeding, which set the deposition phase.
    """

    def __init__(
        self,
        k_push: float | Sequence[float] | torch.Tensor,
        alpha: float | Sequence[float] | torch.Tensor,
        *,
        n_refs: int = 10,
        update_interval: int | None,
        atom_mask: torch.Tensor | None = None,
        energy_label: str = "rmsd_bias_energy",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the RMSD bias."""
        super().__init__()
        if n_refs < 1 or (update_interval is not None and update_interval < 1):
            raise ValueError(f"{n_refs=} and {update_interval=} must be >= 1")
        self._device = device or torch.device("cpu")
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self.k_push = _positive(k_push, "k_push", device, dtype)
        self.alpha = _positive(alpha, "alpha", device, dtype)
        if atom_mask is not None and atom_mask.dtype != torch.bool:
            raise TypeError(f"atom_mask must be a boolean tensor, got {atom_mask.dtype}")
        self.n_refs = n_refs
        self.update_interval = update_interval
        self.atom_mask = atom_mask
        self.energy_label = energy_label
        self.refs: torch.Tensor | None = None
        self.n_calls = 0
        # system and atomic number of each biased atom, and biased atoms per
        # system, in the batch the references belong to
        self._layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def reset(self) -> None:
        """Drop all references so the next call seeds the bias again."""
        self.refs, self.n_calls, self._layout = None, 0, None

    def get_extra_state(self) -> dict[str, Any]:
        """Save the references, their batch layout and the deposition phase."""
        system_idx, atomic_numbers, _ = self._layout or (None, None, None)
        return {
            "refs": self.refs,
            "system_idx": system_idx,
            "atomic_numbers": atomic_numbers,
            "n_calls": self.n_calls,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore what :meth:`get_extra_state` saved, keeping the newest n_refs."""
        refs, system_idx = state["refs"], state["system_idx"]
        atomic_numbers = state["atomic_numbers"]
        self._layout = None
        if refs is not None:  # load_state_dict may map them to another device
            refs = refs[-self.n_refs :].to(self._device, self._dtype)
            system_idx = system_idx.to(self._device)
            atomic_numbers = atomic_numbers.to(self._device)
            self._layout = (system_idx, atomic_numbers, torch.bincount(system_idx))
        self.refs, self.n_calls = refs, state["n_calls"]

    def _biased(self, state: SimState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return positions, system indices and per-system counts of biased atoms.

        The first call after construction or :meth:`reset` fixes the batch
        layout (the system and atomic number of each biased atom) and checks
        the counts; later calls only compare the layout.

        Raises:
            ValueError: If ``k_push`` or ``alpha`` has neither one nor
                ``n_systems`` values, some system has fewer than two biased
                atoms, or the batch layout differs from the stored references'.
        """
        positions, system_idx = state.positions, state.system_idx
        atomic_numbers = state.atomic_numbers
        if self.atom_mask is not None:
            positions, system_idx = positions[self.atom_mask], system_idx[self.atom_mask]
            atomic_numbers = atomic_numbers[self.atom_mask]
        if self._layout is None:
            for param, name in ((self.k_push, "k_push"), (self.alpha, "alpha")):
                _per_system(param, state.n_systems, name)
            counts = torch.bincount(system_idx, minlength=state.n_systems)
            # after centering, one atom has an RMSD of 0 and a constant bias
            if (counts < 2).any():
                sparse = torch.nonzero(counts < 2).flatten().tolist()
                raise ValueError(f"fewer than 2 biased atoms in system(s) {sparse}")
            self._layout = (system_idx.clone(), atomic_numbers.clone(), counts)
        elif not (
            torch.equal(system_idx, self._layout[0])
            and torch.equal(atomic_numbers, self._layout[1])
        ):
            raise ValueError(
                "the batch's biased atoms (their systems and elements) differ from "
                "the stored references' batch; call reset() first"
            )
        return positions, system_idx, self._layout[2]

    @torch.no_grad()
    def push_reference(self, state: SimState) -> None:
        """Store the current structure as a reference, keeping the newest ``n_refs``."""
        positions, system_idx, counts = self._biased(state)
        ref = _centered(positions, system_idx, counts).unsqueeze(0)
        refs = ref if self.refs is None else torch.cat([self.refs, ref])
        self.refs = refs[-self.n_refs :]

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return bias energies [n_systems] and forces [n_atoms, 3].

        Deposits the current structure afterwards on deposition calls.
        """
        if self.refs is None:
            self.push_reference(state)
            # at its own reference each system's bias is k_push, with zero force
            k_push = self.k_push.to(state.positions)
            energy = _per_system(k_push, state.n_systems, "k_push").clone()
            forces = torch.zeros_like(state.positions)
            return {"energy": energy, "forces": forces, self.energy_label: energy}

        positions, system_idx, counts = self._biased(state)
        n_systems = state.n_systems
        refs = self.refs.to(positions)
        with torch.enable_grad():
            positions = positions.detach().requires_grad_()
            current = _centered(positions, system_idx, counts)
            with torch.no_grad():
                rot = _kabsch(current, refs, system_idx, n_systems)
            diff = torch.einsum("rnij,nj->rni", rot[:, system_idx], current) - refs
            sq_dist = diff.pow(2).sum(dim=-1)  # [n_refs, n_atoms]
            msd = sq_dist.new_zeros(len(refs), n_systems).index_add(
                1, system_idx, sq_dist
            )
            msd = msd / counts
            k_push = _per_system(self.k_push.to(msd), n_systems, "k_push")
            alpha = _per_system(self.alpha.to(msd), n_systems, "alpha")
            energy = (k_push * torch.exp(-alpha * msd)).sum(dim=0)
            (grad,) = torch.autograd.grad(energy.sum(), positions)

        if self.atom_mask is None:
            forces = -grad
        else:
            forces = torch.zeros_like(state.positions)
            forces[self.atom_mask] = -grad
        self.n_calls += 1
        if self.update_interval is not None and self.n_calls % self.update_interval == 0:
            self.push_reference(state)
        energy = energy.detach()
        return {"energy": energy, "forces": forces, self.energy_label: energy}
