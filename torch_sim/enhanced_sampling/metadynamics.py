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
    positions). They contribute no stress. When using SumModel, turn off
    per-atom energies on the base model: collective biases do not decompose
    into atomic contributions. Disable autobatching with per-system parameters
    or a reference history, since these depend on the input batch order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from torch_sim.integrators.bxd import BoxedMDState
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import _ADDITIVE_KEYS, ModelInterface
from torch_sim.typing import AtomExtras, SystemExtras


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch_sim.state import SimState


_RESERVED = {
    *_ADDITIVE_KEYS,
    *AtomExtras,
    *SystemExtras,
    *BoxedMDState.__dataclass_fields__,
}


class _BiasModel(ModelInterface):
    """Bias with analytic forces, a labeled energy and no stress."""

    _default_label: str
    _compute_forces, _compute_stress = True, False
    _memory_scales_with = "n_atoms"

    def __init__(
        self, label: str, device: torch.device | None, dtype: torch.dtype
    ) -> None:
        super().__init__()
        if (
            not label
            or label.startswith("_")
            or (label in _RESERVED and label != self._default_label)
            or hasattr(BoxedMDState, label)
        ):
            raise ValueError(f"Reserved energy_label {label!r}")
        self.energy_label = label
        self._device, self._dtype = device or torch.device("cpu"), dtype


class LogFermiWallModel(_BiasModel):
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

    _default_label = SystemExtras.LOG_FERMI_WALL_ENERGY.value

    def __init__(
        self,
        radius: float | Sequence[float] | torch.Tensor,
        *,
        k_wall: float | Sequence[float] | torch.Tensor,
        beta: float | Sequence[float] | torch.Tensor,
        center: torch.Tensor | Sequence[float] | Sequence[Sequence[float]] | None = None,
        energy_label: str = _default_label,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the log-Fermi wall."""
        super().__init__(energy_label, device, dtype)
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
        if not torch.isfinite(center).all():
            raise ValueError("center must be finite")
        self.center = center.detach().reshape(-1, 3).clone()
        self.requires_fixed_batch = any(
            len(value) > 1 for value in (self.center, self.radius, self.k_wall, self.beta)
        )

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return wall energies [n_systems] and analytic forces [n_atoms, 3]."""
        n_systems, system_idx = state.n_systems, state.system_idx
        center, radius, k_wall, beta = (
            _per_system(getattr(self, name).to(state.positions), n_systems, name)[
                system_idx
            ]
            for name in ("center", "radius", "k_wall", "beta")
        )
        dvec = state.positions - center
        dist = dvec.norm(dim=-1)
        arg = beta * (dist - radius)
        # log(1 + exp(arg)) without softplus's linear switch at arg > 20, which
        # makes the energy jump by k_wall * log1p(exp(-20)) ~ 2e-9 * k_wall
        atom_energy = k_wall * torch.logaddexp(arg, torch.zeros_like(arg))
        energy = _sum_per_system(atom_energy, system_idx, n_systems)
        # dV/dr = k_wall * beta * sigmoid(arg); an atom at the center feels no force
        d_energy_d_dist = k_wall * beta * torch.sigmoid(arg)
        forces = -(d_energy_d_dist / dist.masked_fill(dist == 0, 1)).unsqueeze(-1) * dvec
        return {"energy": energy, "forces": forces, self.energy_label: energy}


def _positive(
    values: float | Sequence[float] | torch.Tensor,
    name: str,
    device: torch.device | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``values`` as a 1D tensor, checking that all are positive."""
    tensor = torch.as_tensor(values, device=device, dtype=dtype)
    if tensor.ndim > 1:
        raise ValueError(f"{name} must be scalar or one-dimensional")
    if not tensor.numel() or not ((tensor > 0) & torch.isfinite(tensor)).all():
        raise ValueError(f"{name} must be positive and finite, got {tensor.tolist()}")
    return tensor.detach().reshape(-1).clone()


def _per_system(values: torch.Tensor, n_systems: int, name: str) -> torch.Tensor:
    """Expand a shared or per-system parameter [1 or n_systems, ...] to n_systems."""
    if len(values) not in {1, n_systems}:
        raise ValueError(f"{name} has {len(values)} values for {n_systems} systems")
    return values.expand(n_systems, *values.shape[1:])


def _centered(
    positions: torch.Tensor, system_idx: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Subtract each system's centroid from its atoms' positions."""
    sums = _sum_per_system(positions, system_idx, len(counts))
    return positions - (sums / counts.unsqueeze(-1))[system_idx]


def _kabsch(
    current: torch.Tensor, refs: torch.Tensor, system_idx: torch.Tensor, n_systems: int
) -> torch.Tensor:
    """Proper rotations that best align centered ``current`` onto each reference.

    The result has shape [n_refs, n_systems, 3, 3].
    """
    if n_systems == 1:
        cov = (current.mT @ refs).unsqueeze(1)
    else:
        outer = current.unsqueeze(-1) * refs.unsqueeze(-2)
        cov = outer.new_zeros(len(refs), n_systems, 3, 3).index_add(1, system_idx, outer)
    u_mat, _, vh_mat = torch.linalg.svd(cov)
    v_mat = vh_mat.mT
    # flip the axis of the smallest singular value if the optimum is a reflection;
    # the triple product avoids linalg.det, which falls back to the CPU on MPS
    rot = v_mat @ u_mat.mT
    det = torch.linalg.vecdot(torch.linalg.cross(rot[..., 0], rot[..., 1]), rot[..., 2])
    ones = torch.ones_like(det)
    v_mat = v_mat * torch.stack([ones, ones, det.sign()], dim=-1).unsqueeze(-2)
    return v_mat @ u_mat.mT


class RMSDBiasModel(_BiasModel):
    """History-dependent Gaussian bias on the RMSD to earlier structures.

    Each system feels ``E = sum_i k_push * exp(-alpha * RMSD_i^2)``, where
    ``RMSD_i^2`` is the mean over biased atoms of the squared displacement from
    stored reference ``i`` after removing translation and the best rotation
    (Kabsch). As references accumulate along a trajectory, the bias fills the
    visited basins and pushes the dynamics toward new structures.

    TorchSim MD seeds an empty history at initialization and deposits once
    every ``update_interval`` steps, synchronously across the batch. At capacity,
    a new reference replaces the oldest before evaluation. Model evaluations
    alone never deposit. For standalone use, call :meth:`push_reference` first.
    Call :meth:`reset` to change batches. Autobatching is unsupported.

    MD records ``rmsd_bias_n_refs`` and ``rmsd_bias_deposited`` on the state.
    With a custom energy label, these use the label as their prefix instead
    of ``rmsd_bias``. The initial seed counts as a deposit.

    Analytic forces hold the Kabsch rotation fixed. Where the
    optimal rotation is unique, its derivative does not contribute (envelope
    theorem) and the forces are exact. Avoiding differentiation through the SVD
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
        update_interval: MD steps per deposit after seeding. Use None for a
            static bias. CREST deposits roughly every picosecond.
        atom_mask: Boolean mask [n_atoms] over the batch's atoms selecting the
            biased atoms; every system needs at least two. Unselected atoms feel
            no bias. Defaults to all atoms.
        energy_label: Extra output key that also carries this bias's energy.
            Defaults to "rmsd_bias_energy".
        device: Device for computations. Defaults to CPU.
        dtype: Floating-point dtype. Defaults to torch.float64.

    Attributes:
        refs: Centered references [n_stored, n_biased_atoms, 3], or None
            before seeding. Saved with ``state_dict`` together with ``n_steps``.
        n_steps: MD steps since seeding a dynamic bias.
    """

    requires_fixed_batch = True
    _default_label = SystemExtras.RMSD_BIAS_ENERGY.value
    refs: torch.Tensor | None
    _layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None

    def __init__(
        self,
        k_push: float | Sequence[float] | torch.Tensor,
        alpha: float | Sequence[float] | torch.Tensor,
        *,
        n_refs: int = 10,
        update_interval: int | None,
        atom_mask: torch.Tensor | None = None,
        energy_label: str = _default_label,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the RMSD bias."""
        super().__init__(energy_label, device, dtype)
        counts = (n_refs,) if update_interval is None else (n_refs, update_interval)
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError(
                f"{n_refs=} and {update_interval=} must be >= 1 and integers"
            )
        self.k_push = _positive(k_push, "k_push", device, dtype)
        self.alpha = _positive(alpha, "alpha", device, dtype)
        if atom_mask is not None and atom_mask.dtype != torch.bool:
            raise TypeError(f"atom_mask must be a boolean tensor, got {atom_mask.dtype}")
        self.n_refs = n_refs
        self.update_interval = update_interval
        self.atom_mask = (
            None if atom_mask is None else atom_mask.to(self.device, copy=True)
        )
        self.reset()

    @property
    def md_biases(self) -> tuple[RMSDBiasModel, ...]:
        """History advanced by built-in MD integrators."""
        return (self,)

    def reset(self) -> None:
        """Drop all references so the next MD run seeds the bias again."""
        self.refs, self.n_steps, self._layout = None, 0, None

    def get_extra_state(self) -> dict[str, Any]:
        """Save the references, their batch layout and the deposition phase."""
        system_idx, atomic_numbers, _ = self._layout or (None, None, None)
        return {
            "atom_mask": self.atom_mask,
            "refs": self.refs,
            "system_idx": system_idx,
            "atomic_numbers": atomic_numbers,
            "n_steps": self.n_steps,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore what :meth:`get_extra_state` saved, keeping the newest n_refs."""
        mask = state["atom_mask"]
        if (mask is None) != (self.atom_mask is None) or (
            self.atom_mask is not None
            and not torch.equal(mask.to(self.device), self.atom_mask)
        ):
            raise ValueError("Checkpoint atom_mask differs from the selected atoms")
        self.reset()
        if state["refs"] is None:
            return
        self.refs = state["refs"][-self.n_refs :].to(self.device, self.dtype)
        self.n_steps = state["n_steps"]
        system_idx = state["system_idx"].to(self.device)
        self._layout = (
            system_idx,
            state["atomic_numbers"].to(self.device),
            torch.bincount(system_idx),
        )

    def _biased(self, state: SimState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select atoms, binding references to their system and element order."""
        positions, system_idx = state.positions, state.system_idx
        atomic_numbers = state.atomic_numbers
        if self.atom_mask is not None:
            if self.atom_mask.shape != system_idx.shape:
                raise ValueError(f"atom_mask must have shape ({len(system_idx)},)")
            positions, system_idx = positions[self.atom_mask], system_idx[self.atom_mask]
            atomic_numbers = atomic_numbers[self.atom_mask]
        if self._layout is None:
            _per_system(self.k_push, state.n_systems, "k_push")
            _per_system(self.alpha, state.n_systems, "alpha")
            counts = torch.bincount(system_idx, minlength=state.n_systems)
            # after centering, one atom has an RMSD of 0 and a constant bias
            if (counts < 2).any():
                sparse = torch.nonzero(counts < 2).flatten().tolist()
                raise ValueError(f"fewer than 2 biased atoms in system(s) {sparse}")
            self._layout = (system_idx.clone(), atomic_numbers.clone(), counts)
        elif not (
            state.n_systems == len(self._layout[2])
            and torch.equal(system_idx, self._layout[0])
            and torch.equal(atomic_numbers, self._layout[1])
        ):
            raise ValueError(
                "the batch's biased atoms (their systems and elements) differ from "
                "the stored references' batch; call reset() first"
            )
        return positions, system_idx, self._layout[2]

    @torch.no_grad()
    def push_reference(self, state: SimState) -> None:
        """Store the current structure, keeping the newest ``n_refs`` references."""
        positions, system_idx, counts = self._biased(state)
        ref = _centered(positions, system_idx, counts).unsqueeze(0)
        self.refs = (
            ref if self.refs is None else torch.cat([self.refs, ref])[-self.n_refs :]
        )

    def advance(
        self, state: SimState, *, initial: bool = False
    ) -> dict[str, torch.Tensor]:
        """Seed or advance by one accepted MD step and return per-system diagnostics.

        For custom integrators, call with ``initial=True`` on init and resume,
        then once per step before evaluating forces at the accepted positions.
        """
        deposit = self.refs is None
        if not deposit and not initial and self.update_interval is not None:
            self.n_steps += 1
            deposit = self.n_steps % self.update_interval == 0
        if deposit:
            self.push_reference(state)
        count = len(self.refs) if self.refs is not None else 0
        prefix = (
            "rmsd_bias" if self.energy_label == self._default_label else self.energy_label
        )
        size = (state.n_systems,)
        return {
            f"{prefix}_n_refs": state.system_idx.new_full(size, count),
            f"{prefix}_deposited": state.system_idx.new_full(
                size, deposit, dtype=torch.bool
            ),
        }

    @torch.no_grad()
    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Evaluate against a fixed history without advancing the deposition clock."""
        if self.refs is None:
            raise ValueError(
                "Seed RMSDBiasModel with push_reference(state) or run MD first"
            )
        positions, system_idx, counts = self._biased(state)
        current = _centered(positions, system_idx, counts)
        n_systems = state.n_systems
        k_push = _per_system(self.k_push.to(positions), n_systems, "k_push")
        refs = self.refs.to(positions)
        rotation = _kabsch(current, refs, system_idx, n_systems)
        if n_systems > 1:
            rotation = rotation[:, system_idx]
        diff = torch.einsum("rnij,nj->rni", rotation, current) - refs
        # The SVD of a self-alignment need not return exactly the identity.
        # Even a tiny residual can launch a stationary system off a hill.
        if n_systems == 1:
            same = (current == refs).all(dim=(-1, -2), keepdim=True)
        else:
            changed = (current != refs).any(dim=-1).to(positions.dtype)
            changes = changed.new_zeros(len(refs), n_systems)
            changes.index_add_(1, system_idx, changed)
            same = changes[:, system_idx, None] == 0
        diff.masked_fill_(same, 0)
        sq_dist = diff.square().sum(dim=-1)
        msd = (
            sq_dist.new_zeros(len(refs), n_systems).index_add(1, system_idx, sq_dist)
            / counts
        )
        alpha = _per_system(self.alpha.to(msd), n_systems, "alpha")
        terms = k_push * torch.exp(-alpha * msd)
        energy = terms.sum(dim=0)
        # At the optimal rotation its derivative drops out. Rotate each residual
        # back and subtract the centroid contribution of the selected atoms.
        direction = torch.einsum("rnij,rni->rnj", rotation, diff)
        weights = (2 * alpha * terms / counts)[:, system_idx, None]
        selected = _centered((weights * direction).sum(0), system_idx, counts)
        if self.atom_mask is None:
            forces = selected
        else:
            forces = torch.zeros_like(state.positions)
            forces[self.atom_mask] = selected
        return {"energy": energy, "forces": forces, self.energy_label: energy}
