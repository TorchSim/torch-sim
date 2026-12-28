"""Bias potentials for RMSD metadynamics.

Combine Grimme's log-Fermi wall and history-dependent Gaussian bias
(10.1021/acs.jctc.9b00143) with a base potential through
:class:`~torch_sim.models.interface.SumModel`::

    bias = RMSDBiasModel(k_push=0.5, alpha=1.5, update_interval=1000)
    biased_model = SumModel(mace_model, bias)

For xtb/CREST parameters multiply Hartree by ``UnitConversion.Hartree_to_eV``
and Bohr⁻² by ``UnitConversion.Ang_to_Bohr ** 2``.

Both biases use raw Cartesian positions, ignore the cell and supply no stress.
They suit molecules and clusters in NVT, which leaves positions unwrapped.
Disable per-atom energies on the base model and pass ``batching=None`` for
per-system parameters or reference histories bound to the batch order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from torch_sim._duecredit import dcite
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

    Each atom at distance ``r`` from the center contributes
    ``k_wall * log(1 + exp(beta * (r - radius)))``. The inward force
    saturates at ``k_wall * beta``. xtb uses ``k_wall = kB * T`` (0.026 eV
    at 300 K) and beta = 6/Bohr (11.3/Å).

    Args:
        radius: Positive radius in Å, shared or per system.
        k_wall: Positive strength in eV, shared or per system.
        beta: Positive steepness in 1/Å, shared or per system.
        center: Center in Å, [3] or [n_systems, 3]. Defaults to the origin
            (xtb ``center=zero``). Pass the center of mass for ``center=mass``.
        energy_label: State key for the wall energy in a sum, by default
            ``log_fermi_wall_energy``.
        device: Compute device, default CPU.
        dtype: Floating-point dtype, default torch.float64.
    """

    _default_label = SystemExtras.LOG_FERMI_WALL_ENERGY.value
    conserves_momentum = False

    @dcite(
        "10.1021/acs.jctc.9b00143",
        "log-Fermi wall potential",
        path="torch_sim.enhanced_sampling.metadynamics:LogFermiWallModel",
    )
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
        positions, system_idx = state.positions, state.system_idx
        center, radius, k_wall, beta = (
            _per_system(getattr(self, name).to(positions), state.n_systems, name)[
                system_idx
            ]
            for name in ("center", "radius", "k_wall", "beta")
        )
        dvec = positions - center
        dist = dvec.norm(dim=-1)
        arg = beta * (dist - radius)
        # Avoid softplus's energy jump of ~2e-9 * k_wall at arg = 20.
        atom_energy = k_wall * torch.logaddexp(arg, torch.zeros_like(arg))
        energy = _sum_per_system(atom_energy, system_idx, state.n_systems)
        # An atom at the center feels no force.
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


def _sum_atoms(
    values: torch.Tensor, system_idx: torch.Tensor, n_systems: int
) -> torch.Tensor:
    """Reduce [n_refs, n_atoms, ...] to [n_refs, n_systems, ...]."""
    sums = values.new_zeros(len(values), n_systems, *values.shape[2:])
    return sums.index_add_(1, system_idx, values)


@dcite("10.1107/S0567739476001873", "Kabsch alignment")
def _kabsch(
    current: torch.Tensor, refs: torch.Tensor, system_idx: torch.Tensor, n_systems: int
) -> torch.Tensor:
    """Proper rotations [n_refs, n_systems, 3, 3] aligning current onto refs."""
    if n_systems == 1:
        cov = (current.mT @ refs).unsqueeze(1)
    else:
        outer = current.unsqueeze(-1) * refs.unsqueeze(-2)
        cov = _sum_atoms(outer, system_idx, n_systems)
    u_mat, _, vh_mat = torch.linalg.svd(cov)
    v_mat = vh_mat.mT
    # flip the axis of the smallest singular value if the optimum is a reflection;
    # the triple product avoids linalg.det, which falls back to the CPU on MPS
    rot = v_mat @ u_mat.mT
    det = torch.linalg.vecdot(torch.linalg.cross(rot[..., 0], rot[..., 1]), rot[..., 2])
    v_mat[..., -1] *= det.sign().unsqueeze(-1)
    return v_mat @ u_mat.mT


class RMSDBiasModel(_BiasModel):
    """History-dependent Gaussian bias on the RMSD to earlier structures.

    The energy per system is ``sum_i k_push * exp(-alpha * RMSD_i^2)``.
    Each RMSD averages over selected atoms after centering and optimal
    rotation onto reference i. Deposits fill previously visited basins.

    MD seeds an empty history and deposits synchronously across systems,
    replacing the oldest reference at capacity before evaluating forces.
    Standalone evaluation never deposits. Call :meth:`push_reference` first
    and :meth:`reset` to change batches. Pass ``batching=None`` to the runners.

    MD records ``rmsd_bias_n_refs`` and ``rmsd_bias_deposited`` on the state,
    counting the initial seed as a deposit. A custom energy label replaces
    the ``rmsd_bias`` prefix.

    The envelope theorem gives exact forces at a unique optimum without
    differentiating the Kabsch rotation. For three or more collinear atoms,
    rotation about the line is undetermined. Forces stay finite and give a
    one-sided slope at the RMSD kink.

    Args:
        k_push: Positive Gaussian height in eV, shared or per system.
        alpha: Positive inverse width parameter in 1/Å², shared or per system.
        n_refs: Maximum number of stored references (default 10).
        update_interval: MD steps per deposit after seeding. Use None for a
            static bias. CREST deposits roughly every picosecond.
        atom_mask: Boolean [n_atoms] selection, at least two atoms per system.
            Defaults to all atoms. Excluded atoms feel no bias.
        energy_label: State key for the bias energy, default ``rmsd_bias_energy``.
        device: Compute device, default CPU.
        dtype: Floating-point dtype, default torch.float64.

    Attributes:
        refs: Centered references [n_stored, n_biased_atoms, 3], or None
            before seeding. Saved with ``state_dict`` together with ``n_steps``.
        n_steps: MD steps since seeding a dynamic bias.
    """

    requires_fixed_batch = True
    _default_label = SystemExtras.RMSD_BIAS_ENERGY.value
    refs: torch.Tensor | None
    _layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None

    @dcite(
        "10.1021/acs.jctc.9b00143",
        "RMSD metadynamics",
        path="torch_sim.enhanced_sampling.metadynamics:RMSDBiasModel",
    )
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
        self.n_refs, self.update_interval = n_refs, update_interval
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
        atomic_numbers = state["atomic_numbers"].to(self.device)
        self._layout = (system_idx, atomic_numbers, torch.bincount(system_idx))

    def _biased(self, state: SimState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select and center atoms, enforcing the stored system and element order."""
        positions, system_idx = state.positions, state.system_idx
        atomic_numbers = state.atomic_numbers
        if (mask := self.atom_mask) is not None:
            if mask.shape != system_idx.shape:
                raise ValueError(f"atom_mask must have shape ({len(system_idx)},)")
            positions, system_idx = positions[mask], system_idx[mask]
            atomic_numbers = atomic_numbers[mask]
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
        counts = self._layout[2]
        return _centered(positions, system_idx, counts), system_idx, counts

    @torch.no_grad()
    def push_reference(self, state: SimState) -> None:
        """Store the current structure, keeping the newest ``n_refs`` references."""
        ref = self._biased(state)[0].unsqueeze(0)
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
        step = self.n_steps
        if not deposit and not initial and self.update_interval is not None:
            step += 1
            deposit = step % self.update_interval == 0
        if deposit:
            self.push_reference(state)
        self.n_steps = step
        count = len(self.refs) if self.refs is not None else 0
        label = self.energy_label
        prefix = "rmsd_bias" if label == self._default_label else label
        size = (state.n_systems,)
        new_full = state.system_idx.new_full
        return {
            f"{prefix}_n_refs": new_full(size, count),
            f"{prefix}_deposited": new_full(size, deposit, dtype=torch.bool),
        }

    @torch.no_grad()
    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Evaluate against a fixed history without advancing the deposition clock."""
        if self.refs is None:
            raise ValueError(
                "Seed RMSDBiasModel with push_reference(state) or run MD first"
            )
        current, system_idx, counts = self._biased(state)
        n_systems = state.n_systems
        k_push = _per_system(self.k_push.to(current), n_systems, "k_push")
        refs = self.refs.to(current)
        rotation = _kabsch(current, refs, system_idx, n_systems)
        if n_systems > 1:
            rotation = rotation[:, system_idx]
        diff = torch.einsum("rnij,nj->rni", rotation, current) - refs
        # The SVD of a self-alignment need not return exactly the identity.
        # Even a tiny residual can launch a stationary system off a hill.
        if n_systems == 1:
            same = (current == refs).all(dim=(-1, -2), keepdim=True)
        else:
            changed = (current != refs).any(dim=-1).to(current.dtype)
            changes = _sum_atoms(changed, system_idx, n_systems)
            same = changes[:, system_idx, None] == 0
        diff.masked_fill_(same, 0)
        sq_dist = diff.square().sum(dim=-1)
        msd = _sum_atoms(sq_dist, system_idx, n_systems) / counts
        alpha = _per_system(self.alpha.to(msd), n_systems, "alpha")
        terms = k_push * torch.exp(-alpha * msd)
        energy = terms.sum(dim=0)
        # Rotate residuals back and subtract the selected atoms' centroid term.
        direction = torch.einsum("rnij,rni->rnj", rotation, diff)
        weights = (2 * alpha * terms / counts)[:, system_idx, None]
        forces = _centered((weights * direction).sum(0), system_idx, counts)
        if self.atom_mask is not None:
            full = torch.zeros_like(state.positions)
            full[self.atom_mask] = forces
            forces = full
        return {"energy": energy, "forces": forces, self.energy_label: energy}
