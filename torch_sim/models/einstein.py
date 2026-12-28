"""An isotropic classical Einstein crystal for fixed-volume free-energy calculations."""

import math

import torch

from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState, require_full_pbc
from torch_sim.transforms import (
    _mean_translation,
    _periodic_geometry,
    _wrap_displacements,
)
from torch_sim.units import BaseConstant, MetalUnits, UnitConversion


# ħ in eV times one internal time unit. Convert once in double precision.
_HBAR = (
    BaseConstant.h_planck
    * MetalUnits.time
    / (2 * math.pi * UnitConversion.eV_to_J * UnitConversion.ps_to_s)
)


def thermal_energy(temperature: float) -> float:
    """Convert a positive temperature in K to kT in eV."""
    if not 0 < temperature < math.inf:
        raise ValueError(f"temperature must be finite and positive, got {temperature}")
    return temperature * MetalUnits.temperature


_LAYOUT = ("masses", "system_idx", "atomic_numbers", "cell", "pbc")


class EinsteinModel(ModelInterface):
    """Independent 3D oscillators tied to labeled sites in a fixed cell.

    Each site contributes ``mass * frequency² * displacement² / 2`` using
    minimum images. Keep the full batch in its original order, including
    equivalent sites. Cell, masses and reference positions stay fixed.

    For orthogonal cells, the configurational integral and sampler use the same
    finite periodic intervals as the potential. For reduced skew cells the
    unbounded Gaussian approximation requires each periodic face to be at least
    eight standard deviations from the site. This bounds the omitted probability
    below 4e-15 per site by the union bound over the six faces.

    With ``free_translation``, displacements are relative to their spring-weighted
    mean in each system. The energy then ignores rigid drift, as in a real crystal,
    and the free energy includes translation through the whole cell. This uses the
    unbounded Gaussian in every cell.
    """

    sites: torch.Tensor
    masses: torch.Tensor
    frequencies: torch.Tensor
    system_idx: torch.Tensor
    atomic_numbers: torch.Tensor
    cell: torch.Tensor
    pbc: torch.Tensor
    reference_energy: torch.Tensor
    _basis: torch.Tensor
    _dual: torch.Tensor
    _shifts: torch.Tensor | None
    _lengths: torch.Tensor | None
    _inverse_lengths: torch.Tensor
    requires_fixed_batch = True

    def __init__(  # noqa: C901
        self,
        reference: SimState,
        frequencies: float | torch.Tensor,
        *,
        reference_energy: float | torch.Tensor = 0.0,
        free_translation: bool = False,
        compute_forces: bool = True,
    ) -> None:
        """Snapshot the sites, frequencies and optional energy offset in eV.

        Frequencies are shared or per atom in inverse internal time units
        (divide rad/ps by MetalUnits.time). Offsets are shared or per system.
        Set free_translation to let each fully periodic crystal drift at no cost.
        """
        super().__init__()
        self._compute_forces, self._compute_stress = compute_forces, False
        self._memory_scales_with = "n_atoms"
        if reference.constraints:
            raise ValueError("The Einstein reference requires unconstrained atoms")
        if not ((reference.masses > 0) & torch.isfinite(reference.masses)).all():
            raise ValueError("masses must be finite and positive")
        if not (reference.positions.isfinite().all() and reference.cell.isfinite().all()):
            raise ValueError("Reference positions and cells must be finite")
        for name in _LAYOUT:
            self.register_buffer(name, getattr(reference, name).detach().clone())
        self.register_buffer("sites", reference.positions.detach().clone())
        if free_translation:
            require_full_pbc(reference, "A freely translating Einstein crystal")
        self.conserves_momentum = free_translation
        basis, dual, shifts = _periodic_geometry(self.cell.to(self.sites), self.pbc)
        self.register_buffer("_basis", basis)
        self.register_buffer("_dual", dual)
        self.register_buffer("_shifts", shifts)
        # Diagonal boxes need only three elementwise operations per displacement.
        lengths = basis.diagonal(dim1=-2, dim2=-1)
        if torch.equal(basis, torch.diag_embed(lengths)):
            atom_lengths = lengths[self.system_idx]
            self.register_buffer("_lengths", atom_lengths)
            inverse = atom_lengths.reciprocal().masked_fill(~self.pbc[self.system_idx], 0)
            self.register_buffer("_inverse_lengths", inverse)
        else:
            self._lengths = None
        for name, value, count in (
            ("frequencies", frequencies, reference.n_atoms),
            ("reference_energy", reference_energy, reference.n_systems),
        ):
            tensor = torch.as_tensor(value, device=self.device, dtype=self.dtype)
            if tensor.shape not in {(), (1,), (count,)} or not tensor.isfinite().all():
                raise ValueError(
                    f"{name} must be finite and scalar or have shape ({count},)"
                )
            self.register_buffer(name, tensor.detach().expand(count).clone())
        if (self.frequencies <= 0).any():
            raise ValueError("frequencies must be positive")

        springs = self.spring_constants
        if not (torch.isfinite(springs) & (springs > 0)).all():
            raise ValueError("Spring constants must be finite and positive")

    @ModelInterface.device.getter
    def device(self) -> torch.device:
        """Current device of the reference buffers."""
        return self.sites.device

    @ModelInterface.dtype.getter
    def dtype(self) -> torch.dtype:
        """Current precision of the reference buffers."""
        return self.sites.dtype

    @property
    def spring_constants(self) -> torch.Tensor:
        """Spring constants in eV/Å², one per atom."""
        return self.masses.to(self.sites) * self.frequencies.square()

    def _check_layout(self, state: SimState) -> None:
        """Reject a changed cell, species, mass or ordering before using the sites."""
        if state.constraints:
            raise ValueError("The Einstein reference requires unconstrained atoms")
        if state.device != self.device or state.dtype != self.dtype:
            raise ValueError("State and Einstein reference must share device and dtype")
        if any(
            not torch.equal(getattr(state, name), getattr(self, name)) for name in _LAYOUT
        ):
            raise ValueError("State layout differs from the fixed Einstein reference")

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return potential energy per system and optionally the forces."""
        self._check_layout(state)
        displacement = state.positions - self.sites
        springs = self.spring_constants
        if self.conserves_momentum:
            # Drift must not change the images. Which ones to use has no gradient.
            fractional = self._dual[self.system_idx] @ displacement.detach()[..., None]
            drift = _mean_translation(
                fractional.squeeze(-1),
                self.system_idx,
                len(self.cell),
                weights=springs[:, None],
            )
            drift = (self._basis @ drift[..., None]).squeeze(-1)
            displacement = displacement - drift[self.system_idx]
        displacement = self._wrap(displacement)
        if self.conserves_momentum:
            # Keep energies continuous as an atom crosses the cell by using its image
            # nearest to the mean of the others. Any image fits an atom on its own.
            total = self._sum(springs)[self.system_idx]
            others = (total - springs).clamp_min(torch.finfo(self.dtype).eps * total)
            relative = self._center(displacement.detach()) * (total / others)[:, None]
            displacement = self._center(displacement + self._wrap(relative) - relative)
        atomic = 0.5 * springs * displacement.square().sum(-1)
        output = {"energy": self.reference_energy + self._sum(atomic)}
        if self.compute_forces:
            output["forces"] = -springs[:, None] * displacement
        return output

    def _wrap(self, displacement: torch.Tensor) -> torch.Tensor:
        """Shortest periodic images of atomic displacements."""
        if self._lengths is not None:
            images = (displacement * self._inverse_lengths).round()
            return displacement - images * self._lengths
        return _wrap_displacements(
            displacement, self.system_idx, self._basis, self._dual, self._shifts
        )

    def _center(self, displacement: torch.Tensor) -> torch.Tensor:
        """Subtract each system's spring-weighted mean displacement."""
        springs = self.spring_constants
        mean = self._sum(springs[:, None] * displacement) / self._sum(springs)[:, None]
        return displacement - mean[self.system_idx]

    def _sum(self, values: torch.Tensor) -> torch.Tensor:
        """Sum atomic values within each system."""
        return _sum_per_system(values, self.system_idx, len(self.cell))

    def _domain(self, thermal: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gaussian widths, retained probability per axis, and local axes as columns."""
        widths = (thermal / self.spring_constants).sqrt()[:, None]
        eye = torch.eye(3, dtype=self.dtype, device=self.device)
        lengths = self._basis.norm(dim=1)
        axes = self._basis / lengths.masked_fill(~self.pbc, 1)[:, None, :]
        cross = (axes.mT @ axes) * (1 - eye)
        orthogonal = cross.abs().amax(dim=(1, 2)) <= 8 * torch.finfo(self.dtype).eps
        if self.conserves_momentum:
            orthogonal = torch.zeros_like(orthogonal)  # the mean couples the intervals
        if not self.pbc.all():
            # Complete the active orthonormal directions with free Gaussian axes.
            order = (~self.pbc).long().argsort(dim=1, stable=True)
            ordered = axes.gather(2, order[:, None].expand_as(axes))
            frame = torch.linalg.qr(ordered).Q
            axes = frame.gather(2, order.argsort(1)[:, None].expand_as(axes))
        if not orthogonal.all():
            heights = 1 / self._dual.norm(dim=-1)
            narrow = heights[self.system_idx] < 16 * widths
            if (narrow & (self.pbc & ~orthogonal[:, None])[self.system_idx]).any():
                raise ValueError(
                    "Skew or freely translating cells need at least eight Gaussian "
                    "widths per half-height. "
                    "Enlarge the supercell or increase frequencies."
                )
        finite = self.pbc & orthogonal[:, None]
        retained = torch.erf(lengths[self.system_idx] / (math.sqrt(8) * widths))
        probability = torch.where(finite[self.system_idx], retained, 1)
        return widths, probability, torch.where(orthogonal[:, None, None], axes, eye)

    def free_energy(self, temperature: float) -> torch.Tensor:
        """Return the classical Helmholtz free energy in eV per system at T in K."""
        thermal = thermal_energy(temperature)
        _, probability, _ = self._domain(thermal)
        atomic = thermal * (
            3 * torch.log(_HBAR * self.frequencies / thermal) - probability.log().sum(-1)
        )
        energy = self.reference_energy + self._sum(atomic)
        if self.conserves_momentum:
            # Replace the Gaussian integral over the mean displacement by the volume.
            stiffness = self._sum(self.spring_constants) / (2 * math.pi * thermal)
            volume = torch.linalg.det(self.cell).abs()
            energy = energy - thermal * (volume.log() + 1.5 * stiffness.log())
        return energy

    def sample(self, state: SimState, temperature: float) -> SimState:
        """Draw equilibrium positions at T in K without advancing the input's streams."""
        self._check_layout(state)
        sample = SimState.from_state(state)
        widths, probability, axes = self._domain(thermal_energy(temperature))
        # Inverse CDF on the retained interval. Avoid erfinv(-1) on an exact zero draw.
        uniform = sample.rand(self.sites.shape)
        centered = (2 * uniform - 1).clamp_min(-1 + torch.finfo(self.dtype).eps)
        displacement = math.sqrt(2) * widths * torch.erfinv(centered * probability)
        sample.positions = self.sites + (
            axes[self.system_idx] @ displacement[..., None]
        ).squeeze(-1)
        if self.conserves_momentum:  # place each crystal anywhere in its cell
            shift = self.cell @ sample.rand((len(self.cell), 3, 1))
            sample.positions = sample.positions + shift.squeeze(-1)[self.system_idx]
        return sample
