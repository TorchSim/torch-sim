"""Correlation function calculators for time series data.

Module provides efficient calculator for time correlation functions [1]_,
including both autocorrelation and cross-correlation functionality.
Leverages FFT-based methods [2]_ for performance and supports both CPU and
GPU acceleration through PyTorch.

The ``CorrelationCalculator`` class provides on-the-fly
correlation calculations during simulation runs, and a ``CircularBuffer``
utility class assists in data storage without frequent reallocations.

The ``VelocityAutoCorrelation`` class provides an interface for
computing the velocity autocorrelation functions (VACF).

References:
    .. [1] D. Frenkel and B. Smit, "Understanding molecular simulation: From
       algorithms to applications", Academic Press, 2002.
    .. [2] `pwtools: Phonon DOS <https://elcorto.github.io/pwtools/written/background/phonon_dos.html>`_
"""

from collections.abc import Callable, Mapping
from typing import Any

import torch

from torch_sim.elastic import full_3x3_to_voigt_6_stress
from torch_sim.integrators.md import MDState
from torch_sim.math import _sum_per_system
from torch_sim.quantities import calc_heat_flux
from torch_sim.state import SimState


class CircularBuffer:
    """Circular buffer for storing time series data.

    Provides a fixed-size circular buffer optimized for storing
    and retrieving time series data, with minimal memory allocation.

    Attributes:
        size: Maximum number of elements to store
        buffer: Storage for the data
        head: Current write position
        count: Number of elements currently stored
        device: Device where the buffer is stored, by default that of the first value
    """

    def __init__(self, size: int, device: torch.device | None = None) -> None:
        """Initialize an empty buffer of ``size`` elements on ``device``."""
        self.size = size
        self.buffer: torch.Tensor | None = None
        self.head = 0
        self.count = 0
        self.device = device

    def append(self, value: torch.Tensor) -> None:
        """Append a value, overwriting the oldest one if the buffer is full."""
        if self.buffer is None:  # the first value sets the buffer's shape and dtype
            shape = (self.size, *value.shape)
            device = self.device or value.device
            self.buffer = torch.zeros(shape, device=device, dtype=value.dtype)
        self.buffer[self.head] = value
        self.head = (self.head + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def get_array(self) -> torch.Tensor:
        """Return the buffered data in chronological order."""
        if self.buffer is None:
            return torch.empty(0, device=self.device)
        if self.count < self.size:  # only the filled portion
            return self.buffer[: self.count]
        if self.head == 0:  # already in chronological order, avoid a copy
            return self.buffer
        return torch.cat([self.buffer[self.head :], self.buffer[: self.head]])

    @property
    def is_full(self) -> bool:
        """Check if the buffer is full."""
        return self.count == self.size


# FFT buffers take ~9x their input, so larger inputs are transformed in column chunks
_FFT_CHUNK_SIZE = 2**24


def _correlate(data1: torch.Tensor, data2: torch.Tensor | None = None) -> torch.Tensor:
    """Unbiased time correlation ``C(k) = sum_t x1(t + k) x2(t) / (N - k)``, k >= 0.

    Correlates along the leading time axis of two equally shaped tensors (``data1``
    with itself if ``data2`` is None), separately for every trailing component, via
    zero-padded FFTs. The data is not centered: the estimator assumes zero-mean
    signals, like velocities or heat currents in equilibrium, and dividing lag ``k``
    by its ``N - k`` overlapping samples keeps it unbiased. Large lags average fewer
    samples and are noisier.
    """
    n_steps = data1.shape[0]
    n_fft = 2 * n_steps
    flat1 = data1.reshape(n_steps, -1)
    flat2 = None if data2 is None else data2.reshape(n_steps, -1)

    def correlate_cols(start: int, stop: int) -> torch.Tensor:
        fft1 = torch.fft.rfft(flat1[:, start:stop], n=n_fft, dim=0)
        fft2 = (
            fft1
            if flat2 is None
            else torch.fft.rfft(flat2[:, start:stop], n=n_fft, dim=0)
        )
        lagged = torch.fft.irfft(fft1 * fft2.conj(), n=n_fft, dim=0)[:n_steps]
        n_overlap = torch.arange(n_steps, 0, -1, device=lagged.device, dtype=lagged.dtype)
        return lagged / n_overlap[:, None]

    n_cols = flat1.shape[1]
    chunk = max(1, _FFT_CHUNK_SIZE // n_steps)
    first = correlate_cols(0, chunk)  # FFTs promote integer data to floats
    if n_cols <= chunk:
        return first.reshape(data1.shape)
    corr = first.new_empty(n_steps, n_cols)
    corr[:, :chunk] = first
    for start in range(chunk, n_cols, chunk):
        corr[:, start : start + chunk] = correlate_cols(start, start + chunk)
    return corr.reshape(data1.shape)


def check_same_systems(
    calculator: object,
    systems: tuple[torch.Tensor, ...] | None,
    state: SimState,
) -> tuple[torch.Tensor, ...]:
    """Check that a stateful calculator samples the same systems at every call.

    Args:
        calculator: Calculator named in the error message
        systems: Atoms per system and atomic numbers of the first sample, or None
            at the first sample
        state: State of the current sample

    Returns:
        The atoms per system and atomic numbers of the first sample

    Raises:
        ValueError: If the atoms per system or atomic numbers differ from the first
            sample, e.g. when an autobatched run swaps systems in and out
    """
    current = (state.n_atoms_per_system, state.atomic_numbers)
    if systems is None:
        return tuple(tensor.clone() for tensor in current)
    if not all(map(torch.equal, systems, current)):
        raise ValueError(
            f"{type(calculator).__name__} must see the same systems at every step, got "
            f"atoms per system {current[0].tolist()} after {systems[0].tolist()} (or "
            "other atomic numbers). Use one calculator per batch rather than sharing "
            "it across autobatched runs."
        )
    return systems


def _normalize(acf: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Divide correlation functions along ``dim`` by their zero-lag value."""
    zero_lag = acf.narrow(dim, 0, 1)
    return torch.where(zero_lag.abs() > 1e-10, acf / zero_lag, acf)


class CorrelationCalculator[S]:
    """Efficient on-the-fly correlation function calculator.

    Manage the calculation of time correlation functions during
    simulation, with support for both autocorrelation and cross-correlation
    of arbitrary properties. It keeps a sliding window of historical data and
    computes correlations from it when they are requested. Correlations use the
    unbiased estimator without centering the data, so properties should have zero
    mean, as velocities and heat currents do in equilibrium; subtract a known mean in
    the property function otherwise. Lags near the window length average few samples
    and are noisy, so truncate Green-Kubo integrals well before the window length.

    Attributes:
        window_size: Number of steps to keep in memory
        properties: Map of property names to their calculators
        buffers: Circular buffers for storing historical data
        device: Device where calculations are performed

    Example:
    Computing correlation function in loop::

        corr_calc = CorrelationCalculator(
            window_size=100,
            properties={"velocity": lambda state: state.velocities},
        )

        for step in range(n_steps):
            state = integrator.step(state)
            # Call update at desired frequency
            if step % 10 == 0:  # Sample every 10 steps
                corr_calc.update(state)

            # Periodically retrieve correlation functions
            if step % 1000 == 0:
                acfs = corr_calc.get_auto_correlations()
                # Process or save acfs...
    """

    def __init__(
        self,
        *,
        window_size: int,
        properties: Mapping[str, Callable[[S], torch.Tensor]],
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        """Initialize a correlation calculator.

        Args:
            window_size: Number of steps to keep in memory
            properties: Dictionary mapping names to functions that calculate
                       properties from a SimState
            device: Device for tensor storage and computation
            normalize: Whether to divide autocorrelations by their zero-lag value and
                cross-correlations by ``sqrt(C_aa(0) * C_bb(0))``
        """
        self.window_size = window_size
        self.properties = dict(properties)
        self.device = device
        self.normalize = normalize
        self.reset()

    def add_property(self, name: str, calculator: Callable[[S], torch.Tensor]) -> None:
        """Track a new simulation property.

        Args:
            name: Name of the property
            calculator: Function that calculates property from a SimState
        """
        if name in self.properties:
            raise ValueError(f"Property {name} already exists")

        self.properties[name] = calculator
        self.buffers[name] = CircularBuffer(self.window_size, device=self.device)

    def update(self, state: S) -> None:
        """Append each property of a new state to its buffer.

        Args:
            state: Current simulation state
        """
        for name, calc in self.properties.items():
            self.buffers[name].append(calc(state))

    def get_auto_correlations(self) -> dict[str, torch.Tensor]:
        """Compute the autocorrelation of every buffered property.

        Returns:
            Dictionary mapping property names to correlation tensors with the
            buffered shape ``(n_samples, *property_shape)``
        """
        acfs = {
            name: _correlate(buf.get_array())
            for name, buf in self.buffers.items()
            if buf.count
        }
        if self.normalize:
            acfs = {name: _normalize(acf, dim=0) for name, acf in acfs.items()}
        return acfs

    def get_cross_correlations(self) -> dict[tuple[str, str], torch.Tensor]:
        """Compute cross-correlations of the component means of each property pair.

        For the pair ``(a, b)`` returns ``C_ab(k) = <a(t + k) b(t)>`` at non-negative
        lags only, over the most recent samples both buffers hold.

        Returns:
            Dictionary mapping pairs of property names to cross-correlation tensors
        """
        names = [name for name, buf in self.buffers.items() if buf.count]
        ccfs: dict[tuple[str, str], torch.Tensor] = {}
        for idx, name1 in enumerate(names):
            for name2 in names[idx + 1 :]:
                data1 = self.buffers[name1].get_array()
                data2 = self.buffers[name2].get_array()
                n_steps = min(len(data1), len(data2))
                data1 = data1[-n_steps:].reshape(n_steps, -1).mean(dim=1)
                data2 = data2[-n_steps:].reshape(n_steps, -1).mean(dim=1)
                ccf = _correlate(data1, data2)
                if self.normalize:
                    scale = (data1.square().mean() * data2.square().mean()).sqrt()
                    ccf = ccf / scale if scale > 1e-10 else ccf
                ccfs[name1, name2] = ccf
        return ccfs

    def reset(self) -> None:
        """Empty all buffers."""
        self.buffers = {
            name: CircularBuffer(self.window_size, device=self.device)
            for name in self.properties
        }

    def to(self, device: torch.device) -> "CorrelationCalculator[S]":
        """Move the calculator and its buffers to ``device`` and return it."""
        self.device = device
        for buf in self.buffers.values():
            buf.device = device
            if buf.buffer is not None:
                buf.buffer = buf.buffer.to(device)
        return self


class _WindowedAutoCorrelation:
    """Per-system autocorrelation of one property over complete windows.

    Subclasses reduce a window's raw autocorrelation to ``(n_systems, window_size)``.
    Windows are averaged (optionally as a running average) before normalizing, so
    short noisy windows don't bias the result.
    """

    def __init__(
        self,
        *,
        name: str,
        prop_calculator: Callable[[MDState], torch.Tensor],
        window_size: int,
        device: torch.device,
        use_running_average: bool,
        normalize: bool,
    ) -> None:
        self._name = name
        self.corr_calc = CorrelationCalculator[MDState](
            window_size=window_size,
            properties={name: prop_calculator},
            device=device,
            normalize=False,
        )
        self.use_running_average = use_running_average
        self.normalize = normalize
        self.window_count = 0  # completed correlation windows
        self._avg = torch.zeros(window_size, device=device)
        # atoms per system and atomic numbers of the sampled systems
        self._systems: tuple[torch.Tensor, ...] | None = None

    def _per_system(self, acf: torch.Tensor, state: MDState) -> torch.Tensor:
        """Reduce a raw window autocorrelation to shape (n_systems, window_size)."""
        raise NotImplementedError

    def __call__(self, state: MDState, _: Any = None) -> torch.Tensor:
        """Sample a state and fold every complete window into the average.

        Args:
            state: Current simulation state, possibly with several systems
            _: Unused model argument (required property calculator interface)

        Returns:
            Number of completed correlation windows, repeated for each system

        Raises:
            ValueError: If the atoms per system or atomic numbers differ from the
                first sample, e.g. when an autobatched run swaps systems in and out
        """
        self._systems = check_same_systems(self, self._systems, state)
        self.corr_calc.update(state)

        if self.corr_calc.buffers[self._name].is_full:
            acf = self.corr_calc.get_auto_correlations()[self._name]
            acf = self._per_system(acf, state)
            if state.n_systems == 1:  # keep the single-system shape (window_size,)
                acf = acf.squeeze(0)

            self.window_count += 1
            if self.use_running_average and self.window_count > 1:
                self._avg = self._avg + (acf - self._avg) / self.window_count
            else:
                self._avg = acf
            self.corr_calc.reset()

        return torch.full((state.n_systems,), self.window_count, device=state.device)

    def _result(self) -> torch.Tensor:
        if self.normalize and self.window_count:
            return _normalize(self._avg)
        return self._avg


class VelocityAutoCorrelation(_WindowedAutoCorrelation):
    """Calculator for velocity autocorrelation function (VACF).

    Computes the VACF of each system by averaging over its atoms and dimensions,
    with optional mass weighting and running average across correlation windows.
    Systems in a batched state are kept separate: ``vacf`` has shape
    ``(n_systems, window_size)``, or ``(window_size,)`` if the state holds a
    single system.

    Using ``VelocityAutoCorrelation`` with
    :class:`~ts.trajectory.TrajectoryReporter`::

        # Create VACF calculator
        vacf_calc = VelocityAutoCorrelation(
            window_size=100,
            device=device,
            use_running_average=True,
        )

        # Set up trajectory reporter
        reporter = TrajectoryReporter(
            "simulation_vacf.h5",
            state_frequency=100,
            prop_calculators={10: {"vacf": vacf_calc}},
        )
    """

    def __init__(
        self,
        *,
        window_size: int,
        device: torch.device,
        use_running_average: bool = True,
        normalize: bool = True,
        mass_weighted: bool = False,
    ) -> None:
        """Initialize VACF calculator.

        Args:
            window_size: Number of steps in correlation window
            device: Computation device
            use_running_average: Whether to compute running average across windows
            normalize: Whether to divide each system's VACF by its zero-lag value,
                after averaging over atoms, components and windows
            mass_weighted: Whether to weight each atom's VACF by its mass
        """
        super().__init__(
            name="velocity",
            prop_calculator=lambda s: s.velocities,
            window_size=window_size,
            device=device,
            use_running_average=use_running_average,
            normalize=normalize,
        )
        self.mass_weighted = mass_weighted

    def _per_system(self, acf: torch.Tensor, state: MDState) -> torch.Tensor:
        # (window_size, n_atoms, 3) -> per-atom ACF (n_atoms, window_size)
        acf = acf.mean(dim=2).T
        system_idx = state.system_idx.to(acf.device)
        weights = (
            state.masses.to(device=acf.device, dtype=acf.dtype)
            if self.mass_weighted
            else torch.ones_like(system_idx, dtype=acf.dtype)
        )
        weighted_sum = _sum_per_system(
            acf * weights.unsqueeze(1), system_idx, state.n_systems
        )
        total_weight = torch.bincount(
            system_idx, weights=weights, minlength=state.n_systems
        )
        return weighted_sum / total_weight.unsqueeze(1).to(acf.dtype)

    @property
    def vacf(self) -> torch.Tensor:
        """Current VACF result.

        Shape ``(n_systems, window_size)`` for a batched state and ``(window_size,)``
        for a single system. Zeros of shape ``(window_size,)`` until the first
        window is complete.
        """
        return self._result()


class HeatFluxAutoCorrelation(_WindowedAutoCorrelation):
    """Calculator for heat flux autocorrelation function (HFACF).

    Computes HFACF by averaging the Cartesian components of each system's
    heat-flux correlation, with optional running average across windows.
    Batched systems are kept separate: ``hfacf`` has shape
    ``(n_systems, window_size)``, or ``(window_size,)`` for a single system.

    The heat current is ``J = d/dt sum_i r_i e_i``, with ``e_i`` the per-atom
    potential plus kinetic energy, in eV Å per internal time unit and not divided by
    the volume, so the unnormalized HFACF is in (eV Å / time)^2.

    Using ``HeatFluxAutoCorrelation`` with
    :class:`~ts.trajectory.TrajectoryReporter`::

        # Create HFACF calculator
        hfacf_calc = HeatFluxAutoCorrelation(
            window_size=100,
            device=device,
            use_running_average=True,
            model=model,
        )

        # Set up trajectory reporter
        reporter = TrajectoryReporter(
            "simulation_hfacf.h5",
            state_frequency=100,
            prop_calculators={10: {"hfacf": hfacf_calc}},
        )
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        window_size: int,
        device: torch.device,
        use_running_average: bool = True,
        normalize: bool = True,
    ) -> None:
        """Initialize HFACF calculator.

        Args:
            window_size: Number of steps in correlation window
            device: Computation device
            use_running_average: Whether to compute running average across windows
            normalize: Whether to divide each system's HFACF by its zero-lag value,
                after averaging over components and windows
            model: Model returning per-atom ``"energies"`` and ``"stresses"``, e.g. a
                pair potential built with ``compute_stress=True``,
                ``per_atom_energies=True`` and ``per_atom_stresses=True``
        """
        self.model = model

        def heat_flux(state: MDState) -> torch.Tensor:
            output = self.model(state)  # single forward pass for energies and stresses
            if missing := {"energies", "stresses"} - output.keys():
                raise ValueError(
                    f"HeatFluxAutoCorrelation needs per-atom energies and stresses, "
                    f"but the model output lacks {sorted(missing)}: build it with "
                    "compute_stress=True, per_atom_energies=True and "
                    "per_atom_stresses=True"
                )
            kinetic = 0.5 * (state.momenta**2).sum(dim=1) / state.masses
            # model stresses are per unit volume and in [xx, yy, zz, yz, xz, xy] order,
            # calc_heat_flux reads energy units in [xx, yy, zz, xy, xz, yz] order
            voigt = full_3x3_to_voigt_6_stress(output["stresses"])[:, [0, 1, 2, 5, 4, 3]]
            return calc_heat_flux(
                momenta=state.momenta,
                masses=state.masses,
                velocities=None,
                energies=output["energies"] + kinetic,
                stresses=voigt * state.volume[state.system_idx, None],
                batch=state.system_idx,
                is_centroid_stress=False,
                is_virial_only=False,
            )

        super().__init__(
            name="heat_flux",
            prop_calculator=heat_flux,
            window_size=window_size,
            device=device,
            use_running_average=use_running_average,
            normalize=normalize,
        )

    def _per_system(self, acf: torch.Tensor, state: MDState) -> torch.Tensor:  # noqa: ARG002
        # (window_size, n_systems, 3) -> (n_systems, window_size)
        return acf.mean(dim=2).T

    @property
    def hfacf(self) -> torch.Tensor:
        """Current HFACF result.

        Shape ``(n_systems, window_size)`` for a batched state and
        ``(window_size,)`` for a single system. Zeros of shape ``(window_size,)``
        until the first window is complete. Completed windows retain the
        heat-flux dtype, including when using the running average.
        """
        return self._result()
