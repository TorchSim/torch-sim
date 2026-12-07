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

from collections.abc import Callable
from typing import Any

import torch

from torch_sim.elastic import full_3x3_to_voigt_6_stress
from torch_sim.integrators.md import MDState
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
        device: Device where the buffer is stored
    """

    def __init__(self, size: int, device: torch.device | None = None) -> None:
        """Initialize a circular buffer.

        Args:
            size: Maximum number of elements to store
            device: Device for tensor storage (CPU or GPU)
        """
        self.size = size
        self.buffer: torch.Tensor | None = None
        self.head = 0
        self.count = 0
        self.device = device

    def append(self, value: torch.Tensor) -> None:
        """Append a new value to the buffer.

        Args:
            value (torch.Tensor): New tensor to store
        """
        if self.buffer is None:
            # Initialize buffer shape as first value
            shape = (self.size, *value.shape)
            self.buffer = torch.zeros(shape, device=self.device, dtype=value.dtype)

        if self.buffer is not None:
            self.buffer[self.head] = value
            self.head = (self.head + 1) % self.size
            self.count = min(self.count + 1, self.size)

    def get_array(self) -> torch.Tensor:
        """Get the current buffer contents as a tensor.

        Returns:
            torch.Tensor: Containing the buffered data in chronological order.
        """
        if self.count == 0 or self.buffer is None:
            return torch.empty(0, device=self.device)

        if self.count < self.size:
            # Filled portion only!
            return self.buffer[: self.count]

        # Chronological order
        # Avoid unnecessary copy if unwrapped
        if self.head == 0:
            return self.buffer

        return torch.cat([self.buffer[self.head :], self.buffer[: self.head]])

    @property
    def is_full(self) -> bool:
        """Check if the buffer is full."""
        return self.count == self.size


class CorrelationCalculator[S: SimState]:
    """Efficient on-the-fly correlation function calculator.

    Manage the calculation of time correlation functions during
    simulation, with support for both autocorrelation and cross-correlation
    of arbitrary properties. It maintains a sliding window of historical data
    and performs efficient updates.

    Attributes:
        window_size: Number of steps to keep in memory
        properties: Map of property names to their calculators
        buffers: Circular buffers for storing historical data
        correlations: Current correlation results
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
        properties: dict[str, Callable[[S], torch.Tensor]],
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        """Initialize a correlation calculator.

        Args:
            window_size: Number of steps to keep in memory
            properties: Dictionary mapping names to functions that calculate
                       properties from a SimState
            device: Device for tensor storage and computation
            normalize: Whether to normalize correlation functions to [0,1]
        """
        self.window_size = window_size
        self.properties = properties or {}
        self.device = device
        self.normalize = normalize

        self.buffers = {
            name: CircularBuffer(window_size, device=device) for name in self.properties
        }

        self.correlations: dict[str, torch.Tensor] = {}
        self.cross_correlations: dict[tuple[str, str], torch.Tensor] = {}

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
        """Update correlation calculations with new state data.

        Args:
            state: Current simulation state
        """
        # Single pass update
        buffer_count = 0
        buffer_total = len(self.buffers)

        for name, calc in self.properties.items():
            value = calc(state)
            self.buffers[name].append(value)
            if self.buffers[name].count > 1:
                buffer_count += 1

        # Correlations if we have enough data
        if buffer_count == buffer_total and buffer_total > 0:
            self._compute_correlations()

    def _compute_correlations(self) -> None:  # noqa: C901, PLR0915
        """Compute correlation functions using FFT for efficiency."""
        # Autocorrelations
        for name, buf in self.buffers.items():
            data = buf.get_array()
            if len(data) == 0:
                continue

            original_shape = data.shape

            # Reshape to [time_steps, flattened_dim]
            if len(original_shape) > 1:
                data = data.reshape(original_shape[0], -1)

            n_dims = data.shape[1] if len(data.shape) > 1 else 1

            if n_dims > 1:
                # Pre-allocate/Precompute
                acf = torch.zeros(
                    (original_shape[0], n_dims), device=self.device, dtype=data.dtype
                )

                data_centered = data - data.mean(dim=0, keepdim=True)

                if data_centered.shape[1] <= 128:  # Batch Threshold
                    # Transpose for batch FFT (dimensions become batch)
                    data_batch = data_centered.T  # Shape: [n_dims, time_steps]

                    # Batch FFT processing
                    n_fft = 2 * data_batch.shape[1]
                    fft_batch = torch.fft.rfft(data_batch, n=n_fft)
                    power_batch = torch.square(torch.abs(fft_batch))
                    corr_batch = torch.fft.irfft(power_batch)[:, : data_batch.shape[1]]

                    corr_batch = corr_batch.T  # Shape: [time_steps, n_dims]

                    if self.normalize:
                        norms = corr_batch[0].clone()
                        mask = norms > 1e-10
                        if mask.any():
                            corr_batch[:, mask] = corr_batch[:, mask] / norms[
                                mask
                            ].unsqueeze(0)

                    acf = corr_batch.reshape(original_shape)
                else:
                    # Fallback for very high-dimensional data
                    for i in range(n_dims):
                        dim_data = data_centered[:, i]

                        # FFT: n=2*len for zero-padding
                        n_fft = 2 * len(dim_data)
                        fft = torch.fft.rfft(dim_data, n=n_fft)
                        power = torch.square(torch.abs(fft))
                        corr = torch.fft.irfft(power)[: len(dim_data)]

                        if self.normalize and corr[0] > 1e-10:
                            corr = corr / corr[0]

                        acf[:, i] = corr

                    # Reshape back to match input dimensions
                    acf = acf.reshape(original_shape)
            else:
                # Single dimension case
                dim_data = data.reshape(-1) - data.mean()

                n_fft = 2 * len(dim_data)
                fft = torch.fft.rfft(dim_data, n=n_fft)
                power = torch.square(torch.abs(fft))
                corr = torch.fft.irfft(power)[: len(dim_data)]

                if self.normalize and corr[0] > 1e-10:
                    corr = corr / corr[0]

                acf = corr.reshape(original_shape)

            self.correlations[name] = acf

        # Cross-correlations
        names = list(self.buffers)
        for i, name1 in enumerate(names):
            for name2 in names[i + 1 :]:
                data1 = self.buffers[name1].get_array()
                data2 = self.buffers[name2].get_array()

                if len(data1) == 0 or len(data2) == 0:
                    continue

                min_len = min(len(data1), len(data2))
                data1 = data1[:min_len]
                data2 = data2[:min_len]

                # Multidimensional data
                if len(data1.shape) > 1 or len(data2.shape) > 1:
                    # For now, simplify by taking mean across dimensions
                    if len(data1.shape) > 1:
                        # More efficient with tuple unpacking
                        non_time_dims = tuple(range(1, len(data1.shape)))
                        data1 = torch.mean(data1, dim=non_time_dims)
                    if len(data2.shape) > 1:
                        non_time_dims = tuple(range(1, len(data2.shape)))
                        data2 = torch.mean(data2, dim=non_time_dims)

                # Center data
                data1 = data1 - data1.mean()
                data2 = data2 - data2.mean()

                n_fft = 2 * min_len
                fft1 = torch.fft.rfft(data1, n=n_fft)
                fft2 = torch.fft.rfft(data2, n=n_fft)
                ccf = torch.fft.irfft(fft1 * fft2.conj())[:min_len]

                if self.normalize and torch.abs(ccf[0]) > 1e-10:
                    ccf = ccf / ccf[0]

                self.cross_correlations[(name1, name2)] = ccf

    def get_auto_correlations(self) -> dict[str, torch.Tensor]:
        """Get autocorrelation results.

        Returns:
            Dictionary mapping property names to their correlation tensors
        """
        return self.correlations

    def get_cross_correlations(self) -> dict[tuple[str, str], torch.Tensor]:
        """Get cross-correlation results.

        Returns:
            Dictionary mapping pairs of property names to their
            cross-correlation tensors
        """
        return self.cross_correlations

    def reset(self) -> None:
        """Reset all buffers and correlations."""
        self.buffers = {
            name: CircularBuffer(self.window_size, device=self.device)
            for name in self.properties
        }
        self.correlations = {}
        self.cross_correlations = {}

    def to(self, device: torch.device) -> "CorrelationCalculator[S]":
        """Move calculator to specified device.

        Args:
            device: Target device

        Returns:
            Self, for method chaining
        """
        # Skip if already on target device
        if self.device == device:
            return self

        self.device = device

        new_buffers = {}
        for name, buf in self.buffers.items():
            new_buf = CircularBuffer(self.window_size, device=device)
            if buf.buffer is not None:
                data = buf.get_array().to(device)
                # Larger buffers use a batch
                if len(data) > 100:
                    # Balances memory transfer
                    batch_size = 20
                    for i in range(0, len(data), batch_size):
                        batch = data[i : min(i + batch_size, len(data))]
                        for j in range(len(batch)):
                            new_buf.append(batch[j])
                else:
                    for i in range(len(data)):
                        new_buf.append(data[i])
            new_buffers[name] = new_buf

        self.buffers = new_buffers

        # Move correlations
        if self.correlations:
            self.correlations = {
                name: corr.to(device) for name, corr in self.correlations.items()
            }

        if self.cross_correlations:
            self.cross_correlations = {
                names: corr.to(device) for names, corr in self.cross_correlations.items()
            }

        return self


class VelocityAutoCorrelation:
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
            normalize: Whether to normalize correlations at zero lag
            mass_weighted: Whether to weight each atom's VACF by its mass
        """
        self.corr_calc = CorrelationCalculator[MDState](
            window_size=window_size,
            properties={"velocity": lambda s: s.velocities},
            device=device,
            normalize=normalize,
        )
        self.use_running_average = use_running_average
        self.normalize = normalize
        self.mass_weighted = mass_weighted
        self._window_count = 0
        self._avg = torch.zeros(window_size, device=device)

    def __call__(self, state: MDState, _: Any = None) -> torch.Tensor:
        """Update VACF with new state.

        Args:
            state: Current simulation state, possibly with several systems
            _: Unused model argument (required property calculator interface)

        Returns:
            Number of completed correlation windows, shape (1,)
        """
        self.corr_calc.update(state)

        if self.corr_calc.buffers["velocity"].count == self.corr_calc.window_size:
            correlations = self.corr_calc.get_auto_correlations()
            # dims: (window_size, n_atoms, 3) -> per-atom ACF (n_atoms, window_size)
            acf = correlations["velocity"].mean(dim=2).T
            system_idx = state.system_idx.to(acf.device)
            denominator = torch.bincount(
                system_idx, minlength=state.n_systems
            ).to(acf.dtype)
            if self.mass_weighted:
                masses = state.masses.to(device=acf.device, dtype=acf.dtype)
                acf = acf * masses.unsqueeze(1)
                denominator = torch.bincount(
                    system_idx,
                    weights=masses,
                    minlength=state.n_systems,
                )

            vacf = acf.new_zeros(state.n_systems, acf.shape[1]).index_add(
                0, system_idx, acf
            ) / denominator.unsqueeze(1)
            if state.n_systems == 1:  # keep the single-system shape (window_size,)
                vacf = vacf.squeeze(0)

            self._window_count += 1

            if self.use_running_average and self._window_count > 1:
                factor = 1.0 / self._window_count
                self._avg += (vacf - self._avg) * factor
            else:
                self._avg = vacf

            self.corr_calc.reset()

        return torch.tensor([self._window_count], device=state.device)

    @property
    def vacf(self) -> torch.Tensor | None:
        """Current VACF result.

        Shape ``(n_systems, window_size)`` for a batched state and ``(window_size,)``
        for a single system. Zeros of shape ``(window_size,)`` until the first
        window is complete.
        """
        return self._avg


class HeatFluxAutoCorrelation:
    """Calculator for heat flux autocorrelation function (HFACF).

    Computes HFACF by averaging the Cartesian components of each system's
    heat-flux correlation, with optional running average across windows.
    Batched systems are kept separate: ``hfacf`` has shape
    ``(n_systems, window_size)``, or ``(window_size,)`` for a single system.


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
            normalize: Whether to normalize correlation functions to [0,1]
            model: Model to use for calculating heat flux
        """
        # TODO (AG): Figure out how to do it in a more efficient way
        self.model = model
        self.model.per_atom_stresses = True  # ty: ignore[unresolved-attribute]
        self.model.per_atom_energies = True  # ty: ignore[unresolved-attribute]

        def heat_flux(state: MDState) -> torch.Tensor:
            output = self.model(state)  # single forward pass for energies and stresses
            return calc_heat_flux(
                momenta=state.momenta,
                masses=state.masses,
                velocities=None,
                energies=output["energies"],
                stresses=full_3x3_to_voigt_6_stress(output["stresses"]),
                batch=state.system_idx,
                is_centroid_stress=False,
                is_virial_only=False,
            )

        self.corr_calc = CorrelationCalculator[MDState](
            window_size=window_size,
            properties={"heat_flux": heat_flux},
            device=device,
            normalize=normalize,
        )
        self.use_running_average = use_running_average
        self._window_count = 0
        self._avg = torch.zeros(window_size, device=device)

    def __call__(self, state: MDState, _: Any = None) -> torch.Tensor:
        """Update HFACF with new state.

        Args:
            state: Current simulation state
            _: Unused model argument (required property calculator interface)

        Returns:
            Number of completed correlation windows, shape (1,)
        """
        self.corr_calc.update(state)

        if self.corr_calc.buffers["heat_flux"].count == self.corr_calc.window_size:
            correlations = self.corr_calc.get_auto_correlations()
            # (window_size, n_systems, 3) -> (n_systems, window_size)
            hfacf = correlations["heat_flux"].mean(dim=2).T
            if state.n_systems == 1:
                hfacf = hfacf.squeeze(0)

            self._window_count += 1

            if self.use_running_average and self._window_count > 1:
                factor = 1.0 / self._window_count
                self._avg += (hfacf - self._avg) * factor
            else:
                self._avg = hfacf

            self.corr_calc.reset()

        return torch.tensor([self._window_count], device=state.device)

    @property
    def hfacf(self) -> torch.Tensor:
        """Current HFACF result.

        Shape ``(n_systems, window_size)`` for a batched state and
        ``(window_size,)`` for a single system. Zeros of shape ``(window_size,)``
        until the first window is complete. Completed windows retain the
        heat-flux dtype, including when using the running average.
        """
        return self._avg
