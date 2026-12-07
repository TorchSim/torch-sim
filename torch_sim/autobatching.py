"""Automatic batching and GPU memory management.

This module provides utilities for efficient batch processing of simulation states
by dynamically determining optimal batch sizes based on GPU memory constraints.
It includes tools for memory usage estimation, batch size determination, and
two complementary strategies for batching: binning and hot-swapping.

Example:
    Using BinningAutoBatcher with a model::

        batcher = BinningAutoBatcher(model, memory_scales_with="n_atoms")
        batcher.load_states(states)
        final_states = []
        for batch, _indices in batcher:
            final_states.append(evolve_batch(batch))
        final_states = batcher.restore_original_order(final_states)

Notes:
    Memory scaling estimates are approximate and may need tuning for specific
    model architectures and GPU configurations.
"""

import logging
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from itertools import chain
from typing import Any, get_args

import torch

import torch_sim as ts
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torchsim_nl
from torch_sim.state import SimState, detach_state_graph
from torch_sim.typing import MemoryScaling


logger = logging.getLogger(__name__)

# Substrings used to recognise out-of-memory errors raised during the memory
# estimation forward passes. Different backends word this differently: PyTorch
# raises "CUDA out of memory", cuequivariance raises "out of memory", and
# Warp-based neighbor lists (e.g. the nvalchemiops kernels used by ORB v3) raise
# "Failed to allocate <n> bytes".
DEFAULT_OOM_ERROR_MESSAGES = ("out of memory", "Failed to allocate")

# Atoms per neighbor-list pass when computing n_edges scalers. Alchemiops holds
# fixed-width buffers of ~4.4 KiB per atom at a 6 A cutoff, so this caps the
# pass at about 1 GiB however large the state is.
N_EDGES_MAX_ATOMS_PER_CHUNK = 250_000


def to_constant_volume_bins(  # noqa: C901
    items: dict[int, float] | list[Any],
    max_volume: float,
    *,
    weight_pos: int | None = None,
    key: Callable[[Any], float] | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> list[Any]:
    """Distribute items into bins of fixed maximum volume.

    Groups items into the minimum number of bins possible while ensuring each bin's
    total weight does not exceed max_volume. Items are sorted by weight in descending
    order before binning to improve packing efficiency.

    Ported here from binpacking by @benmaier. https://pypi.org/project/binpacking.

    Args:
        items (dict[int, float] | list[float] | list[tuple]): Items to distribute,
            provided as either:
            - Dictionary with numeric weights as values: maps system_idx -> weight
            - List of numeric weights. Useful when you care about how many bins
              are needed since the index isn't tracked.
            - List of tuples containing weights (requires weight_pos or key)
        max_volume (float): Maximum allowed weight sum per bin.
        weight_pos (int | None): For tuple lists, index of weight in each tuple.
            Defaults to None.
        key (callable | None): Function to extract weight from list items.
            Defaults to None.
        lower_bound (float | None): Exclude items with weights below this value.
            Defaults to None.
        upper_bound (float | None): Exclude items with weights above this value.
            Defaults to None.

    Returns:
        list[dict[int, float]] | list[list[float]] | list[list[tuple]]:
            List of bins, where each bin contains items of the same type as input:
            - List of dictionaries if input was a dictionary
            - List of lists if input was a list of numbers
            - List of lists of tuples if input was a list of tuples

    Raises:
        ValueError: If weight_pos or key is not provided for tuple list input,
            or if lower_bound >= upper_bound.
    """
    if lower_bound is not None and upper_bound is not None and lower_bound >= upper_bound:
        raise ValueError("lower_bound is greater or equal to upper_bound")

    if not hasattr(items, "__len__"):
        raise TypeError("items must be iterable")
    if lower_bound is not None and upper_bound is not None and lower_bound >= upper_bound:
        raise ValueError("lower_bound is greater or equal to upper_bound")
    if len(items) == 0:
        return []

    # Normalize input to (weight, payload) entries. The payload is whatever gets
    # placed in the output bin: the dict key, the original tuple, or the weight.
    is_dict = isinstance(items, dict)
    if is_dict:
        entries = [(weight, k) for k, weight in items.items()]
    # list of objects: dispatch on how to extract the weight from each item
    elif weight_pos is not None:
        # weight lives at a fixed tuple/list position; payload is the original item
        entries = [(item[weight_pos], item) for item in items]
    elif key is not None:
        # custom extractor for arbitrary item types; payload is the original item
        entries = [(key(item), item) for item in items]
    elif isinstance(items[0], (tuple, list)):
        # structured items but caller didn't say how to extract a weight
        raise ValueError("Must provide weight_pos or key for tuple list")
    else:
        # plain numeric weights; the item is its own payload
        entries = [(weight, weight) for weight in items]

    if lower_bound is not None:
        entries = [e for e in entries if e[0] > lower_bound]
    if upper_bound is not None:
        entries = [e for e in entries if e[0] < upper_bound]

    # Pack heaviest first, opening a new bin only when nothing fits.
    entries.sort(key=lambda e: -e[0])
    bin_entries: list[list[tuple[float, Any]]] = []
    bin_sums: list[float] = []
    for weight, payload in entries:
        # get all bin indices that can fit this payload
        candidate_bin_indices = [
            i for i, s in enumerate(bin_sums) if s + weight <= max_volume
        ]
        if candidate_bin_indices:
            # get the idx of the most-full bin that has enough space
            b = max(candidate_bin_indices, key=lambda i: bin_sums[i])
        else:  # no bin has enough space. Create a new bin
            b = len(bin_sums)
            bin_entries.append([])
            bin_sums.append(0.0)
        bin_entries[b].append((weight, payload))
        bin_sums[b] += weight

    if is_dict:
        return [{payload: weight for weight, payload in bin_} for bin_ in bin_entries]
    return [[payload for _, payload in bin_] for bin_ in bin_entries]


def measure_model_memory_forward(state: SimState, model: ModelInterface) -> float:
    """Measure peak GPU memory usage during a model's forward pass.

    Clears GPU cache, runs a forward pass with the provided state, and measures
    the maximum memory allocated during execution. This function helps determine
    the actual GPU memory requirements for processing a simulation state.

    Args:
        state (SimState): Input state to pass to the model, with shape information
            determined by the specific SimState instance.
        model (ModelInterface): Model to measure memory usage for, implementing
            the ModelInterface protocol.

    Returns:
        float: Peak memory usage in gigabytes.

    Raises:
        ValueError: If the model device is CPU, as memory estimation is only
            meaningful for GPU-based models.

    Notes:
        This function performs a synchronization and cache clearing operation
        before measurement, which may impact performance if called frequently.
    """
    # TODO: Make it cleaner
    # assert model device is not cpu
    if (isinstance(model.device, str) and model.device == "cpu") or (
        isinstance(model.device, torch.device) and model.device.type == "cpu"
    ):
        raise ValueError(
            "Memory estimation does not make sense on CPU and is unsupported."
        )

    print(  # noqa: T201
        "Model Memory Estimation: Running forward pass on state with "
        f"{state.n_atoms} atoms and {state.n_systems} systems.",
    )
    # Clear GPU memory
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.reset_peak_memory_stats()

    model(state)

    return torch.cuda.max_memory_allocated() / 1024**3  # Convert to GB


def determine_max_batch_size(
    state: SimState,
    model: ModelInterface,
    max_atoms: int = 500_000,
    start_size: int = 1,
    scale_factor: float = 1.6,
    oom_error_message: str | Sequence[str] = DEFAULT_OOM_ERROR_MESSAGES,
) -> int:
    """Determine maximum batch size that fits in GPU memory.

    Uses a geometric sequence to efficiently search for the largest number of
    batches that can be processed without running out of GPU memory. This function
    incrementally tests larger batch sizes until it encounters an out-of-memory
    error or reaches the specified maximum atom count.

    Args:
        state (SimState): State to replicate for testing.
        model (ModelInterface): Model to test with.
        max_atoms (int): Upper limit on number of atoms to try (for safety).
            Defaults to 500,000.
        start_size (int): Initial batch size to test. Defaults to 1.
        scale_factor (float): Factor to multiply batch size by in each iteration.
            Defaults to 1.6.
        oom_error_message (str | list[str]): String or list of strings to match in
            RuntimeError messages to identify out-of-memory errors. If any
            listed substring appears in the error, it is treated as OOM.
            torch.cuda.OutOfMemoryError is always treated as OOM.
            Defaults to ``("out of memory", "Failed to allocate")``.

    Returns:
        int: Maximum number of batches that fit in GPU memory.

    Raises:
        RuntimeError: If a RuntimeError occurs that is not a
            torch.cuda.OutOfMemoryError and doesn't match any of the specified
            OOM error messages, or if the first batch size already runs out of
            memory.

    Example::

        # Find the maximum batch size for a Lennard-Jones model
        max_batches = determine_max_batch_size(
            state=sample_state, model=lj_model, max_atoms=100_000
        )

    Notes:
        The function returns a batch size slightly smaller than the actual maximum
        (with a safety margin) to avoid operating too close to memory limits.

        On CUDA devices the caching allocator is released before returning, so that
        separately-allocating backends - such as the Warp/cudaMallocAsync pool behind
        the alchemiops neighbor lists - are not starved by memory the probe left
        cached.
    """
    # Convert oom_error_message to list if it's a string
    if isinstance(oom_error_message, str):
        oom_error_message = [oom_error_message]

    # Create a geometric sequence of batch sizes
    sizes = [start_size]
    while (
        next_size := max(round(sizes[-1] * scale_factor), sizes[-1] + 1)
    ) * state.n_atoms <= max_atoms:
        sizes.append(next_size)

    try:
        for sys_idx in range(len(sizes)):
            n_systems = sizes[sys_idx]
            concat_state = ts.concatenate_states([state] * n_systems)

            try:
                measure_model_memory_forward(concat_state, model)
            except Exception as exc:
                exc_str = str(exc)
                # Check the OOM exception type or any of the OOM error messages
                if isinstance(exc, torch.cuda.OutOfMemoryError) or any(
                    msg in exc_str for msg in oom_error_message
                ):
                    if sys_idx == 0:
                        raise RuntimeError(
                            f"A batch of {n_systems} system(s) with "
                            f"{concat_state.n_atoms} atoms does not fit on the device."
                        ) from exc
                    safe_size = sizes[max(0, sys_idx - 2)]
                    logger.debug(
                        "OOM at %d systems (%d atoms), returning safe batch size %d",
                        n_systems,
                        concat_state.n_atoms,
                        safe_size,
                    )
                    return safe_size

                # Not an OOM error - re-raise
                raise

        return sizes[-1]
    finally:
        # The probing above deliberately grows batches until an OOM, which
        # leaves PyTorch's caching allocator holding most of the device memory.
        # Release it on every exit path, including the OOM return above: a
        # separate allocator - such as the Warp/cudaMallocAsync pool behind the
        # alchemiops neighbor lists - draws from what PyTorch is not holding, so
        # it can otherwise fail to allocate even a few bytes on the next call.
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def _n_edges_scalers(
    state: SimState,
    cutoff: float,
    max_atoms_per_chunk: int = N_EDGES_MAX_ATOMS_PER_CHUNK,
) -> list[float]:
    """Return per-system edge counts from the neighbor list as memory scalers.

    The neighbor list runs over contiguous runs of systems holding at most
    ``max_atoms_per_chunk`` atoms, so peak memory does not grow with the size of
    the state. A system larger than the bound runs alone. Edge counts do not
    depend on other systems, so the result equals a single pass over the state.
    """
    n_atoms_per_system = state.n_atoms_per_system.tolist()
    n_systems = len(n_atoms_per_system)
    scalers: list[float] = []
    s0 = a0 = 0
    while s0 < n_systems:
        s1, a1 = s0 + 1, a0 + n_atoms_per_system[s0]
        while s1 < n_systems and a1 - a0 + n_atoms_per_system[s1] <= max_atoms_per_chunk:
            a1 += n_atoms_per_system[s1]
            s1 += 1
        _, system_mapping, _ = torchsim_nl(
            positions=state.positions[a0:a1],
            cell=state.cell[s0:s1],
            pbc=state.pbc,
            cutoff=cutoff,
            system_idx=state.system_idx[a0:a1] - s0,
        )
        scalers.extend(system_mapping.bincount(minlength=s1 - s0).float().tolist())
        s0, a0 = s1, a1
    return scalers


def calculate_memory_scalers(
    state: SimState,
    memory_scales_with: MemoryScaling = "n_atoms_x_density",
    cutoff: float = 6.0,
) -> list[float]:
    """Calculate a metric that estimates memory requirements for each system in a state.

    Provides different scaling metrics that correlate with memory usage.
    Models with radial neighbor cutoffs generally scale with "n_atoms_x_density",
    while models with a fixed number of neighbors scale with "n_atoms".
    For molecular systems, "n_edges" gives the most accurate estimate by computing
    the actual neighbor list edge count using the provided cutoff.
    The choice of metric can significantly impact the accuracy of memory requirement
    estimations for different types of simulation systems.

    Uses vectorized operations for batched periodic states and ``state[i]``
    indexing for non-periodic systems so no eager split is needed.

    Args:
        state (SimState): State to calculate metric for, with shape information
            specific to the SimState instance.
        memory_scales_with ("n_atoms_x_density" | "n_atoms" | "n_edges"): Type of
            metric to use. "n_atoms" uses only atom count and is suitable for models
            that have a fixed number of neighbors. "n_atoms_x_density" uses atom count
            multiplied by number density and is better for models with radial cutoffs.
            "n_edges" computes the actual neighbor list edge count, which is the most
            accurate metric overall but more expensive to compute than the alternatives;
            strongly recommended for molecular systems. Defaults to "n_atoms_x_density".
        cutoff (float): Neighbor list cutoff distance in Angstroms. Only used when
            memory_scales_with="n_edges". Should match the model's cutoff for best
            accuracy. Defaults to 7.0.

    Returns:
        list[float]: Calculated metric value for each system.

    Raises:
        ValueError: If an invalid metric type is provided.

    Example::

        # Calculate memory scaling factor based on atom count
        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms")

        # Calculate memory scaling factor based on atom count and density
        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms_x_density")

        # Calculate memory scaling factor based on actual neighbor list edge count
        metrics = calculate_memory_scalers(
            state, memory_scales_with="n_edges", cutoff=5.0
        )
    """
    if memory_scales_with == "n_atoms":
        return state.n_atoms_per_system.tolist()
    if memory_scales_with == "n_atoms_x_density":
        pbc_all = (
            state.pbc.all().item()
            if torch.is_tensor(state.pbc)
            else (state.pbc if isinstance(state.pbc, bool) else all(state.pbc))
        )
        if state.n_systems > 1 and pbc_all:
            # Vectorized volume only valid when all axes periodic
            n_atoms = state.n_atoms_per_system.to(state.volume.dtype)
            volume = torch.abs(state.volume) / 1000  # A^3 -> nm^3
            return torch.where(volume > 0, n_atoms * n_atoms / volume, n_atoms).tolist()
        # per-system path (non-periodic or single system)
        scalers = []
        for system_idx in range(state.n_systems):
            system_state = state[system_idx]
            system_pbc_all = (
                system_state.pbc
                if isinstance(system_state.pbc, bool)
                else (
                    all(system_state.pbc)
                    if isinstance(system_state.pbc, (list, tuple))
                    else system_state.pbc.all().item()
                )
            )
            if system_pbc_all:
                volume = system_state.volume[0] / 1000
            else:
                bbox = (
                    system_state.positions.max(dim=0).values
                    - system_state.positions.min(dim=0).values
                )
                pbc_iter: tuple[bool, ...] | list[bool] = (
                    (system_state.pbc,) * 3
                    if isinstance(system_state.pbc, bool)
                    else (
                        system_state.pbc.tolist()
                        if torch.is_tensor(system_state.pbc)
                        else system_state.pbc
                    )
                )
                for axis_idx, periodic in enumerate(pbc_iter):
                    if not periodic:
                        bbox[axis_idx] += 2.0
                volume = bbox.prod() / 1000
            scalers.append(system_state.n_atoms * (system_state.n_atoms / volume.item()))
        return scalers
    if memory_scales_with == "n_edges":
        return _n_edges_scalers(state, cutoff)
    raise ValueError(
        f"Invalid metric: {memory_scales_with}, must be one of {get_args(MemoryScaling)}"
    )


def _unit_memory_scaler(
    state: SimState,
    memory_scales_with: MemoryScaling,
    cutoff: float,
) -> float:
    """Estimate memory for one autobatching unit, which may contain many systems."""
    return float(sum(calculate_memory_scalers(state, memory_scales_with, cutoff)))


def _group_memory_scalers(
    state: SimState,
    memory_scales_with: MemoryScaling,
    cutoff: float,
) -> list[float]:
    """Estimate memory for each optimizer group without materializing per-group states.

    Computes per-system memory scalers with the already-vectorized
    ``calculate_memory_scalers`` and segment-sums them by ``group_idx`` so that
    each group's scaler is the sum over its constituent systems.
    """
    per_system = torch.tensor(
        calculate_memory_scalers(state, memory_scales_with, cutoff),
        dtype=torch.float64,
        device=state.device,
    )
    return torch.bincount(
        state.group_idx, weights=per_system, minlength=state.n_groups
    ).tolist()


def _system_indices_for_groups(
    state: SimState, group_ids: Sequence[int], *, sort: bool = True
) -> torch.Tensor:
    """Return system indices for optimizer groups in canonical group order."""
    ordered_group_ids = sorted(group_ids) if sort else group_ids
    return torch.cat(
        [torch.where(state.group_idx == group_idx)[0] for group_idx in ordered_group_ids]
    )


def estimate_max_memory_scaler(
    states: SimState | Sequence[SimState],
    model: ModelInterface,
    metric_values: list[float] | torch.Tensor,
    **kwargs: Any,
) -> float:
    """Estimate maximum memory scaling metric that fits in GPU memory.

    Tests both minimum and maximum metric states to determine a safe upper bound
    for the memory scaling metric. This approach ensures the estimated value works
    for both small, dense systems and large, sparse systems.

    Args:
        states (SimState | Sequence[SimState]): Batched state or list of states.
            Individual systems are accessed via ``states[idx]`` (integer
            indexing), so only the two extreme states are materialized.
        model (ModelInterface): Model to test with, implementing the ModelInterface
            protocol.
        metric_values (list[float]): Corresponding metric values for each state,
            as calculated by calculate_memory_scalers().
        **kwargs: Additional keyword arguments passed to determine_max_batch_size.

    Returns:
        float: Maximum safe metric value that fits in GPU memory.

    Example::

        # Calculate metrics for a set of states
        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms")

        # Estimate maximum safe metric value
        max_metric = estimate_max_memory_scaler(states, model, metrics)

    Notes:
        This function tests batch sizes with both the smallest and largest systems
        to find a conservative estimate that works across varying system sizes.
        The returned value will be the minimum of the two estimates.
    """
    # with the float32 default, a single system's limit could round below its own metric
    metric_tensor = torch.as_tensor(metric_values, dtype=torch.float64)

    # metric_values may be per-group (e.g. from _group_memory_scalers) or per-system
    # (e.g. from calculate_memory_scalers). When indexing a batched SimState by group,
    # aggregate per-system metrics by group_idx so argmin/argmax index valid groups.
    if isinstance(states, SimState):
        metric_tensor = metric_tensor.to(device=states.device)
        if metric_tensor.numel() == states.n_groups:
            group_metrics = metric_tensor
        elif metric_tensor.numel() == states.n_systems:
            group_metrics = torch.bincount(
                states.group_idx, weights=metric_tensor, minlength=states.n_groups
            )
        else:
            raise ValueError(
                f"Expected {states.n_groups} (n_groups) or {states.n_systems} "
                f"(n_systems) metric values, got {metric_tensor.numel()}"
            )
        min_metric = group_metrics.min()
        max_metric = group_metrics.max()
        min_idx = int(group_metrics.argmin())
        max_idx = int(group_metrics.argmax())
        min_state = states[_system_indices_for_groups(states, [min_idx])]
        max_state = states[_system_indices_for_groups(states, [max_idx])]
    else:
        min_metric = metric_tensor.min()
        max_metric = metric_tensor.max()
        min_idx = int(metric_tensor.argmin())
        max_idx = int(metric_tensor.argmax())
        min_state = states[min_idx]
        max_state = states[max_idx]

    print(  # noqa: T201
        "Model Memory Estimation: Estimating memory from worst case of "
        f"largest and smallest system. Largest system has {max_state.n_atoms} atoms "
        f"and {max_state.n_systems} batches, and smallest system has "
        f"{min_state.n_atoms} atoms and {min_state.n_systems} batches.",
    )

    # determine_max_batch_size releases the caching allocator on its way out, so
    # the device is already handed back before the real optimization run starts.
    min_state_max_batches = determine_max_batch_size(min_state, model, **kwargs)
    if max_idx == min_idx:
        return min_state_max_batches * min_metric.item()
    max_state_max_batches = determine_max_batch_size(max_state, model, **kwargs)

    return min(
        min_state_max_batches * min_metric.item(),
        max_state_max_batches * max_metric.item(),
    )


class BinningAutoBatcher[T: SimState]:
    """Batcher that groups states into bins of similar computational cost.

    Divides a collection of states into batches that can be processed efficiently
    without exceeding GPU memory. States are grouped based on a memory scaling
    metric to maximize GPU utilization. This approach is ideal for scenarios where
    all states need to be evolved the same number of steps.

    To avoid a slow memory estimation step, set the `max_memory_scaler` to a
    known value.

    Attributes:
        model (ModelInterface): Model used for memory estimation and processing.
        memory_scales_with (str): Metric type used for memory estimation.
        max_memory_scaler (float): Maximum memory metric allowed per system.
        max_atoms_to_try (int): Maximum number of atoms to try when estimating memory.
        memory_scalers (list[float]): Memory scaling metrics for each state.
        index_to_scaler (dict): Mapping from state index to its scaling metric.
        index_bins (list[list[int]]): Groups of state indices that can be batched
            together.
        batched_states (list[torch.Tensor]): Per-bin system indices into the loaded
            state, used to materialize each batch lazily.
        current_state_bin (int): Index of the current batch being processed.

    Example::

        # Create a batcher with a Lennard-Jones model
        batcher = BinningAutoBatcher(
            model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=1000.0
        )

        # Load states and process them in batches
        batcher.load_states(states)
        final_states = []
        for batch, _indices in batcher:
            final_states.append(evolve_batch(batch))

        # Restore original order
        ordered_final_states = batcher.restore_original_order(final_states)
    """

    index_bins: list[list[int]]

    def __init__(
        self,
        model: ModelInterface,
        *,
        memory_scales_with: MemoryScaling = "n_atoms_x_density",
        cutoff: float = 6.0,
        max_memory_scaler: float | None = None,
        max_atoms_to_try: int = 500_000,
        memory_scaling_factor: float = 1.6,
        max_memory_padding: float = 1.0,
        oom_error_message: str | Sequence[str] = DEFAULT_OOM_ERROR_MESSAGES,
    ) -> None:
        """Initialize the binning auto-batcher.

        Args:
            model (ModelInterface): Model to batch for, used to estimate memory
                requirements.
            memory_scales_with ("n_atoms" | "n_atoms_x_density" | "n_edges"): Metric to
                use for estimating memory requirements:
                - "n_atoms": Uses only atom count
                - "n_atoms_x_density": Uses atom count multiplied by number density
                - "n_edges": Uses actual neighbor list edge count; most accurate overall
                  but more expensive; strongly recommended for molecular systems
                Defaults to "n_atoms_x_density".
            cutoff (float): Neighbor list cutoff in Angstroms. Only used when
                memory_scales_with="n_edges". Should match the model's cutoff.
                Defaults to 7.0.
            max_memory_scaler (float | None): Maximum metric value allowed per system. If
                None, will be automatically estimated. Defaults to None.
            max_atoms_to_try (int): Maximum number of atoms to try when estimating
                max_memory_scaler. Defaults to 500,000.
            memory_scaling_factor (float): Factor to multiply batch size by in each
                iteration. Larger values will get a batch size more quickly, smaller
                values will get a more accurate limit. Must be greater than 1. Defaults
                to 1.6.
            max_memory_padding (float): Multiply the auto-determined max_memory_scaler
                by this value to account for fluctuations in max memory. Defaults to 1.0.
            oom_error_message (str | list[str]): String or list of strings to match in
                RuntimeError messages to identify out-of-memory errors. If any
                listed substring appears in the error, it is treated as OOM.
                Defaults to ``("out of memory", "Failed to allocate")``.
        """
        self.max_memory_scaler = max_memory_scaler
        self.max_atoms_to_try = max_atoms_to_try
        self.memory_scales_with = memory_scales_with
        self.cutoff = cutoff
        self.model = model
        self.memory_scaling_factor = memory_scaling_factor
        self.max_memory_padding = max_memory_padding
        self.oom_error_message = oom_error_message

    def load_states(self, states: T | Sequence[T]) -> float:
        """Load new states into the batcher.

        Processes the input states, computes memory scaling metrics for each,
        and organizes them into optimal batches using a bin-packing algorithm
        to maximize GPU utilization.

        Args:
            states (SimState | list[SimState]): Collection of states to batch. Either a
                list of individual SimState objects or a single batched SimState. The
                batcher works in units of optimizer groups (one per system by default),
                so multi-system groups are kept together in the same batch.

        Returns:
            float: Maximum memory scaling metric that fits in GPU memory.

        Raises:
            ValueError: If any individual state has a memory scaling metric greater
                than the maximum allowed value.

        Example::

            # Load individual states
            batcher.load_states([state1, state2, state3])

            # Or load a batched state that will be split
            batcher.load_states(batched_state)

        Notes:
            This method resets the current state bin index, so any ongoing iteration
            will be restarted when this method is called.
        """
        batched = (
            ts.concatenate_states(states) if isinstance(states, Sequence) else states
        )
        self._batched = batched
        self.memory_scalers = _group_memory_scalers(
            batched, self.memory_scales_with, self.cutoff
        )
        if not self.max_memory_scaler:
            self.max_memory_scaler = estimate_max_memory_scaler(
                batched,
                self.model,
                self.memory_scalers,
                max_atoms=self.max_atoms_to_try,
                scale_factor=self.memory_scaling_factor,
                oom_error_message=self.oom_error_message,
            )
            # The probe of the largest system fit at least one copy of it, so the
            # padding must not bring the limit below that system
            self.max_memory_scaler = max(
                self.max_memory_scaler * self.max_memory_padding, *self.memory_scalers
            )
            logger.debug("Estimated max memory scaler: %.3g", self.max_memory_scaler)

        # verify that no systems are too large
        max_metric_value = max(self.memory_scalers)
        max_metric_idx = self.memory_scalers.index(max_metric_value)
        if max_metric_value > self.max_memory_scaler:
            raise ValueError(
                f"Max metric of system with index {max_metric_idx} in states: "
                f"{max(self.memory_scalers)} is greater than max_metric "
                f"{self.max_memory_scaler}, please set a larger max_metric "
                f"or run smaller systems metric."
            )

        self.index_to_scaler = dict(enumerate(self.memory_scalers))
        index_bins = to_constant_volume_bins(
            self.index_to_scaler, max_volume=self.max_memory_scaler
        )  # list[dict[original_index: int, memory_scale:float]]
        # Keep groups in canonical order so later split_groups() calls see contiguous
        # group blocks after the batched state is sliced.
        self.index_bins = [sorted(batch) for batch in index_bins]
        # Per bin, the system indices for that bin's groups, ordered by group so the
        # remapped group_idx after indexing matches the bin's group order. Materialized
        # lazily in next_batch to avoid eagerly splitting one SimState per group.
        self.batched_states = [
            _system_indices_for_groups(batched, index_bin)
            for index_bin in self.index_bins
        ]
        self._group_system_counts = torch.bincount(
            batched.group_idx, minlength=batched.n_groups
        ).tolist()
        # Later batches get their own seeds, so replicas don't replay one stream.
        self._bin_seeds: list[int | None] = [None]
        if len(self.batched_states) > 1:
            parent_rng = torch.Generator(device=batched.device)
            parent_rng.set_state(batched.rng.get_state())
            self._bin_seeds.extend(
                int(
                    torch.randint(
                        2**62, (1,), generator=parent_rng, device=batched.device
                    )
                )
                for _ in self.batched_states[1:]
            )
        self.current_state_bin = 0

        logger.info(
            "BinningAutoBatcher: %d group(s) across %d system(s) → %d batch(es), "
            "max_memory_scaler=%.3g",
            batched.n_groups,
            batched.n_systems,
            len(self.index_bins),
            self.max_memory_scaler,
        )
        return self.max_memory_scaler

    def next_batch(self) -> tuple[T | None, list[int]]:
        """Get the next batch of states.

        Returns batches sequentially until all states have been processed. Each batch
        contains states grouped together to maximize GPU utilization without exceeding
        memory constraints.

        Returns:
            tuple[T | None, list[int]]: A tuple containing:
                - A concatenated SimState containing the next batch of states,
                  or None if no more batches
                - List of indices of states in the current batch

        Example::

            # Get batches one by one
            for batch, indices in batcher:
                process_batch(batch)

        """
        # TODO: need to think about how this intersects with reporting too
        # TODO: definitely a clever treatment to be done with iterators here
        if self.current_state_bin < len(self.batched_states):
            system_indices = self.batched_states[self.current_state_bin]
            state = self._batched[system_indices]
            bin_seed = self._bin_seeds[self.current_state_bin]
            if bin_seed is not None:
                state.rng = bin_seed
            indices = (
                self.index_bins[self.current_state_bin]
                if self.current_state_bin < len(self.index_bins)
                else []
            )
            self.current_state_bin += 1
            remaining = len(self.batched_states) - self.current_state_bin
            logger.info(
                (
                    "BinningAutoBatcher: returning batch %d/%d with %d system(s), "
                    "%d batch(es) remaining"
                ),
                self.current_state_bin,
                len(self.batched_states),
                state.n_systems,
                remaining,
            )
            return state, indices
        return None, []

    def __iter__(self) -> Iterator[tuple[T, list[int]]]:
        """Return self as an iterator.

        Allows using the batcher in a for loop to iterate through all batches.
        Resets the current state bin index to start iteration from the beginning.

        Returns:
            Iterator[tuple[T, list[int]]]: Self as an iterator.

        Example::

            # Iterate through all batches
            for batch, indices in batcher:
                process_batch(batch)
        """
        return self

    def __next__(self) -> tuple[T, list[int]]:
        """Get the next batch for iteration.

        Implements the iterator protocol to allow using the batcher in a for loop.

        Returns:
            tuple[T, list[int]]: The next batch of states and their indices.

        Raises:
            StopIteration: When there are no more batches.
        """
        next_batch, indices = self.next_batch()
        if next_batch is None:
            raise StopIteration
        return next_batch, indices

    def restore_original_order(self, batched_states: Sequence[T]) -> list[T]:
        """Reorder processed states back to their original sequence.

        Takes states that were processed in batches and restores them to the
        original order they were provided in. This is essential after batch
        processing to ensure results correspond to the input states.

        Args:
            batched_states (Sequence[SimState]): State batches to reorder. These can be
                either concatenated batch states that will be split, or already
                split individual states.

        Returns:
            list[SimState]: States in their original order, with shape information
                matching the original input states.

        Raises:
            ValueError: If the number of states doesn't match the number of
                original indices.

        Example::

            # Process batches and restore original order
            results = []
            for batch, _indices in batcher:
                results.append(process_batch(batch))
            ordered_results = batcher.restore_original_order(results)

        """
        all_states = list(
            chain.from_iterable(state.split_groups() for state in batched_states)
        )
        original_indices = list(chain.from_iterable(self.index_bins))

        if (
            len(all_states) != len(original_indices)
            and all(state.n_systems == 1 for state in batched_states)
            and hasattr(self, "_group_system_counts")
            and len(batched_states)
            == sum(self._group_system_counts[idx] for idx in original_indices)
        ):
            reassembled: list[T] = []
            cursor = 0
            for idx in original_indices:
                count = self._group_system_counts[idx]
                chunk = list(batched_states[cursor : cursor + count])
                cursor += count
                if count == 1:
                    reassembled.append(chunk[0])
                else:
                    grouped = ts.concatenate_states(chunk)
                    grouped.group_idx = torch.zeros(
                        count, device=grouped.device, dtype=torch.int64
                    )
                    reassembled.append(grouped)
            all_states = reassembled

        if len(all_states) != len(original_indices):
            raise ValueError(
                f"Number of states ({len(all_states)}) does not match "
                f"number of original indices ({len(original_indices)})"
            )

        # sort states by original indices
        indexed_states = list(zip(original_indices, all_states, strict=True))
        return [state for _, state in sorted(indexed_states, key=lambda x: x[0])]


class InFlightAutoBatcher[T: SimState]:
    """Batcher that dynamically swaps states based on convergence.

    Optimizes GPU utilization by removing converged states from the batch and
    adding new states to process. This approach is ideal for iterative processes
    where different states may converge at different rates, such as geometry
    optimization.

    To avoid a slow memory estimation step, set the `max_memory_scaler` to a
    known value.

    Attributes:
        model (ModelInterface): Model used for memory estimation and processing.
        memory_scales_with (str): Metric type used for memory estimation.
        max_memory_scaler (float): Maximum memory metric allowed per system.
        max_atoms_to_try (int): Maximum number of atoms to try when estimating memory.
        max_iterations (int | None): Maximum number of iterations per state.
        memory_scalers (list[float]): Memory scaling metrics for each state.
        current_idx (list[int]): Indices of states in the current batch.
        completed_idx (list[int]): Indices of states that have been processed.
        completed_idx_og_order (list[int]): Original indices of completed states.
        current_scalers (list[float]): Memory metrics for states in current batch.
        iteration_count (dict[int, int]): Number of iterations for each state.

    Example::

        # Create a hot-swapping batcher
        batcher = InFlightAutoBatcher(
            model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=1000.0
        )

        # Load states and process them with convergence checking
        batcher.load_states(states)
        batch, completed_states = batcher.next_batch(None, None)

        while batch is not None:
            # Process the batch
            batch = process_batch(batch)

            # Check convergence
            convergence = check_convergence(batch)

            # Get next batch, with converged states swapped out
            batch, new_completed = batcher.next_batch(batch, convergence)
            completed_states.extend(new_completed)

        # Restore original order
        ordered_results = batcher.restore_original_order(completed_states)
    """

    def __init__(
        self,
        model: ModelInterface,
        *,
        memory_scales_with: MemoryScaling = "n_atoms_x_density",
        cutoff: float = 6.0,
        max_memory_scaler: float | None = None,
        max_atoms_to_try: int = 500_000,
        memory_scaling_factor: float = 1.6,
        max_iterations: int | None = None,
        max_memory_padding: float = 1.0,
        oom_error_message: str | Sequence[str] = DEFAULT_OOM_ERROR_MESSAGES,
    ) -> None:
        """Initialize the hot-swapping auto-batcher.

        Args:
            model (ModelInterface): Model to batch for, used to estimate memory
                requirements.
            memory_scales_with ("n_atoms" | "n_atoms_x_density" | "n_edges"): Metric to
                use for estimating memory requirements:
                - "n_atoms": Uses only atom count
                - "n_atoms_x_density": Uses atom count multiplied by number density
                - "n_edges": Uses actual neighbor list edge count; most accurate overall
                  but more expensive; strongly recommended for molecular systems
                Defaults to "n_atoms_x_density".
            cutoff (float): Neighbor list cutoff in Angstroms. Only used when
                memory_scales_with="n_edges". Should match the model's cutoff.
                Defaults to 7.0.
            max_memory_scaler (float | None): Maximum metric value allowed per system.
                If None, will be automatically estimated. Defaults to None.
            max_atoms_to_try (int): Maximum number of atoms to try when estimating
                max_memory_scaler. Defaults to 500,000.
            memory_scaling_factor (float): Factor to multiply batch size by in each
                iteration. Larger values will get a batch size more quickly, smaller
                values will get a more accurate limit. Must be greater than 1. Defaults
                to 1.6.
            max_iterations (int | None): Maximum number of iterations to process a state
                before considering it complete, regardless of convergence. Used to prevent
                infinite loops. Defaults to None (no limit).
            max_memory_padding (float): Multiply the auto-determined max_memory_scaler
                by this value to account for fluctuations in max memory. Defaults to 1.0.
            oom_error_message (str | list[str]): String or list of strings to match in
                RuntimeError messages to identify out-of-memory errors. If any
                listed substring appears in the error, it is treated as OOM.
                Defaults to ``("out of memory", "Failed to allocate")``.
        """
        self.model = model
        self.memory_scales_with = memory_scales_with
        self.cutoff = cutoff
        self.max_memory_scaler = max_memory_scaler or None
        self.max_atoms_to_try = max_atoms_to_try
        self.memory_scaling_factor = memory_scaling_factor
        self.max_iterations = max_iterations
        self.max_memory_padding = max_memory_padding
        self.oom_error_message = oom_error_message

    def load_states(self, states: Sequence[T] | Iterator[T] | T) -> float | None:
        """Load new states into the batcher.

        Processes the input states, computes memory scaling metrics for each,
        and prepares them for dynamic batching based on convergence criteria.
        Unlike BinningAutoBatcher, this doesn't create fixed batches upfront.

        Args:
            states (list[SimState] | Iterator[SimState] | SimState): Collection of
                states to batch. Can be a list of individual SimState objects, an
                iterator yielding SimState objects, or a single batched SimState.
                A list or batched state is concatenated into one state, sized up
                front and sliced lazily by optimizer group. An iterator is consumed
                lazily, one item at a time as batch room frees up.

        Raises:
            ValueError: If any individual state has a memory scaling metric greater
                than the maximum allowed value.

        Example::

            # Load individual states
            batcher.load_states([state1, state2, state3])

            # Or load a batched state that will be split
            batcher.load_states(batched_state)

            # Or load states from an iterator
            batcher.load_states(state_generator())

        Notes:
            This method resets the current state indices and completed state tracking,
            so any ongoing processing will be restarted when this method is called.
        """
        if isinstance(states, SimState | Sequence):
            batched = (
                states if isinstance(states, SimState) else ts.concatenate_states(states)
            )
            self._batched: T | None = batched
            self._states_iterator: Iterator[T] | None = None
            self._buffered_groups: deque[tuple[int, float, T]] = deque()
            self.memory_scalers = _group_memory_scalers(
                batched, self.memory_scales_with, self.cutoff
            )
            self._pending_group_ids: deque[int] = deque(range(batched.n_groups))
            self.iteration_count = [0] * batched.n_groups
            # When all the states are known, estimate the limit over them as
            # BinningAutoBatcher does. Lazy iterators instead probe the first group.
            if not self.max_memory_scaler:
                max_memory_scaler = estimate_max_memory_scaler(
                    batched,
                    self.model,
                    self.memory_scalers,
                    max_atoms=self.max_atoms_to_try,
                    scale_factor=self.memory_scaling_factor,
                    oom_error_message=self.oom_error_message,
                )
                # The probe of the largest group fit at least one copy of it, so the
                # padding must not bring the limit below that group
                self.max_memory_scaler = max(
                    max_memory_scaler * self.max_memory_padding, *self.memory_scalers
                )
        else:
            self._batched = None
            self._states_iterator = iter(states)
            self._buffered_groups = deque()
            self._pending_group_ids = deque()
            self.memory_scalers = []
            self.iteration_count = []

        self.current_scalers = []
        self.current_idx = []

        self.completed_idx_og_order = []

        self.first_batch_returned = False
        self._first_batch = self._get_first_batch()
        return self.max_memory_scaler

    def _materialize_groups(self, group_ids: Sequence[int]) -> T:
        """Slice the loaded state to materialize optimizer groups."""
        if self._batched is None:
            raise RuntimeError("_materialize_groups requires a pre-loaded batched state")
        return self._batched[_system_indices_for_groups(self._batched, group_ids)]

    def _peek_streamed_group(self) -> tuple[int, float, T] | None:
        """Fetch at most one item from the iterator and buffer its group unit(s)."""
        while not self._buffered_groups:
            if self._states_iterator is None:
                return None
            state = next(self._states_iterator, None)
            if state is None:
                self._states_iterator = None
                return None
            if state.n_systems == 0:
                continue
            group_metrics = _group_memory_scalers(
                state, self.memory_scales_with, self.cutoff
            )
            group_states = [state] if state.n_groups == 1 else state.split_groups()
            for metric, grp_state in zip(group_metrics, group_states, strict=True):
                group_id = len(self.memory_scalers)
                self.memory_scalers.append(metric)
                self.iteration_count.append(0)
                self._buffered_groups.append((group_id, metric, grp_state))
        return self._buffered_groups[0]

    def _pull_group_ids(self) -> list[int]:
        """Admit pending pre-loaded groups until the memory budget is full.

        Returns:
            list[int]: New group ids added to the batch.
        """
        if self.max_memory_scaler is None:
            raise ValueError("max_memory_scaler must be set before pulling groups")
        new_metrics: list[float] = []
        new_idx: list[int] = []
        while self._pending_group_ids:
            group_id = self._pending_group_ids[0]
            metric = self.memory_scalers[group_id]
            if metric > self.max_memory_scaler:
                raise ValueError(
                    f"State {metric=} is greater than max_metric {self.max_memory_scaler}"
                    ", please set a larger max_metric or run smaller systems metric."
                )
            if (
                sum(self.current_scalers) + sum(new_metrics) + metric
                > self.max_memory_scaler
            ):
                break

            self._pending_group_ids.popleft()
            new_metrics.append(metric)
            new_idx.append(group_id)

        self.current_scalers.extend(new_metrics)
        self.current_idx.extend(new_idx)

        return new_idx

    def _pull_streamed_groups(self) -> list[T]:
        """Admit streamed group states lazily until the memory budget is full."""
        if self.max_memory_scaler is None:
            raise ValueError("max_memory_scaler must be set before pulling groups")
        new_metrics: list[float] = []
        new_idx: list[int] = []
        new_states: list[T] = []
        while (peeked := self._peek_streamed_group()) is not None:
            group_id, metric, grp_state = peeked
            if metric > self.max_memory_scaler:
                raise ValueError(
                    f"State {metric=} is greater than max_metric {self.max_memory_scaler}"
                    ", please set a larger max_metric or run smaller systems metric."
                )
            if (
                sum(self.current_scalers) + sum(new_metrics) + metric
                > self.max_memory_scaler
            ):
                break

            self._buffered_groups.popleft()
            new_metrics.append(metric)
            new_idx.append(group_id)
            new_states.append(grp_state)

        self.current_scalers.extend(new_metrics)
        self.current_idx.extend(new_idx)

        return new_states

    def _delete_old_states(self, completed_idx: list[int]) -> None:
        """Remove completed states from tracking lists.

        Updates internal tracking of states and their metrics when states are
        completed and removed from processing.

        Args:
            completed_idx: Indices of completed states to remove.
        """
        # Sort in descending order to avoid index shifting problems
        completed_idx.sort(reverse=True)

        # update state tracking lists
        for idx in completed_idx:
            og_idx = self.current_idx.pop(idx)
            self.current_scalers.pop(idx)
            self.completed_idx_og_order.append(og_idx)

    def _get_first_batch(self) -> T:
        """Create and return the first batch of states.

        Initializes the batcher by estimating memory requirements if needed
        and creating the first batch of states to process.

        Returns:
            T: first batch of states.
        """
        if self._batched is not None:
            group_ids = self._pull_group_ids()
            if not group_ids:
                raise ValueError("Cannot batch an empty state")
            logger.info(
                "InFlightAutoBatcher: starting with %d group unit(s) in first batch",
                len(group_ids),
            )
            return self._materialize_groups(group_ids)

        peeked = self._peek_streamed_group()
        if peeked is None:
            raise ValueError("Cannot batch an empty collection of states")
        if self.max_memory_scaler:
            all_states = self._pull_streamed_groups()
        else:
            # A lazy iterator can't be surveyed up front: probe the first group to
            # size the first batch, then refine the limit over the admitted groups.
            _, first_metric, first_state = peeked
            n_systems = determine_max_batch_size(
                first_state,
                self.model,
                max_atoms=self.max_atoms_to_try,
                scale_factor=self.memory_scaling_factor,
                oom_error_message=self.oom_error_message,
            )
            # At least one copy of the first state fit
            self.max_memory_scaler = max(n_systems * first_metric * 0.8, first_metric)
            all_states = self._pull_streamed_groups()
            max_memory_scaler = estimate_max_memory_scaler(
                all_states,
                self.model,
                self.current_scalers,
                max_atoms=self.max_atoms_to_try,
                scale_factor=self.memory_scaling_factor,
                oom_error_message=self.oom_error_message,
            )
            # The probe of the largest group fit at least one copy of it, so the
            # padding must not bring the limit below that group
            self.max_memory_scaler = max(
                max_memory_scaler * self.max_memory_padding, *self.current_scalers
            )
            all_states.extend(self._pull_streamed_groups())
            logger.debug(
                "InFlightAutoBatcher: estimated max_memory_scaler=%.3g",
                self.max_memory_scaler,
            )

        logger.info(
            "InFlightAutoBatcher: starting with %d group unit(s) in first batch",
            len(all_states),
        )
        return (
            all_states[0].clone()
            if len(all_states) == 1
            else ts.concatenate_states(all_states)
        )

    def next_batch(  # noqa: C901
        self, updated_state: T | None, convergence_tensor: torch.Tensor | None
    ) -> tuple[T | None, list[T]]:
        """Get the next batch of states based on convergence.

        Removes converged states from the batch, adds new states if possible,
        and returns both the updated batch and the completed states. This method
        implements the core dynamic batching strategy of the InFlightAutoBatcher.

        Args:
            updated_state (SimState | None): Current state after processing, or None
                for the first call. Contains shape information specific to the SimState
                instance.
            convergence_tensor (torch.Tensor | None): Boolean tensor with shape
                [n_systems] indicating which states have converged (True) or not
                (False). Should be None only for the first call.

        Returns:
            tuple[SimState | None, list[SimState]]: (next_batch, completed_states)
                where next_batch is a SimState or None if all states are processed,
                and completed_states is a list of SimState objects.

        Raises:
            AssertionError: If convergence_tensor doesn't match the expected shape or
                if other validation checks fail.

        Example::

            # Initial call
            batch, completed = batcher.next_batch(None, None)

            # Process batch and check for convergence
            batch = process_batch(batch)
            convergence = check_convergence(batch)

            # Get next batch with converged states removed and new states added
            batch, completed = batcher.next_batch(batch, convergence)

        Notes:
            When max_iterations is set, states that exceed this limit will be
            forcibly marked as converged regardless of their actual convergence state.
        """
        if not self.first_batch_returned:
            self.first_batch_returned = True
            return self._first_batch, []

        if (
            convergence_tensor is None or updated_state is None
        ) and self.first_batch_returned:
            raise ValueError(
                "A convergence tensor must be provided after the "
                "first batch has been run."
            )

        # assert statements helpful for debugging, should be moved to validate fn
        # the first two are most important
        if updated_state is None:
            raise ValueError("updated_state cannot be None")
        if convergence_tensor is None:
            raise ValueError("convergence_tensor cannot be None")
        if len(convergence_tensor) != updated_state.n_systems:
            raise ValueError(f"{len(convergence_tensor)=} != {updated_state.n_systems=}")
        if len(self.current_idx) != len(self.current_scalers):
            raise ValueError(f"{len(self.current_idx)=} != {len(self.current_scalers)=}")
        if len(convergence_tensor.shape) != 1:
            raise ValueError(f"{len(convergence_tensor.shape)=} != 1")
        if updated_state.n_systems <= 0:
            raise ValueError(f"{updated_state.n_systems=} <= 0")

        # Increment attempt counters and check for max attempts in a single loop
        for cur_idx, abs_idx in enumerate(self.current_idx):
            self.iteration_count[abs_idx] += 1
            if self.max_iterations is not None and (
                self.iteration_count[abs_idx] >= self.max_iterations
            ):
                convergence_tensor[updated_state.group_idx == cur_idx] = True

        completed_idx = []
        completed_system_indices = []
        for group_idx in range(updated_state.n_groups):
            system_mask = updated_state.group_idx == group_idx
            if convergence_tensor[system_mask].all():
                completed_idx.append(group_idx)
                completed_system_indices.extend(torch.where(system_mask)[0].tolist())

        completed_states = [
            updated_state[torch.where(updated_state.group_idx == group_idx)[0]]
            for group_idx in completed_idx
        ]
        if completed_system_indices:
            updated_state.pop(completed_system_indices)

        # Drop any retained autograd graph before these states are accumulated
        # for the rest of the run. A popped state preserves grad_fn, and models
        # such as UMA return a graph-carrying energy, so without this each
        # completed state would pin its swap's full forward graph - leaking GPU
        # memory (one graph per finished system) until the device fills.
        for completed_state in completed_states:
            detach_state_graph(completed_state)

        # necessary to ensure states that finish at the same time are ordered properly
        completed_states.reverse()
        completed_idx.sort(reverse=True)

        self._delete_old_states(completed_idx)
        next_new_states: list[T]
        if self._batched is not None:
            next_group_ids = self._pull_group_ids()
            next_new_states = (
                [self._materialize_groups(next_group_ids)] if next_group_ids else []
            )
        else:
            next_new_states = self._pull_streamed_groups()

        logger.info(
            "InFlightAutoBatcher: %d group(s) completed, %d group(s) remaining in batch",
            len(completed_states),
            len(self.current_idx),
        )

        # there are no states left to run, return the completed states
        if not self.current_idx:
            return None, completed_states

        # concatenate remaining state with newly materialized groups
        next_states: list[T] = []
        if updated_state.n_systems > 0:
            next_states.append(updated_state)
        next_states.extend(next_new_states)
        if len(next_states) == 1:
            next_batch = (
                next_states[0]
                if next_states[0] is updated_state
                else next_states[0].clone()
            )
        else:
            next_batch = ts.concatenate_states(next_states)

        return next_batch, completed_states

    def restore_original_order(self, completed_states: Sequence[T]) -> list[T]:
        """Reorder completed states back to their original sequence.

        Takes states that were completed in arbitrary order and restores them
        to the original order they were provided in. This is essential after using
        the hot-swapping strategy to ensure results correspond to input states.

        Args:
            completed_states (Sequence[SimState]): Completed states to reorder. Each
                SimState contains simulation data with shape specific to its instance.

        Returns:
            list[SimState]: States in their original order, with shape information
                matching the original input states.

        Raises:
            ValueError: If the number of completed states doesn't match the
                number of completed indices.

        Example::

            # After processing with next_batch
            all_completed_states = []

            # Process all states
            while batch is not None:
                batch = process_batch(batch)
                convergence = check_convergence(batch)
                batch, new_completed = batcher.next_batch(batch, convergence)
                all_completed_states.extend(new_completed)

            # Restore original order
            ordered_results = batcher.restore_original_order(all_completed_states)

        Notes:
            This method should only be called after all states have been processed,
            or you will only get the subset of states that have completed so far.
        """
        # TODO: should act on full states, not state slices
        if len(completed_states) != len(self.completed_idx_og_order):
            raise ValueError(
                f"Number of completed states ({len(completed_states)}) does not match "
                f"number of completed indices ({len(self.completed_idx_og_order)})"
            )

        # Create pairs of (original_index, state)
        indexed_states = list(
            zip(self.completed_idx_og_order, completed_states, strict=True)
        )

        # Sort by original index
        return [state for _, state in sorted(indexed_states, key=lambda x: x[0])]
