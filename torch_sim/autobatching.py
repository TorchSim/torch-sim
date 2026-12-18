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

import contextlib
import copy
import functools
import heapq
import logging
import math
import operator
import random
import threading
import time
import typing
import weakref
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, fields
from itertools import accumulate, chain, pairwise, starmap
from typing import Any, get_args

import torch

import torch_sim as ts
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torchsim_nl
from torch_sim.quantities import cell_volume
from torch_sim.state import (
    SimState,
    _select_systems,
    _slice_system_range,
    _snapshot_predictions,
    _split_constraints,
    detach_state_graph,
)
from torch_sim.transforms import complete_cell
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
    # Weights only decrease. Move newly eligible bins into a max heap, where
    # the fullest fit wins and equal fills retain their original bin order.
    waiting: list[tuple[float, int]] = []
    ready: list[tuple[float, int]] = []
    for weight, payload in entries:
        while waiting and waiting[0][0] + weight <= max_volume:
            filled, idx = heapq.heappop(waiting)
            heapq.heappush(ready, (-filled, idx))
        if ready:
            negative, idx = heapq.heappop(ready)
            filled = -negative
        else:
            idx = len(bin_entries)
            bin_entries.append([])
            filled = 0.0
        bin_entries[idx].append((weight, payload))
        heapq.heappush(waiting, (filled + weight, idx))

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
    if torch.device(model.device).type == "cpu":
        raise ValueError(
            "Memory estimation does not make sense on CPU and is unsupported."
        )

    print(  # noqa: T201
        "Model Memory Estimation: Running forward pass on state with "
        f"{state.n_atoms} atoms and {state.n_systems} systems.",
    )
    # Clear GPU memory, measuring on the model's GPU rather than the current one
    with torch.cuda.device(model.device):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        model(state)
        return torch.cuda.max_memory_allocated() / 1024**3


def _forward_seconds(sample: SimState, model: ModelInterface) -> float:
    """Time one warm CUDA forward including host overhead and outstanding kernels."""
    with torch.cuda.device(model.device):
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(sample)
        torch.cuda.synchronize()
        return time.perf_counter() - start


def _probe_fits(
    state: SimState,
    model: ModelInterface,
    count: int,
    timings: list[tuple[float, float]] | None,
    *,
    group_cost: float,
    start_size: int,
    oom_messages: Sequence[str],
) -> bool:
    """Check capacity and optionally time a warm forward without allocator cleanup."""
    try:
        sample = ts.concatenate_states([state] * count)
        measure_model_memory_forward(sample, model)
        if timings is not None and group_cost > 0:
            cost = group_cost * count
            timings.append((cost, cost / _forward_seconds(sample, model)))
    except Exception as exc:
        if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
            msg in str(exc) for msg in oom_messages
        ):
            raise
        if count == start_size:
            raise RuntimeError(
                f"A batch of {count} system(s) with "
                f"{state.n_atoms * count} atoms does not fit on the device."
            ) from exc
        return False
    return True


def determine_max_batch_size(
    state: SimState,
    model: ModelInterface,
    max_atoms: int = 500_000,
    start_size: int = 1,
    scale_factor: float = 1.6,
    oom_error_message: str | Sequence[str] = DEFAULT_OOM_ERROR_MESSAGES,
    *,
    timings: list[tuple[float, float]] | None = None,
    group_cost: float = 1.0,
    preferred_size: int | None = None,
) -> int:
    """Determine maximum batch size that fits in GPU memory.

    Uses a geometric sequence to efficiently search for the largest number of
    batches that can be processed without running out of GPU memory. This function
    incrementally tests larger batch sizes until it encounters an out-of-memory
    error or reaches the specified maximum atom count.

    Args:
        timings: Collect (cost, cost per second) for warmed CUDA forwards.
        group_cost: Cost of one copy of the input group.
        preferred_size: Try this many groups first when a single batch per
            device could cover the input. If it fits, skip the throughput sweep.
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
    fits = functools.partial(
        _probe_fits,
        state,
        model,
        group_cost=group_cost,
        start_size=start_size,
        oom_messages=[oom_error_message]
        if isinstance(oom_error_message, str)
        else oom_error_message,
    )
    try:
        # A balanced run that fits in one pass needs no search for a larger bin.
        if (
            preferred_size is not None
            and start_size < preferred_size
            and preferred_size * state.n_atoms <= max_atoms
        ):
            if fits(preferred_size, None):
                return preferred_size
            # stay two steps below the failed size, as the sweep does
            max_atoms = int(preferred_size / scale_factor**2) * state.n_atoms
        sizes = [start_size]
        while (
            next_size := max(round(sizes[-1] * scale_factor), sizes[-1] + 1)
        ) * state.n_atoms <= max_atoms:
            sizes.append(next_size)
        for idx, size in enumerate(sizes):
            if not fits(size, timings):
                safe_size = sizes[max(0, idx - 2)]
                logger.debug(
                    "OOM at %d systems (%d atoms), returning safe batch size %d",
                    size,
                    state.n_atoms * size,
                    safe_size,
                )
                return safe_size
        return sizes[-1]
    finally:
        # release the memory the probe left cached on every exit path (see Notes)
        if torch.device(model.device).type == "cuda":  # pragma: no cover
            torch.cuda.synchronize(model.device)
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
            cell=state.row_vector_cell[s0:s1],
            pbc=state.pbc[s0:s1],
            cutoff=cutoff,
            system_idx=state.system_idx[a0:a1] - s0,
        )
        scalers.extend(system_mapping.bincount(minlength=s1 - s0).float().tolist())
        s0, a0 = s1, a1
    return scalers


def _occupied_volume(state: SimState) -> torch.Tensor:
    """Cell volume in Å^3 of each system, cut to the atoms + 2 Å along open axes."""
    cell, pbc = state.row_vector_cell, state.pbc.unsqueeze(-1)
    if not pbc.all():
        # unit vectors along the open axes, orthogonal to the periodic ones
        axes = complete_cell(torch.where(pbc, cell, 0), state.pbc)
        coords = torch.einsum("ni,nai->na", state.positions, axes[state.system_idx])
        index = state.system_idx.unsqueeze(-1).expand_as(coords)
        low, high = (
            torch.zeros_like(state.pbc, dtype=coords.dtype).scatter_reduce(
                0, index, coords, reduce, include_self=False
            )
            for reduce in ("amin", "amax")
        )
        cell = torch.where(pbc, cell, axes * (high - low + 2).unsqueeze(-1))
    return cell_volume(cell)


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

    The density counts the cell along periodic axes, and the extent of the atoms plus
    2 Å along the others, whose cell vectors are arbitrary.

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
            accuracy. Defaults to 6.0.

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
        n_atoms = state.n_atoms_per_system.to(state.dtype)
        volume = _occupied_volume(state) / 1000  # A^3 -> nm^3
        return torch.where(volume > 0, n_atoms * n_atoms / volume, n_atoms).tolist()
    if memory_scales_with == "n_edges":
        return _n_edges_scalers(state, cutoff)
    raise ValueError(
        f"Invalid metric: {memory_scales_with}, must be one of {get_args(MemoryScaling)}"
    )


def _group_memory_scalers(
    state: SimState,
    memory_scales_with: MemoryScaling,
    cutoff: float,
    *,
    atom_floor: bool = False,
) -> list[float]:
    """Sum each group's costs, charging for isolated atoms during edge calibration."""
    system_scalers = calculate_memory_scalers(state, memory_scales_with, cutoff)
    if atom_floor and memory_scales_with == "n_edges":
        system_scalers = list(
            starmap(
                max, zip(system_scalers, state.n_atoms_per_system.tolist(), strict=True)
            )
        )
    if state.n_groups == state.n_systems:
        return system_scalers
    group_scalers = [0.0] * state.n_groups
    for group, scaler in zip(state.group_idx.tolist(), system_scalers, strict=True):
        group_scalers[group] += scaler
    return group_scalers


def _group_system_offsets(state: SimState) -> list[int]:
    """Index of the first system of every optimizer group, followed by n_systems."""
    group_sizes = torch.bincount(state.group_idx, minlength=state.n_groups).tolist()
    return [0, *accumulate(group_sizes)]


def _systems_of_groups(group_ids: Sequence[int], offsets: Sequence[int]) -> list[int]:
    """Systems of the given optimizer groups, group by group."""
    return [
        sys_idx
        for group_id in group_ids
        for sys_idx in range(offsets[group_id], offsets[group_id + 1])
    ]


def _sorted_by_index[V](indices: Sequence[int], items: Sequence[V]) -> list[V]:
    """Order ``items`` by their original ``indices``."""
    pairs = sorted(zip(indices, items, strict=True), key=operator.itemgetter(0))
    return [item for _, item in pairs]


def _probe_kwargs(
    batcher: "BinningAutoBatcher | InFlightAutoBatcher",
) -> dict[str, Any]:
    """The ``determine_max_batch_size`` settings of a batcher."""
    return {
        "max_atoms": batcher.max_atoms_to_try,
        "scale_factor": batcher.memory_scaling_factor,
        "oom_error_message": batcher.oom_error_message,
    }


def _padded_memory_limit(
    batcher: "BinningAutoBatcher | InFlightAutoBatcher",
    states: SimState | Sequence[SimState],
    scalers: Sequence[float],
) -> float:
    """Estimate the max memory scaler over ``states`` and apply the batcher's padding.

    The probe of the largest group fit at least one copy of it, so the padding must
    not bring the limit below that group.
    """
    limit = estimate_max_memory_scaler(
        states, batcher.model, scalers, **_probe_kwargs(batcher)
    )
    return max(limit * batcher.max_memory_padding, *scalers)


def estimate_max_memory_scaler(
    states: SimState | Sequence[SimState],
    model: ModelInterface,
    metric_values: Sequence[float] | torch.Tensor,
    **kwargs: Any,
) -> float:
    """Estimate maximum memory scaling metric that fits in GPU memory.

    Tests both minimum and maximum metric states to determine a safe upper bound
    for the memory scaling metric. This approach ensures the estimated value works
    for both small, dense systems and large, sparse systems.

    Args:
        states (SimState | Sequence[SimState]): Batched state or list of states.
            Only the two extreme optimizer groups of a batched state, or the two
            extreme states of a list, are materialized.
        model (ModelInterface): Model to test with, implementing the ModelInterface
            protocol.
        metric_values (list[float]): One metric value per optimizer group of a
            batched state (one per system by default, as calculated by
            calculate_memory_scalers()), or one per state of a list.
        **kwargs: Additional keyword arguments passed to determine_max_batch_size.

    Returns:
        float: Maximum safe metric value that fits in GPU memory: the smaller of the
            smallest and the largest state's estimates.

    Example::

        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms")
        max_metric = estimate_max_memory_scaler(state, model, metrics)
    """
    # with the float32 default, a single system's limit could round below its own metric
    metric_tensor = torch.as_tensor(metric_values, dtype=torch.float64)
    min_metric, max_metric = metric_tensor.min(), metric_tensor.max()
    min_idx, max_idx = int(metric_tensor.argmin()), int(metric_tensor.argmax())
    if isinstance(states, SimState):
        if len(metric_tensor) != states.n_groups:
            raise ValueError(
                f"Expected one metric value per optimizer group ({states.n_groups}), "
                f"got {len(metric_tensor)}"
            )
        offsets = _group_system_offsets(states)
        min_state = states[_systems_of_groups([min_idx], offsets)]
        max_state = states[_systems_of_groups([max_idx], offsets)]
    else:
        min_state, max_state = states[min_idx], states[max_idx]
    if min_metric.item() <= 0:
        raise ValueError("Memory calibration needs positive costs for all groups")
    # probe on the model's device, which may differ from the states' (several devices)
    if min_state.device != model.device:
        min_state = min_state.to(model.device)
    if max_state.device != model.device:
        max_state = max_state.to(model.device)

    print(  # noqa: T201
        "Model Memory Estimation: Estimating memory from worst case of "
        f"largest and smallest system. Largest system has {max_state.n_atoms} atoms "
        f"and {max_state.n_systems} batches, and smallest system has "
        f"{min_state.n_atoms} atoms and {min_state.n_systems} batches.",
    )

    # determine_max_batch_size releases the caching allocator on its way out, so
    # the device is already handed back before the real optimization run starts.
    if "timings" in kwargs:
        kwargs["group_cost"] = min_metric.item()
    min_state_max_batches = determine_max_batch_size(min_state, model, **kwargs)
    if max_idx == min_idx:
        return min_state_max_batches * min_metric.item()
    if "timings" in kwargs:
        kwargs["group_cost"] = max_metric.item()
    max_state_max_batches = determine_max_batch_size(max_state, model, **kwargs)

    return min(
        min_state_max_batches * min_metric.item(),
        max_state_max_batches * max_metric.item(),
    )


def _materialize[T: SimState](
    state: T, indices: list[int], offsets: list[int], constraints: list
) -> T:
    """Copy ordered contiguous systems without allocating full-state index maps."""
    start = indices[0]
    if indices == list(range(start, start + len(indices))):
        return _slice_system_range(state, start, indices[-1] + 1, offsets, constraints)
    return state[indices]


class _WorkQueue:
    """FIFO by original index, partitioned by the smallest device that fits."""

    def __init__(
        self, costs: Sequence[float], limits: Sequence[float], pending: Iterable[int]
    ) -> None:
        self._limits = sorted(set(limits))
        self._queues: list[deque[int]] = [deque() for _ in self._limits]
        self._count = 0
        for idx in pending:
            self._queues[bisect_left(self._limits, costs[idx])].append(idx)
            self._count += 1

    def __len__(self) -> int:
        return self._count

    def _front(self, limit: float) -> deque[int] | None:
        first = None
        for capacity, queue in zip(self._limits, self._queues, strict=True):
            if capacity > limit:
                break
            if queue and (first is None or queue[0] < first[0]):
                first = queue
        return first

    def peek(self, limit: float) -> int | None:
        """Return the next eligible index without claiming it."""
        queue = self._front(limit)
        return queue[0] if queue else None

    def pop(self, limit: float) -> int | None:
        """Claim the next eligible index, leaving larger jobs for other workers."""
        queue = self._front(limit)
        if not queue:
            return None
        self._count -= 1
        return queue.popleft()


def _reserve(costs: Sequence[float], limits: Sequence[float]) -> dict[int, int]:
    """Reserve work for smaller devices first, so larger jobs always have a home."""
    pending = _WorkQueue(costs, limits, range(len(costs)))
    reserved = {}
    for worker in sorted(range(len(limits)), key=limits.__getitem__):
        if (idx := pending.pop(limits[worker])) is not None:
            reserved[worker] = idx
    return reserved


def _require_reorderable_model(model: ModelInterface) -> None:
    """Reject order-dependent potentials before splitting or retiring systems."""
    if model.requires_fixed_batch:
        raise ValueError(
            f"{type(model).__name__} depends on the original system order. "
            "Disable autobatching or optimize systems individually."
        )


def _can_probe(model: ModelInterface) -> bool:
    return torch.device(model.device).type == "cuda"


def probe_model(models: Sequence[ModelInterface]) -> ModelInterface:
    """The replica to estimate the memory limit on: the GPU with the least free memory.

    This is an estimate. Off CUDA, use the primary replica.
    """
    devices = [torch.device(model.device) for model in models]
    if len(models) == 1 or any(device.type != "cuda" for device in devices):
        return models[0]
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    return models[free.index(min(free))]


type _Metric = MemoryScaling | Callable[[SimState], Sequence[float] | torch.Tensor]


@dataclass(frozen=True, slots=True, kw_only=True)
class Batching:
    """Reusable runner settings. A tuple of limits follows replica order.

    Set max_atoms for an atom budget, or limit for a budget in units of metric.
    A custom metric returns a sequence or 1D tensor of nonnegative costs, one
    per optimizer group. Automatic edge calibration charges at least one unit
    per atom, so even isolated atoms consume capacity. With no
    limit CUDA probes the model, while CPU splits by estimated work. Explicit
    limits skip calibration. A group is never split. A probe's result is kept
    for later runs with this object and the same model, unless an input has more
    atoms than were probed. Create a new object to probe again.
    """

    max_atoms: int | tuple[int, ...] | None = None
    metric: _Metric | None = None
    limit: float | tuple[float, ...] | None = None
    cutoff: float = 6.0
    scale_factor: float = 1.6
    padding: float = 0.9
    max_probe_atoms: int = 500_000
    # model -> (metric, preferred size) -> (atoms probed, capacity, timings)
    _probes: weakref.WeakKeyDictionary[
        ModelInterface, dict[tuple, tuple[int, float, list[tuple[float, float]]]]
    ] = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False, compare=False
    )

    def __getstate__(self) -> tuple:
        """Pickle the settings, not the probe results of models in this process."""
        return tuple(getattr(self, f.name) for f in fields(self) if f.init)

    def __setstate__(self, values: tuple) -> None:
        """Restore the settings with no probe results."""
        names = [f.name for f in fields(self) if f.init]
        for name, value in zip(names, values, strict=True):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_probes", weakref.WeakKeyDictionary())

    def __post_init__(self) -> None:
        """Reject conflicting capacity units and invalid probe parameters."""
        if self.max_atoms is not None and (
            self.limit is not None or self.metric is not None
        ):
            raise ValueError("Use max_atoms alone or specify metric and limit")
        if (
            not 0 < self.padding <= 1
            or self.scale_factor <= 1
            or self.max_probe_atoms < 1
        ):
            raise ValueError("Invalid probe padding, scale factor or atom count")
        if callable(self.metric) and self.limit is None:
            raise ValueError("A custom metric requires an explicit limit")

    def plan(
        self,
        state: SimState,
        model: ModelInterface | Sequence[ModelInterface],
        *,
        batches: Sequence[Sequence[int]] | None = None,
    ) -> "BatchPlan":
        """Plan fixed batches for static or integrate, optionally specifying group IDs."""
        from torch_sim._multi_device import as_replicas

        models = as_replicas(model)
        _require_reorderable_model(models[0])
        largest = max(map(len, batches), default=0) if batches is not None else None
        budget = self._budget(state, models, largest=largest)
        bins = budget.pack() if batches is None else batches
        plan = BatchPlan(
            tuple(tuple(map(operator.index, batch)) for batch in bins),
            tuple(_group_system_offsets(state)),
            budget.limits,
            budget.metric,
            self.cutoff,
        )
        plan.batch_costs(budget.costs)
        return plan

    def _budget(
        self,
        state: SimState,
        models: Sequence[ModelInterface],
        *,
        largest: int | None = None,
    ) -> "_Budget":
        metric: _Metric = (
            "n_atoms"
            if self.max_atoms is not None
            else self.metric or models[0].memory_scales_with
        )
        limit = self.limit if self.max_atoms is None else self.max_atoms
        if limit is None and metric == "n_edges":
            # Keep the calibrated units when a fixed plan is reused.
            metric = functools.partial(
                _group_memory_scalers,
                memory_scales_with="n_edges",
                cutoff=self.cutoff,
                atom_floor=True,
            )
        costs = _costs(state, metric, self.cutoff)
        target = None
        if limit is None:
            model = probe_model(models)
            if _can_probe(model):
                preferred_size = None
                if (largest or len(models) > 1) and min(costs) == max(costs):
                    per_worker = largest or math.ceil(len(costs) / len(models))
                    preferred_size = math.ceil(per_worker / self.padding)
                probe_atoms = (
                    self.max_probe_atoms
                    if largest and preferred_size
                    else min(self.max_probe_atoms, state.n_atoms)
                )
                probes = self._probes.setdefault(model, {})
                key = (self.metric or models[0].memory_scales_with, preferred_size)
                if key not in probes or probes[key][0] < probe_atoms:
                    timings: list[tuple[float, float]] = []
                    capacity = estimate_max_memory_scaler(
                        state,
                        model,
                        costs,
                        max_atoms=probe_atoms,
                        scale_factor=self.scale_factor,
                        timings=timings,
                        preferred_size=preferred_size,
                    )
                    probes[key] = (probe_atoms, capacity, timings)
                _, capacity, timings = probes[key]
                limit = max(capacity * self.padding, *costs)
                eligible = [(size, rate) for size, rate in timings if size <= limit]
                if eligible:
                    best = max(rate for _, rate in eligible)
                    target = min(size for size, rate in eligible if rate >= best * 0.95)
            else:
                limit = max(functools.reduce(operator.add, costs, 0.0), 1.0)
        limits = limit if isinstance(limit, tuple) else (limit,) * len(models)
        if len(limits) != len(models):
            raise ValueError("Provide one finite positive limit per replica")
        _validate_limits(limits)
        if max(costs) > max(limits):
            raise ValueError(
                f"Optimizer group {costs.index(max(costs))} exceeds all device limits"
            )
        return _Budget(costs, limits, target, metric)


def _validate_limits(limits: tuple[float, ...]) -> None:
    if not limits or not all(math.isfinite(val) and val > 0 for val in limits):
        raise ValueError("Provide one finite positive limit per replica")


def _costs(state: SimState, metric: _Metric, cutoff: float) -> list[float]:
    if not callable(metric):
        return _group_memory_scalers(state, metric, cutoff)
    values = metric(state)
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError("Expected a 1D cost tensor")
        costs = values.tolist()
    else:
        costs = [float(value) for value in values]
    if len(costs) != state.n_groups or not all(
        math.isfinite(cost) and cost >= 0 for cost in costs
    ):
        raise ValueError("Expected one finite nonnegative cost per optimizer group")
    return costs


@dataclass(frozen=True, slots=True)
class BatchPlan:
    """Fixed group membership, independent of coordinates, random streams and cursors."""

    batches: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    limits: tuple[float, ...]
    metric: _Metric
    cutoff: float

    def batch_costs(self, costs: list[float]) -> list[float]:
        """Check exact group coverage and compute each batch’s current cost."""
        _validate_limits(self.limits)
        seen = [False] * len(costs)
        totals = []
        for batch in self.batches:
            if not batch:
                raise ValueError("Empty batch in plan")
            total = 0.0
            for idx in batch:
                if not isinstance(idx, int) or not 0 <= idx < len(costs) or seen[idx]:
                    raise ValueError(f"Invalid or duplicate group {idx} in plan")
                seen[idx] = True
                total += costs[idx]
            if total > max(self.limits):
                raise ValueError(f"Planned batch exceeds all device limits: {total}")
            totals.append(total)
        if not all(seen):
            raise ValueError("Plan must include every group exactly once")
        return totals


@dataclass(slots=True)
class _Budget:
    costs: list[float]
    limits: tuple[float, ...]
    target: float | None
    metric: _Metric

    def pack(self) -> list[list[int]]:
        """Fill bins within capacity, splitting large bins when replicas would idle."""
        target = min(max(self.limits), self.target or max(self.limits))
        n_workers = min(len(self.costs), len(self.limits))
        if len(set(self.limits)) > 1:
            return self._pack_heterogeneous(target)

        if n_workers > 1 and len(set(self.costs)) == 1:
            # Equal contiguous slices avoid both indexing and a tiny tail batch.
            width = math.ceil(len(self.costs) / n_workers)
            if functools.reduce(operator.add, self.costs[:width], 0.0) <= target:
                cuts = [
                    idx * len(self.costs) // n_workers for idx in range(n_workers + 1)
                ]
                return [list(range(start, end)) for start, end in pairwise(cuts)]
        total = functools.reduce(operator.add, self.costs, 0.0)
        if n_workers == 1 and total <= target:
            return [list(range(len(self.costs)))]  # packing adds in another order
        if n_workers > 1:
            # One batch per worker if that fits: heaviest groups first, each to the
            # worker with the least work and then the fewest groups.
            loads = [(0.0, 0, worker) for worker in range(n_workers)]
            bins: list[list[int]] = [[] for _ in loads]
            for idx in sorted(range(len(self.costs)), key=lambda idx: -self.costs[idx]):
                load, count, worker = heapq.heappop(loads)
                bins[worker].append(idx)
                heapq.heappush(loads, (load + self.costs[idx], count + 1, worker))
            if max(loads)[0] <= target:
                return bins
            target = min(target, total / n_workers)
        items = dict(enumerate(self.costs))
        bins = [list(batch) for batch in to_constant_volume_bins(items, target)]
        # Even zero-cost groups need a worker.
        while len(bins) < n_workers:
            largest = max(bins, key=len)
            mid = len(largest) // 2
            bins.append(largest[mid:])
            del largest[mid:]
        return bins

    def _pack_heterogeneous(self, target: float) -> list[list[int]]:
        """Reserve one group per eligible worker before filling each round."""
        pending = _WorkQueue(self.costs, self.limits, range(len(self.costs)))
        limits = sorted(self.limits)
        total = sum(self.costs)
        bins = []
        while pending:
            reserved = [
                (limit, first)
                for limit in limits
                if (first := pending.pop(limit)) is not None
            ]
            for pos, (limit, first) in enumerate(reserved):
                left = len(reserved) - pos
                cap = min(limit, target, total / left)
                # With no work estimate, share the unreserved groups by count.
                extra = math.ceil(len(pending) / left) if not total else len(pending)
                batch = [first]
                filled = self.costs[first]
                for _ in range(extra):
                    idx = pending.peek(limit)
                    if idx is None or filled + self.costs[idx] > cap:
                        break
                    pending.pop(limit)
                    batch.append(idx)
                    filled += self.costs[idx]
                bins.append(batch)
                total -= filled
        return bins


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
        index_bins (list[list[int]]): Optimizer groups (one per state by default)
            that are batched together.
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
                Defaults to 6.0.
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
        self._atom_floor = max_memory_scaler is None
        self.max_atoms_to_try = max_atoms_to_try
        self.memory_scales_with = memory_scales_with
        self.cutoff = cutoff
        self.model = model
        self.memory_scaling_factor = memory_scaling_factor
        self.max_memory_padding = max_memory_padding
        self.oom_error_message = oom_error_message

    def load_states(
        self,
        states: T | Sequence[T],
        *,
        plan: BatchPlan | None = None,
        budget: _Budget | None = None,
    ) -> float:
        """Load new states into the batcher.

        Processes the input states, computes memory scaling metrics for each,
        and organizes them into optimal batches using a bin-packing algorithm
        to maximize GPU utilization.

        Args:
            plan: Reuse the fixed group membership of this plan.
            budget: Precomputed costs and device limits for this run.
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
        offsets = self._group_offsets = _group_system_offsets(batched)
        if plan is not None:
            if tuple(offsets) != plan.offsets:
                raise ValueError("Group layout has changed since planning")
            self.memory_scalers = _costs(batched, plan.metric, plan.cutoff)
            self.limits = plan.limits
            self.index_bins = [list(batch) for batch in plan.batches]
            self.batch_costs = plan.batch_costs(self.memory_scalers)
        else:
            if budget is None:
                costs = _group_memory_scalers(
                    batched,
                    self.memory_scales_with,
                    self.cutoff,
                    atom_floor=self._atom_floor,
                )
                limit = self.max_memory_scaler or _padded_memory_limit(
                    self, batched, costs
                )
                if max(costs) > limit:
                    raise ValueError(
                        f"Max metric of optimizer group with index "
                        f"{costs.index(max(costs))} in states: {max(costs)} "
                        f"is greater than max_metric {limit}"
                    )
                budget = _Budget(costs, (limit,), None, self.memory_scales_with)
            self.memory_scalers = budget.costs
            self.limits = budget.limits
            self.index_bins = budget.pack()
            # Use the same addition order as packing, including fractional boundaries.
            self.batch_costs = [
                functools.reduce(
                    operator.add, (self.memory_scalers[idx] for idx in batch), 0.0
                )
                for batch in self.index_bins
            ]
        self.max_memory_scaler = max(self.limits)
        self.index_to_scaler = dict(enumerate(self.memory_scalers))
        self._atom_offsets = [0, *accumulate(batched.n_atoms_per_system.tolist())]
        self._constraints = _split_constraints(batched)
        # Batches are sliced from the loaded state when they are requested
        self._bin_system_idx = [
            _systems_of_groups(index_bin, offsets) for index_bin in self.index_bins
        ]
        # Per-system streams own their draws. Looking up an unused default
        # generator would consume a seed from the global generator.
        self._bin_seeds: list[int] = []
        if len(self.index_bins) > 1 and batched._rng_streams is None:  # noqa: SLF001
            parent = batched.rng
            draw = torch.randint(
                2**62, (1,), generator=parent.clone_state(), device=batched.device
            )
            # CPU generators keep the low 32 bits of a seed, so draw distinct 32-bit
            # seeds that also differ from the parent's
            reserved = parent.initial_seed() % 2**32
            sample = random.Random(int(draw)).sample(  # noqa: S311
                range(2**32 - 1), len(self.index_bins) - 1
            )
            self._bin_seeds = [seed + (seed >= reserved) for seed in sample]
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
            tuple[T | None, list[int]]: The next batch, or None if no batches are
                left, and the indices of its systems in the loaded states.
        """
        if self.current_state_bin >= len(self.index_bins):
            return None, []
        batch = self._batch_at(self.current_state_bin)
        self.current_state_bin += 1
        return batch

    def _slice_from(self, host: T) -> None:
        """Slice batches from ``host``, a copy of the loaded state on the CPU."""
        self._batched, self._constraints = host, _split_constraints(host)

    def _batch_at(self, index: int) -> tuple[T, list[int]]:
        """Materialize a reserved bin without reading or changing the shared cursor."""
        n_bins = len(self.index_bins)
        system_indices = self._bin_system_idx[index]
        state = _materialize(
            self._batched, system_indices, self._atom_offsets, self._constraints
        )
        if index and self._bin_seeds:
            state._rng = self._bin_seeds[index - 1]  # noqa: SLF001
        logger.info(
            "BinningAutoBatcher: returning batch %d/%d with %d system(s), "
            "%d batch(es) remaining",
            index + 1,
            n_bins,
            state.n_systems,
            n_bins - index - 1,
        )
        return state, system_indices

    def __iter__(self) -> Iterator[tuple[T, list[int]]]:
        """Iterate over the remaining batches and their system indices."""
        return self

    def __next__(self) -> tuple[T, list[int]]:
        """Return the next batch and its system indices, or raise StopIteration."""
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
                either concatenated batch states that will be split, or states already
                split by optimizer group (``split_groups``).

        Returns:
            list[SimState]: States in their original order, with shape information
                matching the original input states.

        Raises:
            ValueError: If the number of states doesn't match the number of
                original indices.
        """
        all_states = list(
            chain.from_iterable(state.split_groups() for state in batched_states)
        )
        original_indices = list(chain.from_iterable(self.index_bins))

        if len(all_states) != len(original_indices):
            raise ValueError(
                f"Number of states ({len(all_states)}) does not match number of "
                f"original indices ({len(original_indices)}). Split results by optimizer "
                "group, not by system."
            )

        return _sorted_by_index(original_indices, all_states)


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
        completed_idx_og_order (list[int]): Original indices of completed states.
        current_scalers (list[float]): Memory metrics for states in current batch.
        iteration_count (list[int]): Number of iterations for each state.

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
                Defaults to 6.0.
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
        self._atom_floor = self.max_memory_scaler is None
        self.max_atoms_to_try = max_atoms_to_try
        self.memory_scaling_factor = memory_scaling_factor
        self.max_iterations = max_iterations
        self.max_memory_padding = max_memory_padding
        self.oom_error_message = oom_error_message

    def load_states(
        self,
        states: Sequence[T] | Iterator[T] | T,
        *,
        n_devices: int = 1,
        budget: _Budget | None = None,
    ) -> float | None:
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
            budget: Precomputed costs and device limits for this run.
            n_devices (int): Number of devices that share the groups, through
                replicas of this batcher. A batch then holds about ``1 / n_devices``
                of the total memory scaler, so that every device gets groups. Needs a
                list or batched state. Defaults to 1.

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
        if n_devices < 1:
            raise ValueError("n_devices must be positive")
        self._queue: _WorkQueue | None = None
        self.workers = list(range(n_devices))
        self._limits: tuple[float, ...] = ()
        self._target = budget.target if budget else None
        self._batched: T | None = None
        self.states_iterator: Iterator[T] | None = None
        # Replicas on other devices share the pending groups under this lock, and move
        # the groups they admit to their own device (None: the loaded state's). A lock
        # can't be pickled, so a batcher for one device holds none.
        self._lock = threading.Lock() if n_devices > 1 else contextlib.nullcontext()
        self._device: torch.device | None = None
        # Groups waiting for a batch: (group id, memory scaler, state of a streamed
        # group, None for groups that are sliced from the loaded state)
        self._pending: deque[tuple[int, float, T | None]] = deque()
        if isinstance(states, Iterator):
            if n_devices > 1:
                raise ValueError("Sharing groups among devices needs a list or state")
            self.states_iterator = states
            self.memory_scalers = []
            self._group_offsets = [0]
        else:
            batched = (
                ts.concatenate_states(states) if isinstance(states, Sequence) else states
            )
            self._batched = batched
            self.memory_scalers = (
                budget.costs
                if budget
                else _group_memory_scalers(
                    batched,
                    self.memory_scales_with,
                    self.cutoff,
                    atom_floor=self._atom_floor,
                )
            )
            self._group_offsets = _group_system_offsets(batched)
            self._system_atom_offsets = [
                0,
                *accumulate(batched.n_atoms_per_system.tolist()),
            ]
            self._system_constraints = _split_constraints(batched)
            if budget is not None:
                self.max_memory_scaler = max(budget.limits)
                if len(set(budget.limits)) > 1:
                    self._limits = budget.limits
            if self._limits:
                # Reserve one group per eligible worker. Other admissions draw
                # only from the unreserved queue, including during startup.
                reserved = _reserve(self.memory_scalers, self._limits)
                self.workers = list(reserved)
                n_devices = len(reserved)
                self._pending.extend(
                    (idx, self.memory_scalers[idx], None) for idx in reserved.values()
                )
                taken = set(reserved.values())
                self._queue = _WorkQueue(
                    self.memory_scalers,
                    self._limits,
                    (idx for idx in range(len(self.memory_scalers)) if idx not in taken),
                )
            else:
                self._pending.extend(
                    (idx, cost, None) for idx, cost in enumerate(self.memory_scalers)
                )
            # When all the states are known, estimate the limit over them as
            # BinningAutoBatcher does. Lazy iterators instead probe the first group.
            if not self.max_memory_scaler:
                self.max_memory_scaler = _padded_memory_limit(
                    self, batched, self.memory_scalers
                )
            # fail before any work is done, not when the largest group's turn comes
            self._check_fits(max(self.memory_scalers))
            if self._limits:
                self.max_memory_scaler = self._limits[self.workers[0]]
        self._remaining_scaler = sum(self.memory_scalers) if n_devices > 1 else 0
        self.iteration_count = [0] * len(self.memory_scalers)

        self.current_scalers = []
        self.current_idx = []

        self.completed_idx_og_order = []

        self.first_batch_returned = False
        self._first_batch = self._get_first_batch(n_devices)
        return self.max_memory_scaler

    def system_indices(self, group_ids: Sequence[int]) -> list[int]:
        """Map optimizer group indices to the indices of their systems.

        Args:
            group_ids (Sequence[int]): Group indices as found in ``current_idx`` and
                ``completed_idx_og_order``.

        Returns:
            list[int]: Indices of the groups' systems in the loaded states, group by
                group.
        """
        return _systems_of_groups(group_ids, self._group_offsets)

    def _peek_group(
        self, queue: _WorkQueue | None = None
    ) -> tuple[int, float, T | None] | None:
        """Return the next eligible group, pulling one streamed item if needed."""
        if queue is not None and self.max_memory_scaler is not None:
            idx = queue.peek(self.max_memory_scaler)
            return None if idx is None else (idx, self.memory_scalers[idx], None)
        while not self._pending and self.states_iterator is not None:
            state = next(self.states_iterator, None)
            if state is None:
                self.states_iterator = None
                break
            scalers = _group_memory_scalers(
                state, self.memory_scales_with, self.cutoff, atom_floor=self._atom_floor
            )
            for scaler, group_state in zip(scalers, state.split_groups(), strict=True):
                self._pending.append((len(self.memory_scalers), scaler, group_state))
                self.memory_scalers.append(scaler)
                self.iteration_count.append(0)
                self._group_offsets.append(
                    self._group_offsets[-1] + group_state.n_systems
                )
        return self._pending[0] if self._pending else None

    def _check_fits(self, scaler: float) -> float:
        """Return the hard limit or raise if this group exceeds it on its own."""
        if self.max_memory_scaler is None:
            raise ValueError("max_memory_scaler must be set before adding groups")
        if scaler > self.max_memory_scaler:
            raise ValueError(
                f"State {scaler=} is greater than max_metric {self.max_memory_scaler}"
                ", please set a larger max_metric or run smaller systems metric."
            )
        return self.max_memory_scaler

    def _admit_groups(self, n_devices: int = 1) -> list[T]:
        """Add pending groups to the batch while they fit, returning their states."""
        total_scaler = functools.reduce(operator.add, self.current_scalers, 0.0)
        new_idx: list[int] = []
        new_states: list[T] = []
        # Only the initial partition needs a quota. Later swaps fill available room.
        share = self._remaining_scaler / n_devices if n_devices > 1 else math.inf
        count = len(self._pending) + (len(self._queue) if self._queue else 0)
        limit = count - n_devices + 1 if share else math.ceil(count / n_devices)
        with self._lock:  # replicas pop the shared pending groups one batch at a time
            while True:
                queue = self._queue if new_idx or not self._pending else None
                pending = self._peek_group(queue)
                if pending is None:
                    break
                group_id, scaler, group_state = pending
                capacity = self._check_fits(scaler)
                if (
                    self._target
                    and self.current_idx
                    and total_scaler + scaler > self._target
                ):
                    break
                if total_scaler + scaler > capacity or (
                    n_devices > 1
                    and new_idx
                    and (len(new_idx) >= limit or total_scaler + scaler / 2 > share)
                ):
                    break
                if queue is not None:
                    queue.pop(capacity)
                else:
                    self._pending.popleft()
                total_scaler += scaler
                self.current_scalers.append(scaler)
                self.current_idx.append(group_id)
                new_idx.append(group_id)
                if group_state is not None:
                    new_states.append(group_state)
        if self._batched is not None and new_idx:
            new_states = [
                _materialize(
                    self._batched,
                    self.system_indices(new_idx),
                    self._system_atom_offsets,
                    self._system_constraints,
                )
            ]
        if n_devices > 1:
            self._remaining_scaler -= total_scaler
        if (
            self._device is not None
            and new_states
            and new_states[0].device != self._device
        ):
            new_states[0] = new_states[0].to(self._device)
        return new_states

    def _slice_from(self, host: T) -> None:
        """Slice groups from ``host``, a copy of the loaded state on the CPU.

        Admitted groups still go to the loaded state's device.
        """
        self._device = self._device or typing.cast("T", self._batched).device
        self._batched, self._system_constraints = host, _split_constraints(host)

    def _replica(
        self, device: torch.device, n_devices: int = 1
    ) -> "InFlightAutoBatcher[T] | None":
        """A batcher on ``device`` that admits groups from this batcher's pending ones.

        Replicas share the loaded state and the queue of pending groups, so each device
        takes groups as its own converge. Group indices stay those of the loaded
        state, while each replica tracks its own batch and completed groups. The
        pending groups are still to be shared among ``n_devices``, this one included.

        Returns:
            InFlightAutoBatcher | None: The replica with its first batch admitted, or
                None if no groups are left.
        """
        if not self._pending:
            return None
        replica = copy.copy(self)
        replica._device = device  # noqa: SLF001
        if self._limits:
            replica.max_memory_scaler = self._limits[self.workers[-n_devices]]
        replica.current_scalers, replica.current_idx = [], []
        replica.completed_idx_og_order = []
        # Each group belongs to one worker, so iteration_count can stay shared.
        (replica._first_batch,) = replica._admit_groups(n_devices)  # noqa: SLF001
        self._remaining_scaler = replica._remaining_scaler  # noqa: SLF001
        # Start each device on a distinct stream without advancing the primary.
        replica._first_batch._rng = (  # noqa: SLF001
            self._first_batch.rng.initial_seed() + len(self.workers) - n_devices
        ) % 2**64
        return replica

    def _get_first_batch(self, n_devices: int) -> T:
        """The first batch, estimating the memory limit first if it isn't set."""
        pending = self._peek_group()
        if pending is None:
            raise ValueError("Cannot batch an empty collection of states")
        _, first_scaler, first_state = pending
        if not self.max_memory_scaler and first_state is not None:
            # A lazy iterator can't be surveyed up front: probe the first group to
            # size the first batch, then refine the limit over the admitted groups.
            n_systems = determine_max_batch_size(
                first_state, self.model, **_probe_kwargs(self)
            )
            # At least one copy of the first state fit
            self.max_memory_scaler = max(n_systems * first_scaler * 0.8, first_scaler)
            states = self._admit_groups()
            self.max_memory_scaler = _padded_memory_limit(
                self, states, self.current_scalers
            )
            states += self._admit_groups()
            logger.debug(
                "InFlightAutoBatcher: estimated max_memory_scaler=%.3g",
                self.max_memory_scaler,
            )
        else:
            states = self._admit_groups(n_devices)

        logger.info(
            "InFlightAutoBatcher: starting with %d group(s) in first batch",
            len(self.current_idx),
        )
        return states[0] if self._batched is not None else ts.concatenate_states(states)

    def next_batch(
        self,
        updated_state: T | None,
        convergence_tensor: torch.Tensor | None,
        *,
        initialize: Callable[[T, list[int]], T] | None = None,
    ) -> tuple[T | None, list[T]]:
        """Get the next batch of states based on convergence.

        Removes converged states from the batch, adds new states if possible,
        and returns both the updated batch and the completed states. This method
        implements the core dynamic batching strategy of the InFlightAutoBatcher.

        Args:
            initialize: Initialize newly admitted groups before joining survivors.
            updated_state (SimState | None): Current state after processing, or None
                for the first call. Contains shape information specific to the SimState
                instance.
            convergence_tensor (torch.Tensor | None): Boolean tensor with shape
                [n_systems] on any device indicating which states have converged
                (True) or not (False). Should be None only for the first call. It is
                read, never modified.

        Returns:
            tuple[SimState | None, list[SimState]]: (next_batch, completed_states)
                where next_batch is a SimState or None if all states are processed,
                and completed_states is a list of SimState objects.

        Raises:
            ValueError: If the state or convergence_tensor is missing or misshapen.
            TypeError: If convergence_tensor is not boolean.

        Notes:
            When max_iterations is set, states that exceed this limit will be
            forcibly marked as converged regardless of their actual convergence state.
        """
        if not self.first_batch_returned:
            self.first_batch_returned = True
            first = self._first_batch
            if initialize:
                first = initialize(first, self.system_indices(self.current_idx))
            return first, []

        if convergence_tensor is None or updated_state is None:
            raise ValueError(
                "A convergence tensor must be provided after the "
                "first batch has been run."
            )
        remaining, completed = self.retire(updated_state, convergence_tensor)
        return self.refill(updated_state, remaining, initialize=initialize), completed

    def retire(
        self, updated_state: T, convergence_tensor: torch.Tensor
    ) -> tuple[T | None, list[T]]:
        """Remove completed groups so callers can finalize them before a refill."""
        if len(convergence_tensor) != updated_state.n_systems:
            raise ValueError(f"{len(convergence_tensor)=} != {updated_state.n_systems=}")
        if len(convergence_tensor.shape) != 1:
            raise ValueError(f"{len(convergence_tensor.shape)=} != 1")
        if updated_state.n_systems <= 0:
            raise ValueError(f"{updated_state.n_systems=} <= 0")
        if convergence_tensor.dtype != torch.bool:
            raise TypeError(
                f"convergence_tensor must be boolean, got {convergence_tensor.dtype}"
            )
        for abs_idx in self.current_idx:
            self.iteration_count[abs_idx] += 1

        # A group completes once all of its systems have converged or once it has
        # run max_iterations times (current_idx lists the groups in batch order)
        group_idx, device = updated_state.group_idx, updated_state.device
        n_unconverged = _sum_per_system(
            (~convergence_tensor.to(device)).long(), group_idx, updated_state.n_groups
        )
        group_done = n_unconverged == 0
        if self.max_iterations is not None:
            group_done |= torch.tensor(
                [
                    self.iteration_count[idx] >= self.max_iterations
                    for idx in self.current_idx
                ],
                device=device,
            )
        completed_idx = torch.where(group_done)[0].tolist()
        completed_states: list[T] = []
        remaining: T | None = updated_state
        if completed_idx:
            system_done = group_done[group_idx]
            completed_states = _select_systems(updated_state, system_done).split_groups()
            remaining = (
                _select_systems(updated_state, ~system_done)
                if len(completed_idx) < updated_state.n_groups
                else None
            )

        # Drop any retained autograd graph before these states are accumulated
        # for the rest of the run. A sliced state preserves grad_fn, and models
        # such as UMA return a graph-carrying energy, so without this each
        # completed state would pin its swap's full forward graph - leaking GPU
        # memory (one graph per finished system) until the device fills.
        for completed_state in completed_states:
            detach_state_graph(completed_state)

        # completed groups are dropped back to front, so the indices of the rest hold,
        # and their states are reversed to match that order
        completed_states.reverse()
        for idx in reversed(completed_idx):
            self.current_scalers.pop(idx)
            self.completed_idx_og_order.append(self.current_idx.pop(idx))
        return remaining, completed_states

    def refill(
        self,
        updated_state: T,
        remaining: T | None,
        *,
        initialize: Callable[[T, list[int]], T] | None = None,
    ) -> T | None:
        """Initialize all new groups on the worker's stream before joining survivors."""
        before = len(self.current_idx)
        new_states = self._admit_groups()
        if not new_states:
            return remaining
        arrivals = (
            new_states[0] if len(new_states) == 1 else ts.concatenate_states(new_states)
        )
        arrivals._rng = updated_state._rng  # noqa: SLF001
        if initialize:
            if remaining is updated_state:
                # Initializing arrivals may overwrite the surviving model outputs.
                _snapshot_predictions(remaining)
            arrivals = initialize(
                arrivals, self.system_indices(self.current_idx[before:])
            )
        if remaining is None:
            return arrivals
        remaining._rng = arrivals._rng  # noqa: SLF001
        return ts.concatenate_states([remaining, arrivals])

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
        return _sorted_by_index(self.completed_idx_og_order, completed_states)
