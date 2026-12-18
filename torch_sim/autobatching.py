"""Automatic batching and GPU memory management.

``Batching`` holds the settings the runners batch with, and ``BatchPlan`` the fixed
batches of one input. The helpers below estimate how much of a memory metric fits
on a GPU.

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
            msg in str(exc) for msg in DEFAULT_OOM_ERROR_MESSAGES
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


def estimate_max_memory_scaler(
    states: SimState,
    model: ModelInterface,
    metric_values: Sequence[float] | torch.Tensor,
    **kwargs: Any,
) -> float:
    """Estimate maximum memory scaling metric that fits in GPU memory.

    Tests both minimum and maximum metric states to determine a safe upper bound
    for the memory scaling metric. This approach ensures the estimated value works
    for both small, dense systems and large, sparse systems.

    Args:
        states (SimState): Batched state. Only its two extreme optimizer groups are
            materialized.
        model (ModelInterface): Model to test with, implementing the ModelInterface
            protocol.
        metric_values (list[float]): One metric value per optimizer group (one per
            system by default, as calculated by calculate_memory_scalers()).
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
    if len(metric_tensor) != states.n_groups:
        raise ValueError(
            f"Expected one metric value per optimizer group ({states.n_groups}), "
            f"got {len(metric_tensor)}"
        )
    offsets = _group_system_offsets(states)
    min_state = states[_systems_of_groups([min_idx], offsets)]
    max_state = states[_systems_of_groups([max_idx], offsets)]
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


def _probe_model(models: Sequence[ModelInterface]) -> ModelInterface:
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
        plan, costs = self._plan(state, models, batches)
        plan._batch_costs(costs)  # noqa: SLF001
        return plan

    def _plan(
        self,
        state: SimState,
        models: Sequence[ModelInterface],
        batches: Sequence[Sequence[int]] | None = None,
    ) -> "tuple[BatchPlan, list[float]]":
        """The unchecked plan and the group costs it was made with."""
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
        return plan, budget.costs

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
            model = _probe_model(models)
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

    def split[T: SimState](self, state: T) -> Iterator[tuple[T, list[int]]]:
        """Yield each batch of ``state`` and the indices of its systems in ``state``.

        Use it to run a computation of your own in batches::

            plan = ts.Batching(max_atoms=1000).plan(state, model)
            results = [None] * state.n_systems
            for batch, system_indices in plan.split(state):
                for idx, result in zip(system_indices, compute(batch)):
                    results[idx] = result

        Batches of an unseeded state draw from random streams of their own, as in
        the runners. Call ``state.seed_systems`` first for draws that don't depend
        on the batches.

        Raises:
            ValueError: If the group layout or costs no longer fit the plan.
        """
        return iter(_FixedBatches(state, self))

    def _batch_costs(self, costs: list[float]) -> list[float]:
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


class _FixedBatches[T: SimState]:
    """The fixed batches of one static or integrate run, sliced on request.

    Attributes:
        costs (list[float]): Cost of each optimizer group.
        limits (tuple[float, ...]): Cost limit of each replica.
        batches (list[list[int]]): Optimizer groups of each batch.
        batch_costs (list[float]): Cost of each batch.
    """

    def __init__(
        self, state: T, plan: BatchPlan, costs: list[float] | None = None
    ) -> None:
        """Bind a plan's batches to ``state``.

        Args:
            state: The state to slice batches from.
            plan: The groups of each batch.
            costs: The cost of each group, if already known. By default they are
                computed with the plan's metric.

        Raises:
            ValueError: If the group layout or the costs no longer fit the plan.
        """
        self._batched = state
        offsets = self._group_offsets = _group_system_offsets(state)
        if tuple(offsets) != plan.offsets:
            raise ValueError("Group layout has changed since planning")
        if costs is None:
            costs = _costs(state, plan.metric, plan.cutoff)
        self.costs, self.limits = costs, plan.limits
        self.batches = [list(batch) for batch in plan.batches]
        self.batch_costs = plan._batch_costs(costs)  # noqa: SLF001
        self._atom_offsets = [0, *accumulate(state.n_atoms_per_system.tolist())]
        self._constraints = _split_constraints(state)
        # Batches are sliced from the state when they are requested
        self._bin_system_idx = [
            _systems_of_groups(index_bin, offsets) for index_bin in self.batches
        ]
        # Per-system streams own their draws. Looking up an unused default
        # generator would consume a seed from the global generator.
        self._bin_seeds: list[int] = []
        if len(self.batches) > 1 and state._rng_streams is None:  # noqa: SLF001
            parent = state.rng
            draw = torch.randint(
                2**62, (1,), generator=parent.clone_state(), device=state.device
            )
            # CPU generators keep the low 32 bits of a seed, so draw distinct 32-bit
            # seeds that also differ from the parent's
            reserved = parent.initial_seed() % 2**32
            sample = random.Random(int(draw)).sample(  # noqa: S311
                range(2**32 - 1), len(self.batches) - 1
            )
            self._bin_seeds = [seed + (seed >= reserved) for seed in sample]
        logger.info(
            "%d group(s) across %d system(s) → %d batch(es), limit=%.3g",
            state.n_groups,
            state.n_systems,
            len(self.batches),
            max(self.limits),
        )

    def _slice_from(self, host: T) -> None:
        """Slice batches from ``host``, a copy of the bound state on the CPU."""
        self._batched, self._constraints = host, _split_constraints(host)

    def _batch_at(self, index: int) -> tuple[T, list[int]]:
        """The batch at ``index`` and the indices of its systems in the bound state."""
        system_indices = self._bin_system_idx[index]
        state = _materialize(
            self._batched, system_indices, self._atom_offsets, self._constraints
        )
        if index and self._bin_seeds:
            state._rng = self._bin_seeds[index - 1]  # noqa: SLF001
        logger.info(
            "returning batch %d/%d with %d system(s)",
            index + 1,
            len(self.batches),
            state.n_systems,
        )
        return state, system_indices

    def __iter__(self) -> Iterator[tuple[T, list[int]]]:
        """Iterate over the batches and their system indices."""
        return map(self._batch_at, range(len(self.batches)))

    def restore_original_order(self, batched_states: Sequence[T]) -> list[T]:
        """Split the batches' results by optimizer group, in the bound state's order."""
        groups = chain.from_iterable(state.split_groups() for state in batched_states)
        return _sorted_by_index(list(chain.from_iterable(self.batches)), list(groups))


class _InFlightBatches[T: SimState]:
    """The changing batch of one optimize run on one device.

    Finished optimizer groups retire and pending ones take their room, within the
    budget's limit. Replicas on other devices share the pending groups.

    Attributes:
        costs (list[float]): Cost of each optimizer group.
        limit (float): Cost limit of this device's batch.
        workers (list[int]): Replicas that get a batch, in the order they start.
        current_idx (list[int]): Groups in the current batch, in batch order.
        current_costs (list[float]): Their costs.
        retired_idx (list[int]): Retired groups, in retirement order.
    """

    def __init__(self, state: T, budget: _Budget, *, n_devices: int = 1) -> None:
        """Admit the first batch of ``state``'s groups.

        Args:
            state: All the groups to run.
            budget: Their costs and the limit of each device.
            n_devices: Number of devices that share the groups, through replicas of
                this object. A batch then holds about ``1 / n_devices`` of the total
                cost, so that every device gets groups.
        """
        self._queue: _WorkQueue | None = None
        self.workers = list(range(n_devices))
        self._limits: tuple[float, ...] = ()
        self._target = budget.target
        self._batched = state
        # Replicas on other devices share the pending groups under this lock, and move
        # the groups they admit to their own device (None: the state's). A lock
        # can't be pickled, so a single device holds none.
        self._lock = threading.Lock() if n_devices > 1 else contextlib.nullcontext()
        self._device: torch.device | None = None
        self.costs = budget.costs
        self.limit = max(budget.limits)
        self._group_offsets = _group_system_offsets(state)
        self._system_atom_offsets = [0, *accumulate(state.n_atoms_per_system.tolist())]
        self._system_constraints = _split_constraints(state)
        # Groups waiting for a batch
        self._pending: deque[int] = deque(range(len(self.costs)))
        if len(set(budget.limits)) > 1:
            # Reserve one group per eligible worker. Other admissions draw
            # only from the unreserved queue, including during startup.
            self._limits = budget.limits
            reserved = _reserve(self.costs, self._limits)
            self.workers = list(reserved)
            n_devices = len(reserved)
            self._pending = deque(reserved.values())
            taken = set(reserved.values())
            self._queue = _WorkQueue(
                self.costs,
                self._limits,
                (idx for idx in range(len(self.costs)) if idx not in taken),
            )
            self.limit = self._limits[self.workers[0]]
        self._remaining_cost = sum(self.costs) if n_devices > 1 else 0
        self.current_costs: list[float] = []
        self.current_idx: list[int] = []
        self.retired_idx: list[int] = []
        (self._first_batch,) = self._admit_groups(n_devices)
        logger.info("starting with %d group(s) in first batch", len(self.current_idx))

    def system_indices(self, group_ids: Sequence[int]) -> list[int]:
        """The indices of the groups' systems in the bound state, group by group."""
        return _systems_of_groups(group_ids, self._group_offsets)

    def _admit_groups(self, n_devices: int = 1) -> list[T]:
        """Add pending groups to the batch while they fit, returning them as a state."""
        total = functools.reduce(operator.add, self.current_costs, 0.0)
        new_idx: list[int] = []
        # Only the initial partition needs a quota. Later swaps fill available room.
        share = self._remaining_cost / n_devices if n_devices > 1 else math.inf
        count = len(self._pending) + (len(self._queue) if self._queue else 0)
        limit = count - n_devices + 1 if share else math.ceil(count / n_devices)
        capacity = self.limit
        with self._lock:  # replicas pop the shared pending groups one batch at a time
            while True:
                queue = self._queue if new_idx or not self._pending else None
                if queue is not None:
                    group_id = queue.peek(capacity)
                else:
                    group_id = self._pending[0] if self._pending else None
                if group_id is None:
                    break
                cost = self.costs[group_id]
                if self._target and self.current_idx and total + cost > self._target:
                    break
                if total + cost > capacity or (
                    n_devices > 1
                    and new_idx
                    and (len(new_idx) >= limit or total + cost / 2 > share)
                ):
                    break
                if queue is not None:
                    queue.pop(capacity)
                else:
                    self._pending.popleft()
                total += cost
                self.current_costs.append(cost)
                self.current_idx.append(group_id)
                new_idx.append(group_id)
        if n_devices > 1:
            self._remaining_cost -= total
        if not new_idx:
            return []
        arrivals = _materialize(
            self._batched,
            self.system_indices(new_idx),
            self._system_atom_offsets,
            self._system_constraints,
        )
        if self._device is not None and arrivals.device != self._device:
            arrivals = arrivals.to(self._device)
        return [arrivals]

    def _slice_from(self, host: T) -> None:
        """Slice groups from ``host``, a copy of the bound state on the CPU.

        Admitted groups still go to the bound state's device.
        """
        self._device = self._device or self._batched.device
        self._batched, self._system_constraints = host, _split_constraints(host)

    def _replica(
        self, device: torch.device, n_devices: int = 1
    ) -> "_InFlightBatches[T] | None":
        """The batch on ``device``, which admits groups from this object's pending ones.

        Replicas share the bound state and the queue of pending groups, so each device
        takes groups as its own converge. Group indices stay those of the bound
        state, while each replica tracks its own batch and completed groups. The
        pending groups are still to be shared among ``n_devices``, this one included.

        Returns:
            _InFlightBatches | None: The replica with its first batch admitted, or
                None if no groups are left.
        """
        if not self._pending:
            return None
        replica = copy.copy(self)
        replica._device = device  # noqa: SLF001
        if self._limits:
            replica.limit = self._limits[self.workers[-n_devices]]
        replica.current_costs, replica.current_idx = [], []
        replica.retired_idx = []
        (replica._first_batch,) = replica._admit_groups(n_devices)  # noqa: SLF001
        self._remaining_cost = replica._remaining_cost  # noqa: SLF001
        # Start each device on a distinct stream without advancing the primary.
        replica._first_batch._rng = (  # noqa: SLF001
            self._first_batch.rng.initial_seed() + len(self.workers) - n_devices
        ) % 2**64
        return replica

    def start(self, initialize: Callable[[T, list[int]], T] | None = None) -> T:
        """The first batch, with its groups initialized."""
        if initialize is None:
            return self._first_batch
        return initialize(self._first_batch, self.system_indices(self.current_idx))

    def retire(
        self, updated_state: T, convergence_tensor: torch.Tensor
    ) -> tuple[T | None, list[T]]:
        """Remove the groups whose systems have all converged from the batch.

        Args:
            updated_state: The current batch.
            convergence_tensor: Boolean flags of shape [n_systems], on any device.
                It is read, never modified.

        Returns:
            tuple[SimState | None, list[SimState]]: The groups that stay, None if no
                group does, and the retired groups.

        Raises:
            ValueError: If convergence_tensor is misshapen.
            TypeError: If convergence_tensor is not boolean.
        """
        if convergence_tensor.shape != (updated_state.n_systems,):
            raise ValueError(
                f"{convergence_tensor.shape=} != ({updated_state.n_systems=},)"
            )
        if convergence_tensor.dtype != torch.bool:
            raise TypeError(
                f"convergence_tensor must be boolean, got {convergence_tensor.dtype}"
            )
        # current_idx lists the groups in batch order
        group_idx, device = updated_state.group_idx, updated_state.device
        n_unconverged = _sum_per_system(
            (~convergence_tensor.to(device)).long(), group_idx, updated_state.n_groups
        )
        group_done = n_unconverged == 0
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
            self.current_costs.pop(idx)
            self.retired_idx.append(self.current_idx.pop(idx))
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
        (arrivals,) = new_states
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
        """Reorder the retired groups to the bound state's order.

        Raises:
            RuntimeError: If some groups never ran.
        """
        if len(self.retired_idx) != len(self.costs):
            n_left = len(self.costs) - len(self.retired_idx)
            raise RuntimeError(f"{n_left} optimizer group(s) fit no batch and never ran")
        return _sorted_by_index(self.retired_idx, completed_states)
