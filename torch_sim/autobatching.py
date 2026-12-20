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
import threading
import time
import warnings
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
    _copies,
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
_OOM_ERROR_MESSAGES = ("out of memory", "Failed to allocate")

# Atoms per neighbor-list pass when computing n_edges scalers. Alchemiops holds
# fixed-width buffers of ~4.4 KiB per atom at a 6 A cutoff, so this caps the
# pass at about 1 GiB however large the state is.
_N_EDGES_MAX_ATOMS_PER_CHUNK = 250_000


def _pack_bins(weights: Sequence[float], max_volume: float) -> list[list[int]]:
    """Pack item indices into bins whose weights sum to at most ``max_volume``.

    Best-fit decreasing: the heaviest items go first, each into the fullest bin
    that still has room, opening a bin when none has. An item heavier than
    ``max_volume`` gets a bin of its own. Equal weights keep their order.
    """
    bins: list[list[int]] = []
    # Weights only decrease. Move newly eligible bins into a max heap, where
    # the fullest fit wins and equal fills retain their original bin order.
    waiting: list[tuple[float, int]] = []
    ready: list[tuple[float, int]] = []
    for idx in sorted(range(len(weights)), key=lambda idx: -weights[idx]):
        weight = weights[idx]
        while waiting and waiting[0][0] + weight <= max_volume:
            filled, bin_idx = heapq.heappop(waiting)
            heapq.heappush(ready, (-filled, bin_idx))
        if ready:
            negative, bin_idx = heapq.heappop(ready)
            filled = -negative
        else:
            bin_idx = len(bins)
            bins.append([])
            filled = 0.0
        bins[bin_idx].append(idx)
        heapq.heappush(waiting, (filled + weight, bin_idx))
    return bins


def _measure_model_memory_forward(state: SimState, model: ModelInterface) -> float:
    """Peak GPU memory in GiB of one forward pass of ``model`` on ``state``.

    Synchronizes the device and empties its cache first, so it's slow to call often.
    """
    if torch.device(model.device).type == "cpu":
        raise ValueError(
            "Memory estimation does not make sense on CPU and is unsupported."
        )

    logger.info(
        "Memory estimation: forward pass on %d atoms in %d systems",
        state.n_atoms,
        state.n_systems,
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


def _is_oom(error: Exception) -> bool:
    """Whether an error reports exhausted device memory, by its type or its message."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        msg in str(error) for msg in _OOM_ERROR_MESSAGES
    )


def _probe_fits(
    state: SimState,
    model: ModelInterface,
    count: int,
    timings: list[tuple[float, float]] | None,
    *,
    group_cost: float,
) -> bool:
    """Check capacity and optionally time a warm forward without allocator cleanup."""
    try:
        sample = _copies(state, count)
        _measure_model_memory_forward(sample, model)
        if timings is not None and group_cost > 0:
            cost = group_cost * count
            timings.append((cost, cost / _forward_seconds(sample, model)))
    except Exception as exc:
        if not _is_oom(exc):
            raise
        if count == 1:
            raise RuntimeError(
                f"A batch of {count} system(s) with "
                f"{state.n_atoms * count} atoms does not fit on the device."
            ) from exc
        return False
    return True


def _determine_max_batch_size(
    state: SimState,
    model: ModelInterface,
    max_atoms: int = 500_000,
    scale_factor: float = 1.6,
    *,
    timings: list[tuple[float, float]] | None = None,
    group_cost: float = 1.0,
    preferred_size: int | None = None,
) -> int:
    """The largest number of copies of ``state`` that fit in GPU memory.

    Tries 1 copy, then ``scale_factor`` times more each time, until one runs out of
    memory or exceeds ``max_atoms``. After a failure it returns the size two steps
    below it as a safety margin, otherwise the largest size tried.

    Args:
        state: Group to replicate.
        model: Model to run.
        max_atoms: Most atoms to try.
        scale_factor: Growth of the number of copies per try.
        timings: Collects (cost, cost per second) of the warmed CUDA forwards.
        group_cost: Cost of one copy of ``state``.
        preferred_size: Tried first, for a single batch per device that could cover
            the input. If it fits, the sweep is skipped, otherwise the sweep stops
            below it and counts it as its failure.

    Raises:
        RuntimeError: If a single copy runs out of memory. Other errors of the model
            propagate unchanged.

    Notes:
        On CUDA devices the caching allocator is released before returning, so that
        separately-allocating backends - such as the Warp/cudaMallocAsync pool behind
        the alchemiops neighbor lists - are not starved by memory the probe left
        cached.
    """
    fits = functools.partial(_probe_fits, state, model, group_cost=group_cost)
    failed = None
    try:
        # A balanced run that fits in one pass needs no search for a larger bin.
        if (
            preferred_size is not None
            and preferred_size > 1
            and preferred_size * state.n_atoms <= max_atoms
        ):
            if fits(preferred_size, None):
                return preferred_size
            failed, max_atoms = preferred_size, (preferred_size - 1) * state.n_atoms
        sizes = [1]
        while (
            next_size := max(round(sizes[-1] * scale_factor), sizes[-1] + 1)
        ) * state.n_atoms <= max_atoms:
            sizes.append(next_size)
        if failed is not None:  # stay two steps below it, as after any failure
            sizes.append(failed)
        for idx, size in enumerate(sizes):
            if size == failed or not fits(size, timings):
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
    max_atoms_per_chunk: int = _N_EDGES_MAX_ATOMS_PER_CHUNK,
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


def _cuts(costs: Sequence[float], ceiling: float) -> list[int]:
    """Boundaries of consecutive runs of groups that cost at most ``ceiling`` each.

    A group above the ceiling gets a run of its own.
    """
    cuts, filled = [0], 0.0
    for idx, cost in enumerate(costs):
        # sums of the same costs in another order may differ by round-off
        if idx > cuts[-1] and filled + cost > ceiling * (1 + 1e-9):
            cuts.append(idx)
            filled = 0.0
        filled += cost
    return [*cuts, len(costs)]


class _SplitOnOOM:
    """Stands in for a model and evaluates in chunks what runs out of memory in one call.

    A step function moves atoms before it calls the model, so a failed step cannot be
    repeated, but a failed model call can. The first is repeated on the two parts of
    the most even cut between optimizer groups, and later calls that cost more than
    the larger part, the ceiling, are split up front. That may be half of what fits, so
    a later call is cut halfway from the ceiling to the cost that failed if that takes
    fewer chunks. A chunk that runs raises the ceiling. One that fails is cut at the
    ceiling, or lowers it to its own even cut if it cost no more. Costs are in the
    model's memory metric, with atoms times density standing in for edges, which are
    slow to count on every call.

    Chunks hold what models read: the base state's tensors, groups and extras. Outputs
    are joined if their first dimension is a chunk's number of atoms or systems in
    every chunk, which an output of another kind may match by chance. The others are
    dropped. A single group is tried once more on a GPU, where earlier calls may have
    left the cache in pieces, and raises if it runs out of memory again. So does a
    model whose memory doesn't shrink with the state, such as one that pads every call
    to the largest it has seen.
    """

    __slots__ = ("_model", "ceiling", "failed_cost", "n_failed")

    def __init__(self, model: ModelInterface) -> None:
        self._model = model
        self.ceiling = math.inf  # calls that cost more are split up front
        self.failed_cost = math.inf  # of the last call that ran out of memory
        self.n_failed = 0

    # type checks in step functions see the model
    __class__ = property(lambda self: type(self._model))

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_model"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _SplitOnOOM.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._model, name, value)

    def __call__(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        costs = None
        if self.ceiling < math.inf and state.n_groups > 1:
            costs = self._costs(state)
            # A larger chunk may fail, which wastes a call, so it has to save one.
            halfway = _cuts(costs, (self.ceiling + self.failed_cost) / 2)
            cuts = min(_cuts(costs, self.ceiling), halfway, key=len)
            if len(cuts) > 2:
                return self._in_chunks(state, cuts, kwargs)
        try:
            output = self._model(state, **kwargs)
        except Exception as error:
            device = torch.device(self._model.device)
            # one group can only be tried again, which helps where a cache is emptied
            if not _is_oom(error) or (state.n_groups == 1 and device.type != "cuda"):
                raise
        else:
            if costs:
                self.ceiling = max(self.ceiling, sum(costs))
            return output
        # Past the handler nothing refers to the failed call's tensors any more.
        if device.type == "cuda":  # cached blocks may be too small for what comes next
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        if state.n_groups == 1:
            return self._model(state, **kwargs)
        cuts = self._cuts_of_failed(costs or self._costs(state))
        logger.info(
            "A model call on %d systems ran out of memory on %s, evaluating in chunks",
            state.n_systems,
            device,
        )
        return self._in_chunks(state, cuts, kwargs)

    def _cuts_of_failed(self, costs: list[float]) -> list[int]:
        self.n_failed += 1
        # the smallest so far, as a call that cost more was split up front
        total = self.failed_cost = sum(costs)
        cuts = _cuts(costs, self.ceiling)
        if len(cuts) == 2:  # at the ceiling, so nothing this large is known to fit
            # the larger part of the most even cut between two groups
            self.ceiling = min(max(part, total - part) for part in accumulate(costs[:-1]))
            cuts = _cuts(costs, self.ceiling)
            if len(cuts) == 2:
                raise RuntimeError(
                    "A model call ran out of memory and can't be split, as the memory "
                    f"costs of its {len(costs)} groups aren't all finite and positive"
                )
        return cuts

    def _costs(self, state: SimState) -> list[float]:
        metric = getattr(self._model, "memory_scales_with", "n_atoms_x_density")
        if metric == "n_edges":
            metric = "n_atoms_x_density"
        return _group_memory_scalers(state, metric, cutoff=0)  # only edges need a cutoff

    def _in_chunks(
        self, state: SimState, cuts: list[int], kwargs: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        system_offsets = _group_system_offsets(state)
        atom_offsets = [0, *accumulate(state.n_atoms_per_system.tolist())]
        retain_graph = getattr(self._model, "retain_graph", False)
        outputs = []
        for first, last in pairwise(cuts):
            start, stop = system_offsets[first], system_offsets[last]
            atoms = slice(atom_offsets[start], atom_offsets[stop])
            chunk = SimState(
                positions=state.positions[atoms],
                masses=state.masses[atoms],
                cell=state.cell[start:stop],
                pbc=state.pbc[start:stop],
                atomic_numbers=state.atomic_numbers[atoms],
                system_idx=state.system_idx[atoms] - start,
                group_idx=state.group_idx[start:stop] - first,
                _system_extras={
                    key: val[start:stop] for key, val in state.system_extras.items()
                },
                _atom_extras={key: val[atoms] for key, val in state.atom_extras.items()},
            )
            sizes = (chunk.n_atoms, chunk.n_systems)
            # Copy, as the next call may reuse the model's buffers, and drop a graph
            # the model doesn't mean to keep, which would hold every chunk's memory.
            # An earlier chunk may have moved the ceiling, which can split this one.
            outputs.append(
                {
                    key: (val if retain_graph else val.detach()).clone()
                    for key, val in self(chunk, **kwargs).items()
                    if isinstance(val, torch.Tensor)
                    and val.ndim
                    and val.shape[0] in sizes
                }
            )
        shared = set(outputs[0]).intersection(*outputs[1:])
        return {
            key: torch.cat([output[key] for output in outputs])
            for key in outputs[0]
            if key in shared
        }


def _split_on_oom(model: ModelInterface) -> ModelInterface:
    """A stand-in that splits calls which run out of memory, unless order matters."""
    if getattr(model, "requires_fixed_batch", False):
        return model
    return _SplitOnOOM(model)  # ty: ignore[invalid-explicit-return]


def _forget_split(model: ModelInterface) -> None:
    """Let a stand-in find its split anew, as each batch of an MD run does."""
    if isinstance(model, _SplitOnOOM):
        model.ceiling = model.failed_cost = math.inf


def _warn_of_splits(models: Iterable[ModelInterface]) -> None:
    """Tell the caller of a runner that model calls ran out of memory and were split."""
    failed = [model for model in models if type(model) is _SplitOnOOM and model.n_failed]
    if not failed:
        return
    n_failed = sum(model.n_failed for model in failed)
    devices = ", ".join(sorted({str(model.device) for model in failed}))
    msg = (
        f"{n_failed} model call{'s' * (n_failed > 1)} ran out of memory on {devices}. "
        "Their systems, and those of later calls that large, were evaluated in "
        "chunks. Smaller batches avoid the failed calls."
    )
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)


def _sorted_by_index[V](indices: Sequence[int], items: Sequence[V]) -> list[V]:
    """Order ``items`` by their original ``indices``."""
    pairs = sorted(zip(indices, items, strict=True), key=operator.itemgetter(0))
    return [item for _, item in pairs]


def estimate_max_memory_scaler(
    state: SimState,
    model: ModelInterface,
    metric_values: Sequence[float] | torch.Tensor,
    *,
    max_atoms: int = 500_000,
    scale_factor: float = 1.6,
    timings: list[tuple[float, float]] | None = None,
    preferred_size: int | None = None,
) -> float:
    """Estimate the largest total memory metric of a batch that fits in GPU memory.

    Fills the GPU with copies of the optimizer group with the smallest metric and of
    the one with the largest, and returns the smaller of the two totals, so the
    estimate holds for both small, dense systems and large, sparse ones.

    Args:
        state: Batched state. Only its two extreme optimizer groups are materialized.
        model: Model to run, on a GPU.
        metric_values: One metric value per optimizer group (one per system by
            default), e.g. from :func:`calculate_memory_scalers`.
        max_atoms: Most atoms to try in one batch.
        scale_factor: Growth of the number of copies per try.
        timings: Collects (metric, metric per second) of the warmed CUDA forwards.
        preferred_size: Number of copies to try first. If it fits, larger batches
            aren't tried.

    Returns:
        float: Largest metric total found to fit, two tries below an out-of-memory
            error if one occurred.

    Example::

        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms")
        max_metric = estimate_max_memory_scaler(state, model, metrics)
    """
    # with the float32 default, a single system's limit could round below its own metric
    metric_tensor = torch.as_tensor(metric_values, dtype=torch.float64)
    min_idx, max_idx = int(metric_tensor.argmin()), int(metric_tensor.argmax())
    if len(metric_tensor) != state.n_groups:
        raise ValueError(
            f"Expected one metric value per optimizer group ({state.n_groups}), "
            f"got {len(metric_tensor)}"
        )
    offsets = _group_system_offsets(state)
    if metric_tensor[min_idx] <= 0:
        raise ValueError("Memory calibration needs positive costs for all groups")
    logger.info("Memory estimation: probing the smallest and the largest group")
    # _determine_max_batch_size releases the caching allocator on its way out, so
    # the device is already handed back before the real run starts.
    totals = []
    for group_idx in dict.fromkeys((min_idx, max_idx)):
        # probe on the model's device, which may differ from the state's
        group = state[_systems_of_groups([group_idx], offsets)].to(model.device)
        metric = metric_tensor[group_idx].item()
        n_copies = _determine_max_batch_size(
            group,
            model,
            max_atoms=max_atoms,
            scale_factor=scale_factor,
            timings=timings,
            group_cost=metric,
            preferred_size=preferred_size,
        )
        totals.append(n_copies * metric)
    return min(totals)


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
    limit CUDA probes the model, while other devices take one batch per replica,
    split by estimated work. Explicit
    limits skip calibration. A group is never split. A model call that still runs
    out of memory is evaluated in chunks, and the runner warns. A probe's result is kept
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
                if min(costs) == max(costs):  # try one padded batch per replica
                    per_worker = largest or math.ceil(len(costs) / len(models))
                    preferred_size = math.ceil(per_worker / self.padding)
                probe_atoms = (
                    self.max_probe_atoms
                    if preferred_size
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
                # the padded limit, which packing applies, may cut the target
                eligible = [(size, rate) for size, rate in timings if size <= capacity]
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

        Random draws of an unseeded state depend on its batches. Call ``state.seed``
        first for draws that don't.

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
        bins = _pack_bins(self.costs, target)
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

    def __init__(
        self, state: T, budget: _Budget, *, n_devices: int = 1, host: T | None = None
    ) -> None:
        """Admit the first batch of ``state``'s groups.

        Args:
            state: All the groups to run.
            budget: Their costs and the limit of each device.
            n_devices: Number of devices that share the groups, through replicas of
                this object. A batch then holds about ``1 / n_devices`` of the total
                cost, so that every device gets groups.
            host: A copy of ``state`` on the CPU to slice all groups from. They still
                go to the state's device.
        """
        self._queue: _WorkQueue | None = None
        self.workers = list(range(n_devices))
        self._limits: tuple[float, ...] = ()
        self._target = budget.target
        self._batched = state if host is None else host
        # Replicas on other devices share the pending groups under this lock, and move
        # the groups they admit to their own device (None: that of the state they
        # are sliced from). A lock can't be pickled, so a single device holds none.
        self._lock = threading.Lock() if n_devices > 1 else contextlib.nullcontext()
        self._device: torch.device | None = None if host is None else state.device
        self.costs = budget.costs
        self.limit = max(budget.limits)
        self._group_offsets = _group_system_offsets(state)
        self._system_atom_offsets = [0, *accumulate(state.n_atoms_per_system.tolist())]
        self._system_constraints = _split_constraints(self._batched)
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
        return replica

    def start(self, initialize: Callable[[T, list[int]], T] | None = None) -> T:
        """The first batch, with its groups initialized."""
        batch = self._first_batch
        del self._first_batch  # the run holds it now
        if initialize is None:
            return batch
        return initialize(batch, self.system_indices(self.current_idx))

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
        """Admit the groups that fit, initialize them and join them to the survivors."""
        before = len(self.current_idx)
        new_states = self._admit_groups()
        if not new_states:
            return remaining
        (arrivals,) = new_states
        if initialize:
            if remaining is updated_state:
                # Initializing arrivals may overwrite the surviving model outputs.
                _snapshot_predictions(remaining)
            arrivals = initialize(
                arrivals, self.system_indices(self.current_idx[before:])
            )
        if remaining is None:
            return arrivals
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
