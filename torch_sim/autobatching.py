"""Automatic batching and GPU memory management.

``Batching`` holds the settings the runners batch with, and ``BatchPlan`` the fixed
batches of one input. The helpers below estimate how much of a memory metric fits
on a GPU.

Notes:
    Memory scaling estimates are approximate and may need tuning for specific
    model architectures and GPU configurations.
"""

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
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, fields
from itertools import accumulate, chain, compress, pairwise
from typing import Any, get_args

import torch

import torch_sim as ts
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.models.process import ask, run_on_each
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


def _fits(
    model: ModelInterface,
    sample: SimState,
    cost: float = 0.0,
    timings: list[tuple[float, float]] | None = None,
) -> bool:
    """Whether one forward pass on ``sample`` fits in the memory of the model's GPU.

    ``timings`` collects the sample's cost and cost per second in a warm pass.
    """
    try:
        sample = sample.to(model.device)
        _measure_model_memory_forward(sample, model)
        if timings is not None:
            timings.append((cost, cost / _forward_seconds(sample, model)))
    except Exception as error:
        if not _is_oom(error):
            raise
        return False
    return True


def _release_cache(model: ModelInterface) -> None:
    """Hand back the memory that probes left cached.

    Backends that allocate for themselves, such as the Warp/cudaMallocAsync pool of
    the alchemiops neighbor lists, would be starved by it.
    """
    if torch.device(model.device).type == "cuda":  # pragma: no cover
        torch.cuda.synchronize(model.device)
        torch.cuda.empty_cache()


def _batch_fits(model: ModelInterface, sample: SimState) -> bool:
    """``_fits`` for a single batch, where the model runs."""
    try:
        return _fits(model, sample)
    finally:
        _release_cache(model)


def _determine_max_batch_size(
    state: SimState,
    model: ModelInterface,
    max_atoms: int = 500_000,
    scale_factor: float = 1.6,
    *,
    group_cost: float = 1.0,
    failed_cost: float = math.inf,
    timings: list[tuple[float, float]] | None = None,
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
        group_cost: Cost of one copy of ``state``.
        failed_cost: Cost of a batch that ran out of memory. Sizes that cost as much
            count as failures without a try.
        timings: Collects (cost, cost per second) of the warmed CUDA forwards.

    Raises:
        RuntimeError: If a single copy runs out of memory. Other errors of the model
            propagate unchanged.
    """
    sizes = [1]
    while (
        next_size := max(round(sizes[-1] * scale_factor), sizes[-1] + 1)
    ) * state.n_atoms <= max_atoms:
        sizes.append(next_size)
    try:
        for idx, size in enumerate(sizes):
            cost = size * group_cost
            # no name for the copies, which would outlive the try
            if cost < failed_cost and _fits(model, _copies(state, size), cost, timings):
                continue
            if size == 1:
                raise RuntimeError(
                    f"A batch of {state.n_systems} system(s) with {state.n_atoms} atoms "
                    "does not fit on the device."
                )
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
        _release_cache(model)


def _n_edges_scalers(
    state: SimState,
    cutoff: float,
    max_atoms_per_chunk: int = _N_EDGES_MAX_ATOMS_PER_CHUNK,
    device: torch.device | None = None,
) -> list[float]:
    """Return per-system edge counts from the neighbor list as memory scalers.

    They are counted on ``device``, by default the state's.

    The neighbor list runs over contiguous runs of systems holding at most
    ``max_atoms_per_chunk`` atoms, so peak memory does not grow with the size of
    the state. A system larger than the bound runs alone. Edge counts do not
    depend on other systems, so the result equals a single pass over the state.
    """
    device = state.device if device is None else device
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
            positions=state.positions[a0:a1].to(device),
            cell=state.row_vector_cell[s0:s1].to(device),
            pbc=state.pbc[s0:s1].to(device),
            cutoff=cutoff,
            system_idx=(state.system_idx[a0:a1] - s0).to(device),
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
    model: ModelInterface | None = None,
) -> list[float]:
    """Sum each group's costs, charging at least an edge per atom, however isolated.

    Edges are counted where ``model`` runs, as that is slow on the CPU.
    """
    if memory_scales_with == "n_edges":
        # an optimizer's history isn't needed to count edges
        structures = SimState.from_state(state)
        edges = (
            _n_edges_scalers(structures, cutoff)
            if model is None
            else run_on_each([model], _count_edges, structures, cutoff)[0]
        )
        system_scalers = list(map(max, edges, state.n_atoms_per_system.tolist()))
    else:
        system_scalers = calculate_memory_scalers(state, memory_scales_with)
    if state.n_groups == state.n_systems:
        return system_scalers
    group_scalers = [0.0] * state.n_groups
    for group, scaler in zip(state.group_idx.tolist(), system_scalers, strict=True):
        group_scalers[group] += scaler
    return group_scalers


def _count_edges(model: ModelInterface, state: SimState, cutoff: float) -> list[float]:
    return _n_edges_scalers(state, cutoff, device=torch.device(model.device))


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
        return _group_memory_scalers(state, metric, cutoff=0)  # only edges need one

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
) -> float:
    """Estimate the largest total memory metric of a batch that fits in GPU memory.

    Fills the GPU with copies of the optimizer group with the smallest metric and of
    the one with the largest, and returns the smaller of the two totals, so the
    estimate holds for both small, dense systems and large, sparse ones. A model in a
    process of its own is probed there.

    Args:
        state: Batched state. Only its two extreme optimizer groups are materialized.
        model: Model to run, on a GPU.
        metric_values: One metric value per optimizer group (one per system by
            default), e.g. from :func:`calculate_memory_scalers`.
        max_atoms: Most atoms to try in one batch.
        scale_factor: Growth of the number of copies per try.

    Returns:
        float: Largest metric total found to fit, two tries below an out-of-memory
            error if one occurred.

    Example::

        metrics = calculate_memory_scalers(state, memory_scales_with="n_atoms")
        max_metric = estimate_max_memory_scaler(state, model, metrics)
    """
    values = torch.as_tensor(metric_values, dtype=torch.float64).tolist()
    capacity, _ = _sweep(
        state, model, values, max_atoms=max_atoms, scale_factor=scale_factor
    )
    return capacity


def _sweep(
    state: SimState,
    model: ModelInterface,
    costs: list[float],
    *,
    max_atoms: int,
    scale_factor: float,
    failed_cost: float = math.inf,
) -> tuple[float, list[tuple[float, float]]]:
    """The largest total cost found to fit, and (cost, cost per second) of the tries."""
    if len(costs) != state.n_groups:
        raise ValueError(
            f"Expected one metric value per optimizer group ({state.n_groups}), "
            f"got {len(costs)}"
        )
    if min(costs) <= 0:
        raise ValueError("Memory calibration needs positive costs for all groups")
    logger.info("Memory estimation: probing the smallest and the largest group")
    offsets = _group_system_offsets(state)
    extremes = sorted({costs.index(min(costs)), costs.index(max(costs))})
    groups = [(state[_systems_of_groups([idx], offsets)], costs[idx]) for idx in extremes]
    settings = {
        "max_atoms": max_atoms,
        "scale_factor": scale_factor,
        "failed_cost": failed_cost,
    }
    return run_on_each([model], _sweep_groups, groups, settings)[0]


def _sweep_groups(
    model: ModelInterface, groups: list[tuple[SimState, float]], settings: dict[str, Any]
) -> tuple[float, list[tuple[float, float]]]:
    """``_sweep`` where the model runs, which gets the extreme groups alone."""
    timings: list[tuple[float, float]] = []
    capacity = math.inf
    for group, cost in groups:
        size = _determine_max_batch_size(
            group.to(model.device), model, group_cost=cost, timings=timings, **settings
        )
        capacity = min(capacity, size * cost)
    return capacity, timings


def _free_memory(model: ModelInterface) -> int:
    """Free bytes on the model's GPU, read where the model runs."""
    return torch.cuda.mem_get_info(model.device)[0]


def _materialize[T: SimState](
    state: T, indices: list[int], offsets: list[int], constraints: list
) -> T:
    """Copy ordered contiguous systems without allocating full-state index maps."""
    start = indices[0]
    if indices == list(range(start, start + len(indices))):
        return _slice_system_range(state, start, indices[-1] + 1, offsets, constraints)
    return state[indices]


def _require_reorderable_model(model: ModelInterface) -> None:
    """Reject order-dependent potentials before splitting or retiring systems."""
    if model.requires_fixed_batch:
        raise ValueError(
            f"{type(model).__name__} depends on the original system order. "
            "Disable autobatching or optimize systems individually."
        )


def _can_probe(model: ModelInterface) -> bool:
    return torch.device(model.device).type == "cuda"


def _fullest(models: Sequence[ModelInterface]) -> ModelInterface:
    """The replica whose GPU has the least free memory."""
    if len(models) == 1:
        return models[0]
    free = run_on_each(models, _free_memory)
    return models[free.index(min(free))]


type _Metric = MemoryScaling | Callable[[SimState], Sequence[float] | torch.Tensor]


@dataclass(slots=True)
class _Probe:
    """What is known of a model's memory, in units of one metric."""

    fits: list[tuple[float, int]] = field(default_factory=list)  # (cost, atoms) that ran
    capacity: float = math.inf  # until a batch doesn't fit and a sweep finds it
    sparsest: float = 0.0  # most atoms per unit of cost in the input of the sweep
    timings: list[tuple[float, float]] = field(default_factory=list)  # of the sweep


@dataclass(frozen=True, slots=True, kw_only=True)
class Batching:
    """Reusable runner settings, with one limit for every replica.

    Set max_atoms for an atom budget, or limit for a budget in units of metric.
    A custom metric returns a sequence or 1D tensor of nonnegative costs, one per
    optimizer group, for a state that runners keep on the CPU. ``n_edges`` charges at
    least one unit per atom, so even isolated atoms consume capacity. A group is never
    split.

    With no limit, the groups are split into one batch per replica of about equal
    cost. On CUDA every replica first tries a model call on the costliest of them,
    enlarged by some of its groups for a margin of ``1 - padding``. If one runs out of
    memory, copies of the cheapest and of the costliest group are tried on the replica
    with the least free memory to find the limit. What was found is kept for later runs
    with this object and the same models, except for inputs with larger or sparser
    batches than it covers. Create a new object to probe again.

    A model call that still runs out of memory in a run is evaluated in chunks, and the
    runner warns.
    """

    max_atoms: int | None = None
    metric: _Metric | None = None
    limit: float | None = None
    cutoff: float = 6.0
    scale_factor: float = 1.6
    padding: float = 0.9
    max_probe_atoms: int = 500_000
    _probes: weakref.WeakKeyDictionary[ModelInterface, dict[_Metric, _Probe]] = field(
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
        plan._check(costs)  # noqa: SLF001
        return plan

    def _plan(
        self,
        state: SimState,
        models: Sequence[ModelInterface],
        batches: Sequence[Sequence[int]] | None = None,
    ) -> "tuple[BatchPlan, list[float]]":
        """The unchecked plan and the group costs it was made with."""
        if batches is not None:
            batches = [list(map(operator.index, batch)) for batch in batches]
            _check_cover(batches, state.n_groups)
        budget = self._budget(state, models, batches)
        bins = budget.pack() if batches is None else batches
        plan = BatchPlan(
            tuple(map(tuple, bins)),
            tuple(_group_system_offsets(state)),
            budget.limit,
            budget.metric,
            self.cutoff,
        )
        return plan, budget.costs

    def _budget(
        self,
        state: SimState,
        models: Sequence[ModelInterface],
        batches: Sequence[Sequence[int]] | None = None,
    ) -> "_Budget":
        metric: _Metric = (
            "n_atoms"
            if self.max_atoms is not None
            else self.metric or models[0].memory_scales_with
        )
        limit = self.limit if self.max_atoms is None else self.max_atoms
        costs = _costs(state, metric, self.cutoff, models[0])
        target = None
        if limit is None:
            if all(map(_can_probe, models)):
                limit, target = self._probed(state, models, metric, costs, batches)
            else:
                limit = max(_total(costs), 1.0)
        _validate_limit(limit)
        if max(costs) > limit:
            raise ValueError(
                f"Optimizer group {costs.index(max(costs))} exceeds the limit {limit}"
            )
        return _Budget(costs, limit, target, metric, len(models))

    def _probed(
        self,
        state: SimState,
        models: Sequence[ModelInterface],
        metric: _Metric,
        costs: list[float],
        batches: Sequence[Sequence[int]] | None,
    ) -> tuple[float, float | None]:
        """The limit that the models' memory sets, and the fastest cost if known."""
        bins = _balanced(costs, len(models)) if batches is None else batches
        loads = [_total([costs[idx] for idx in batch]) for batch in bins]
        load = max(loads)
        if max(map(len, bins)) == 1:
            return load / self.padding, None  # single groups can't be split further
        probes = [
            self._probes.setdefault(model, {}).setdefault(metric, _Probe())
            for model in models
        ]
        heaviest = bins[loads.index(load)]
        extra = _margin(heaviest, costs, load / self.padding - load)
        padded = load + _total(costs[idx] for idx in extra)
        atoms = _group_memory_scalers(state, "n_atoms", self.cutoff)
        n_atoms = int(sum(atoms[idx] for idx in [*heaviest, *extra]))
        # memory grows with cost and atoms, so a result only holds up to both
        if all(
            any(padded <= cost and n_atoms <= ran for cost, ran in probe.fits)
            for probe in probes
        ):
            return padded, None  # one batch per replica
        sparsest = max(map(operator.truediv, atoms, costs))
        # the padding also covers systems that expanded a little since the sweep
        swept = [probe for probe in probes if sparsest * self.padding <= probe.sparsest]
        if not swept:
            small = n_atoms <= self.max_probe_atoms
            if small and all(
                run_on_each(models, _batch_fits, _padded_batch(state, heaviest, extra))
            ):
                for probe in probes:
                    probe.fits.append((padded, n_atoms))
                return padded, None
            fullest = _fullest(models)
            probe = self._probes[fullest][metric]
            probe.capacity, probe.timings = _sweep(
                state,
                fullest,
                costs,
                max_atoms=self.max_probe_atoms,
                scale_factor=self.scale_factor,
                failed_cost=padded if small else math.inf,
            )
            probe.sparsest = sparsest
            swept = [probe]
        probe = min(swept, key=operator.attrgetter("capacity"))
        # the padded limit, which packing applies, may cut the target
        eligible = [item for item in probe.timings if item[0] <= probe.capacity]
        best = max((rate for _, rate in eligible), default=0.0)
        fast = [cost for cost, rate in eligible if rate >= best * 0.95]
        return max(probe.capacity * self.padding, *costs), min(fast, default=None)


def _margin(batch: Sequence[int], costs: Sequence[float], room: float) -> list[int]:
    """Different groups of a batch that together cost about ``room``.

    The heaviest that fit go first. If any is left over, the lightest covers the rest.
    """
    extra, tolerance = [], 1e-9 * room
    by_cost = sorted(batch, key=lambda idx: -costs[idx])
    for idx in by_cost:
        if costs[idx] <= room + tolerance:
            extra.append(idx)
            room -= costs[idx]
    if room > tolerance and by_cost[-1] not in extra:
        extra.append(by_cost[-1])
    return extra


def _padded_batch(
    state: SimState, groups: Sequence[int], extra: Sequence[int]
) -> SimState:
    """A batch of ``groups`` and another copy of the ``extra`` ones."""
    offsets = _group_system_offsets(state)
    batch = state[_systems_of_groups(groups, offsets)]
    if not extra:
        return batch
    # copies of a seeded state need streams of their own
    copies = _copies(state[_systems_of_groups(extra, offsets)], 1)
    return ts.concatenate_states([batch, copies])


def _total(costs: Iterable[float]) -> float:
    """The costs added in order, as a batch's are, while ``sum`` compensates."""
    return functools.reduce(operator.add, costs, 0.0)


def _check_cover(batches: Sequence[Sequence[int]], n_groups: int) -> None:
    """Raise unless the batches hold every group once and none is empty."""
    seen = [False] * n_groups
    for batch in batches:
        if not batch:
            raise ValueError("Empty batch in plan")
        for idx in batch:
            if not isinstance(idx, int) or not 0 <= idx < n_groups or seen[idx]:
                raise ValueError(f"Invalid or duplicate group {idx} in plan")
            seen[idx] = True
    if not all(seen):
        raise ValueError("Plan must include every group exactly once")


def _validate_limit(limit: float) -> None:
    if not (math.isfinite(limit) and limit > 0):
        raise ValueError(f"The limit must be finite and positive, got {limit}")


def _costs(
    state: SimState, metric: _Metric, cutoff: float, model: ModelInterface | None = None
) -> list[float]:
    if not callable(metric):
        return _group_memory_scalers(state, metric, cutoff, model)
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
    limit: float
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

    def _check(self, costs: list[float]) -> None:
        """Raise unless the batches hold every group once, within the limit."""
        _validate_limit(self.limit)
        _check_cover(self.batches, len(costs))
        largest = max(_total(costs[idx] for idx in batch) for batch in self.batches)
        if largest > self.limit:
            raise ValueError(f"Planned batch exceeds the limit: {largest}")


@dataclass(slots=True)
class _Budget:
    costs: list[float]
    limit: float
    target: float | None
    metric: _Metric
    n_workers: int  # replicas that share the batches

    def pack(self) -> list[list[int]]:
        """Fill bins within capacity, splitting large bins when replicas would idle."""
        target = min(self.limit, self.target or self.limit)
        n_workers = min(len(self.costs), self.n_workers)

        def balanced(n_bins: int) -> list[list[int]] | None:
            """Bins of equal work, so no worker idles while others finish theirs."""
            bins = _balanced(self.costs, n_bins)
            fits = all(
                len(batch) == 1 or _total(self.costs[idx] for idx in batch) <= target
                for batch in bins
            )
            return bins if fits else None

        if one_round := balanced(n_workers):
            return one_round
        bins = _pack_bins(self.costs, target)
        if n_workers == 1:
            return bins
        # as many rounds of one batch per worker as packing to capacity takes
        return balanced(n_workers * math.ceil(len(bins) / n_workers)) or bins


def _balanced(costs: Sequence[float], n_bins: int) -> list[list[int]]:
    """Up to ``n_bins`` bins of about equal cost, and of equal size if costs are equal.

    Equal costs take contiguous slices, which avoid indexing. Otherwise the
    heaviest groups go first, each to the bin with the least work and then the
    fewest groups.
    """
    n_groups = len(costs)
    if n_bins == 1 or len(set(costs)) == 1:
        cuts = [idx * n_groups // n_bins for idx in range(n_bins + 1)]
        return [list(range(start, end)) for start, end in pairwise(cuts) if end > start]
    loads = [(0.0, 0, bin_idx) for bin_idx in range(n_bins)]
    bins: list[list[int]] = [[] for _ in loads]
    for idx in sorted(range(n_groups), key=lambda idx: -costs[idx]):
        load, count, bin_idx = heapq.heappop(loads)
        bins[bin_idx].append(idx)
        heapq.heappush(loads, (load + costs[idx], count + 1, bin_idx))
    return [batch for batch in bins if batch]


class _FixedBatches[T: SimState]:
    """The fixed batches of one static or integrate run, sliced on request.

    Attributes:
        costs (list[float]): Cost of each optimizer group.
        batches (list[list[int]]): Optimizer groups of each batch.
    """

    def __init__(
        self,
        state: T,
        plan: BatchPlan,
        costs: list[float] | None = None,
        *,
        model: ModelInterface | None = None,
    ) -> None:
        """Bind a plan's batches to ``state``.

        Args:
            state: The state the batches are sliced from.
            plan: The groups of each batch.
            costs: The cost of each group, if already known. By default they are
                computed with the plan's metric.
            model: Counts edges on its device, by default on the state's.

        Raises:
            ValueError: If the group layout or the costs no longer fit the plan.
        """
        self._batched = state
        offsets = _group_system_offsets(state)
        if tuple(offsets) != plan.offsets:
            raise ValueError("Group layout has changed since planning")
        if costs is None:
            costs = _costs(state, plan.metric, plan.cutoff, model)
        plan._check(costs)  # noqa: SLF001
        self.costs = costs
        self.batches = [list(batch) for batch in plan.batches]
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
            plan.limit,
        )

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
        limit (float): Cost limit of a batch.
        n_devices (int): Number of devices that share the groups.
        current_idx (list[int]): Groups in the current batch, in batch order.
        current_costs (list[float]): Their costs.
        retired_idx (list[int]): Retired groups, in retirement order.
    """

    def __init__(self, state: T, budget: _Budget, *, n_devices: int = 1) -> None:
        """Admit the first batch of ``state``'s groups.

        Args:
            state: All the groups to run, which batches are sliced from.
            budget: Their costs and the limit of a batch.
            n_devices: Number of devices that share the groups, through replicas of
                this object. A first batch then holds about ``1 / n_devices`` of the
                total cost, so that every device gets groups.
        """
        self.n_devices = n_devices
        self._target = budget.target
        self._batched = state
        # Replicas on other devices share the pending groups under this lock.
        self._lock = threading.Lock()
        self.costs = budget.costs
        self.limit = budget.limit
        self._group_offsets = _group_system_offsets(state)
        self._system_atom_offsets = [0, *accumulate(state.n_atoms_per_system.tolist())]
        self._system_constraints = _split_constraints(state)
        # Groups waiting for a batch
        self._pending: deque[int] = deque(range(len(self.costs)))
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
        total = _total(self.current_costs)
        new_idx: list[int] = []
        # Only the first batches take a share of the pending groups, which leaves the
        # other devices at least a group each. Later swaps fill available room.
        share, max_groups = math.inf, len(self._pending)
        if n_devices > 1:
            share = sum(self.costs[idx] for idx in self._pending) / n_devices
            max_groups = (
                len(self._pending) - n_devices + 1
                if share
                else math.ceil(len(self._pending) / n_devices)
            )
        with self._lock:  # replicas pop the shared pending groups one batch at a time
            while self._pending:
                cost = self.costs[self._pending[0]]
                if self._target and self.current_idx and total + cost > self._target:
                    break
                if total + cost > self.limit or (
                    new_idx and (len(new_idx) >= max_groups or total + cost / 2 > share)
                ):
                    break
                group_id = self._pending.popleft()
                total += cost
                self.current_costs.append(cost)
                self.current_idx.append(group_id)
                new_idx.append(group_id)
        if not new_idx:
            return []
        return [
            _materialize(
                self._batched,
                self.system_indices(new_idx),
                self._system_atom_offsets,
                self._system_constraints,
            )
        ]

    def _replica(self, n_devices: int) -> "_InFlightBatches[T]":
        """The batch of another device, which admits this object's pending groups.

        Replicas share the bound state and the queue of pending groups, so each device
        takes groups as its own converge. Group indices stay those of the bound
        state, while each replica tracks its own batch and completed groups. The
        pending groups are still to be shared among ``n_devices``, this one included.
        """
        replica = copy.copy(self)
        replica.current_costs, replica.current_idx = [], []
        replica.retired_idx = []
        (replica._first_batch,) = replica._admit_groups(n_devices)  # noqa: SLF001
        return replica

    def _admit_for(
        self, current_idx: list[int], current_costs: list[float]
    ) -> tuple[list[int], list[float], T | None, bool]:
        """Admit groups to the batch that a replica's process holds now.

        Returns:
            The new groups, their costs, their systems if any fit, and whether groups
            are still pending.
        """
        before = len(current_idx)
        self.current_idx, self.current_costs = list(current_idx), list(current_costs)
        arrivals = self._admit_groups()
        new_idx, new_costs = self.current_idx[before:], self.current_costs[before:]
        return new_idx, new_costs, arrivals[0] if arrivals else None, bool(self._pending)

    def start(self, initialize: Callable[[T, list[int]], T] | None = None) -> T:
        """The first batch, with its groups initialized."""
        batch = self._first_batch
        del self._first_batch  # the run holds it now
        if initialize is None:
            return batch
        return initialize(batch, self.system_indices(self.current_idx))

    def retire(
        self, updated_state: T, convergence_tensor: torch.Tensor
    ) -> tuple[T | None, T | None]:
        """Remove the groups whose systems have all converged from the batch.

        Args:
            updated_state: The current batch.
            convergence_tensor: Boolean flags of shape [n_systems], on any device.
                It is read, never modified.

        Returns:
            tuple[SimState | None, SimState | None]: The groups that stay and those
                that retired, each None if there are none.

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
        done = group_done.tolist()
        if not any(done):
            return updated_state, None
        system_done = group_done[group_idx]
        retired = _select_systems(updated_state, system_done)
        remaining = None if all(done) else _select_systems(updated_state, ~system_done)
        # Models such as UMA return a graph-carrying energy, and a slice keeps its
        # grad_fn, so the retired groups would hold their last forward's memory.
        detach_state_graph(retired)
        self.retired_idx += compress(self.current_idx, done)
        stays = [not is_done for is_done in done]
        self.current_idx = list(compress(self.current_idx, stays))
        self.current_costs = list(compress(self.current_costs, stays))
        return remaining, retired

    def refill(
        self,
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
            if remaining is not None:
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


class _RemoteBatches[T: SimState](_InFlightBatches[T]):
    """The batch of a replica in a process of its own.

    It admits groups from the pending ones of the caller's batch, which it asks for
    them.
    """

    def __init__(self, source: _InFlightBatches[T]) -> None:
        self._group_offsets = source._group_offsets  # noqa: SLF001
        self.current_idx = list(source.current_idx)
        self.current_costs = list(source.current_costs)
        self.retired_idx = []
        self._first_batch = source._first_batch  # noqa: SLF001
        self._drained = False  # set once the caller has no groups left to hand out

    def _admit_groups(self, n_devices: int = 1) -> list[T]:  # noqa: ARG002
        if self._drained:  # pending groups never come back
            return []
        new_idx, new_costs, arrivals, pending = ask(
            "admit", self.current_idx, self.current_costs
        )
        self._drained = not pending
        self.current_idx += new_idx
        self.current_costs += new_costs
        return [] if arrivals is None else [arrivals]
