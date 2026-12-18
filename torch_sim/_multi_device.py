"""Run independent batches on one thread per model replica.

Workers pull work as they finish, so faster devices take more batches. A worker
failure stops its peers at the next batch or step and propagates to the caller.
"""

import contextlib
import heapq
import threading
import typing
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

import torch
from torch.utils._pytree import tree_map  # noqa: PLC2701

import torch_sim as ts
from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _reserve,
    _systems_of_groups,
    _WorkQueue,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torchsim_nl
from torch_sim.recording._writer import _Recorder
from torch_sim.state import DEFERRED, SimState
from torch_sim.typing import ModelLike


class _Stopped(Exception):  # noqa: N818
    """Raised in a worker whose run was stopped by a failure on another device."""


_worker = threading.local()
_pool_lock = threading.Lock()  # torch.compiler.set_stance affects the entire process


def check_stop() -> None:
    """Stop a worker once another worker has failed (a no-op outside workers)."""
    stop: threading.Event | None = getattr(_worker, "stop", None)
    if stop is not None and stop.is_set():
        raise _Stopped


def _normalized_device(device: torch.device | str) -> torch.device:
    """The device, with an unindexed accelerator resolved to its tensors' index.

    That is the current GPU for ``cuda`` and 0 for others such as ``mps``.
    """
    device = torch.device(device)
    if device.type == "cpu" or device.index is not None:
        return device
    index = torch.cuda.current_device() if device.type == "cuda" else 0
    return torch.device(device.type, index)


def as_replicas(model: ModelLike) -> list[ModelInterface]:
    """Validate replicas before running a probe or opening trajectory files."""
    if not isinstance(model, Sequence):
        return [model]  # as it is, so that a wrapper needn't be a ModelInterface
    if not model:
        raise TypeError("model must be a model or a non-empty sequence of models")
    models = list(model)
    if not all(isinstance(replica, ModelInterface) for replica in models):
        raise TypeError("Every model replica must be a ModelInterface")
    if len(models) == 1:
        return models
    for attr in (
        "dtype",
        "compute_forces",
        "compute_stress",
        "memory_scales_with",
        "requires_fixed_batch",
    ):
        if len({getattr(replica, attr) for replica in models}) > 1:
            raise ValueError(f"Model replicas must share their {attr}")
    if len({type(replica) for replica in models}) > 1:
        raise ValueError(f"Model replicas must all be {type(models[0]).__name__}")
    if torch._C._len_torch_function_stack() > 0:  # noqa: SLF001
        raise RuntimeError(
            "Several devices run in worker threads, which don't inherit the active "
            "torch function modes (e.g. torch.set_default_device)"
        )
    _check_devices(models)
    return models


def _check_devices(models: list[ModelInterface]) -> None:
    """Raise unless each replica holds its weights on an accelerator of its own."""
    if len({id(replica) for replica in models}) < len(models):
        raise ValueError("Each device needs its own model object")
    devices = [_normalized_device(replica.device) for replica in models]
    accelerators = [device for device in devices if device.type != "cpu"]
    if len(set(accelerators)) < len(accelerators):
        raise ValueError(
            f"An accelerator can run one replica only, got devices {devices}: each "
            "worker fills its device's memory with a batch"
        )
    if devices[0].type == "mps":
        raise ValueError(
            "An MPS replica can't come first: every worker reads the state held on the "
            "first device, and PyTorch aborts when several threads use MPS"
        )
    for replica, device in zip(models, devices, strict=True):
        tensors = [*replica.parameters(), *replica.buffers()]
        if any(_normalized_device(tensor.device) != device for tensor in tensors):
            raise ValueError(
                f"A {type(replica).__name__} replica on {device} holds weights on "
                "another device: replicas must not share an underlying module, as "
                "module.to(device) moves it in place"
            )


def on_host[T: SimState](state: T, models: Sequence[ModelInterface]) -> T:
    """Where several devices slice batches and settings from: a CPU copy of ``state``.

    Copying a slice of the input to a device would otherwise wait for all the work
    queued on the device that holds the input. The copy draws from the caller's
    generator, as slices of the input would. One model uses ``state`` as it is.
    """
    if len(models) == 1:
        return state
    host = state.to(torch.device("cpu"))
    host._rng = state.rng  # noqa: SLF001 (shared, so neither creates another)
    return host


def to_device(value: Any, device: torch.device) -> Any:
    """Move the states and tensors in dicts, lists and tuples to ``device``."""

    def move(leaf: Any) -> Any:
        movable = isinstance(leaf, SimState | torch.Tensor) and leaf.device != device
        return leaf.to(device) if movable else leaf

    return tree_map(move, value)


def _on_device(device: torch.device) -> contextlib.AbstractContextManager:
    """Make ``device`` the current device of the calling thread, if it is a GPU."""
    return (
        torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    )


def _in_stream(stream: torch.cuda.Stream | None) -> contextlib.AbstractContextManager:
    """Select a CUDA stream. torch.cuda.stream(None) raises on machines with MPS."""
    return contextlib.nullcontext() if stream is None else torch.cuda.stream(stream)


def _warm_up(model: ModelInterface, device: torch.device, batch: SimState) -> None:
    """Compile and load what a worker runs, while no other thread does.

    Recorded quantities such as a radial distribution function use the default neighbor
    list even if the model doesn't, so it runs here too, with and without periodicity.
    """
    # Give torch.compile up to two shapes, keeping coupled groups intact. Slice
    # private samples so warm-up cannot change a worker's state or consume its RNG.
    with _on_device(device):
        for n_groups in range(1, min(2, batch.n_groups) + 1):
            sample = (
                batch[:n_groups]
                if batch.n_groups == batch.n_systems
                else batch[batch.group_idx < n_groups]
            )
            sample.rng = 0
            model(to_device(sample, device))
        if device.type == "mps":  # unsupported by Warp
            return
        positions = torch.eye(2, 3, device=device, dtype=model.dtype)
        cell = 5 * torch.eye(3, device=device, dtype=model.dtype).unsqueeze(0)
        system_idx = torch.zeros(2, device=device, dtype=torch.long)
        for periodic in (True, False):
            pbc = torch.full((1, 3), periodic, device=device)
            torchsim_nl(positions, cell, pbc, 2, system_idx)


def run_workers[R](
    models: Sequence[ModelInterface],
    work: Callable[[ModelInterface, Any], R],
    batches: Sequence[SimState],
    record: _Recorder | None,
    *,
    primary: torch.device | None = None,
) -> list[R]:
    """Run work in replica order, propagating the first failure after all threads exit.

    Compile serially because Warp cannot load kernels concurrently. A custom recorded
    quantity using other Warp kernels must warm them on each device before the run.
    Dynamo compilation on one thread can disrupt Python code on another. Keep the
    process-wide compiler stance scoped to a single pool and run new shapes eagerly.
    """
    # resolved here, as the current GPU that "cuda" stands for is thread-local
    devices = [_normalized_device(model.device) for model in models]
    # Workers read the primary state and operate on their own GPU. Both streams
    # must match the caller's so that input, warm-up and result copies are ordered.
    primary = primary or devices[0]
    streams = {
        device: torch.cuda.current_stream(device)
        for device in [*devices, primary]
        if device.type == "cuda"
    }
    stop = threading.Event()
    errors: list[BaseException] = []  # in the order they were raised
    grad_enabled = torch.is_grad_enabled()
    inference_mode = torch.is_inference_mode_enabled()
    autocast_modes = {
        device_type: (
            torch.is_autocast_enabled(device_type),
            torch.get_autocast_dtype(device_type),
        )
        for device_type in {device.type for device in devices}
    }

    if record is not None:
        record.select([])

    def run(model: ModelInterface, device: torch.device) -> R:
        _worker.stop = stop
        enabled, dtype = autocast_modes[device.type]
        try:
            with (
                _in_stream(streams.get(primary)),
                _in_stream(streams.get(device)),
                _on_device(device),
                torch.inference_mode(inference_mode),
                torch.set_grad_enabled(grad_enabled),
                torch.autocast(device.type, dtype=dtype, enabled=enabled),
                contextlib.nullcontext() if record is None else record.worker() as own,
            ):
                return work(model, own)
        except _Stopped:
            raise
        except BaseException as error:
            errors.append(error)
            stop.set()
            raise
        finally:
            _worker.stop = None

    if not _pool_lock.acquire(blocking=False):
        raise RuntimeError(
            "Multi-device runs cannot overlap or nest because PyTorch's compiler "
            "stance is process-wide"
        )
    try:
        for idx, (model, device) in enumerate(zip(models, devices, strict=True)):
            _warm_up(model, device, batches[0 if len(batches) == 1 else idx])
        with (
            torch.compiler.set_stance("eager_on_recompile"),
            ThreadPoolExecutor(
                len(models), thread_name_prefix="torch_sim_device"
            ) as pool,
        ):
            try:
                futures = [
                    pool.submit(run, model, device)
                    for model, device in zip(models, devices, strict=True)
                ]
                wait(futures)
            finally:
                stop.set()  # also stop workers if the caller was interrupted
    finally:
        _pool_lock.release()
    if errors:
        for other in errors[1:]:
            errors[0].add_note(f"Another device also failed: {other!r}")
        raise errors[0]
    return [future.result() for future in futures]


def _warm_up_sample(
    batcher: BinningAutoBatcher | InFlightAutoBatcher, limit: float
) -> tuple[SimState, float]:
    """The run's cheapest group, twice if that fits, and the cost of warming up on it.

    Warm-up runs one group, then two, so a compiler sees two shapes.
    """
    costs = batcher.memory_scalers
    group = costs.index(min(costs))
    systems = _systems_of_groups([group], batcher._group_offsets)  # noqa: SLF001
    # several devices need a loaded state, not a stream of them
    sample = typing.cast("SimState", batcher._batched)[systems]  # noqa: SLF001
    sample._rng_streams = DEFERRED  # noqa: SLF001 (warm-up draws nothing, copies may not share)
    if 2 * costs[group] > limit:
        return sample, costs[group]
    return ts.concatenate_states([sample, sample]), 3 * costs[group]


def _n_replicas(
    bin_costs: Sequence[float], forwards: int, warm_up: float, most: int
) -> int:
    """How many replicas finish soonest, as each warms up in turn before working.

    One replica runs without a warm-up. Each bin goes to the least loaded replica.
    """

    def finish(n: int) -> float:
        loads = [0.0] * n
        for cost in sorted(bin_costs, reverse=True):
            heapq.heapreplace(loads, loads[0] + cost)
        return max(loads) * forwards + (n * warm_up if n > 1 else 0)

    return min(range(1, most + 1), key=finish)


def map_batches[R](
    models: Sequence[ModelInterface],
    batcher: BinningAutoBatcher | Iterable[tuple[SimState, list[int]]],
    run_batch: Callable[[ModelInterface, SimState, list[int], Any], R],
    record: _Recorder | None,
    *,
    forwards: int = 1,
) -> list[R]:
    """Run each bin once, returning results in bin order on the primary device.

    ``forwards`` is the number of model calls per bin. Replicas that would spend
    longer warming up than they save stay idle, keeping those with the largest
    limits, which every bin fits.
    """
    if len(models) == 1:
        return [
            run_batch(models[0], state, indices, record) for state, indices in batcher
        ]
    if not isinstance(batcher, BinningAutoBatcher):
        raise TypeError("Several devices need a batch plan")

    primary = _normalized_device(models[0].device)
    costs, limits = batcher.batch_costs, batcher.limits
    first = _reserve(costs, limits)
    sample, warm_up = _warm_up_sample(batcher, min(limits[idx] for idx in first))
    n_replicas = _n_replicas(costs, forwards, warm_up, len(first))
    kept = sorted(first, key=lambda idx: (-limits[idx], idx))[:n_replicas]
    first = {idx: start for idx, start in first.items() if idx in kept}
    active = [models[idx] for idx in first]
    assignments = {
        id(models[idx]): (start, batcher.limits[idx]) for idx, start in first.items()
    }
    reserved = set(first.values())
    pending = _WorkQueue(
        costs, batcher.limits, (idx for idx in range(len(costs)) if idx not in reserved)
    )
    results: dict[int, R] = {}
    lock = threading.Lock()

    def work(model: ModelInterface, record: _Recorder | None) -> None:
        device = _normalized_device(model.device)
        index, limit = assignments[id(model)]
        while index is not None:
            check_stop()
            state, indices = batcher._batch_at(index)  # noqa: SLF001
            if state.device != device:
                state = state.to(device)
            result = run_batch(model, state, indices, record)
            results[index] = result if device == primary else to_device(result, primary)
            with lock:
                index = pending.pop(limit)

    if len(active) == 1:
        with _on_device(_normalized_device(active[0].device)):
            work(active[0], record)
    else:
        run_workers(active, work, [sample], record, primary=primary)
    return [results[index] for index in range(len(batcher.index_bins))]


def run_in_flight[T: SimState](
    models: Sequence[ModelInterface],
    autobatcher: InFlightAutoBatcher[T],
    record: _Recorder | None,
    run: Callable[..., tuple[list[T], torch.Tensor | int]],
) -> tuple[list[T], int]:
    """Share one queue and restore retired groups in the original input order."""
    primary = _normalized_device(models[0].device)
    active = [models[idx] for idx in autobatcher.workers]
    if active[0] is not models[0]:
        autobatcher._device = active[0].device  # noqa: SLF001
        autobatcher._first_batch = autobatcher._first_batch.to(active[0].device)  # noqa: SLF001
    batchers = {id(active[0]): autobatcher}

    def work(model: ModelInterface, record: _Recorder[T] | None) -> tuple[list[T], int]:
        states, n_unconverged = run(batchers[id(model)], model, record)
        return states, int(n_unconverged)

    try:
        for idx, replica in enumerate(active[1:], start=1):
            batcher = autobatcher._replica(replica.device, len(active) - idx)  # noqa: SLF001
            if batcher is None:
                raise RuntimeError("No groups reserved for a device")
            batchers[id(replica)] = batcher
        if len(active) == 1:
            with _on_device(_normalized_device(active[0].device)):
                results = [work(active[0], record)]
        else:
            # the budget sets the limit of each device, or the one they share
            shared = typing.cast("float", autobatcher.max_memory_scaler)
            limits = autobatcher._limits or (shared,)  # noqa: SLF001
            sample, _ = _warm_up_sample(autobatcher, min(limits))
            results = run_workers(active, work, [sample], record, primary=primary)
    finally:
        autobatcher._lock = contextlib.nullcontext()  # noqa: SLF001 (locks don't pickle)

    states: list[T] = []
    for model, (retired, _) in zip(active, results, strict=True):
        if model is not active[0]:
            autobatcher.completed_idx_og_order.extend(
                batchers[id(model)].completed_idx_og_order
            )
        states.extend(
            retired
            if _normalized_device(model.device) == primary
            else to_device(retired, primary)
        )
    return autobatcher.restore_original_order(states), sum(count for _, count in results)
