"""Run the batches of the high level runners on several devices.

``ts.integrate``, ``ts.optimize`` and ``ts.static`` take a list of models, one replica per
device, and run one worker thread per replica. PyTorch releases the GIL while it
dispatches and runs operations, so each thread keeps its device busy while the others
queue work on theirs. Workers pull batches from the autobatcher as they finish one, so
fast devices take more batches. No worker waits on another: when one fails, the others
stop at their next batch or step and the failure is raised in the caller.
"""

import contextlib
import copy
import functools
import inspect
import operator
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import is_dataclass
from typing import Any

import torch

from torch_sim.autobatching import BinningAutoBatcher
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState, _map_tensor_fields
from torch_sim.trajectory import TrajectoryReporter


class _Stopped(Exception):  # noqa: N818
    """Raised in a worker whose run was stopped by a failure on another device."""


_worker = threading.local()


def check_stop() -> None:
    """Stop a worker once another worker has failed (a no-op outside workers)."""
    stop: threading.Event | None = getattr(_worker, "stop", None)
    if stop is not None and stop.is_set():
        raise _Stopped


def _normalized_device(device: torch.device | str) -> torch.device:
    """The device, with an unindexed ``cuda`` resolved to the current GPU."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def as_replicas(model: ModelInterface | Sequence[ModelInterface]) -> list[ModelInterface]:
    """Check the model replicas a runner gets, one per device.

    Args:
        model: A model, or a list or tuple of replicas of one model on different
            devices, each built with its own weights (e.g. from a ``copy.deepcopy`` of
            the underlying module).

    Returns:
        list[ModelInterface]: The replicas, the first one being the primary device's.

    Raises:
        TypeError: If ``model`` is neither a model nor a list or tuple of models.
        ValueError: If the replicas share an object, weights or an accelerator, or
            differ in type, dtype, outputs or memory scaling.
    """
    if isinstance(model, ModelInterface):
        return [model]
    if not isinstance(model, list | tuple) or not model:
        raise TypeError(
            f"model must be a ModelInterface or a non-empty list or tuple of them, got "
            f"{type(model).__name__}"
        )
    models = list(model)
    if not all(isinstance(replica, ModelInterface) for replica in models):
        raise TypeError("Every model replica must be a ModelInterface")
    if len(models) == 1:
        return models
    first = models[0]
    for attr in ("dtype", "compute_forces", "compute_stress", "memory_scales_with"):
        if len({getattr(replica, attr) for replica in models}) > 1:
            raise ValueError(f"Model replicas must share their {attr}")
    if len({type(replica) for replica in models}) > 1:
        raise ValueError(f"Model replicas must all be {type(first).__name__}")
    if len({id(replica) for replica in models}) < len(models):
        raise ValueError("Each device needs its own model object")
    _check_weights(models)
    return models


def _check_weights(models: list[ModelInterface]) -> None:
    """Raise unless each replica holds weights of its own on a device of its own."""
    devices = [_normalized_device(replica.device) for replica in models]
    accelerators = [device for device in devices if device.type != "cpu"]
    if len(set(accelerators)) < len(accelerators):
        raise ValueError(
            f"An accelerator can run one replica only, got devices {devices}: each "
            "worker fills its device's memory with a batch"
        )
    storages: set[int] = set()
    for replica, device in zip(models, devices, strict=True):
        tensors = [*replica.parameters(), *replica.buffers()]
        if any(_normalized_device(tensor.device) != device for tensor in tensors):
            raise ValueError(
                f"A {type(replica).__name__} replica on {device} holds weights on "
                "another device: replicas must not share an underlying module, as "
                "module.to(device) moves it in place"
            )
        # empty tensors hold no memory, and all report address 0
        replica_storages = {
            storage.data_ptr()
            for tensor in tensors
            if (storage := tensor.untyped_storage()).nbytes()
        }
        if storages & replica_storages:
            raise ValueError("Model replicas must not share weights")
        storages |= replica_storages


def probe_model(models: Sequence[ModelInterface]) -> ModelInterface:
    """The replica to estimate the memory limit on: the GPU with the least free memory.

    The limit sized on it fits every device. Off CUDA, the primary replica.
    """
    devices = [_normalized_device(model.device) for model in models]
    if len(models) == 1 or any(device.type != "cuda" for device in devices):
        return models[0]
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    return models[free.index(min(free))]


def check_calculators(trajectory_reporter: TrajectoryReporter | dict | None) -> None:
    """Reject property calculators that keep state, which the devices would share.

    Raises:
        ValueError: If a calculator is not a plain function or a partial of one.
    """
    if isinstance(trajectory_reporter, TrajectoryReporter):
        calculators = trajectory_reporter.prop_calculators
    elif isinstance(trajectory_reporter, dict):
        calculators = trajectory_reporter.get("prop_calculators") or {}
    else:
        return
    for by_name in calculators.values():
        for name, calculator in by_name.items():
            func = inspect.unwrap(calculator)
            if isinstance(func, functools.partial):
                func = func.func
            if not (inspect.isfunction(func) or inspect.isbuiltin(func)):
                raise ValueError(
                    f"Property calculator {name!r} is a {type(func).__name__}: with "
                    "several devices, calculators must be plain functions, as the "
                    "devices would share and interleave a calculator's state"
                )


def to_device(value: Any, device: torch.device) -> Any:
    """Copy the tensors in dicts, lists, tuples and tensor dataclasses to ``device``.

    Containers are always rebuilt, so a value shared by several workers is never
    modified.
    """
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(to_device(item, device) for item in value)
    if is_dataclass(value):
        return _map_tensor_fields(value, lambda tensor: tensor.to(device))
    return value


def state_to_device[T: SimState](state: T, device: torch.device) -> T:
    """Copy a state to ``device``, continuing its random stream there.

    ``SimState.to`` seeds a generator moved to another device from a draw. A move
    between devices of one type (e.g. two GPUs) copies the generator state instead, so
    a batch continues the stream it would follow on the primary device.
    """
    if state.device == device:
        return state
    rng = state._rng  # noqa: SLF001
    moved = state.to(device)
    if isinstance(rng, torch.Generator) and rng.device.type == device.type:
        generator = torch.Generator(device=device)
        generator.set_state(rng.get_state())
        moved.rng = generator
    return moved


def _on_device(device: torch.device) -> contextlib.AbstractContextManager:
    """Make ``device`` the current device of the calling thread, if it is a GPU."""
    return (
        torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    )


def run_workers[R](
    models: Sequence[ModelInterface],
    work: Callable[[ModelInterface], R],
    sample: SimState,
) -> list[R]:
    """Run ``work(model)`` for every replica, each in its own thread.

    First, each replica evaluates ``sample`` in the caller's thread, one after the
    other: libraries that compile or load kernels on first use, such as Warp, which
    the default neighbor list runs on, fail when several threads do so at once.
    Workers run on their replica's device, in the caller's grad, inference and
    autocast modes, which are thread-local. Once one fails, the others stop at their
    next :func:`check_stop`. This returns after all workers have stopped.

    Returns:
        list[R]: The workers' results, in the order of ``models``.

    Raises:
        RuntimeError: If a torch function mode such as ``torch.set_default_device``
            is active, which wouldn't apply in the workers.
        Exception: The first failure in device order, with the others as notes.
    """
    if torch._C._len_torch_function_stack() > 0:  # noqa: SLF001
        raise RuntimeError(
            "Several devices run in worker threads, which don't inherit the active "
            "torch function modes (e.g. torch.set_default_device)"
        )
    for model in models:
        device = _normalized_device(model.device)
        with _on_device(device):
            model(state_to_device(sample, device))
    stop = threading.Event()
    grad_enabled = torch.is_grad_enabled()
    inference_mode = torch.is_inference_mode_enabled()
    autocast_modes = {
        device_type: (
            torch.is_autocast_enabled(device_type),
            torch.get_autocast_dtype(device_type),
        )
        for device_type in {torch.device(model.device).type for model in models}
    }

    def run(model: ModelInterface) -> R:
        _worker.stop = stop
        device = _normalized_device(model.device)
        enabled, dtype = autocast_modes[device.type]
        autocast = torch.autocast(device.type, dtype=dtype, enabled=enabled)
        try:
            with (
                _on_device(device),
                torch.inference_mode(inference_mode),
                torch.set_grad_enabled(grad_enabled),
                autocast,
            ):
                return work(model)
        finally:
            _worker.stop = None

    pool = ThreadPoolExecutor(len(models), thread_name_prefix="torch_sim_device")
    futures = []
    try:
        futures = [pool.submit(run, model) for model in models]
        wait(futures, return_when=FIRST_EXCEPTION)
    finally:
        # after a failure, or when the caller is interrupted while waiting
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    errors = [
        error
        for future in futures
        if (error := future.exception()) is not None and not isinstance(error, _Stopped)
    ]
    if errors:
        for other in errors[1:]:
            errors[0].add_note(f"Another device also failed: {other!r}")
        raise errors[0]
    return [future.result() for future in futures]


def map_batches[R](
    models: Sequence[ModelInterface],
    batcher: BinningAutoBatcher,
    work: Callable[[ModelInterface, Iterator[tuple[SimState, list[int]]]], list[R]],
) -> list[R]:
    """Run the batches of a loaded ``BinningAutoBatcher`` on several devices.

    Each worker calls ``work(model, batches)``, which must return one result per batch
    it draws from ``batches``. A worker draws the next batch when it is done with the
    last, sliced from the batcher only then and copied to its device.

    Returns:
        list[R]: One result per batch, in the batcher's order, as
            ``restore_original_order`` expects.
    """
    lock = threading.Lock()

    def run(model: ModelInterface) -> list[tuple[int, R]]:
        device = _normalized_device(model.device)
        drawn: list[int] = []

        def batches() -> Iterator[tuple[SimState, list[int]]]:
            while True:
                check_stop()
                with lock:
                    batch_idx = batcher.current_state_bin
                    state, system_indices = batcher.next_batch()
                if state is None:
                    return
                drawn.append(batch_idx)
                yield state_to_device(state, device), system_indices

        results = work(model, batches())
        return list(zip(drawn, results, strict=True))

    sample = batcher._batched[0]  # noqa: SLF001
    pairs = [pair for worker in run_workers(models, run, sample) for pair in worker]
    return [result for _, result in sorted(pairs, key=operator.itemgetter(0))]


@contextlib.contextmanager
def worker_reporter(
    trajectory_reporter: TrajectoryReporter | None,
) -> Generator[TrajectoryReporter | None]:
    """A reporter with the caller's settings for one worker, closed when it is done.

    It opens no files: the worker reopens the files of its batches through it, in
    append mode. Its property calculators are the caller's, so they must keep no state
    (see :func:`check_calculators`).

    Yields:
        TrajectoryReporter | None: The worker's reporter, None without a caller's one.
    """
    if trajectory_reporter is None:
        yield None
        return
    reporter = copy.copy(trajectory_reporter)
    reporter.trajectories = []
    with reporter:
        yield reporter
