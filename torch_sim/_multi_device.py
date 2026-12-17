"""Run the batches of the high level runners on several devices.

``ts.integrate``, ``ts.optimize`` and ``ts.static`` take a list of models, one replica per
device, and run one worker thread per replica. PyTorch releases the GIL while it
dispatches and runs operations, so each thread keeps its device busy while the others
queue work on theirs. Workers pull batches from the autobatcher as they finish one, so
fast devices take more batches. No worker waits on another: when one fails, the others
stop at their next batch or step and the failure is raised in the caller.
"""

import contextlib
import operator
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any

import torch
from torch.utils._pytree import tree_map  # noqa: PLC2701

from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _sorted_by_index,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import torchsim_nl
from torch_sim.recording._writer import _Recorder
from torch_sim.state import SimState
from torch_sim.typing import ModelLike


class _Stopped(Exception):  # noqa: N818
    """Raised in a worker whose run was stopped by a failure on another device."""


_worker = threading.local()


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


def as_replicas(model: ModelLike, *, autobatcher: object) -> list[ModelInterface]:
    """Check the model replicas a runner gets, one per device.

    Args:
        model: A model, or a sequence of replicas of one model on different devices,
            each built with its own weights (e.g. from a ``copy.deepcopy`` of
            the underlying module).
        autobatcher: The runner's autobatcher, which several replicas need, as they
            share its batches.

    Returns:
        list[ModelInterface]: The replicas, the first one being the primary device's.

    Raises:
        TypeError: If ``model`` is an empty sequence or holds anything but models.
        ValueError: If the replicas share an object or an accelerator, hold weights on
            another device, or differ in type, dtype, outputs or memory scaling, or if
            several replicas get no autobatcher.
    """
    if not isinstance(model, Sequence):
        return [model]  # as it is, so that a wrapper needn't be a ModelInterface
    if not model:
        raise TypeError("model must be a model or a non-empty sequence of models")
    models = list(model)
    if not all(isinstance(replica, ModelInterface) for replica in models):
        raise TypeError("Every model replica must be a ModelInterface")
    if len(models) == 1:
        return models
    if autobatcher is False:
        raise ValueError("Several model replicas need an autobatcher")
    first = models[0]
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
        raise ValueError(f"Model replicas must all be {type(first).__name__}")
    if len({id(replica) for replica in models}) < len(models):
        raise ValueError("Each device needs its own model object")
    _check_devices(models)
    return models


def _check_devices(models: list[ModelInterface]) -> None:
    """Raise unless each replica holds its weights on an accelerator of its own."""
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


def probe_model(models: Sequence[ModelInterface]) -> ModelInterface:
    """The replica to estimate the memory limit on: the GPU with the least free memory.

    The limit sized on it fits every device. Off CUDA, the primary replica.
    """
    devices = [_normalized_device(model.device) for model in models]
    if len(models) == 1 or any(device.type != "cuda" for device in devices):
        return models[0]
    free = [torch.cuda.mem_get_info(device)[0] for device in devices]
    return models[free.index(min(free))]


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


def _warm_up(
    model: ModelInterface, device: torch.device, batches: Sequence[SimState]
) -> None:
    """Compile and load what a worker runs, while no other thread does.

    Recorded quantities such as a radial distribution function use the default neighbor
    list even if the model doesn't, so it runs here too, with and without periodicity.
    """
    # torch.compile only reuses code for other sizes after it has seen two, so run one
    # and two systems, or two batches if each holds a single system
    largest = max(batches, key=lambda batch: batch.n_systems)
    samples = [largest[:1], largest[:2]] if largest.n_systems > 1 else batches[:2]
    with _on_device(device):
        for sample in samples:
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
) -> list[R]:
    """Run ``work(model, record)`` for every replica, each in its own thread.

    First, each replica evaluates systems of ``batches`` and the default neighbor list
    in the caller's thread, one after the other: libraries that compile or load kernels
    on first use, such as Warp, which that neighbor list runs on, fail when several
    threads do so at once. A recorded quantity with other Warp kernels must have run
    once on each device before.
    Workers then compile nothing: they run code ``torch.compile`` compiled for the
    warm-up or earlier, and run code that would need a new compilation eagerly
    (``torch.compiler.set_stance("eager_on_recompile")``, which applies to the whole
    process until the workers are done). While Dynamo compiles in one thread, it
    flags the process as compiling, which makes host-only code running in another
    thread fail, such as the default neighbor list's shift count.
    Workers run on their replica's device, in the caller's grad, inference and
    autocast modes, which are thread-local. Once one fails, the others stop at their
    next :func:`check_stop`. This returns after all workers have stopped.

    The caller's recorder has created its files and closes them here. Each worker gets
    a recorder of its own for the systems of its batches (see ``_Recorder.worker``).
    Scheduled quantities run in all workers at once, so one that accumulates has to be
    declared ``stateful``, which runners reject with an autobatcher.

    Returns:
        list[R]: The workers' results, in the order of ``models``.

    Raises:
        RuntimeError: If a torch function mode such as ``torch.set_default_device``
            is active, which wouldn't apply in the workers.
        BaseException: The failure that came first, with later ones as notes.
    """
    if torch._C._len_torch_function_stack() > 0:  # noqa: SLF001
        raise RuntimeError(
            "Several devices run in worker threads, which don't inherit the active "
            "torch function modes (e.g. torch.set_default_device)"
        )
    # resolved here, as the current GPU that "cuda" stands for is thread-local
    devices = [_normalized_device(model.device) for model in models]
    for model, device in zip(models, devices, strict=True):
        _warm_up(model, device, batches)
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
            raise
        finally:
            _worker.stop = None

    pool = ThreadPoolExecutor(len(models), thread_name_prefix="torch_sim_device")
    with torch.compiler.set_stance("eager_on_recompile"):
        try:
            futures = [
                pool.submit(run, *args) for args in zip(models, devices, strict=True)
            ]
            wait(futures, return_when=FIRST_EXCEPTION)
        finally:
            # after a failure, or when the caller is interrupted while waiting
            stop.set()
            pool.shutdown(wait=True)
    if errors:
        for other in errors[1:]:
            errors[0].add_note(f"Another device also failed: {other!r}")
        raise errors[0]
    return [future.result() for future in futures]


def map_batches[R](
    models: Sequence[ModelInterface],
    batcher: BinningAutoBatcher | Iterable[tuple[SimState, list[int]]],
    run_batches: Callable[
        [ModelInterface, Iterator[tuple[SimState, list[int]]], Any], list[R]
    ],
    record: _Recorder | None,
) -> list[R]:
    """Run the batches of a loaded ``BinningAutoBatcher`` on the replicas' devices.

    Each worker calls ``run_batches(model, batches, record)``, which returns one
    result per batch it draws. A worker draws the next batch when it is done with the
    last, sliced from the batcher only then and copied to its device. A single model
    runs all batches of any iterable in the caller's thread.

    Returns:
        list[R]: One result per batch in the batcher's order, as
            ``restore_original_order`` expects, moved to the first replica's device.

    Raises:
        TypeError: If several replicas get batches other than a ``BinningAutoBatcher``.
    """
    if len(models) == 1:
        return run_batches(models[0], iter(batcher), record)
    if not isinstance(batcher, BinningAutoBatcher):
        raise TypeError("Several devices share the batches of a BinningAutoBatcher")
    lock = threading.Lock()

    def work(model: ModelInterface, record: _Recorder | None) -> list[tuple[int, R]]:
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
                yield to_device(state, device), system_indices

        return list(zip(drawn, run_batches(model, batches(), record), strict=True))

    largest = sorted(batcher._bin_system_idx, key=len, reverse=True)[:2]  # noqa: SLF001
    samples = [batcher._batched[indices[:2]] for indices in largest]  # noqa: SLF001
    workers = run_workers(models, work, samples, record)
    pairs = sorted(
        (pair for worker in workers for pair in worker), key=operator.itemgetter(0)
    )
    return [to_device(result, models[0].device) for _, result in pairs]


def run_in_flight[T: SimState](
    models: Sequence[ModelInterface],
    autobatcher: InFlightAutoBatcher[T],
    step: torch.Tensor,
    record: _Recorder[T] | None,
    run: Callable[..., tuple[list[T], torch.Tensor | int]],
) -> tuple[list[T], int]:
    """Share the groups of a loaded in-flight batcher among the replicas' devices.

    The batcher steps on the first replica's device, and replicas of it on the others
    admit groups from the same queue as their own retire. Each worker calls
    ``run(batcher, model, step, record)`` with the per-system steps on its device.
    A single model runs the batcher in the caller's thread. Replicas on the CPU
    share ``step``, of which each advances the entries of its own groups.

    Returns:
        tuple[list[T], int]: The retired groups' states in their original order, on
            the first replica's device, and the number that retired unconverged.
    """
    if len(models) == 1:
        states, n_unconverged = run(autobatcher, models[0], step, record)
        return autobatcher.restore_original_order(states), int(n_unconverged)
    batchers = {id(models[0]): autobatcher}
    for idx, replica in enumerate(models[1:], start=1):
        batcher = autobatcher._replica(replica.device, len(models) - idx)  # noqa: SLF001
        if batcher is not None:  # devices left without groups sit out
            batchers[id(replica)] = batcher

    def work(
        model: ModelInterface, record: _Recorder[T] | None
    ) -> tuple[list[T], list[int], int]:
        batcher = batchers[id(model)]
        states, n_unconverged = run(batcher, model, step.to(model.device), record)
        return states, batcher.completed_idx_og_order, int(n_unconverged)

    workers = [model for model in models if id(model) in batchers]
    firsts = [batcher._first_batch for batcher in batchers.values()]  # noqa: SLF001
    try:
        results = run_workers(workers, work, firsts, record)
    finally:
        autobatcher._lock = contextlib.nullcontext()  # noqa: SLF001 (locks don't pickle)
    group_ids = [group_id for _, ids, _ in results for group_id in ids]
    states = [state for group_states, _, _ in results for state in group_states]
    states = to_device(states, models[0].device)
    return _sorted_by_index(group_ids, states), sum(n for *_, n in results)
