"""Run the batches of a runner on replicas of a model, each in a process of its own.

A thread per replica hands its process one job, which asks this process for the next
batch, or for optimizer groups, as it finishes the last, so faster devices take more.
A failure stops the other replicas at their next batch or step and propagates to the
caller.
"""

import contextlib
import copy
import functools
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

import torch
from torch.utils._pytree import tree_map  # noqa: PLC2701

from torch_sim.autobatching import (
    _FixedBatches,
    _InFlightBatches,
    _RemoteBatches,
    _split_on_oom,
    _SplitOnOOM,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.models.process import ProcessModel, _modes, _Stopped, ask, check_stop
from torch_sim.recording._writer import _Recorder
from torch_sim.state import SimState
from torch_sim.typing import ModelLike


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
    models = list(model)
    if not models:
        raise TypeError("model must be a model or a non-empty sequence of models")
    if len(models) > 1 and not all(isinstance(rep, ProcessModel) for rep in models):
        raise TypeError(
            "Several replicas must each be a ProcessModel, which runs its model in a "
            "process of its own"
        )
    if len({id(replica) for replica in models}) < len(models):
        raise ValueError("Each device needs its own model object")
    shared = ("dtype", "compute_forces", "compute_stress", "memory_scales_with")
    for attr in (*shared, "conserves_momentum"):
        if len({getattr(replica, attr) for replica in models}) > 1:
            raise ValueError(f"Model replicas must share their {attr}")
    devices = [_normalized_device(replica.device) for replica in models]
    accelerators = [device for device in devices if device.type != "cpu"]
    if len(set(accelerators)) < len(accelerators):
        raise ValueError(
            f"An accelerator can run one replica only, got devices {devices}: each "
            "replica fills its device's memory with a batch"
        )
    return models


def on_host[T: SimState](state: T, models: Sequence[ModelInterface]) -> T:
    """Where batches and settings are sliced from.

    That is a CPU copy of ``state`` for replicas in processes of their own, which move
    them to their devices, else ``state`` itself.
    """
    if isinstance(models[0], ProcessModel):
        return state.to(torch.device("cpu"))
    return state


def seeded[T: SimState](state: T, models: Sequence[ModelInterface]) -> T:
    """``state``, with a random stream per system for replicas in processes of their own.

    Their processes draw from generators of their own, which the caller's
    ``torch.manual_seed`` doesn't reach. The caller's state stays unseeded, and so does
    the one the run returns.
    """
    if not isinstance(models[0], ProcessModel) or state._rng_streams is not None:  # noqa: SLF001
        return state
    state = copy.copy(state)
    state.seed()
    return state


def to_device(value: Any, device: torch.device) -> Any:
    """Move the states and tensors in dicts, lists and tuples to ``device``."""

    def move(leaf: Any) -> Any:
        movable = isinstance(leaf, SimState | torch.Tensor) and leaf.device != device
        return leaf.to(device) if movable else leaf

    return tree_map(move, value)


def _run_jobs(
    models: Sequence[ModelInterface],
    job: Callable[..., Any],
    args: Sequence[tuple],
    answers: Sequence[Mapping[str, Callable[..., Any]]],
    record: _Recorder | None,
) -> list[Any]:
    """Run ``job(model, record, *args)`` in every replica's process at once.

    A thread per replica answers its job's requests. Each process opens the files of
    its systems itself, and the samples it keeps, the count of its split calls and its
    warnings join this process's. The first failure stops the other jobs and is raised
    once all have ended, with later failures as its notes.
    """
    detached = None if record is None else record._detached()  # noqa: SLF001
    stop = threading.Event()
    errors: list[BaseException] = []  # in the order they were raised
    warned: list[tuple[type[Warning], str]] = []

    def run(
        model: ModelInterface,
        args: tuple,
        answers: Mapping[str, Callable[..., Any]],
        modes: tuple,
    ) -> Any:
        process = model._model if isinstance(model, _SplitOnOOM) else model  # noqa: SLF001
        if not isinstance(process, ProcessModel):  # narrows the type for the call below
            raise TypeError(f"{type(process).__name__} runs in this process")
        try:
            value, samples, n_failed, caught = process.run_job(
                _in_process, (job, detached, *args), answers, stop, modes
            )
        except _Stopped:
            raise
        except BaseException as error:
            errors.append(error)
            stop.set()
            raise
        if record is not None:
            record.samples.update(samples)  # of systems that no other replica ran
        if isinstance(model, _SplitOnOOM):
            model.n_failed += n_failed
        warned.extend(caught)
        return value

    # threads don't inherit the caller's grad, inference and autocast modes
    modes = [_modes(torch.device(model.device)) for model in models]
    with ThreadPoolExecutor(len(models), thread_name_prefix="torch_sim_device") as pool:
        try:
            futures = [
                pool.submit(run, *item)
                for item in zip(models, args, answers, modes, strict=True)
            ]
            wait(futures)
        finally:
            stop.set()  # also stop the jobs if the caller was interrupted
    for category, message in dict.fromkeys(warned):  # once, whichever replicas warned
        warnings.warn(message, category, stacklevel=4)  # the caller of the runner
    if errors:
        for other in errors[1:]:
            errors[0].add_note(f"Another device also failed: {other!r}")
        raise errors[0]
    return [future.result() for future in futures]


def _in_process(
    model: ModelInterface, job: Callable[..., Any], record: _Recorder | None, *args: Any
) -> tuple[Any, dict, int, list[tuple[type[Warning], str]]]:
    """Run a job in a replica's process, splitting calls that run out of memory.

    Returns:
        The job's result, the samples it kept, the number of calls it split and its
        warnings, which the caller's filters decide on.
    """
    split = _split_on_oom(model)
    with (
        warnings.catch_warnings(record=True) as caught,
        # the recorder's files close with its stack
        contextlib.nullcontext() if record is None else record._stack,  # noqa: SLF001
    ):
        warnings.simplefilter("always")
        value = job(split, record, *args)
    samples = {} if record is None else record.samples
    n_failed = split.n_failed if isinstance(split, _SplitOnOOM) else 0
    warned = [(warning.category, str(warning.message)) for warning in caught]
    return value, samples, n_failed, warned


def _serve_batches[R](
    model: ModelInterface,
    record: _Recorder | None,
    run_batch: Callable[[ModelInterface, SimState, list[int], Any], R],
) -> None:
    """Run the batches the caller hands out, in a replica's process.

    Each result goes back with the request for the next batch.
    """
    device = _normalized_device(model.device)
    done = None
    while (batch := ask("next", done)) is not None:
        check_stop()  # a batch may hold no step to stop at
        index, state, indices = batch
        done = index, indices, run_batch(model, state.to(device), indices, record)


def map_batches[R](
    models: Sequence[ModelInterface],
    batcher: _FixedBatches | Sequence[tuple[SimState, list[int]]],
    run_batch: Callable[[ModelInterface, SimState, list[int], Any], R],
    record: _Recorder | None,
    *,
    progress: Callable[[int], None] | None = None,
) -> list[R]:
    """Run each batch once, returning results in batch order on the first device.

    ``progress`` counts the systems of each finished batch.
    """
    if not isinstance(models[0], ProcessModel):
        results = []
        for state, indices in batcher:
            results.append(run_batch(models[0], state, indices, record))
            if progress:
                progress(len(indices))
        return results
    primary = _normalized_device(models[0].device)
    pending = enumerate(batcher)  # slices each batch as it is handed out
    lock = threading.Lock()
    stored: dict[int, R] = {}

    def next_batch(
        done: tuple[int, list[int], R] | None,
    ) -> tuple[int, SimState, list[int]] | None:
        if done is not None:
            index, indices, result = done
            stored[index] = to_device(result, primary)
            if progress:
                progress(len(indices))
        with lock:
            item = next(pending, None)
        return None if item is None else (item[0], *item[1])

    args, answers = [(run_batch,)] * len(models), [{"next": next_batch}] * len(models)
    _run_jobs(models, _serve_batches, args, answers, record)
    return [stored[index] for index in range(len(stored))]


def _serve_in_flight[T: SimState](
    model: ModelInterface,
    record: _Recorder | None,
    run: Callable[..., tuple[list[T], torch.Tensor | int]],
    batches: _RemoteBatches[T],
    progress: Callable[[int], None] | None,
) -> tuple[list[T], int, list[int]]:
    """Run an optimizer batch in a replica's process, returning its retired groups.

    Groups join it from the caller's pending ones.
    """
    batches._device = device = _normalized_device(model.device)  # noqa: SLF001
    batches._first_batch = batches._first_batch.to(device)  # noqa: SLF001
    states, n_unconverged = run(batches, model, record, progress=progress)
    return states, int(n_unconverged), batches.retired_idx


def run_in_flight[T: SimState](
    models: Sequence[ModelInterface],
    batches: _InFlightBatches[T],
    record: _Recorder | None,
    run: Callable[..., tuple[list[T], torch.Tensor | int]],
    progress: Callable[[int], None] | None,
) -> tuple[list[T], int]:
    """Optimize on each replica, which takes pending groups as its own retire.

    Returns:
        The retired groups in the input order and the number that didn't converge.
    """
    if not isinstance(models[0], ProcessModel):
        states, n_unconverged = run(batches, models[0], record, progress=progress)
        return batches.restore_original_order(states), int(n_unconverged)
    batchers = [
        batches,
        *(batches._replica(n_left) for n_left in range(batches.n_devices - 1, 0, -1)),  # noqa: SLF001
    ]
    shared = {"progress": progress} if progress else {}
    remote_progress = functools.partial(ask, "progress") if progress else None
    args = [(run, _RemoteBatches(batcher), remote_progress) for batcher in batchers]
    answers = [{"admit": batcher._admit_for, **shared} for batcher in batchers]  # noqa: SLF001
    results = _run_jobs(models[: len(batchers)], _serve_in_flight, args, answers, record)
    batches.retired_idx = [idx for _, _, retired in results for idx in retired]
    states = [state for retired, _, _ in results for state in retired]
    states = to_device(states, _normalized_device(models[0].device))
    n_unconverged = sum(count for _, count, _ in results)
    return batches.restore_original_order(states), n_unconverged
