"""Run the batches of a runner on a model, or on replicas in processes of their own.

A job is a generator that runs where its model does. It yields what it finished and is
sent the next batch, or optimizer groups, so faster devices take more.
"""

import contextlib
import copy
import functools
import warnings
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, as_completed
from typing import Any

import torch

from torch_sim.autobatching import (
    _InFlightBatches,
    _release_cache,
    _RunningBatch,
    _split_on_oom,
    _warn_of_splits,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.models.process import ProcessModel, _check_stop, _result_of, _Stopped
from torch_sim.recording._writer import _Recorder
from torch_sim.state import SimState, normalized_device, to_device
from torch_sim.typing import ModelLike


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
    shared = ("dtype", "compute_forces", "compute_stress", "memory_scales_with")
    for attr in (*shared, "conserves_momentum"):
        if len({getattr(replica, attr) for replica in models}) > 1:
            raise ValueError(f"Model replicas must share their {attr}")
    devices = [normalized_device(replica.device) for replica in models]
    accelerators = [device for device in devices if device.type != "cpu"]
    if len(set(accelerators)) < len(accelerators):
        raise ValueError(
            f"An accelerator can run one replica only, got devices {devices}: each "
            "replica fills its device's memory with a batch"
        )
    return models


def home_device(model: ModelInterface, *, batching: bool) -> torch.device:
    """Where a run keeps the systems it isn't computing on.

    That is the CPU for a run in batches, so that a GPU only holds its active batch,
    and for models in processes of their own, which exchange systems through the CPU.
    """
    if batching or isinstance(model, ProcessModel):
        return torch.device("cpu")
    return normalized_device(model.device)


def seeded[T: SimState](state: T, model: ModelInterface) -> T:
    """``state``, with a random stream per system for a model in a process of its own.

    Such processes draw from generators of their own, which the caller's
    ``torch.manual_seed`` doesn't reach. The caller's state stays unseeded, and so does
    the one the run returns.
    """
    if not isinstance(model, ProcessModel) or state._rng_streams is not None:  # noqa: SLF001
        return state
    state = copy.copy(state)
    state.seed()
    return state


type _Job = Callable[..., Generator[Any, Any, Any]]

# In a model's process, the jobs that wait for their caller's reply
_waiting: dict[tuple[int, int], Generator[Any, Any, Any]] = {}


def _run_jobs(  # noqa: C901
    models: Sequence[Any],
    job: _Job,
    args: Sequence[tuple[Any, ...]],
    answers: Sequence[Callable[[Any], Any]],
    record: _Recorder[Any] | None,
) -> list[Any]:
    """Run the generator ``job(model, record, *args)`` where each model runs, all at once.

    What a job yields goes to its entry of ``answers``, whose reply the job is sent.
    Each process opens the files of its systems itself, and the samples it keeps and
    its warnings join this process's. The first failure stops the other jobs at their
    next batch or step and is raised once all have ended, with later ones as its notes.
    """
    if not isinstance(models[0], ProcessModel):
        model = _split_on_oom(models[0])
        steps, reply = job(model, record, *args[0]), None
        try:
            while True:
                try:
                    request = steps.send(reply)
                except StopIteration as done:
                    return [done.value]
                reply = answers[0](request)
        finally:
            _warn_of_splits(model)

    running: dict[Future[bytes], int] = {}
    run = id(running)  # tells this run's jobs from those of another thread
    calls: deque[Any] = deque(
        (idx, _begin, ((run, idx), job, record, *arg)) for idx, arg in enumerate(args)
    )
    results: dict[int, Any] = {}
    errors: list[BaseException] = []
    for model in models:
        model._stop.clear()  # noqa: SLF001 (which a failed run leaves set)
    while calls or running:
        try:  # noqa: PLW0717
            if not calls:
                future = next(as_completed(running))
                idx = running.pop(future)
                ended, value = _result_of(future)
                if ended:
                    results[idx] = value
                    continue
                calls.append((idx, _advance, ((run, idx), answers[idx](value))))
            idx, function, values = calls.popleft()
            running[models[idx]._submit(function, values)] = idx  # noqa: SLF001
        except BaseException as error:  # also an interrupt, raised below
            if errors and isinstance(error, KeyboardInterrupt):
                raise  # again, as a model may hang and never stop
            errors.append(error)
            for model in models:
                model._stop.set()  # noqa: SLF001
    for model in models if errors else ():
        with contextlib.suppress(Exception):  # a model whose process has ended
            model._run_job(_close, (run,))  # noqa: SLF001
    warned: dict[tuple[type[Warning], str], None] = {}  # once, whichever replicas warned
    for _, samples, caught in results.values():
        warned |= dict.fromkeys(caught)
        if record:
            record.samples.update(samples)  # of systems that no other replica ran
    for category, message in warned:
        warnings.warn(message, category, stacklevel=4)  # the caller of the runner
    if errors:
        # a stopped job only failed by itself if its model was closed
        first, *others = sorted(errors, key=lambda error: isinstance(error, _Stopped))
        for other in others:
            if not isinstance(other, _Stopped):
                first.add_note(f"Another device also failed: {other!r}")
        raise first
    return [results[idx][0] for idx in range(len(args))]


def _begin(
    model: ModelInterface,
    key: tuple[int, int],
    job: _Job,
    record: _Recorder[Any] | None,
    *args: Any,
) -> tuple[bool, Any]:
    """Run a job in a model's process until it asks its caller for something."""
    _waiting[key] = _in_process(model, job, record, *args)
    return _advance(model, key, None)


def _close(_model: ModelInterface, run: int) -> None:
    """End the jobs of a run that still wait for a reply, which closes their files."""
    for key in [key for key in _waiting if key[0] == run]:
        _waiting.pop(key).close()


def _advance(
    _model: ModelInterface, key: tuple[int, int], reply: Any
) -> tuple[bool, Any]:
    """Run a job on its caller's reply, returning whether it ended and what it gave."""
    steps = _waiting.pop(key)  # or a stopped job would keep its files open
    _check_stop()
    try:
        request = steps.send(reply)
    except StopIteration as done:
        return True, done.value
    _waiting[key] = steps
    return False, request


def _in_process(
    model: ModelInterface, job: _Job, record: _Recorder[Any] | None, *args: Any
) -> Generator[Any, Any, tuple[Any, dict[int, Any], list[tuple[type[Warning], str]]]]:
    """Run a job in a replica's process, splitting calls that run out of memory.

    Returns:
        The job's result, the samples it kept and its warnings, which the caller's
        filters decide on.

    Yields:
        What the job does.
    """
    split = _split_on_oom(model)
    with (
        warnings.catch_warnings(record=True) as caught,
        # the recorder's files close with its stack
        record._stack if record else contextlib.nullcontext(),  # noqa: SLF001
    ):
        warnings.simplefilter("always")
        value = yield from job(split, record, *args)
        _warn_of_splits(split)
    _release_cache(model)  # the caller joins the results on the first replica's device
    samples = record.samples if record else {}
    warned = [(warning.category, str(warning.message)) for warning in caught]
    return value, samples, warned  # noqa: B901


# Runs a batch, yielding systems and their result as they finish
type _RunBatch[R] = Callable[
    [ModelInterface, SimState, list[int], Any], Iterable[tuple[list[int], R]]
]


def _run_batches[R](
    model: ModelInterface, record: _Recorder[Any] | None, run_batch: _RunBatch[R]
) -> Generator[tuple[int, list[int], R] | None, Any, None]:
    """Run the batches the caller hands out, each in reply to the last one's end.

    Yields:
        The batch index, systems and result of what finished, or None to get the first
        batch.
    """
    device = normalized_device(model.device)
    batch = yield None
    while batch is not None:
        index, (state, indices) = batch
        for finished, result in run_batch(
            model, to_device(state, device), indices, record
        ):
            done = index, finished, to_device(result, state.device)
            del result  # or the device holds it during the next batch
            batch = yield done


def map_batches[R](
    models: Sequence[ModelInterface],
    batches: Iterable[tuple[SimState, list[int]]],
    run_batch: _RunBatch[R],
    record: _Recorder[Any] | None,
    progress: Callable[[int], object] | None,
    on_result: Callable[[R], object] | None = None,
) -> list[tuple[list[int], R]]:
    """Run each batch once, returning systems and results in batch order.

    The results are where the batches come from. ``progress`` counts systems as they
    finish, and ``on_result`` gets their result.
    """
    pending = enumerate(batches)  # slices each batch as it is handed out
    results: dict[int, list[tuple[list[int], R]]] = {}
    n_running: dict[int, int] = {}  # systems of each batch

    def next_batch(done: tuple[int, list[int], R] | None) -> tuple[Any, ...] | None:
        if done is not None:
            index, indices, result = done
            results[index].append((indices, result))
            if progress:
                progress(len(indices))
            if on_result:
                on_result(result)
            n_running[index] -= len(indices)
            if n_running[index]:
                return None  # the rest of the batch goes on
        batch = next(pending, None)
        if batch is not None:
            index, (_state, indices) = batch
            results[index], n_running[index] = [], len(indices)
        return batch

    n_models = len(models)
    answers = [next_batch] * n_models
    _run_jobs(models, _run_batches, [(run_batch,)] * n_models, answers, record)
    return [done for index in range(len(results)) for done in results[index]]


def run_in_flight[T: SimState](
    models: Sequence[ModelInterface],
    replicas: Sequence[_InFlightBatches[T]],
    record: _Recorder[Any] | None,
    run: _Job,
    progress: Callable[[int], object] | None,
    on_result: Callable[[Any], object],
) -> list[Any]:
    """Optimize a batch on each model, which takes pending groups as its own retire.

    Returns:
        What each batch passed on whenever systems retired, which ``on_result`` got too
        and ``progress`` counts.
    """
    finished: list[Any] = []

    def admit(batches: _InFlightBatches[T], request: tuple[list[int], Any]) -> Any:
        kept, done = request
        if done:
            finished.append(done)
            if progress:
                progress(len(done.system_indices))
            on_result(done)
        return batches._admit_for(kept)  # noqa: SLF001

    args = [(_RunningBatch(batches),) for batches in replicas]
    answers = [functools.partial(admit, batches) for batches in replicas]
    _run_jobs(models, run, args, answers, record)
    return finished
