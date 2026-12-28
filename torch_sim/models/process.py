"""Run a model in a process of its own, so that several GPUs don't share one interpreter.

Models on several GPUs of one process would take turns holding its GIL, which
serializes the GPUs for a model with little GPU work per step. A ``ProcessModel``
keeps its model in a process that lives as long as the ``ProcessModel`` does. Given
one such replica per device, ``integrate``, ``optimize`` and ``static`` run whole
batches in their processes: the steps, the model calls and the recording of the
batch's systems. Only each batch's systems and its final state or properties pass
between processes::

    import functools

    import torch_sim as ts
    from torch_sim.models.lennard_jones import LennardJonesModel
    from torch_sim.models.process import ProcessModel

    if __name__ == "__main__":  # processes are spawned, which imports this script
        replicas = [
            ProcessModel(functools.partial(LennardJonesModel, device=f"cuda:{idx}"))
            for idx in range(4)
        ]
        final = ts.integrate(state, replicas, ...)

What runs there has to pickle, so custom integrators, optimizers, convergence functions
and recorded quantities must be module-level functions or classes, not lambdas or local
functions. Called directly, a ``ProcessModel`` evaluates its model in its process,
copying its inputs and outputs through the CPU, and its outputs carry no autograd graph.
"""

import functools
import io
import multiprocessing
import os
import pickle  # noqa: S403 (between our own processes)
import signal
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing.synchronize import Event
from types import MappingProxyType
from typing import Any

import torch

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState, to_device


# What runners read from a model besides its outputs
_SETTINGS = (
    "device",
    "dtype",
    "compute_forces",
    "compute_stress",
    "conserves_momentum",
    "memory_scales_with",
    "requires_fixed_batch",
)

# In a model's process, its model and the event that stops its caller's run
_model: ModelInterface | None = None
_stop: Event | None = None
_CLOSED = "The model's process was closed"


class _Stopped(RuntimeError):  # noqa: N818
    """Raised in a run that another replica's failure or ``close`` stopped."""


def _check_stop() -> None:
    """Stop the run in a model's process once its caller says so (a no-op elsewhere)."""
    if _stop is not None and _stop.is_set():
        raise _Stopped(_CLOSED)


class _HostPickler(pickle.Pickler):
    """Pickles every tensor from the CPU and without the rest of its storage.

    A tensor on a GPU would unpickle on that GPU, and a view, such as one system's
    part of a batch, would pickle the whole batch.
    """

    def reducer_override(self, obj: Any) -> Any:
        # a parameter pickles its data, which comes here as a tensor
        if isinstance(obj, torch.Tensor) and not isinstance(obj, torch.nn.Parameter):
            return obj.to("cpu", copy=True).__reduce_ex__(pickle.HIGHEST_PROTOCOL)
        if isinstance(obj, MappingProxyType):  # a recording's metadata
            return dict, (dict(obj),)
        return NotImplemented


def _dumps(message: Any) -> bytes:
    buffer = io.BytesIO()
    try:
        _HostPickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(message)
    except (pickle.PicklingError, TypeError, AttributeError) as error:
        error.add_note(
            "Everything a model's process runs has to pickle: pass module-level "
            "functions or classes, not lambdas or local functions"
        )
        raise
    return buffer.getvalue()


def _result_of(reply: Future[bytes]) -> Any:
    """What a submitted job returned, with its tensors on the CPU, once it is done."""
    return pickle.loads(reply.result())  # noqa: S301 (from our own process)


def _start_process(stop: Event) -> None:
    global _stop  # noqa: PLW0603
    _stop = stop
    # Ctrl-C reaches every process of the terminal's group: the caller stops the job
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # a killed caller can't end the process, which would hold its device
    threading.Thread(target=_exit_with_caller, daemon=True).start()


def _exit_with_caller() -> None:
    if caller := multiprocessing.parent_process():
        caller.join()
        os._exit(1)


def _work(request: bytes) -> bytes:
    """Run ``job(model, *args)`` in the caller's grad, inference and autocast modes."""
    try:
        job, args, (grad, inference, autocast) = pickle.loads(request)  # noqa: S301
        with (
            torch.inference_mode(inference),
            torch.set_grad_enabled(grad),
            torch.autocast(**autocast),
        ):
            return _dumps(job(_model, *args))
    except Exception as error:
        try:
            pickle.loads(pickle.dumps(error))  # noqa: S301 (it unpickles in the caller)
        except Exception:  # noqa: BLE001 (its type or arguments don't, as of some libraries)
            raise RuntimeError(f"{type(error).__name__}: {error}") from error
        raise


def _build(
    _: None, make_model: Callable[[], ModelInterface], n_threads: int
) -> dict[str, Any]:
    """Build the process's model and return its settings."""
    global _model  # noqa: PLW0603
    model = make_model()
    torch.set_num_threads(n_threads)  # after imports, which may set their own
    if model.md_biases or getattr(model, "retain_graph", False):
        raise ValueError(
            "A model with MD biases or a retained graph can't run in a process of its "
            "own, as its outputs carry no graph and its biases no state"
        )
    if torch.device(model.device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(model.device)  # for what allocates on plain "cuda"
    _model = model
    return {name: getattr(model, name) for name in _SETTINGS}


def _forward(
    model: ModelInterface, state: SimState, kwargs: dict[str, Any]
) -> dict[str, torch.Tensor]:
    device = torch.device(model.device)
    return model(state.to(device), **to_device(kwargs, device))


class ProcessModel(ModelInterface):
    """A model that runs in a spawned process of its own until ``close`` or exit.

    The process starts at once, and the first use of the model waits until it has
    built its model, so replicas created in a row start in parallel.

    Args:
        make_model: Builds the model in the new process. It must pickle, so use a
            module-level function or a ``functools.partial`` of a model class.
    """

    def __init__(self, make_model: Callable[[], ModelInterface]) -> None:
        """Spawn the process and have it build the model."""
        super().__init__()
        context = multiprocessing.get_context("spawn")
        self._stop = context.Event()  # stops a run at its next batch or step
        self._pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=context,
            initializer=_start_process,
            initargs=(self._stop,),
        )
        self._built = self._submit(_build, (make_model, torch.get_num_threads()))

    def close(self) -> None:
        """End the model's process, once a run in another thread has stopped.

        That run stops at its next batch or step and raises. Later calls raise too.
        """
        self._stop.set()
        self._pool.shutdown()

    @functools.cached_property
    def _settings(self) -> dict[str, Any]:
        try:
            return _result_of(self._built)
        except Exception as error:
            # also since torch.nn.Module hides an AttributeError raised in a property
            raise RuntimeError(f"Building the model raised {error!r}") from error

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Evaluate the model in its process, returning outputs on the state's device."""
        return to_device(self._run_job(_forward, (state, kwargs)), state.device)

    def _submit(self, job: Callable[..., Any], args: tuple[Any, ...]) -> Future[bytes]:
        """Queue ``job(model, *args)``, which must pickle, in the model's process."""
        device_type = "cpu" if job is _build else torch.device(self.device).type
        autocast = {
            "device_type": device_type,
            "dtype": torch.get_autocast_dtype(device_type),
            "enabled": torch.is_autocast_enabled(device_type),
        }
        modes = torch.is_grad_enabled(), torch.is_inference_mode_enabled(), autocast
        work = _dumps((job, args, modes))
        try:
            return self._pool.submit(_work, work)
        except RuntimeError as error:
            if self._stop.is_set():  # maybe between two jobs of a run
                raise _Stopped(_CLOSED) from error
            raise

    def _run_job(self, job: Callable[..., Any], args: tuple[Any, ...]) -> Any:
        """The result of ``job(model, *args)``, run in the model's process."""
        return _result_of(self._submit(job, args))


for _name in _SETTINGS:  # those of the model in its process
    setattr(ProcessModel, _name, property(lambda self, name=_name: self._settings[name]))


def _run_on_each[R](
    models: Sequence[ModelInterface], job: Callable[..., R], *args: Any
) -> list[R]:
    """``job(model, *args)`` of every model, at once for those in processes of their own.

    The job runs where its model does.
    """
    replies = [
        model._submit(job, args)  # noqa: SLF001
        if isinstance(model, ProcessModel)
        else job(model, *args)
        for model in models
    ]
    return [
        _result_of(reply) if isinstance(reply, Future) else reply for reply in replies
    ]
