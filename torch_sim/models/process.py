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

import contextlib
import io
import multiprocessing
import multiprocessing.connection
import multiprocessing.synchronize
import operator
import os
import pickle  # noqa: S403 (between our own processes)
import signal
import threading
import traceback
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten  # noqa: PLC2701

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


def to_device(value: Any, device: torch.device) -> Any:
    """Move the states and tensors in dicts, lists and tuples to ``device``.

    Containers that hold nothing to move stay the same objects, as a callback may share
    them with the caller.
    """
    if isinstance(value, SimState | torch.Tensor):
        return value if value.device == device else value.to(device)
    children, spec = tree_flatten(value, is_leaf=lambda node: node is not value)
    if len(children) == 1 and children[0] is value:  # not a container
        return value
    moved = [to_device(child, device) for child in children]
    if all(map(operator.is_, moved, children)):
        return value
    return tree_unflatten(moved, spec)


def _modes(device: torch.device) -> tuple[bool, bool, bool, torch.dtype]:
    """The caller's grad, inference and autocast modes, which the model runs in."""
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type),
    )


class _HostPickler(pickle.Pickler):
    """Pickles every tensor from the CPU and without the rest of its storage.

    A tensor on a GPU would unpickle on that GPU, and a view, such as one system's
    part of a batch, would pickle the whole batch.
    """

    def reducer_override(self, obj: Any) -> Any:
        # a parameter pickles its data, which comes here as a tensor
        if isinstance(obj, torch.Tensor) and not isinstance(obj, torch.nn.Parameter):
            if obj.device.type != "cpu":
                return obj.cpu().__reduce_ex__(pickle.HIGHEST_PROTOCOL)
            if (
                obj.layout == torch.strided
                and obj.untyped_storage().nbytes() > obj.nbytes
            ):
                return obj.clone().__reduce_ex__(pickle.HIGHEST_PROTOCOL)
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


def _send(conn: Connection, message: Any) -> None:
    conn.send_bytes(_dumps(message))


def _receive(conn: Connection) -> Any:
    return pickle.loads(conn.recv_bytes())  # noqa: S301 (from our own process)


def _error_reply(error: BaseException) -> tuple[str, BaseException]:
    """The error to raise in the caller, with the model process's traceback as a note.

    It holds no frames, so a failed call's tensors can be freed before it is sent.
    """
    error.add_note(
        "Raised in the model's process:\n" + "".join(traceback.format_exception(error))
    )
    error.__context__ = error.__cause__ = None  # neither pickles
    error = error.with_traceback(None)
    try:
        pickle.loads(pickle.dumps(error))  # noqa: S301 (it unpickles in the caller)
    except Exception:  # noqa: BLE001 (an error whose type or arguments don't pickle)
        error = RuntimeError(f"{type(error).__name__}: {error}\n{error.__notes__[-1]}")
    return "error", error


def _build(make_model: Callable[[], ModelInterface]) -> ModelInterface:
    """The model, if it can run in a process of its own."""
    model = make_model()
    if not isinstance(model, ModelInterface):
        raise TypeError(f"make_model returned a {type(model).__name__}")
    if model.md_biases or getattr(model, "retain_graph", False):
        raise ValueError(
            "A model with MD biases or a retained graph can't run in a process of its "
            "own, as its outputs carry no graph and its biases no state"
        )
    return model


def _settings(model: ModelInterface) -> dict[str, Any]:
    """What runners read from a model besides its outputs."""
    return {
        "device": torch.device(model.device),
        "dtype": model.dtype,
        "compute_forces": model.compute_forces,
        "compute_stress": model.compute_stress,
        "memory_scales_with": model.memory_scales_with,
        "requires_fixed_batch": model.requires_fixed_batch,
        "conserves_momentum": model.conserves_momentum,
        "name": type(model).__name__,
    }


# In a model's process, the pipe to its caller and the event that stops its job
_caller: Connection | None = None
_stop: multiprocessing.synchronize.Event | None = None


class _Stopped(Exception):  # noqa: N818
    """Raised in a job that its caller stopped."""


def ask(name: str, *args: Any) -> Any:
    """Have the caller answer a request of a job in a model's process."""
    if _caller is None:
        raise RuntimeError("Only a job in a model's process can ask its caller")
    _send(_caller, ("ask", name, args))
    kind, payload = _receive(_caller)
    if kind == "error":
        raise payload
    return payload


def check_stop() -> None:
    """Stop the job of a model's process once its caller says so (a no-op elsewhere)."""
    if _stop is not None and _stop.is_set():
        raise _Stopped


def _execute(model: ModelInterface, message: tuple) -> tuple[str, Any]:
    """Run ``job(model, *args)`` in the caller's modes, on the model's GPU if any."""
    device = torch.device(model.device)
    job, args, (grad, inference, autocast, autocast_dtype) = message
    with (
        torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext(),
        torch.inference_mode(inference),
        torch.set_grad_enabled(grad),
        torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast),
    ):
        return "done", job(model, *args)


def _forward(
    model: ModelInterface, state: SimState, kwargs: dict[str, Any]
) -> dict[str, torch.Tensor]:
    device = torch.device(model.device)
    return model(state.to(device), **to_device(kwargs, device))


def _exit_with_caller() -> None:
    """End this process once its caller has exited, even in the middle of a job."""
    caller = multiprocessing.parent_process()
    if caller is not None:
        multiprocessing.connection.wait([caller.sentinel])
        os._exit(1)


def _serve(
    conn: Connection,
    make_model: Callable[[], ModelInterface],
    n_threads: int,
    stop: multiprocessing.synchronize.Event,
) -> None:
    """Build the model, then answer each request until the caller ends the process."""
    from torch_sim.autobatching import _is_oom

    global _caller, _stop  # one of each per process
    _caller, _stop = conn, stop
    # Ctrl-C reaches every process of the terminal's group: the caller stops the job
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # a killed caller can't end the process, which would hold its device until a job ends
    threading.Thread(target=_exit_with_caller, daemon=True).start()
    torch.set_num_threads(n_threads)
    try:
        model = _build(make_model)
    except BaseException as error:  # noqa: BLE001 (reported to the caller)
        _send(conn, _error_reply(error))
        return
    _send(conn, ("ready", _settings(model)))
    device = torch.device(model.device)
    while True:
        try:
            request = conn.recv_bytes()
        except EOFError:  # the caller exited
            return
        try:
            message = pickle.loads(request)  # noqa: S301 (from our own process)
            if message is None:
                return
            data = _dumps(_execute(model, message))
        except Exception as error:  # noqa: BLE001 (reported to the caller)
            data = _dumps(_error_reply(error))
            if _is_oom(error) and device.type == "cuda":
                # free the failed call's memory before the caller splits it
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
        conn.send_bytes(data)


def _setting(name: str) -> Any:
    """A read-only property for one of the settings a model's process reports."""
    return property(lambda self: self._built()[name])


def _shut_down(conn: Connection, process: multiprocessing.process.BaseProcess) -> None:
    with contextlib.suppress(OSError):
        _send(conn, None)
    process.join(timeout=10)
    if process.is_alive():
        process.terminate()
        process.join()
    conn.close()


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
        self._conn, child = context.Pipe()
        self._stop = context.Event()  # stops a job at its next batch or step
        self._process = context.Process(
            target=_serve,
            args=(child, make_model, torch.get_num_threads(), self._stop),
            daemon=True,
            name="torch_sim_model",
        )
        self._process.start()
        child.close()
        self._lock = threading.Lock()
        self._settings: dict[str, Any] | None = None
        self._broken: str | None = None
        self._finalizer = weakref.finalize(self, _shut_down, self._conn, self._process)

    def __reduce__(self) -> Any:  # noqa: D105
        raise TypeError("A ProcessModel can't be copied or pickled: it owns a process")

    def close(self) -> None:
        """End the model's process, once a call in another thread has stopped.

        That call stops at its next batch or step and raises. Later calls raise too.
        """
        if self._broken is None:
            self._broken = "it was closed"
            self._stop.set()
        with self._lock:  # the call's reply is read before the process is told to end
            self._finalizer()

    def _exchange(
        self,
        message: Any,
        answers: Mapping[str, Callable[..., Any]] | None = None,
        stop: threading.Event | None = None,
    ) -> Any:
        """Send a request, or none to read the settings, and wait for the reply.

        Meanwhile answer what the job asks, and stop it once ``stop`` is set.
        """
        if self._broken is not None:
            raise RuntimeError(f"The model's process can't be used: {self._broken}")
        # before the exchange, so that a setting that doesn't pickle leaves it usable
        data = None if message is None else _dumps(message)
        try:
            if data is not None:
                self._conn.send_bytes(data)
            kind, payload, failure = self._answer_until_done(answers or {}, stop)
        except (EOFError, OSError) as error:
            self._broken = "it exited"
            self._finalizer()
            raise RuntimeError(
                f"The model's process exited with code {self._process.exitcode}"
            ) from error
        except BaseException as error:
            # A reply still on its way would answer the next request. A job stops at
            # its next step, so that the process can exit soon.
            self._stop.set()
            self._broken = f"a call was interrupted by {error!r}"
            self._finalizer()
            raise
        if failure is not None:
            raise failure
        if kind == "error" and self._broken == "it was closed":
            raise RuntimeError("The model's process was closed during the call")
        if kind == "error":
            raise payload[0]
        return payload[0]

    def _answer_until_done(
        self, answers: Mapping[str, Callable[..., Any]], stop: threading.Event | None
    ) -> tuple[str, list, BaseException | None]:
        """Answer a job's requests until the process replies to the caller's.

        Returns:
            The reply's kind and payload, and the first error an answer raised. The
            job then raised too.
        """
        failure = None
        while True:
            while stop is not None and not (stop.is_set() or self._conn.poll(0.05)):
                pass
            # before every answer, as requests may keep coming, an optimizer's at
            # every swap
            if stop is not None and stop.is_set():
                self._stop.set()
            kind, *payload = _receive(self._conn)
            if kind != "ask":
                return kind, payload, failure
            name, args = payload
            try:
                data = _dumps(("answer", answers[name](*args)))
            except BaseException as error:  # noqa: BLE001 (raised by the caller)
                failure = failure or error
                data = _dumps(("error", RuntimeError(f"The caller raised {error!r}")))
            self._conn.send_bytes(data)

    def _built(self) -> dict[str, Any]:
        """The model's settings, once its process has built it."""
        if self._settings is None:
            with self._lock:
                if self._settings is None:
                    try:
                        self._settings = self._exchange(None)
                    except BaseException as error:
                        self._broken = f"building the model raised {error!r}"
                        self._finalizer()
                        raise
        return self._settings

    # those of the model in its process
    device = _setting("device")
    dtype = _setting("dtype")
    compute_forces = _setting("compute_forces")
    compute_stress = _setting("compute_stress")
    memory_scales_with = _setting("memory_scales_with")
    requires_fixed_batch = _setting("requires_fixed_batch")
    conserves_momentum = _setting("conserves_momentum")

    def __repr__(self) -> str:
        """The model's name and device, once its process reported them."""
        if self._settings is None:
            return "ProcessModel(starting)"
        return f"ProcessModel({self._settings['name']} on {self._settings['device']})"

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Evaluate the model in its process, returning outputs on the state's device."""
        return to_device(self.run_job(_forward, (state, kwargs)), state.device)

    def run_job(
        self,
        job: Callable[..., Any],
        args: tuple,
        answers: Mapping[str, Callable[..., Any]] | None = None,
        stop: threading.Event | None = None,
        modes: tuple[bool, bool, bool, torch.dtype] | None = None,
    ) -> Any:
        """Run ``job(model, *args)`` in the model's process, in the caller's modes.

        Everything it is given has to pickle. The job's ``ask`` requests go to
        ``answers``, and its next ``check_stop`` raises once ``stop`` is set, as this
        call then does. ``modes`` are the grad, inference and autocast modes of a
        caller in another thread, by default those of this one.

        Returns:
            The job's result, with its tensors on the CPU.
        """
        device = self.device  # waits for the process to report that its model is built
        message = (job, args, modes or _modes(device))
        with self._lock:
            self._stop.clear()
            return self._exchange(message, answers, stop)


def run_on_each[R](
    models: Sequence[ModelInterface], job: Callable[..., R], *args: Any
) -> list[R]:
    """``job(model, *args)`` of every model, at once for those in processes of their own.

    The job runs where its model does.
    """
    processes = [model for model in models if isinstance(model, ProcessModel)]
    if not processes:
        return [job(model, *args) for model in models]
    # threads don't inherit the caller's grad, inference and autocast modes
    modes = [_modes(model.device) for model in processes]
    with ThreadPoolExecutor(len(processes)) as pool:
        futures = [
            pool.submit(model.run_job, job, args, modes=mode)
            for model, mode in zip(processes, modes, strict=True)
        ]
        return [future.result() for future in futures]
