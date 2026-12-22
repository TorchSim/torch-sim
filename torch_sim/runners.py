"""High level runners: molecular dynamics, optimization and static calculations."""

import contextlib
import functools
import inspect
import logging
import sys
import typing
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from tqdm import tqdm

import torch_sim as ts
from torch_sim import _multi_device
from torch_sim.autobatching import (
    Batching,
    BatchPlan,
    _FixedBatches,
    _forget_split,
    _InFlightBatches,
    _require_reorderable_model,
    _sorted_by_index,
    _split_on_oom,
    _warn_of_splits,
)
from torch_sim.integrators import INTEGRATOR_REGISTRY, Integrator
from torch_sim.integrators.bxd import BoxedMDState, _check_bxd, bxd_langevin_step
from torch_sim.integrators.md import MDState, _check_stress, _update_from_model
from torch_sim.integrators.npt import (
    NPTCRescaleState,
    NPTLangevinState,
    NPTNoseHooverState,
    _check_langevin_cell,
    _check_system_shape,
    _check_targets,
    _npt_langevin_step,
    npt_langevin_step,
    npt_nose_hoover_step,
)
from torch_sim.integrators.nve import NVEState
from torch_sim.integrators.nvt import (
    NVTNoseHooverState,
    NVTVRescaleState,
    nvt_nose_hoover_step,
)
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.models.process import ProcessModel, check_stop
from torch_sim.optimizers import (
    OPTIM_REGISTRY,
    BFGSState,
    CellBFGSState,
    CellFireState,
    CellGradientDescentState,
    CellLBFGSState,
    CellOptimState,
    FireState,
    GradientDescentState,
    LBFGSState,
    Optimizer,
    OptimState,
)
from torch_sim.optimizers.cell_filters import (
    CellFilterArg,
    cell_filter_settings,
    check_filter_kwargs,
)
from torch_sim.optimizers.cell_filters import (
    _update_from_model as _update_optimizer_state,
)
from torch_sim.recording import Recording, every
from torch_sim.recording import quantities as qty
from torch_sim.recording._writer import _Recorder, _splitter
from torch_sim.state import (
    _CANONICAL_MODEL_KEYS,
    DEFERRED,
    SimState,
    _atom_indices,
    _snapshot_predictions,
    concatenate_states,
    detach_state_graph,
)
from torch_sim.typing import ModelLike, ScopeAnnotation, StateLike, scope_from_annotation
from torch_sim.units import UnitSystem, unit_factor_from_annotation


logger = logging.getLogger(__name__)


type _Batching = Literal["auto"] | Batching | BatchPlan | None


def _resolve_batching(batching: _Batching, replicas: int) -> Batching | BatchPlan | None:
    if batching == "auto":
        return Batching() if replicas > 1 else None
    if batching is None:
        if replicas > 1:
            raise ValueError("Several model replicas need batching")
        return None
    if not isinstance(batching, Batching | BatchPlan):
        raise TypeError("Expected batching='auto', None, Batching or BatchPlan")
    return batching


def _join[T: SimState](states: list[T], device: torch.device | str) -> T:
    """The final states of a run as one state on ``device``.

    A run in batches keeps them on the CPU, so the device only has to fit the whole.
    """
    joined = states[0] if len(states) == 1 else concatenate_states(states)
    return _multi_device.to_device(joined, _multi_device.normalized_device(device))


def _configure_batches_iterator(
    state: SimState,
    models: list[ModelInterface],
    batching: Batching | BatchPlan | None,
) -> _FixedBatches[SimState] | list[tuple[SimState, list[int]]]:
    """Bind the plan to this run without caching states or cursors on the policy."""
    if batching is None:
        return [(state, [])]
    _require_reorderable_model(models[0])
    if isinstance(batching, BatchPlan):
        return _FixedBatches(state, batching, model=models[0])
    return _FixedBatches(state, *batching._plan(state, models))  # noqa: SLF001


# State types each registered optimizer's init returns, without and with a cell filter
_OPTIM_STATE_TYPES: dict[Optimizer, tuple[type[OptimState], type[CellOptimState]]] = {
    Optimizer.gradient_descent: (GradientDescentState, CellGradientDescentState),
    Optimizer.fire: (FireState, CellFireState),
    Optimizer.lbfgs: (LBFGSState, CellLBFGSState),
    Optimizer.bfgs: (BFGSState, CellBFGSState),
}


def _resumes_optimizer_state(
    state: SimState, optimizer: Optimizer, optimizer_kwargs: dict[str, Any]
) -> bool:
    """Whether ``optimize`` continues from ``state`` instead of initializing it.

    A state of this optimizer resumes with the settings it stores, so chunked runs keep
    their velocities and Hessians. Settings given along with it raise instead of being
    matched against the stored ones. Any other state, plain or another optimizer's,
    is initialized with ``optimizer_kwargs``.

    Raises:
        ValueError: If ``state`` is this optimizer's state and settings are given
    """
    if type(state) not in _OPTIM_STATE_TYPES[optimizer]:
        return False
    if optimizer_kwargs:
        raise ValueError(
            f"A {type(state).__name__} resumes with the settings it stores, so "
            f"{sorted(optimizer_kwargs)} can't be applied to it. Pass no optimizer "
            "settings to resume it, or SimState.from_state(state) to initialize it "
            "with new ones"
        )
    return True


def _check_optimizer_kwargs(
    optimizer: Optimizer | tuple[Callable[..., Any], Callable[..., Any]],
    init_fn: Callable[..., Any],
    kwargs: dict[str, Any],
) -> None:
    """Raise for settings the optimizer's init doesn't take, before any file opens."""
    params = inspect.signature(init_fn).parameters
    unknown = kwargs.keys() - params.keys()
    if any(param.kind is param.VAR_KEYWORD for param in params.values()):
        if not isinstance(optimizer, Optimizer):
            return  # an init of your own may take anything
        # the built-in inits pass what they don't take to their cell filter
        check_filter_kwargs(kwargs.get("cell_filter"), dict.fromkeys(unknown))
        unknown -= inspect.signature(cell_filter_settings).parameters.keys()
    if unknown:
        name = getattr(init_fn, "__name__", init_fn)
        raise TypeError(
            f"Unexpected optimizer kwargs {sorted(unknown)}: {name} doesn't take them"
        )


def _unit_kwargs(func: Callable[..., Any]) -> dict[str, float]:
    """Map the unit-annotated kwargs of an integrator function to their unit factors.

    Reads ``TimeArg``/``InverseTimeArg``/``PressureArg``/``InversePressureArg``
    annotations as :func:`_annotations` resolves them.
    """
    return {
        name: factor
        for name, hint in _annotations(func).items()
        if (factor := unit_factor_from_annotation(hint)) is not None
    }


def _accepted(kwargs: dict[str, Any], func: Callable[..., Any]) -> dict[str, Any]:
    """The kwargs ``func`` takes, all of them if it takes ``**kwargs``."""
    params = inspect.signature(func).parameters
    if any(param.kind is param.VAR_KEYWORD for param in params.values()):
        return dict(kwargs)
    return {key: val for key, val in kwargs.items() if key in params}


def _resolve_integrator(
    integrator: Integrator | tuple[Callable[..., Any], Callable[..., Any]],
    state: SimState,
    model: ModelInterface,
    kwargs: dict[str, Any],
) -> tuple[Callable[..., Any], Callable[..., Any], dict[str, Any], dict[str, Any]]:
    """Look up ``ts.integrate``'s functions and split its kwargs between them.

    Checks for missing and unexpected kwargs before any model call. An integrator that
    continues a run refreshes model outputs and keeps the dynamic variables.
    """
    if isinstance(integrator, Integrator):
        init_func, step_func = INTEGRATOR_REGISTRY[integrator]
    elif (
        isinstance(integrator, tuple)
        and len(integrator) == 2
        and all(map(callable, integrator))
    ):
        init_func, step_func = integrator
    else:
        raise ValueError(
            f"integrator must be key from Integrator or a tuple of "
            f"(init_func, step_func), got {type(integrator)}"
        )
    replacements = {"dt": "timestep", "kT": "temperature", "state": "system"}
    if reserved := sorted(kwargs.keys() & replacements.keys()):
        raise TypeError(
            "Pass "
            + ", ".join(f"{key} to integrate as {replacements[key]}" for key in reserved)
        )
    init_kwargs, step_kwargs = _accepted(kwargs, init_func), _accepted(kwargs, step_func)
    if unknown := sorted(kwargs.keys() - init_kwargs.keys() - step_kwargs.keys()):
        init_name, step_name = (
            getattr(fn, "__name__", fn) for fn in (init_func, step_func)
        )
        raise TypeError(
            f"Unexpected integrator kwargs {unknown}: neither {init_name} nor "
            f"{step_name} takes them"
        )

    # a registered integrator continues a state of the type its init builds
    resume = False
    if isinstance(integrator, Integrator):
        state_cls = typing.get_type_hints(init_func)["return"]
        _check_stress(state_cls, model)
        resume = type(state) is state_cls
    if resume and init_kwargs:
        raise ValueError(
            f"A {type(state).__name__} continues its run with the init settings it "
            f"stores, so {sorted(init_kwargs)} can't be applied to it. Write a stored "
            "setting where the state keeps it, in internal units (e.g. state.tau_p or "
            "state.chain.tau.fill_(0.5 * ts.units.MetalUnits.time)), or pass "
            "SimState.from_state(state) to start a new run."
        )
    _check_required_kwargs(step_func, step_kwargs)
    # BXDE refreshes its own state to check the floor even on a zero-step run.
    if resume and integrator != Integrator.bxd_langevin:
        if isinstance(state, NPTLangevinState):
            _check_langevin_cell(state)
        return _update_from_model, step_func, {"initial": True}, step_kwargs
    _check_required_kwargs(init_func, init_kwargs)
    return init_func, step_func, init_kwargs, step_kwargs


def _integrator_batch_kwargs(
    func: Callable[..., Any],
    kwargs: dict[str, Any],
    state: SimState,
    *,
    batching: bool,
) -> "_BatchKwargs":
    """Convert to internal units and check shapes before opening any files."""
    scopes = _kwarg_scopes(func)
    for name, factor in _unit_kwargs(func).items():
        if (value := kwargs.get(name)) is not None:
            tensor = torch.as_tensor(value, dtype=state.dtype, device=state.device)
            if (scope := scopes.get(name)) and scope.scope == "per-system":
                _check_system_shape(name, tensor, state.n_systems, scope.value_ndim)
            kwargs[name] = tensor * factor
    return _prepare_batch_kwargs(kwargs, scopes, state, batching=batching)


def _check_required_kwargs(func: Callable[..., Any], kwargs: dict[str, Any]) -> None:
    """Raise if ``func`` requires a kwarg that neither integrate nor the caller passes.

    Runs before any model call or trajectory write, so a call missing e.g.
    ``external_pressure`` fails before it touches the trajectory files.
    """
    params = inspect.signature(func).parameters.values()
    missing = sorted(
        param.name
        for param in params
        if param.kind in {param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD}
        and param.default is param.empty
        and param.name not in {"state", "model", "dt", "kT", *kwargs}
    )
    if missing:
        name = getattr(func, "__name__", func)
        raise TypeError(f"{name} requires {missing}, pass them to integrate")


def _kwarg_scopes(func: Callable[..., Any]) -> dict[str, ScopeAnnotation]:
    """Map the kwargs of an init or step that take per-system or per-group values.

    Reads ``PerSystemArg``/``PerGroupArg`` annotations as :func:`_annotations`
    resolves them.
    """
    return {
        name: scope
        for name, hint in _annotations(func).items()
        if (scope := scope_from_annotation(hint)) is not None
    }


def _annotations(func: Callable[..., Any]) -> dict[str, object]:
    """The parameter annotations of a function that can be resolved.

    Looks through ``functools.partial`` and decorators. String annotations
    (``from __future__ import annotations``) are evaluated in the function's globals;
    names imported only under ``TYPE_CHECKING`` can't carry metadata and are skipped,
    quoted or not (lazy annotations on Python 3.14+).
    """
    func_globals = getattr(inspect.unwrap(getattr(func, "func", func)), "__globals__", {})
    if sys.version_info >= (3, 14):
        import annotationlib

        sig = inspect.signature(func, annotation_format=annotationlib.Format.FORWARDREF)
    else:
        sig = inspect.signature(func)
    hints: dict[str, object] = {}
    for name, param in sig.parameters.items():
        hint = param.annotation
        if isinstance(hint, str):
            try:
                hint = eval(hint, func_globals)  # noqa: S307
            except (NameError, AttributeError):
                continue
        hints[name] = hint
    return hints


def _determine_initial_step_for_integrate[State: SimState](
    record: _Recorder[State] | None,
) -> int:
    """First step of an integration: 1, or one past the steps already on file."""
    last_steps = set(record.steps_at_open) if record else set()
    if None in last_steps and len(last_steps) > 1:
        raise ValueError(
            "Some trajectory files are empty and others are not, so the systems "
            "can't resume from one step"
        )
    if len(last_steps) > 1:
        raise ValueError(
            f"Trajectory files have different last steps: {last_steps}. "
            "Cannot resume integration from inconsistent states. "
            "You can truncate the trajectories to the same step using:\n\n"
            "    trajectory.truncate_to_step(min(trajectory.last_written_steps))\n\n"
            "before calling integrate again."
        )
    last_step = next(iter(last_steps), None) or 0
    if record and last_step:
        if record.plan.stateful:
            raise ValueError(
                "Stateful quantities can't resume: their sums from the earlier run "
                "are not on file"
            )
        logger.info(
            "Detected existing trajectory with last step %s. Resuming integration "
            "from step %s.",
            last_step,
            last_step + 1,
        )
    return last_step + 1


def _normalize_temperature_tensor(
    temperature: float | list | torch.Tensor, n_steps: int, initial_state: SimState
) -> torch.Tensor:
    """Validate a schedule, keeping shared steps and systems as singleton axes."""
    temps = torch.atleast_1d(
        torch.as_tensor(
            temperature, dtype=initial_state.dtype, device=initial_state.device
        )
    )
    if temps.ndim > 2:
        raise ValueError(f"Temperature tensor must be 1D or 2D, got shape {temps.shape}.")
    if temps.numel() == 0:
        raise ValueError(
            "Temperature must not be empty: the state is initialized at a "
            "temperature even when n_steps=0."
        )

    if temps.numel() == 1:
        return temps.reshape(1)

    if temps.ndim == 2:
        if temps.shape[0] != n_steps:
            raise ValueError("Temperature's first dimension must be n_steps.")
        if temps.shape[1] not in {1, initial_state.n_systems}:
            raise ValueError("Temperature's second dimension must be 1 or n_systems.")
        return temps

    if temps.shape[0] == initial_state.n_systems == n_steps:
        msg = (
            "n_systems is equal to n_steps. Interpreting temperature array of length "
            "n_systems as temperatures for each system, broadcasted over steps."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    if temps.shape[0] == initial_state.n_systems:
        # Interpret as single-step multi-system temperatures → broadcast over steps
        return temps.unsqueeze(0)

    if temps.shape[0] == n_steps:
        return temps

    raise ValueError(
        f"Temperature length ({temps.shape[0]}) must be either:\n"
        f" - n_steps ({n_steps}), or\n"
        f" - n_systems ({initial_state.n_systems}), or\n"
        f" - 1 (scalar),\n"
        f"but got {temps.shape[0]}."
    )


def _write_initial_state[State: SimState](
    record: _Recorder[State] | None, state: State
) -> None:
    """Record step zero after the integration resume check verified all files agree."""
    if record and (not record.steps_at_open or record.steps_at_open[0] is None):
        record(state, 0)


@dataclass(frozen=True, kw_only=True)
class _IntegrateBatch[T: SimState]:
    """Integrate one batch with its own settings and recorder.

    It pickles, so that a replica in a process of its own can run it there.
    """

    init_func: Callable[..., T]
    step_func: Callable[..., T]
    init_keys: tuple[str, ...]
    step_keys: tuple[str, ...]
    thermal_energies: torch.Tensor  # kT of each step, and of each system if given
    dt: torch.Tensor  # on the device the settings come from
    init_for_batch: "_BatchKwargs"
    step_for_batch: "_BatchKwargs"
    n_steps: int
    initial_step: int
    batching: bool
    multiple_batches: bool
    stop_when: Callable[[T], bool] | None
    pbar: dict[str, Any] | None  # options of a bar for each batch, if any

    def __call__(
        self,
        model: ModelInterface,
        batch_state: SimState,
        system_indices: list[int],
        record: _Recorder[T] | None,
    ) -> T:
        """The batch's final state."""
        _forget_split(model)  # this batch calls the model on other systems
        device, n_steps, kTs = batch_state.device, self.n_steps, self.thermal_energies
        batch_kT = kTs
        if system_indices and kTs.ndim == 2 and kTs.shape[1] > 1:
            batch_kT = kTs[:, system_indices]
        # Broadcast only after slicing and transferring the compact schedule.
        systems = (batch_state.n_systems,) if batch_kT.ndim == 2 else ()
        batch_kT = batch_kT.to(device).expand(max(n_steps, 1), *systems)
        dt = self.dt
        batch_dt = dt[system_indices] if system_indices and dt.numel() > 1 else dt
        inputs = {"dt": batch_dt.to(device), "kT": batch_kT[0]}
        batch_init_kwargs = self.init_for_batch(system_indices)
        batch_step_kwargs = self.step_for_batch(system_indices)
        batch_init_kwargs = _multi_device.to_device(batch_init_kwargs, device)
        batch_step_kwargs = _multi_device.to_device(batch_step_kwargs, device)
        state = self.init_func(
            state=batch_state,
            model=model,
            **{key: inputs[key] for key in self.init_keys},
            **batch_init_kwargs,
        )
        if record and self.batching:
            record.select(system_indices)
        _write_initial_state(record, state)
        stop_when, initial_step = self.stop_when, self.initial_step
        budget = 0 if stop_when is not None and stop_when(state) else n_steps
        steps = range(initial_step, initial_step + budget)
        if self.pbar is not None:
            desc = f"Batch systems {system_indices}" if system_indices else "Integrate"
            steps = tqdm(steps, **{"desc": desc, "leave": False, **self.pbar})
        for step in steps:
            check_stop()
            inputs["kT"] = batch_kT[step - initial_step]
            state = self.step_func(
                state=state,
                model=model,
                **{key: inputs[key] for key in self.step_keys},
                **batch_step_kwargs,
            )
            stop = stop_when is not None and stop_when(state)
            if record:
                record(state, step, final=stop or step == initial_step + n_steps - 1)
            if stop:
                break
        if self.multiple_batches:
            _snapshot_predictions(state)
            if not getattr(model, "retain_graph", False):
                detach_state_graph(state)  # or it keeps the batch's memory
        return state


def _progress_bar(
    stack: contextlib.ExitStack,
    pbar: bool | dict[str, Any],  # noqa: FBT001
    *,
    total: int,
    desc: str,
) -> Callable[[int], None] | None:
    """Advance a progress bar over all systems by a number of finished ones.

    The runners' ``pbar`` argument configures it.
    """
    if not pbar:
        return None
    pbar_kwargs = pbar if isinstance(pbar, dict) else {}
    bar = stack.enter_context(
        tqdm(total=total, **{"desc": desc, "disable": None, **pbar_kwargs})
    )
    return functools.partial(_advance, bar)


def _advance(bar: tqdm, n_systems: int) -> None:
    """Count finished systems, which several workers may do at once."""
    with bar.get_lock():
        bar.update(n_systems)


# One overload per state class, so that recordings, stop_when and the result are typed
# by the integrator's own state. nvt_langevin and integrators chosen at runtime get
# MDState.
@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.nve],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVEState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NVEState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NVEState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.nvt_vrescale],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVTVRescaleState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NVTVRescaleState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NVTVRescaleState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.nvt_nose_hoover],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVTNoseHooverState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NVTNoseHooverState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NVTNoseHooverState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.bxd_langevin],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[BoxedMDState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[BoxedMDState], bool] | None = None,
    **integrator_kwargs: Any,
) -> BoxedMDState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.npt_langevin],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTLangevinState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NPTLangevinState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NPTLangevinState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.npt_nose_hoover],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTNoseHooverState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NPTNoseHooverState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NPTNoseHooverState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[
        Integrator.npt_crescale_isotropic, Integrator.npt_crescale_triclinic
    ],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTCRescaleState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[NPTCRescaleState], bool] | None = None,
    **integrator_kwargs: Any,
) -> NPTCRescaleState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Integrator,
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[MDState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[MDState], bool] | None = None,
    **integrator_kwargs: Any,
) -> MDState: ...


@typing.overload
def integrate[T: SimState](
    system: StateLike,
    model: ModelLike,
    *,
    integrator: tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[T] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[T], bool] | None = None,
    **integrator_kwargs: Any,
) -> T: ...


def integrate[T: SimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Integrator | tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[T] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[T], bool] | None = None,
    **integrator_kwargs: Any,
) -> T:
    """Simulate a system using a model and integrator.

    Each kwarg goes to the integrator function that takes it, the init (e.g. ``tau_p``,
    ``chain_length``) or the step (e.g. ``external_pressure``, ``gamma``), and a kwarg
    neither takes raises. Settings that take one value per system follow their systems
    into their batches.

    Resuming with the same integrator preserves momenta, thermostat and barostat
    variables and init settings. For reproducible stochastic restarts, call
    ``state.seed(seed)`` before the first run: the returned state then continues each
    system's random stream. An unseeded state draws from torch's global generator.
    ``temperature``, ``timestep`` and the step kwargs are those of the new call,
    while init kwargs raise: write a stored setting on the state instead, in internal
    units, e.g. ``state.tau_p = 0.5 * ts.units.MetalUnits.time``. Defaults derived
    from the timestep (e.g. ``tau_p``) keep the first call's timestep, and resuming
    re-evaluates the model, so positions edited between calls take effect.
    ``ProcessModel`` replicas, one per device, take whole batches as they finish
    others and return results on the first replica's device.

    Args:
        system (StateLike): Input system to simulate
        model (ModelInterface | Sequence[ProcessModel]): Model, or one
            ``ProcessModel`` replica per device
        integrator (Integrator | tuple): Either a key from Integrator or a tuple of
            (init_func, step_func) functions. In both cases, kwargs annotated with a
            unit (e.g. ``TimeArg``, ``PressureArg``) are converted from metal units.
        n_steps (int): Number of integration steps. If resuming from a trajectory, this
            is the  number of additional steps to run.
        temperature (float | ArrayLike): Temperature or array of temperatures for each
            step or system:
            Float: used for all steps and systems
            1D array of length n_steps: used for each step
            1D array of length n_systems: used for each system
            2D array of shape (n_steps, n_systems): used for each step and system.
            A single column shares the schedule across all systems.
        timestep: Integration time step in ps, shared or one per system
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system) or ``in_memory`` (read its ``results``).
        batching: Settings or fixed plan. Auto enables batching for multiple replicas.
        pbar (bool | dict[str, Any], optional): Show a progress bar. If a dict is given,
            it's passed to `tqdm` as kwargs.
        stop_when: Stop the whole run when this predicate returns true on the
            initial state or after any step. Requires ``batching=None``.
            For example, stop BXDE after any system places five boundaries with
            ``lambda state: bool((state.n_floors >= 5).any())``.
        **integrator_kwargs: Settings of the integrator's init or step function

    Returns:
        T: Final state after integration
    """
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        models = _multi_device.as_replicas(model)
        batching = _resolve_batching(batching, len(models))
        model = models[0]
        if stop_when is not None and batching:
            raise ValueError("stop_when requires batching=None and a single model")
        if trajectory and trajectory.stateful and batching:
            raise ValueError(
                "Stateful quantities must see one fixed batch, use batching=None "
                "and a single model"
            )
        if n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}")
        unit_system = UnitSystem.metal

        home = _multi_device.home_device(models, batching=batching)
        initial_state: SimState = ts.initialize_state(system, home, model.dtype)
        given = initial_state
        initial_state = _multi_device.seeded(initial_state, models)
        logger.info(
            "integrate: n_systems=%d, n_steps=%d, integrator=%s",
            initial_state.n_systems,
            n_steps,
            integrator,
        )
        # at least one step's temperature, so n_steps=0 can still initialize the state
        kTs = (
            _normalize_temperature_tensor(temperature, max(n_steps, 1), initial_state)
            * unit_system.temperature
        )

        init_func, step_func, init_kwargs, step_kwargs = _resolve_integrator(
            integrator, initial_state, model, integrator_kwargs
        )
        if step_func is bxd_langevin_step:
            _check_bxd(model, step_kwargs["window_steps"])
        dt = (
            torch.as_tensor(timestep, dtype=initial_state.dtype, device=home)
            * unit_system.time
        )
        if dt.shape not in {(), (1,), (initial_state.n_systems,)}:
            raise ValueError(
                f"timestep must be scalar or have {initial_state.n_systems} entries"
            )
        init_keys, step_keys = (
            _accepted({"dt": dt, "kT": None}, func).keys()
            for func in (init_func, step_func)
        )
        init_for_batch, step_for_batch = (
            _integrator_batch_kwargs(func, kwargs, initial_state, batching=bool(batching))
            for kwargs, func in ((init_kwargs, init_func), (step_kwargs, step_func))
        )
        # by identity, as custom step functions may not be hashable
        if n_steps and any(
            step_func is func
            for func in (npt_langevin_step, nvt_nose_hoover_step, npt_nose_hoover_step)
        ):
            _check_targets(kTs, step_kwargs.get("external_pressure"))
        if step_func is npt_langevin_step:
            step_func = _npt_langevin_step
        batch_iterator = _configure_batches_iterator(initial_state, models, batching)

        record = (
            stack.enter_context(trajectory.open(initial_state.n_systems))
            if trajectory
            else None
        )
        if record:
            record.check_resumable()
        initial_step = _determine_initial_step_for_integrate(record)

        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        progress = (
            _progress_bar(stack, pbar, total=initial_state.n_systems, desc="Integrate")
            if batching
            else None
        )

        multiple_batches = (
            isinstance(batch_iterator, _FixedBatches) and len(batch_iterator.batches) > 1
        )

        run_batch = _IntegrateBatch(
            init_func=init_func,
            step_func=step_func,
            init_keys=tuple(init_keys),
            step_keys=tuple(step_keys),
            thermal_energies=kTs,
            dt=dt,
            init_for_batch=init_for_batch,
            step_for_batch=step_for_batch,
            n_steps=n_steps,
            initial_step=initial_step,
            batching=bool(batching),
            multiple_batches=multiple_batches,
            stop_when=stop_when,
            # a bar per batch, which a process of its own couldn't draw for the caller
            pbar=pbar_kwargs
            if pbar is not False and not isinstance(model, ProcessModel)
            else None,
        )
        splitters = [_split_on_oom(replica) for replica in models]
        final_states = _multi_device.map_batches(
            splitters,
            batch_iterator,
            run_batch,
            record,
            progress=progress,
        )
        _warn_of_splits(splitters)

    if isinstance(batch_iterator, _FixedBatches):
        order = [idx for batch in batch_iterator.batches for idx in batch]
        if order != sorted(order):
            restored = batch_iterator.restore_original_order(final_states)
            final_states = typing.cast("list[T]", restored)
    logger.info("integrate: complete")
    final = _join(final_states, model.device)
    if initial_state is not given:  # drop the streams the run seeded for its replicas
        final._rng_streams = DEFERRED  # noqa: SLF001
    return final


def _batch_value(
    value: Any, scope: ScopeAnnotation | None, states: SimState
) -> tuple[str | None, Any]:
    """Normalize arrays and identify which entries a batch needs, if any."""
    if scope and scope.scope == "global":
        return None, value
    if isinstance(value, np.ndarray):
        value = value.tolist() if value.dtype.kind in "OSU" else torch.as_tensor(value)
    if scope and scope.scope == "per-atom" and value is not None:
        return scope.scope, torch.as_tensor(value, device=states.device)
    if scope and scope.value_ndim and isinstance(value, list | tuple):
        value = torch.as_tensor(value, dtype=states.dtype, device=states.device)
    if isinstance(value, torch.Tensor):
        if (
            value.ndim == 0
            or (scope and value.ndim == scope.value_ndim)
            or len(value) == 1
        ):
            return None, value
    elif isinstance(value, list | tuple):
        if len(value) == 1:
            return None, value[0] if scope else value
    else:
        return None, value
    return scope.scope if scope else "unannotated", value


@dataclass(frozen=True)
class _BatchKwargs:
    """The settings of each batch, in its own system order."""

    shared: dict[str, Any]
    indexed: dict[str, tuple[str, Any]]  # name -> scope and one value per entry
    states: SimState | None  # locates the atoms and groups of indexed settings

    def __call__(self, system_indices: list[int]) -> dict[str, Any]:
        """The shared settings and the batch's entries of the indexed ones."""
        if self.states is None:
            return self.shared
        states = self.states
        indices = {"per-system": torch.as_tensor(system_indices, device=states.device)}
        selected = self.shared.copy()
        for name, (scope, value) in self.indexed.items():
            if scope not in indices:
                system_idx = indices["per-system"]
                indices[scope] = (
                    _atom_indices(states, system_idx)
                    if scope == "per-atom"
                    else torch.unique_consecutive(states.group_idx[system_idx])
                )
            idx = indices[scope]
            selected[name] = (
                value[idx.to(value.device)]
                if isinstance(value, torch.Tensor)
                else [value[entry] for entry in idx.tolist()]
            )
        return selected


def _prepare_batch_kwargs(
    kwargs: dict[str, Any],
    kwarg_scopes: dict[str, ScopeAnnotation],
    states: SimState,
    *,
    batching: bool = True,
) -> _BatchKwargs:
    """Validate settings once, then select each batch in its own system order.

    Scalars, a single system's shape and a leading dimension of one are shared.
    Atom inputs always track the atoms of their system.
    """
    sizes = {
        "per-system": states.n_systems,
        "per-group": states.n_groups,
        "per-atom": states.n_atoms,
    }
    shared: dict[str, Any] = {}
    indexed: dict[str, tuple[str, Any]] = {}
    for name, raw_value in kwargs.items():
        scope, value = _batch_value(raw_value, kwarg_scopes.get(name), states)
        if (
            scope == "unannotated"
            and batching
            and len(value) in {states.n_systems, states.n_groups}
        ):
            raise TypeError(
                f"{name} has one value per system or group, but the function it "
                "goes to doesn't annotate it as PerSystemArg or PerGroupArg. "
                "Use ScopeAnnotation('global') for a shared sequence."
            )
        if scope in sizes:
            if len(value) != sizes[scope]:
                raise ValueError(
                    f"{name} must have {sizes[scope]} values, got {len(value)}"
                )
            if batching:
                indexed[name] = (scope, value)
                continue
        shared[name] = value
    return _BatchKwargs(shared, indexed, states if indexed else None)


@dataclass(frozen=True)
class _ForceConvergence:
    """Whether each system's largest force, and cell force if asked, is below a tol."""

    force_tol: float
    include_cell_forces: bool

    def __call__(
        self,
        state: MDState | FireState,
        last_energy: torch.Tensor | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        """Per-system convergence mask of shape (n_systems,)."""
        force_conv = ts.system_wise_max_force(state) < self.force_tol
        if not self.include_cell_forces:
            return force_conv
        if (cell_forces := getattr(state, "cell_forces", None)) is None:
            raise ValueError("cell_forces not found in state")
        cell_forces_norm, _ = cell_forces.norm(dim=2).max(dim=1)
        return force_conv & (cell_forces_norm < self.force_tol)


@dataclass(frozen=True)
class _EnergyConvergence:
    """Whether each system's energy changed by less than a tolerance since the last."""

    energy_tol: float

    def __call__(self, state: SimState, last_energy: torch.Tensor) -> torch.Tensor:
        """Per-system convergence mask of shape (n_systems,)."""
        return torch.abs(state.energy - last_energy) < self.energy_tol


def generate_force_convergence_fn(
    force_tol: float = 1e-1, *, include_cell_forces: bool = False
) -> Callable:
    """Generate a force-based convergence function for optimize's convergence_fn.

    Args:
        force_tol (float): Force tolerance for convergence
        include_cell_forces (bool): Whether to include the `cell_forces` in
            the convergence check. Defaults to False.

    Returns:
        Convergence function that takes a state and last energy and
        returns a systemwise boolean function
    """
    return _ForceConvergence(force_tol, include_cell_forces)


def generate_energy_convergence_fn[T: MDState | OptimState](
    energy_tol: float = 1e-3,
) -> Callable[[T, torch.Tensor], torch.Tensor]:
    """Generate an energy-based convergence function for optimize's convergence_fn.

    Args:
        energy_tol (float): Energy tolerance for convergence

    Returns:
        Callable[[T, torch.Tensor | None], torch.Tensor]: Convergence function that takes
            a state and last energy and returns a systemwise boolean function.
    """
    return _EnergyConvergence(energy_tol)


# As for integrate, plus the cell optimizer states when a cell_filter is given
@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.gradient_descent],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellGradientDescentState, torch.Tensor], torch.Tensor]
    | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellGradientDescentState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> CellGradientDescentState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.gradient_descent],
    convergence_fn: Callable[[GradientDescentState, torch.Tensor], torch.Tensor]
    | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[GradientDescentState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> GradientDescentState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.fire],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellFireState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellFireState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> CellFireState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.fire],
    convergence_fn: Callable[[FireState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[FireState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> FireState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.lbfgs],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellLBFGSState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellLBFGSState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> CellLBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.lbfgs],
    convergence_fn: Callable[[LBFGSState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[LBFGSState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> LBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.bfgs],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellBFGSState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellBFGSState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> CellBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.bfgs],
    convergence_fn: Callable[[BFGSState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[BFGSState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> BFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer,
    convergence_fn: Callable[[OptimState, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[OptimState] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> OptimState: ...


@typing.overload
def optimize[T: OptimState](
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> T: ...


@typing.overload
def optimize[T: OptimState](
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: bool,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> OptimState: ...


def optimize[T: OptimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Literal["auto"] | Batching | None = "auto",
    keep_optimizer_state: bool = True,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> OptimState:
    """Optimize a system using a model and optimizer.

    ``ProcessModel`` replicas, one per device, draw optimizer groups from a shared
    queue as their own groups converge. Each group keeps its convergence interval
    and step limit. Batch composition can change between runs. The result is
    returned in input order on the first replica's device. Convergence criteria
    should be independent of other groups in the batch.

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface | Sequence[ProcessModel]): Model, or one
            ``ProcessModel`` replica per device
        optimizer (Optimizer | tuple): Optimization algorithm function
        convergence_fn (Callable | None): Condition for convergence, should return a
            boolean tensor of length n_systems. Defaults to an energy convergence
            with ``energy_tol=1e-3``. It gets the state and the energies before the
            last step. The systems of a resumed state are also checked before they
            step, on energies and forces from this model, so those that converged in
            the earlier run take no further step.
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system) or ``in_memory`` (read its ``results``).
        batching: Settings for dynamic replacement of converged groups.
            Auto enables batching with multiple replicas. None runs one batch.
            Limits apply to active batches. Finished groups wait on the CPU, and the
            first device only has to fit the returned state at the end.
        keep_optimizer_state: Keep the optimizer's settings and history for
            resuming. Set False to return an ``OptimState`` with the final structure,
            energy, forces and stress. This drops optimizer-specific fields as
            each group finishes, avoiding padding all BFGS Hessians and L-BFGS
            histories to the largest system.
        max_steps (int): Maximum number of total optimization steps per system. The
            last swap is cut short to stop there. When resuming from trajectory
            files, it counts from the first run's start, so systems already at the
            limit (or ``max_steps=0``) take no step.
        steps_between_swaps: Number of steps to take before checking convergence
            and swapping out states. Must be positive.
        pbar (bool | dict[str, Any], optional): Show a progress bar over the systems,
            in an interactive shell. If a dict is given, it's passed to `tqdm` as
            kwargs.
        **optimizer_kwargs: Keyword arguments for the optimizer's init function, which
            stores every setting on the state (e.g. ``cell_filter``, ``fire_flavor``,
            ``max_step``). Settings that take one value per system or optimizer group
            may be tensors in the order of ``system``. A ``system`` that is already
            this optimizer's state resumes with its stored settings, and passing
            settings with it raises: initialize ``SimState.from_state(system)``
            instead. Custom (init, step) tuples continue from any optimizer state
            unless kwargs are given.

    Returns:
        T: Optimized system state

    Notes:
        The state is returned even if max_steps was reached before
        `convergence_fn` was satisfied. To check per-system convergence,
        evaluate `convergence_fn(final_state)` on the returned state
    """
    if convergence_fn is None:
        convergence_fn = generate_energy_convergence_fn(energy_tol=1e-3)

    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        models = _multi_device.as_replicas(model)
        resolved = _resolve_batching(batching, len(models))
        model = models[0]
        if steps_between_swaps < 1:  # a swap without steps would never retire a system
            raise ValueError(
                f"steps_between_swaps must be positive, got {steps_between_swaps}"
            )
        if trajectory and trajectory.stateful:
            raise ValueError(
                "optimize retires converged systems from the batch, so it can't drive "
                "stateful quantities"
            )
        home = _multi_device.home_device(models)
        initial_state = ts.initialize_state(system, home, model.dtype)
        given = initial_state
        if not isinstance(optimizer, Optimizer):  # built-in optimizers draw nothing
            initial_state = _multi_device.seeded(initial_state, models)
        logger.info(
            "optimize: n_systems=%d, max_steps=%d, optimizer=%s",
            initial_state.n_systems,
            max_steps,
            optimizer,
        )
        if isinstance(optimizer, Optimizer):
            init_fn, step_fn = OPTIM_REGISTRY[optimizer]
        elif (
            isinstance(optimizer, tuple)
            and len(optimizer) == 2
            and all(map(callable, optimizer))
        ):
            init_fn, step_fn = optimizer
        else:
            optimizer_type = type(optimizer).__name__
            raise TypeError(
                f"Invalid {optimizer_type=}, must be key from Optimizer or a tuple of "
                f"(init_func, step_func), got {optimizer_type}"
            )

        # Even a single optimization batch drops systems as they converge.
        if initial_state.n_systems > 1 or resolved is not None:
            _require_reorderable_model(model)
        if isinstance(resolved, BatchPlan):
            raise TypeError(
                "optimize refills batches dynamically and cannot use a fixed plan"
            )
        if isinstance(optimizer, Optimizer):
            resume = _resumes_optimizer_state(initial_state, optimizer, optimizer_kwargs)
        else:
            resume = isinstance(initial_state, OptimState) and not optimizer_kwargs
        _check_optimizer_kwargs(optimizer, init_fn, optimizer_kwargs)
        scopes = _kwarg_scopes(cell_filter_settings) | _kwarg_scopes(init_fn)
        init_for_batch = _prepare_batch_kwargs(optimizer_kwargs, scopes, initial_state)
        policy = resolved or Batching(max_atoms=initial_state.n_atoms)
        budget = policy._budget(initial_state, models)  # noqa: SLF001
        batches = _InFlightBatches[Any](
            initial_state,
            budget,
            n_devices=min(len(models), initial_state.n_groups),
        )
        step = torch.zeros(initial_state.n_systems, dtype=torch.long)  # on the CPU

        record = None
        if trajectory:
            record = stack.enter_context(trajectory.open(initial_state.n_systems))
            record.check_resumable()
            if previous := record.steps_at_open:
                step = torch.tensor([last or 0 for last in previous])

        progress = _progress_bar(
            stack, pbar, total=initial_state.n_systems, desc="Optimize"
        )
        run = functools.partial(
            _run_in_flight,
            initialize=_InitOptimizer(
                resume=resume,
                refresh=isinstance(optimizer, Optimizer),
                init_fn=init_fn,
                init_for_batch=init_for_batch,
            ),
            step=step,
            step_fn=step_fn,
            convergence_fn=convergence_fn,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            keep_optimizer_state=keep_optimizer_state,
        )
        splitters = [_split_on_oom(replica) for replica in models]
        final_states_ordered, n_unconverged = _multi_device.run_in_flight(
            splitters, batches, record, run, progress
        )
        _warn_of_splits(splitters)
    if n_unconverged:
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{n_unconverged} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    result = _join(final_states_ordered, model.device)
    if initial_state is not given:  # drop the streams the run seeded for its replicas
        result._rng_streams = DEFERRED  # noqa: SLF001
    logger.info("optimize: complete, %d systems returned", result.n_systems)
    return result


@dataclass(frozen=True, kw_only=True)
class _InitOptimizer:
    """Initialize groups arriving in an optimizer batch, or resume their states."""

    resume: bool
    refresh: bool  # a built-in optimizer's state, whose outputs the runner knows
    init_fn: Callable[..., OptimState]
    init_for_batch: _BatchKwargs

    def __call__[T: OptimState](
        self, replica: ModelInterface, raw: T, indices: list[int]
    ) -> T:
        """The arrivals' optimizer states."""
        if self.resume:
            # Validated by _resumes_optimizer_state. Its energies and forces may be
            # another model's or older than its positions, and decide whether it
            # steps at all. A state of your own pair resumes as it is.
            if self.refresh:
                _update_optimizer_state(raw, replica)
            return raw
        kwargs = _multi_device.to_device(self.init_for_batch(indices), raw.device)
        state = detach_state_graph(self.init_fn(state=raw, model=replica, **kwargs))
        # a new optimization has taken no step, whatever the input state had
        state._last_energy = torch.full_like(state.energy, torch.inf)  # noqa: SLF001
        return typing.cast("T", state)


def _run_in_flight[T: OptimState](  # noqa: C901, PLR0915
    batches: _InFlightBatches[T],
    model: ModelInterface,
    record: _Recorder[T] | None,
    *,
    initialize: Callable[[ModelInterface, T, list[int]], T],
    step: torch.Tensor,
    step_fn: Callable[..., T],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor],
    max_steps: int,
    steps_between_swaps: int,
    keep_optimizer_state: bool,
    progress: Callable[[int], None] | None,
) -> tuple[list[OptimState], torch.Tensor | int]:
    """Return retired groups in completion order, on the CPU, and the unconverged count.

    Each replica updates its own systems in its copy of the CPU step counters. Checking
    the budget once per swap avoids a host-device synchronization on every step.
    Convergence is checked at multiples of ``steps_between_swaps``, also on resume,
    where groups that join the batch at such a step are checked before they step.
    """
    device = _multi_device.normalized_device(model.device)

    def start(raw: T, indices: list[int]) -> T:
        """Initialize arriving systems and write step zero of those with new files."""
        arrivals = initialize(model, _multi_device.to_device(raw, device), indices)
        if record:
            previous = record.steps_at_open
            fresh = [
                pos
                for pos, idx in enumerate(indices)
                if not previous or previous[idx] is None
            ]
            if fresh:
                record.select([indices[pos] for pos in fresh])
                record(arrivals if len(fresh) == len(indices) else arrivals[fresh], 0)
        return arrivals

    state: T | None = batches.start(start)
    finished: list[OptimState] = []
    n_unconverged: torch.Tensor | int = 0
    n_checked = 0  # systems at the front of the batch, which were checked on arrival
    while state is not None:
        active_og_sys_idx = batches.system_indices(batches.current_idx)

        if record:
            record.select(active_og_sys_idx)

        active = step[active_og_sys_idx]
        until_check = steps_between_swaps - active % steps_between_swaps
        # Arrivals that stepped in an earlier run are checked before they step again,
        # if they are at their check interval or step limit. The batch waits for
        # that, so the converged systems of a resumed state retire as they are.
        due = None
        if n_checked < state.n_systems:
            waiting = torch.arange(state.n_systems) >= n_checked
            waiting &= (until_check == steps_between_swaps) | (active >= max_steps)
            resumed = waiting.to(state.device) & state._last_energy.isfinite()  # noqa: SLF001
            if resumed.any():
                due = resumed
        budget = 0
        if due is None:
            budget = min(int(until_check.min()), max_steps - int(active.max()))
        last_energy = None
        for offset in range(budget):
            check_stop()
            if offset == budget - 1:
                last_energy = state.energy.clone()  # models may reuse output buffers
            state = step_fn(state=state, model=model)
            if record:
                record(state, (active + offset + 1).tolist())
        if last_energy is not None:
            active += budget
            step[active_og_sys_idx] = active
            state._last_energy = last_energy  # noqa: SLF001

        # A group steps as one and retires when any member runs out of steps.
        out_of_steps = _sum_per_system(
            (active >= max_steps).to(device=state.device, dtype=torch.long),
            state.group_idx,
            state.n_groups,
        )
        exceeded = (out_of_steps > 0)[state.group_idx]
        if last_energy is not None:
            # A neighbor's step limit may have cut this swap short. Only test
            # systems that reached their own check interval or step limit.
            due = (until_check == budget).to(state.device) | exceeded
        if due is None:
            convergence_tensor = torch.zeros_like(exceeded)
        else:
            convergence_tensor = convergence_fn(state, state._last_energy) & due  # noqa: SLF001
        # Retire systems that exceeded max steps from the batch, counting the
        # groups that retire unconverged
        unconverged = _sum_per_system(
            (exceeded & ~convergence_tensor).long(), state.group_idx, state.n_groups
        )
        n_unconverged = n_unconverged + (unconverged > 0).sum()  # stays on device
        remaining, retired = batches.retire(state, convergence_tensor | exceeded)
        if retired is not None:
            if record:
                # Flush final samples even if initializing the next batch fails.
                indices = batches.system_indices(batches.retired_idx[-retired.n_groups :])
                for idx, single in zip(indices, retired.split(), strict=True):
                    record.finish_system(idx, single, int(step[idx]))
            if progress:
                progress(retired.n_systems)
            kept = retired if keep_optimizer_state else OptimState.from_state(retired)
            kept = _multi_device.to_device(kept, torch.device("cpu"))
            finished += kept.split_groups()
            del kept
        del state, retired  # or the device holds them while the next groups join
        state = batches.refill(remaining, initialize=start)
        n_checked = 0 if remaining is None else remaining.n_systems
    return finished, n_unconverged


def _add_extra_model_outputs(
    props: list[dict[str, torch.Tensor]],
    model_outputs: dict[str, torch.Tensor],
    state: SimState,
) -> None:
    """Add per-atom and per-system extra model outputs to each system's props."""
    split = _splitter(state)
    for key, value in model_outputs.items():
        if key in _CANONICAL_MODEL_KEYS or key in props[0]:
            continue  # already split when explicitly requested
        if not isinstance(value, torch.Tensor) or value.shape[:1] not in {
            (state.n_atoms,),
            (state.n_systems,),
        }:
            continue
        parts = split(value, "system" if value.shape[0] == state.n_systems else "atom")
        for system_props, part in zip(props, parts, strict=True):
            system_props[key] = part


def _move_props(
    props: list[dict[str, torch.Tensor]], device: torch.device
) -> list[dict[str, torch.Tensor]]:
    """A batch's properties on ``device``, moved together as each move has a cost."""
    moved: list[dict[str, torch.Tensor]] = [{} for _ in props]
    for key, first in props[0].items():
        parts = [system_props[key] for system_props in props]
        if len(parts) > 1 and first.device != device:
            whole = torch.cat(parts).to(device)
            parts = whole.split([len(part) for part in parts])
        for system_props, part in zip(moved, parts, strict=True):
            system_props[key] = part.to(device)
    return moved


@dataclass(kw_only=True)
class StaticState(SimState):
    """State with a single model evaluation for recording static properties."""

    energy: torch.Tensor
    _model_forces: torch.Tensor
    _model_stress: torch.Tensor

    _atom_attributes: ClassVar[set[str]] = {"_model_forces"}
    _system_attributes: ClassVar[set[str]] = {"energy", "_model_stress"}

    @property
    def forces(self) -> torch.Tensor:
        """Require a real prediction when a quantity reads forces."""
        return qty.model.forces(self)

    @property
    def stress(self) -> torch.Tensor:
        """Require a real prediction when a quantity reads stress."""
        return qty.model.stress(self)


@dataclass(frozen=True, kw_only=True)
class _StaticBatch:
    """Evaluate and record one batch, in this process or a replica's."""

    batching: bool
    multiple_bins: bool
    home: torch.device  # where the properties wait for those of the other batches

    def __call__(
        self,
        model: ModelInterface,
        sub_state: SimState,
        system_indices: list[int],
        record: _Recorder[StaticState],
    ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
        """The batch's system indices and the properties of each of its systems."""
        model_outputs = model(sub_state)
        if self.multiple_bins:
            # A model may overwrite these buffers on its next call, and a graph it
            # doesn't mean to keep would hold the batch's memory. Copy once per batch
            # before splitting the predictions into per-system views.
            keep_graph = getattr(model, "retain_graph", False)
            model_outputs = {
                key: (value if keep_graph else value.detach()).clone()
                if isinstance(value, torch.Tensor)
                else value
                for key, value in model_outputs.items()
            }
        static_state = StaticState.from_state(
            state=sub_state,
            energy=model_outputs["energy"],
            # Scoped tensors must be splittable even when this prediction is absent.
            _model_forces=model_outputs["forces"]
            if "forces" in model_outputs
            else sub_state.positions[:, :0],
            _model_stress=model_outputs["stress"]
            if "stress" in model_outputs
            else sub_state.cell[:, :0],
        )
        static_state.store_model_extras(model_outputs)
        if self.batching:
            record.select(system_indices)
        props = record(static_state, 0, model_outputs=model_outputs)
        _add_extra_model_outputs(props, model_outputs, static_state)
        return system_indices, _move_props(props, self.home)


def static(
    system: StateLike,
    model: ModelLike,
    *,
    trajectory: Recording[StaticState] | None = None,
    batching: _Batching = "auto",
    pbar: bool | dict[str, Any] = False,
) -> list[dict[str, torch.Tensor]]:
    """Run single point calculations on a batch of systems.

    Return one dictionary per system, including extra model outputs. By default
    return potential energy and the model's enabled forces and stress. An explicit
    recording selects the quantities to evaluate at step zero.

    With ``ProcessModel`` replicas, one per device, the batches are evaluated on all
    of their devices at once, and the properties are returned on the first replica's
    device.

    Args:
        system (StateLike): Input system to calculate properties for
        model (ModelInterface | Sequence[ProcessModel]): Model, or one
            ``ProcessModel`` replica per device
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system) or ``in_memory`` (read its ``results``).
        batching: Settings or fixed plan. Auto enables batching for multiple replicas.
        pbar (bool | dict[str, Any], optional): Show a progress bar.
            Only works with batching in an interactive shell. If a dict is given,
            it's passed to `tqdm` as kwargs.

    Returns:
        list[dict[str, torch.Tensor]]: Maps of property names to tensors for all batches
    """
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        models = _multi_device.as_replicas(model)
        batching = _resolve_batching(batching, len(models))
        model = models[0]
        if trajectory and trajectory.stateful and batching:
            raise ValueError(
                "Stateful quantities must see one fixed batch, use batching=None "
                "and a single model"
            )
        if trajectory and not all(sch.due(0) for sch in trajectory.schedules):
            raise ValueError("static records step 0 only, so every schedule must be due")
        home = _multi_device.home_device(models, batching=batching)
        state: SimState = ts.initialize_state(system, home, model.dtype)
        logger.info("static: n_systems=%d", state.n_systems)
        batch_iterator = _configure_batches_iterator(state, models, batching)

        if trajectory is None:
            predictions = []
            if model.compute_forces:
                predictions.append(qty.model.forces)
            if model.compute_stress:
                predictions.append(qty.model.stress)
            schedule = every(1, qty.potential_energy, *predictions)
            trajectory = Recording(filenames=(), schedules=(schedule,))
        record = stack.enter_context(trajectory.open(state.n_systems))

        progress = (
            _progress_bar(stack, pbar, total=state.n_systems, desc="Static")
            if batching
            else None
        )

        multiple_bins = (
            isinstance(batch_iterator, _FixedBatches) and len(batch_iterator.batches) > 1
        )

        run_batch = _StaticBatch(
            batching=bool(batching), multiple_bins=multiple_bins, home=home
        )
        splitters = [_split_on_oom(replica) for replica in models]
        results = _multi_device.map_batches(
            splitters, batch_iterator, run_batch, record, progress=progress
        )
        _warn_of_splits(splitters)
        original_indices = [idx for indices, _ in results for idx in indices]
        device = _multi_device.normalized_device(model.device)
        all_props = [
            props
            for _, batch_props in results
            for props in _move_props(batch_props, device)
        ]

    if isinstance(batch_iterator, _FixedBatches):
        return _sorted_by_index(original_indices, all_props)
    return all_props
