"""High level runners: molecular dynamics, optimization and static calculations."""

import contextlib
import functools
import inspect
import logging
import operator
import sys
import typing
import warnings
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from itertools import chain, compress
from typing import Any, ClassVar, Literal, get_args

import numpy as np
import torch
from tqdm import tqdm

import torch_sim as ts
from torch_sim import _multi_device
from torch_sim.autobatching import (
    Batching,
    BatchPlan,
    _any_per_group,
    _forget_split,
    _InFlightBatches,
    _require_reorderable_model,
    _RunningBatch,
    _sorted_by_index,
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
from torch_sim.models.process import ProcessModel, _check_stop
from torch_sim.optimizers import (
    OPTIMIZER_REGISTRY,
    BFGSState,
    CellBFGSState,
    CellFireState,
    CellGradientDescentState,
    CellLBFGSState,
    CellOptimState,
    FireFlavor,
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
    _select_systems,
    concatenate_states,
    detach_state_graph,
    normalized_device,
    to_device,
)
from torch_sim.typing import ModelLike, ScopeAnnotation, StateLike, scope_from_annotation
from torch_sim.units import UnitSystem, unit_factor_from_annotation


logger = logging.getLogger(__name__)


type _Batching = Batching | BatchPlan | None

# Reasons to stop a system, and what tells for each system whether they hold
type _Conditions[T: SimState] = dict[str, Callable[[T], torch.Tensor]]


@dataclass(frozen=True, slots=True, kw_only=True)
class FinishedSystems[T: SimState]:
    """Systems of a run that finished together, as ``on_finish`` receives them.

    Attributes:
        system_indices (list[int]): Position of each system in the run's input.
        state (SimState): Their final state, on the CPU.
        steps (list[int]): Last step of each system, counted from the first run's start
            when resuming from trajectory files.
        reasons (list[str]): Why each system finished: a condition of ``stop_when``,
            "completed" in ``integrate``, or "converged", "max_steps" or "diverged" in
            ``optimize``.
    """

    system_indices: list[int]
    state: T
    steps: list[int]
    reasons: list[str]


type _OnFinish[T: SimState] = Callable[[FinishedSystems[T]], object]


# For several replicas without settings. One object, as it keeps what it probed.
_DEFAULT_BATCHING = Batching()


def _replicas[B: _Batching](
    model: ModelLike, batching: B
) -> tuple[list[ModelInterface], B | Batching]:
    """The models of a run, and its batching, by default one batch for each replica."""
    models = _multi_device.as_replicas(model)
    if batching is None and len(models) > 1:
        return models, _DEFAULT_BATCHING
    return models, batching


def _join[T: SimState](states: list[T], device: torch.device | str, given: SimState) -> T:
    """The final states of a run as one state on ``device``.

    A run in batches keeps them on the CPU, so the device only has to fit the whole.
    """
    joined = states[0] if len(states) == 1 else concatenate_states(states)
    if given._rng_streams is DEFERRED:  # noqa: SLF001
        joined._rng_streams = DEFERRED  # noqa: SLF001 (as seeded for replicas)
    return to_device(joined, normalized_device(device))


def _initial_state(
    system: StateLike,
    model: ModelInterface,
    trajectory: Recording[Any] | None,
    batching: _Batching,
) -> SimState:
    """The systems of a run, on the CPU if they wait there for their batches."""
    if (
        trajectory
        and trajectory.stateful
        and (batching or isinstance(model, ProcessModel))
    ):
        raise ValueError(
            "Stateful quantities must see one fixed batch in this process, use "
            "batching=None and a single model that isn't a ProcessModel"
        )
    home = _multi_device.home_device(model, batching=bool(batching))
    return ts.initialize_state(system, home, model.dtype)


def _check_flags(name: str, flags: Any, state: SimState) -> torch.Tensor:
    """Raise unless a user's function returned one boolean per system."""
    shape, dtype = getattr(flags, "shape", ()), getattr(flags, "dtype", type(flags))
    if shape != (state.n_systems,) or dtype != torch.bool:
        raise TypeError(
            f"{name} must return a boolean tensor with one value for each of "
            f"{state.n_systems} systems, got {dtype} of shape {tuple(shape)}"
        )
    return flags.to(state.device)


def _conditions[T: SimState](stop_when: _Conditions[T] | None) -> _Conditions[T]:
    """The conditions of a run, checked before it opens any files."""
    if not isinstance(stop_when, dict | None):
        raise TypeError(
            "stop_when must map reasons to functions that return one boolean per "
            f"system, got {stop_when!r}"
        )
    stop_when = stop_when or {}
    if taken := stop_when.keys() & {"completed", "converged", "diverged", "max_steps"}:
        raise ValueError(f"stop_when can't use the runners' own reasons {sorted(taken)}")
    return stop_when


def _first_met[T: SimState](state: T, conditions: _Conditions[T]) -> torch.Tensor:
    """The first condition that any system of each one's group meets.

    Counted from the last condition, which is 1. Zero means none [n_systems].
    """
    met = torch.zeros(state.n_systems, dtype=torch.long, device=state.device)
    for code, reason in enumerate(reversed(conditions), start=1):
        flags = conditions[reason](state)
        flags = _check_flags(f"Condition {reason!r}", flags, state)
        met = torch.where(flags, code, met)
    groups = met.new_zeros(state.n_groups)
    return groups.scatter_reduce(0, state.group_idx, met, "amax")[state.group_idx]


def _diverged(state: OptimState) -> torch.Tensor:
    """Systems with non-finite positions or forces, which no optimizer mends.

    Later model calls can hide it, as atoms at NaN have no neighbors and thus no forces.
    Energies and stresses may recover.
    """
    finite = (state.positions.isfinite() & state.forces.isfinite()).all(dim=1)
    return _sum_per_system((~finite).long(), state.system_idx, state.n_systems) > 0


def _group_converged(
    convergence_fn: Callable[..., Any], state: OptimState
) -> torch.Tensor:
    """Systems whose whole group converged."""
    flags = convergence_fn(state)
    flags = _check_flags("convergence_fn", flags, state)
    return ~_any_per_group(~flags, state)[state.group_idx]


def _in_order[T: SimState](
    finished: Sequence[FinishedSystems[T]], given: SimState
) -> list[T]:
    """The states of finished systems in the order of the run's input."""
    states = [done.state for done in finished]
    order = [idx for done in finished for idx in done.system_indices]
    if order == sorted(order):
        return states
    group_ids = given.group_idx[order].unique_consecutive().tolist()
    groups = chain.from_iterable(state.split_groups() for state in states)
    return _sorted_by_index(group_ids, groups)


def _by_reason(finished: Sequence[FinishedSystems[Any]]) -> dict[str, list[int]]:
    """The systems that finished for each reason."""
    systems: dict[str, list[int]] = defaultdict(list)
    for done in finished:
        for idx, reason in zip(done.system_indices, done.reasons, strict=True):
            systems[reason].append(idx)
    return systems


def _describe_stops(stopped: dict[str, list[int]], n_systems: int) -> str:
    """Which systems stopped early and why, naming up to ten for each reason."""
    named = [
        f"{reason!r} ({', '.join(map(str, sorted(indices)[:10]))}"
        f"{', ...' if len(indices) > 10 else ''})"
        for reason, indices in stopped.items()
    ]
    n_stopped = sum(map(len, stopped.values()))
    return f"{n_stopped} of {n_systems} systems stopped early: {', '.join(named)}"


def _deliver[T: SimState](
    on_finish: _OnFinish[T] | None, finished: Sequence[FinishedSystems[T]]
) -> None:
    """Pass on copies on the CPU, as the run uses the originals for its result."""
    if on_finish:
        for done in finished:
            state = to_device(done.state, torch.device("cpu")).clone()
            on_finish(
                FinishedSystems(
                    system_indices=[*done.system_indices],
                    state=state,
                    steps=[*done.steps],
                    reasons=[*done.reasons],
                )
            )


def _batch_plan(
    state: SimState, models: list[ModelInterface], batching: _Batching
) -> BatchPlan | None:
    """The plan to run, or None for the whole state as one batch."""
    if batching is None:
        return None
    _require_reorderable_model(models[0])
    if isinstance(batching, Batching):
        batching = batching.plan(state, models)
    if isinstance(batching, BatchPlan):
        return batching
    raise TypeError(f"Expected batching=None, Batching or BatchPlan, got {batching!r}")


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
    unknown = kwargs.keys() - _accepted(kwargs, init_fn).keys()
    if isinstance(optimizer, Optimizer):
        # the built-in inits pass what they don't take to their cell filter
        unknown = kwargs.keys() - inspect.signature(init_fn).parameters.keys()
        check_filter_kwargs(kwargs.get("cell_filter"), dict.fromkeys(unknown))
        unknown -= inspect.signature(cell_filter_settings).parameters.keys()
        flavor = kwargs.get("fire_flavor", "ase_fire")
        if flavor not in get_args(FireFlavor):
            raise ValueError(
                f"Unknown fire_flavor={flavor!r}, must be one of {get_args(FireFlavor)}"
            )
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


def _convert_units(
    kwargs: dict[str, Any],
    units: dict[str, float],
    scopes: dict[str, ScopeAnnotation],
    state: SimState,
) -> None:
    """Convert the kwargs annotated with a unit from metal units in place."""
    for name, factor in units.items():
        if (value := kwargs.get(name)) is not None:
            tensor = torch.as_tensor(value, dtype=state.dtype, device=state.device)
            if (scope := scopes.get(name)) and scope.scope == "per-system":
                _check_system_shape(name, tensor, state.n_systems, scope.value_ndim)
            kwargs[name] = tensor * factor


def _integrator_batch_kwargs(
    func: Callable[..., Any],
    kwargs: dict[str, Any],
    dt: torch.Tensor,
    state: SimState,
    *,
    batching: bool,
) -> Callable[[list[int]], dict[str, Any]]:
    """Convert to internal units and check shapes before opening any files."""
    scopes = _kwarg_scopes(func)
    _convert_units(kwargs, _unit_kwargs(func), scopes, state)
    kwargs |= _accepted({"dt": dt}, func)
    scopes["dt"] = ScopeAnnotation("per-system")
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
            "Continue systems that share a step with state[indices], in their own files "
            "or a new one, or truncate all to the same step using:\n\n"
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
    temperature: float | Sequence[float] | torch.Tensor,
    n_steps: int,
    initial_state: SimState,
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
        f"Expected 1, n_steps ({n_steps}) or n_systems ({initial_state.n_systems}) "
        f"temperatures, got {temps.shape[0]}"
    )


def _write_initial_state[State: SimState](
    record: _Recorder[State] | None, state: State
) -> None:
    """Record step zero after the integration resume check verified all files agree."""
    if record and (not record.steps_at_open or record.steps_at_open[0] is None):
        record(state, 0)


def _integrate_batch[T: SimState](  # noqa: C901, PLR0915
    model: ModelInterface,
    batch_state: SimState,
    system_indices: list[int],
    record: _Recorder[T] | None,
    *,
    init_func: Callable[..., T],
    step_func: Callable[..., T],
    init_for_batch: Callable[[list[int]], dict[str, Any]],
    step_for_batch: Callable[[list[int]], dict[str, Any]],
    kTs: torch.Tensor,  # of each step, and of each system if given
    n_steps: int,
    initial_step: int,
    conditions: _Conditions[T],
    stop_together: bool,
    batched: bool,
    home: torch.device,  # where the state waits for those of the other batches
    pbar: bool | dict[str, Any],
) -> list[FinishedSystems[T]]:
    """Integrate one batch with its own settings and recorder.

    Returns:
        The systems that stopped at each step where a condition held, and the rest.
    """
    _forget_split(model)  # this batch calls the model on other systems
    device = batch_state.device
    kT_per_system = kTs.ndim == 2 and kTs.shape[1] > 1
    if kT_per_system:
        kTs = kTs[:, system_indices]
    kTs = kTs.to(device)
    init_kwargs = to_device(init_for_batch(system_indices), device)
    step_kwargs = to_device(step_for_batch(system_indices), device)
    state = init_func(
        state=batch_state,
        model=model,
        **_accepted({"kT": _temperature_at(kTs, 0, batch_state.n_systems)}, init_func),
        **init_kwargs,
    )
    if record:
        record.select(system_indices)
    _write_initial_state(record, state)

    takes_kT = "kT" in _accepted({"kT": kTs}, step_func)
    names = ["completed", *reversed(conditions)]
    step, last_step = initial_step - 1, initial_step - 1 + n_steps
    finished: list[FinishedSystems[T]] = []
    desc = f"Batch systems {system_indices}" if batched else "Integrate"
    options = _tqdm_kwargs(
        pbar, total=n_steps, desc=desc, leave=False, disable=pbar is False
    )
    with tqdm(**options) as progress:
        while True:
            codes: list[int] = []
            if conditions:
                met = _first_met(state, conditions)
                codes = (met.max().expand_as(met) if stop_together else met).tolist()
            if step == last_step or any(codes):
                codes = codes or [0] * state.n_systems
                stops = [step == last_step or code > 0 for code in codes]
                mask = torch.tensor(stops, device=device)
                done = state if all(stops) else _select_systems(state, mask)
                indices = [*compress(system_indices, stops)]
                if record and step < last_step:  # which writes the final samples
                    record.finish_systems(indices, done, [step] * len(indices))
                # it waits for other systems, its graph would keep their memory
                if not getattr(model, "retain_graph", False):
                    detach_state_graph(done)
                finished.append(
                    FinishedSystems(
                        system_indices=indices,
                        state=to_device(done, home),
                        steps=[step] * len(indices),
                        reasons=[names[code] for code in compress(codes, stops)],
                    )
                )
                if all(stops):
                    return finished
                state = _select_systems(state, ~mask)
                system_indices = [*compress(system_indices, map(operator.not_, stops))]
                if record:
                    record.select(system_indices)
                step_kwargs = to_device(step_for_batch(system_indices), device)
                if kT_per_system:
                    kTs = kTs[:, ~mask]
            _check_stop()
            kT = _temperature_at(kTs, step + 1 - initial_step, state.n_systems)
            state = step_func(
                state=state,
                model=model,
                **({"kT": kT} if takes_kT else {}),
                **step_kwargs,
            )
            step += 1
            if record:
                record(state, step, final=step == last_step)
            progress.update()


def _temperature_at(kTs: torch.Tensor, step_idx: int, n_systems: int) -> torch.Tensor:
    """The temperature of a step from a schedule that may be shared by all of them."""
    temperature = kTs[step_idx if len(kTs) > 1 else 0]
    return temperature.expand(n_systems) if temperature.ndim else temperature


def _tqdm_kwargs(pbar: bool | dict[str, Any], **defaults: Any) -> dict[str, Any]:  # noqa: FBT001
    """The options of a runner's ``pbar`` argument over its defaults."""
    return defaults | (pbar if isinstance(pbar, dict) else {})


def _progress_bar(
    stack: contextlib.ExitStack,
    pbar: bool | dict[str, Any],  # noqa: FBT001
    *,
    total: int,
    desc: str,
) -> Callable[[int], object] | None:
    """Advance a progress bar over all systems by a number of finished ones.

    The runners' ``pbar`` argument configures it.
    """
    if not pbar:
        return None
    options = _tqdm_kwargs(pbar, total=total, desc=desc, disable=None)
    return stack.enter_context(tqdm(**options)).update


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
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVEState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NVEState] | None = None,
    on_finish: _OnFinish[NVEState] | None = None,
    **integrator_kwargs: Any,
) -> NVEState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.nvt_vrescale],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVTVRescaleState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NVTVRescaleState] | None = None,
    on_finish: _OnFinish[NVTVRescaleState] | None = None,
    **integrator_kwargs: Any,
) -> NVTVRescaleState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.nvt_nose_hoover],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NVTNoseHooverState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NVTNoseHooverState] | None = None,
    on_finish: _OnFinish[NVTNoseHooverState] | None = None,
    **integrator_kwargs: Any,
) -> NVTNoseHooverState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.bxd_langevin],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[BoxedMDState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[BoxedMDState] | None = None,
    on_finish: _OnFinish[BoxedMDState] | None = None,
    **integrator_kwargs: Any,
) -> BoxedMDState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.npt_langevin],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTLangevinState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NPTLangevinState] | None = None,
    on_finish: _OnFinish[NPTLangevinState] | None = None,
    **integrator_kwargs: Any,
) -> NPTLangevinState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Literal[Integrator.npt_nose_hoover],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTNoseHooverState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NPTNoseHooverState] | None = None,
    on_finish: _OnFinish[NPTNoseHooverState] | None = None,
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
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[NPTCRescaleState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[NPTCRescaleState] | None = None,
    on_finish: _OnFinish[NPTCRescaleState] | None = None,
    **integrator_kwargs: Any,
) -> NPTCRescaleState: ...


@typing.overload
def integrate(
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Integrator,
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[MDState] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[MDState] | None = None,
    on_finish: _OnFinish[MDState] | None = None,
    **integrator_kwargs: Any,
) -> MDState: ...


@typing.overload
def integrate[T: SimState](
    system: StateLike,
    model: ModelLike,
    *,
    integrator: tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[T] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[T] | None = None,
    on_finish: _OnFinish[T] | None = None,
    **integrator_kwargs: Any,
) -> T: ...


def integrate[T: SimState](
    system: StateLike,
    model: ModelLike,
    *,
    integrator: Integrator | tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | Sequence[float] | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory: Recording[T] | None = None,
    batching: _Batching = None,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[T] | None = None,
    on_finish: _OnFinish[T] | None = None,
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
            (one filename per input system or for all) or ``in_memory`` (read its
            ``results``).
        batching: Settings or a fixed plan. None runs all systems in one batch, or in
            one batch per replica. Later calls with the same replicas reuse the
            memory limit that None found. Pass a new ``Batching`` to probe again.
        pbar (bool | dict[str, Any], optional): Show a progress bar. If a dict is given,
            it's passed to `tqdm` as kwargs.
        stop_when: Conditions that stop single systems, as a mapping from reasons to
            functions that return one boolean per system of the state they get. They
            are checked on the initial state and after every step. For example, stop
            each system that places five BXDE boundaries with
            ``{"five floors": lambda state: state.n_floors >= 5}``. Groups stop as
            one, and so do all systems of a batch if the model has
            ``requires_fixed_batch`` or a recorded quantity is stateful. Random draws
            of an unseeded state depend on which systems are left. With ``ProcessModel``
            replicas, conditions must be module-level functions.
        on_finish: Function that gets :class:`FinishedSystems` when a batch ends, once
            for each step where any stopped and once for the rest, e.g. to save them
            during a long run. It runs in this process and the run waits for it. The
            state is a copy.
        **integrator_kwargs: Settings of the integrator's init or step function

    Returns:
        T: Final state after integration
    """
    models, batching = _replicas(model, batching)
    model = models[0]
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        conditions = _conditions(stop_when)
        if n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}")
        unit_system = UnitSystem.metal
        given = _initial_state(system, model, trajectory, batching)
        initial_state = _multi_device.seeded(given, model)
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
        dt = unit_system.time * torch.as_tensor(
            timestep, dtype=initial_state.dtype, device=initial_state.device
        )
        _check_system_shape("timestep", dt, initial_state.n_systems)
        stop_together = model.requires_fixed_batch or bool(
            trajectory and trajectory.stateful
        )
        selects = bool(batching or (conditions and not stop_together))
        init_for_batch, step_for_batch = (
            _integrator_batch_kwargs(
                func,
                kwargs,
                dt,
                initial_state,
                batching=selects,
            )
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
        plan = _batch_plan(initial_state, models, batching)
        batches = (
            plan.split(initial_state)
            if plan
            else [(initial_state, list(range(initial_state.n_systems)))]
        )

        record = (
            stack.enter_context(trajectory.open(initial_state.n_systems))
            if trajectory
            else None
        )
        if record:
            record.check_resumable()
        initial_step = _determine_initial_step_for_integrate(record)

        progress = _progress_bar(
            stack,
            pbar if batching else False,
            total=initial_state.n_systems,
            desc="Integrate",
        )
        run_batch = functools.partial(
            _integrate_batch,
            init_func=init_func,
            step_func=step_func,
            init_for_batch=init_for_batch,
            step_for_batch=step_for_batch,
            kTs=kTs,
            n_steps=n_steps,
            initial_step=initial_step,
            conditions=conditions,
            stop_together=stop_together,
            batched=bool(batching),
            home=initial_state.device,
            # a bar per batch, which a process of its own couldn't draw for the caller
            pbar=not isinstance(model, ProcessModel) and pbar,
        )
        deliver = functools.partial(_deliver, on_finish)
        batches_done = _multi_device.map_batches(
            models, batches, run_batch, record, progress, deliver
        )

    finished = [*chain.from_iterable(batches_done)]
    stopped = _by_reason(finished)
    stopped.pop("completed", None)
    if stopped:
        logger.info("integrate: %s", _describe_stops(stopped, initial_state.n_systems))
    logger.info("integrate: complete")
    return _join(_in_order(finished, initial_state), model.device, given)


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


def _select_kwargs(
    system_indices: list[int],
    *,
    shared: dict[str, Any],
    indexed: dict[str, tuple[str, Any]],  # name -> scope and one value per entry
    states: SimState | None,  # locates the atoms and groups of indexed settings
) -> dict[str, Any]:
    """The shared settings and a batch's entries of the indexed ones, in its order."""
    if states is None:
        return shared
    indices = {"per-system": torch.as_tensor(system_indices, device=states.device)}
    selected = shared.copy()
    for name, (scope, value) in indexed.items():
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
) -> Callable[[list[int]], dict[str, Any]]:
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
    return functools.partial(
        _select_kwargs,
        shared=shared,
        indexed=indexed,
        states=states if indexed else None,
    )


def _forces_converged(
    state: MDState | OptimState, *, force_tol: float, include_cell_forces: bool | None
) -> torch.Tensor:
    """Whether each system's largest force, and cell force if any, is below a tol."""
    force_conv = ts.system_wise_max_force(state) < force_tol
    cell_forces = getattr(state, "cell_forces", None)
    if include_cell_forces is True and cell_forces is None:
        raise ValueError("cell_forces not found in state")
    if include_cell_forces is False or cell_forces is None:
        return force_conv
    return force_conv & (cell_forces.norm(dim=2).amax(dim=1) < force_tol)


def _energy_converged(state: OptimState, *, energy_tol: float) -> torch.Tensor:
    """Whether each system's energy changed by less than a tolerance in the last step."""
    return torch.abs(state.energy - state.last_energy) < energy_tol


def generate_force_convergence_fn(
    force_tol: float = 1e-1, *, include_cell_forces: bool | None = None
) -> Callable[..., torch.Tensor]:
    """Generate a force-based convergence function for optimize's convergence_fn.

    Args:
        force_tol (float): Force tolerance for convergence
        include_cell_forces (bool | None): Whether the `cell_forces` must be below
            force_tol too. By default, they must if the state has them, i.e. if the
            optimizer uses a cell filter. True raises if the state has none.

    Returns:
        Convergence function that returns one boolean per system of a state
    """
    return functools.partial(
        _forces_converged, force_tol=force_tol, include_cell_forces=include_cell_forces
    )


def generate_energy_convergence_fn(
    energy_tol: float = 1e-3,
) -> Callable[[OptimState], torch.Tensor]:
    """Generate an energy-based convergence function for optimize's convergence_fn.

    Args:
        energy_tol (float): Energy tolerance for convergence

    Returns:
        Convergence function that returns one boolean per system of a state
    """
    return functools.partial(_energy_converged, energy_tol=energy_tol)


# As for integrate, plus the cell optimizer states when a cell_filter is given
@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.gradient_descent],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellGradientDescentState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellGradientDescentState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[CellGradientDescentState] | None = None,
    on_finish: _OnFinish[CellGradientDescentState] | None = None,
    **optimizer_kwargs: Any,
) -> CellGradientDescentState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.gradient_descent],
    convergence_fn: Callable[[GradientDescentState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[GradientDescentState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[GradientDescentState] | None = None,
    on_finish: _OnFinish[GradientDescentState] | None = None,
    **optimizer_kwargs: Any,
) -> GradientDescentState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.fire],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellFireState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellFireState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[CellFireState] | None = None,
    on_finish: _OnFinish[CellFireState] | None = None,
    **optimizer_kwargs: Any,
) -> CellFireState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.fire],
    convergence_fn: Callable[[FireState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[FireState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[FireState] | None = None,
    on_finish: _OnFinish[FireState] | None = None,
    **optimizer_kwargs: Any,
) -> FireState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.lbfgs],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellLBFGSState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellLBFGSState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[CellLBFGSState] | None = None,
    on_finish: _OnFinish[CellLBFGSState] | None = None,
    **optimizer_kwargs: Any,
) -> CellLBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.lbfgs],
    convergence_fn: Callable[[LBFGSState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[LBFGSState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[LBFGSState] | None = None,
    on_finish: _OnFinish[LBFGSState] | None = None,
    **optimizer_kwargs: Any,
) -> LBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.bfgs],
    cell_filter: CellFilterArg,
    convergence_fn: Callable[[CellBFGSState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[CellBFGSState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[CellBFGSState] | None = None,
    on_finish: _OnFinish[CellBFGSState] | None = None,
    **optimizer_kwargs: Any,
) -> CellBFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Literal[Optimizer.bfgs],
    convergence_fn: Callable[[BFGSState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[BFGSState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[BFGSState] | None = None,
    on_finish: _OnFinish[BFGSState] | None = None,
    **optimizer_kwargs: Any,
) -> BFGSState: ...


@typing.overload
def optimize(
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer,
    convergence_fn: Callable[[OptimState], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[OptimState] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[OptimState] | None = None,
    on_finish: _OnFinish[OptimState] | None = None,
    **optimizer_kwargs: Any,
) -> OptimState: ...


@typing.overload
def optimize[T: OptimState](
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: Literal[True] = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[T] | None = None,
    on_finish: _OnFinish[T] | None = None,
    **optimizer_kwargs: Any,
) -> T: ...


@typing.overload
def optimize[T: OptimState](
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: bool,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[T] | None = None,
    on_finish: _OnFinish[OptimState] | None = None,
    **optimizer_kwargs: Any,
) -> OptimState: ...


def optimize[T: OptimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    batching: Batching | None = None,
    keep_optimizer_state: bool = True,
    pbar: bool | dict[str, Any] = False,
    stop_when: _Conditions[T] | None = None,
    on_finish: _OnFinish[OptimState] | None = None,
    **optimizer_kwargs: Any,
) -> OptimState:
    """Optimize a system using a model and optimizer.

    With ``batching``, pending optimizer groups take the room of those that converge.
    ``ProcessModel`` replicas, one per device, draw them from a shared queue, so batches
    can differ between runs. Each group keeps its convergence interval and step limit,
    and the result is returned in input order on the first replica's device.
    Convergence criteria should be independent of other groups in the batch.

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface | Sequence[ProcessModel]): Model, or one
            ``ProcessModel`` replica per device
        optimizer (Optimizer | tuple): Optimization algorithm function
        convergence_fn (Callable | None): Condition for convergence, a function that
            returns one boolean per system of the state it gets, whose ``last_energy``
            holds the energies before the last step. Defaults to an energy convergence
            with ``energy_tol=1e-3``. With a built-in optimizer, the systems of a resumed
            state are also checked before they step, on energies and forces from this
            model, so those that converged in the earlier run take no further step. With
            trajectory files, which continue its step count, this needs a step that
            is a multiple of ``steps_between_swaps``.
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system or for all) or ``in_memory`` (read its
            ``results``).
        batching: Settings for dynamic replacement of converged groups.
            None runs one batch per device. Later calls with the same replicas reuse
            the memory limit that None found. Pass a new ``Batching`` to probe again.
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
        stop_when: Conditions that stop single systems, e.g. before a collapsing cell
            fills the memory, as a mapping from reasons to functions that return one
            boolean per system of the state they get::

                {"collapsed": lambda state: state.volume / state.n_atoms_per_system < 5}

            They are checked along with convergence, every ``steps_between_swaps``
            steps, and win over it. Optimizer groups stop as one. Systems with
            non-finite positions or forces always stop, as "diverged". With
            ``ProcessModel`` replicas, conditions must be module-level functions.
        on_finish: Function that gets the :class:`FinishedSystems` that leave a batch at
            the same check, e.g. to save them during a long run. It runs in this process
            and the run waits for it. The state is a copy.
        **optimizer_kwargs: Keyword arguments for the optimizer's init function, which
            stores every setting on the state (e.g. ``cell_filter``, ``fire_flavor``,
            ``max_step``), pressures in bar and FIRE's timesteps in internal units.
            Settings that take one value per system or optimizer group may be tensors
            in the order of ``system``. A ``system`` that is already this optimizer's
            state resumes with its stored settings, and passing settings with it raises:
            initialize ``SimState.from_state(system)`` instead. Custom (init, step)
            tuples continue from any optimizer state unless kwargs are given.

    Returns:
        T: Optimized system state

    Notes:
        The state is returned even if max_steps was reached before
        `convergence_fn` was satisfied, or a system was stopped. A warning says so,
        and `on_finish` tells the reason for each system.
    """
    if convergence_fn is None:
        convergence_fn = generate_energy_convergence_fn(energy_tol=1e-3)
    elif not callable(convergence_fn):
        raise TypeError(f"convergence_fn must be callable, got {convergence_fn!r}")
    conditions = {
        "diverged": _diverged,
        **_conditions(stop_when),
        "converged": functools.partial(_group_converged, convergence_fn),
    }

    models, batching = _replicas(model, batching)
    model = models[0]
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        if steps_between_swaps < 1:  # a swap without steps would never retire a system
            raise ValueError(
                f"steps_between_swaps must be positive, got {steps_between_swaps}"
            )
        if trajectory and trajectory.stateful:
            raise ValueError(
                "optimize retires converged systems from the batch, so it can't drive "
                "stateful quantities"
            )
        given = ts.initialize_state(system, torch.device("cpu"), model.dtype)
        # built-in optimizers draw nothing
        custom = not isinstance(optimizer, Optimizer)
        initial_state = _multi_device.seeded(given, model) if custom else given
        logger.info(
            "optimize: n_systems=%d, max_steps=%d, optimizer=%s",
            initial_state.n_systems,
            max_steps,
            optimizer,
        )
        if isinstance(optimizer, Optimizer):
            init_fn, step_fn = OPTIMIZER_REGISTRY[optimizer]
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
        if initial_state.n_systems > 1 or batching is not None:
            _require_reorderable_model(model)
        if not isinstance(batching, Batching | None):
            raise TypeError(
                "optimize takes batching=None or Batching: it refills batches "
                f"dynamically and can't use a fixed plan, got a {type(batching).__name__}"
            )
        if isinstance(optimizer, Optimizer):
            resume = _resumes_optimizer_state(initial_state, optimizer, optimizer_kwargs)
        else:
            resume = isinstance(initial_state, OptimState) and not optimizer_kwargs
        _check_optimizer_kwargs(optimizer, init_fn, optimizer_kwargs)
        scopes = _kwarg_scopes(cell_filter_settings) | _kwarg_scopes(init_fn)
        units = _unit_kwargs(cell_filter_settings) | _unit_kwargs(init_fn)
        _convert_units(optimizer_kwargs, units, scopes, initial_state)
        init_for_batch = _prepare_batch_kwargs(optimizer_kwargs, scopes, initial_state)
        if optimizer_kwargs.get("cell_filter") is not None and not custom:
            # raises for invalid values, before the files of an earlier run are replaced
            settings = init_for_batch(list(range(initial_state.n_systems)))
            cell_filter_settings(
                initial_state, **_accepted(settings, cell_filter_settings)
            )
        policy = batching or Batching(max_atoms=initial_state.n_atoms)
        budget = policy._budget(initial_state, models)  # noqa: SLF001
        replicas = [_InFlightBatches[Any](initial_state, budget)]
        if len(models) > 1:
            replicas = replicas[0]._replicas(budget.pack()[: len(models)])  # noqa: SLF001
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
            resume=resume,
            # the outputs of a built-in optimizer's state, which the runner knows
            refresh=isinstance(optimizer, Optimizer),
            init_fn=init_fn,
            init_for_batch=init_for_batch,
            step=step,
            step_fn=step_fn,
            conditions=conditions,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            keep_optimizer_state=keep_optimizer_state,
        )
        finished = _multi_device.run_in_flight(
            models,
            replicas,
            record,
            run,
            progress,
            functools.partial(_deliver, on_finish),
        )
    stopped = _by_reason(finished)
    stopped.pop("converged", None)
    if unconverged := stopped.pop("max_steps", []):
        n_unconverged = initial_state.group_idx[unconverged].unique().numel()
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{n_unconverged} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)
    if stopped:
        msg = _describe_stops(stopped, initial_state.n_systems)
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    result = _join(_in_order(finished, initial_state), model.device, given)
    logger.info("optimize: complete, %d systems returned", result.n_systems)
    return result


def _run_in_flight[T: OptimState](  # noqa: C901, PLR0915
    model: ModelInterface,
    record: _Recorder[T] | None,
    batches: _RunningBatch[T],
    *,
    resume: bool,
    refresh: bool,
    init_fn: Callable[..., T],
    init_for_batch: Callable[[list[int]], dict[str, Any]],
    step: torch.Tensor,
    step_fn: Callable[..., T],
    conditions: _Conditions[T],
    max_steps: int,
    steps_between_swaps: int,
    keep_optimizer_state: bool,
) -> Generator[
    tuple[list[int], FinishedSystems[OptimState] | None], tuple[Any, ...], None
]:
    """Optimize a changing batch until no groups are left.

    ``step`` counts each system's steps on the CPU and is updated in place. Convergence
    is checked at its multiples of ``steps_between_swaps`` and at ``max_steps``, once
    per step, so systems that resume at such a step are checked before they go on.

    Yields:
        The groups the batch kept, and the systems that retired, on the CPU, when any
        did or others may still join. The reply holds those that join.
    """
    device = normalized_device(model.device)
    checked = torch.empty_like(step)  # the step of each system's last check

    def start(state: T, indices: list[int]) -> T:
        """Initialize or resume arriving systems and record step zero in new files."""
        state = to_device(state, device)
        if not resume:
            kwargs = to_device(init_for_batch(indices), device)
            state = detach_state_graph(init_fn(state=state, model=model, **kwargs))
            # A new optimization has taken no step, whatever the input state had. States
            # of custom functions that aren't an OptimState hold this as an extra.
            last_energy = torch.full_like(state.energy, torch.inf)
            state = state.from_state(state, last_energy=last_energy)
        elif refresh:
            # The energies and forces may be another model's or older than the
            # positions, and decide whether the systems step at all.
            _update_optimizer_state(state, model)
        # Convergence can't be judged without a step, nor on outputs that may be
        # another model's.
        judge = state.last_energy.isfinite().cpu() & refresh
        checked[indices] = torch.where(judge, -1, step[indices])
        if record:
            previous = record.steps_at_open
            fresh = [
                pos
                for pos, idx in enumerate(indices)
                if not previous or previous[idx] is None
            ]
            if fresh:
                record.select([indices[pos] for pos in fresh])
                record(state if len(fresh) == len(indices) else state[fresh], 0)
        return state

    state: T | None = batches.refill(None, initialize=start)
    names = ["max_steps", *reversed(conditions)]
    while state is not None:
        indices = batches.system_indices(batches.current_idx)
        if record:
            record.select(indices)
        active = step[indices]
        until_check = steps_between_swaps - active % steps_between_swaps
        out_of_steps = active >= max_steps
        due = (until_check == steps_between_swaps) | out_of_steps
        due &= checked[indices] != active
        if not (due | out_of_steps).any():
            # Finding the next check here avoids a host-device sync on every step.
            budget = min(int(until_check.min()), max_steps - int(active.max()))
            for _ in range(budget):
                _check_stop()
                # a step may update it in place, and its graph holds memory
                last_energy = state.energy.detach().clone()
                state = step_fn(state=state, model=model)
                state.last_energy = last_energy
                active += 1
                if record:
                    record(state, active.tolist())
            step[indices] = active
            continue

        checked[indices] = active
        # A group steps as one and retires when any member runs out of steps. Members
        # whose files end at different steps are due at different times.
        exceeded, judged = (
            _any_per_group(flags, state)[state.group_idx] for flags in (out_of_steps, due)
        )
        codes = _first_met(state, conditions) * judged
        # Rebind and delete, or the device holds the last batch while others join it.
        leaves = exceeded | (codes > 0)
        state, retired = batches.retire(state, leaves)
        done = None
        if retired is not None:
            indices = batches.system_indices(batches.retired_idx[-retired.n_groups :])
            steps = step[indices].tolist()
            if record:
                # Flush final samples even if initializing the next batch fails.
                record.finish_systems(indices, retired, steps)
            kept = retired if keep_optimizer_state else OptimState.from_state(retired)
            done = FinishedSystems(
                system_indices=indices,
                state=to_device(kept, torch.device("cpu")),
                steps=steps,
                reasons=[names[code] for code in codes[leaves].tolist()],
            )
            del kept, retired
        # a check without a swap asks the caller for nothing once no groups are left
        if batches.pending or done:
            batches.admitted, batches.pending = yield batches.current_idx, done
        state = batches.refill(state, initialize=start)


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
        if not torch.is_tensor(value) or value.shape[:1] not in {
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
    """Move a batch's properties in place, together as each move has a cost."""
    for key, first in props[0].items():
        if first.device != device:
            parts = [system_props[key] for system_props in props]
            moved = torch.cat(parts).to(device).split(list(map(len, parts)))
            for system_props, part in zip(props, moved, strict=True):
                system_props[key] = part
    return props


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


def _evaluate_batch(
    model: ModelInterface,
    batch_state: SimState,
    system_indices: list[int],
    record: _Recorder[StaticState],
    *,
    home: torch.device,  # where the properties wait for those of the other batches
) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
    """Evaluate and record one batch, returning its systems and their properties."""
    model_outputs = model(batch_state)
    if system_indices:
        record.select(system_indices)
        # a graph the model doesn't mean to keep would hold the batch's memory
        if not getattr(model, "retain_graph", False):
            model_outputs = {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in model_outputs.items()
            }
    static_state = StaticState.from_state(
        state=batch_state,
        energy=model_outputs["energy"],
        # Scoped tensors must be splittable even when this prediction is absent.
        _model_forces=model_outputs.get("forces", batch_state.positions[:, :0]),
        _model_stress=model_outputs.get("stress", batch_state.cell[:, :0]),
    )
    static_state.store_model_extras(model_outputs)
    props = record(static_state, 0, model_outputs=model_outputs)
    _add_extra_model_outputs(props, model_outputs, static_state)
    return system_indices, _move_props(props, home)


def static(
    system: StateLike,
    model: ModelLike,
    *,
    trajectory: Recording[StaticState] | None = None,
    batching: _Batching = None,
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
            (one filename per input system or for all) or ``in_memory`` (read its
            ``results``).
        batching: Settings or a fixed plan. None runs all systems in one batch, or in
            one batch per replica. Later calls with the same replicas reuse the
            memory limit that None found. Pass a new ``Batching`` to probe again.
        pbar (bool | dict[str, Any], optional): Show a progress bar.
            Only works with batching in an interactive shell. If a dict is given,
            it's passed to `tqdm` as kwargs.

    Returns:
        list[dict[str, torch.Tensor]]: Maps of property names to tensors for all batches
    """
    models, batching = _replicas(model, batching)
    model = models[0]
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        if trajectory and not all(sch.due(0) for sch in trajectory.schedules):
            raise ValueError("static records step 0 only, so every schedule must be due")
        state = _initial_state(system, model, trajectory, batching)
        logger.info("static: n_systems=%d", state.n_systems)
        plan = _batch_plan(state, models, batching)
        batches = plan.split(state) if plan else [(state, [])]

        if trajectory is None:
            predictions = []
            if model.compute_forces:
                predictions.append(qty.model.forces)
            if model.compute_stress:
                predictions.append(qty.model.stress)
            schedule = every(1, qty.potential_energy, *predictions)
            trajectory = Recording(filenames=(), schedules=(schedule,))
        record = stack.enter_context(trajectory.open(state.n_systems))

        progress = _progress_bar(
            stack, pbar if batching else False, total=state.n_systems, desc="Static"
        )
        run_batch = functools.partial(_evaluate_batch, home=state.device)
        results = _multi_device.map_batches(models, batches, run_batch, record, progress)
        original_indices = [idx for indices, _ in results for idx in indices]
        device = normalized_device(model.device)
        all_props = [
            props
            for _, batch_props in results
            for props in _move_props(batch_props, device)
        ]

    return _sorted_by_index(original_indices, all_props) if batching else all_props
