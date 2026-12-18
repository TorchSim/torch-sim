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
    BinningAutoBatcher,
    InFlightAutoBatcher,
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
    _check_langevin_targets,
    _check_system_shape,
    _npt_langevin_step,
    npt_langevin_step,
)
from torch_sim.integrators.nve import NVEState
from torch_sim.integrators.nvt import NVTNoseHooverState, NVTVRescaleState
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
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
from torch_sim.optimizers.cell_filters import CellFilterArg, cell_filter_settings
from torch_sim.recording import Recording, every
from torch_sim.recording import quantities as qty
from torch_sim.recording._writer import _Recorder, _splitter
from torch_sim.state import (
    _CANONICAL_MODEL_KEYS,
    SimState,
    _atom_indices,
    detach_state_graph,
)
from torch_sim.typing import ModelLike, ScopeAnnotation, StateLike, scope_from_annotation
from torch_sim.units import UnitSystem, unit_factor_from_annotation


logger = logging.getLogger(__name__)


def _require_reorderable_model(model: ModelInterface) -> None:
    """Reject order-dependent potentials before splitting or retiring systems."""
    if model.requires_fixed_batch:
        raise ValueError(
            f"{type(model).__name__} depends on the original system order. "
            "Disable autobatching or optimize systems individually."
        )


def _configure_batches_iterator(
    state: SimState,
    models: list[ModelInterface],
    *,
    autobatcher: BinningAutoBatcher | bool,
) -> BinningAutoBatcher[SimState] | list[tuple[SimState, list[int]]]:
    """Batches to run: the loaded autobatcher, or the whole state as one batch."""
    if autobatcher is False:
        return [(state, [])]
    _require_reorderable_model(models[0])
    if autobatcher is True:
        autobatcher = BinningAutoBatcher[SimState](
            model=_multi_device.probe_model(models), max_memory_padding=0.9
        )
    if not isinstance(autobatcher, BinningAutoBatcher):
        autobatcher_type = type(autobatcher).__name__
        raise TypeError(
            f"Invalid {autobatcher_type=}, must be bool or BinningAutoBatcher."
        )
    autobatcher.load_states(state)
    return autobatcher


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
) -> Callable[[list[int]], dict[str, Any]]:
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


def _snapshot_predictions(state: SimState, batcher: BinningAutoBatcher | list) -> None:
    """Keep predictions before another bin reuses the model's output buffers."""
    if not isinstance(batcher, BinningAutoBatcher) or len(batcher.index_bins) == 1:
        return
    # Copy just predictions, not the entire state (e.g. a dense optimizer Hessian).
    for name in (*_CANONICAL_MODEL_KEYS, "_model_forces", "_model_stress"):
        if isinstance(value := vars(state).get(name), torch.Tensor):
            vars(state)[name] = value.clone()
    for extras in (state.atom_extras, state.system_extras):
        for key in extras.keys() & state._model_output_keys:  # noqa: SLF001
            extras[key] = extras[key].clone()


def _progress_bar(
    stack: contextlib.ExitStack,
    pbar: bool | dict[str, Any],  # noqa: FBT001
    *,
    total: int,
    desc: str,
) -> tqdm | None:
    """Progress bar over all systems, configured by the runners' ``pbar`` argument."""
    if not pbar:
        return None
    pbar_kwargs = pbar if isinstance(pbar, dict) else {}
    return stack.enter_context(
        tqdm(total=total, **{"desc": desc, "disable": None, **pbar_kwargs})
    )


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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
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
    autobatcher: BinningAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    stop_when: Callable[[T], bool] | None = None,
    **integrator_kwargs: Any,
) -> T:
    """Simulate a system using a model and integrator.

    Each kwarg goes to the integrator function that takes it, the init (e.g. ``tau_p``,
    ``chain_length``) or the step (e.g. ``external_pressure``, ``gamma``), and a kwarg
    neither takes raises. Settings that take one value per system follow their systems
    into the autobatcher's batches.

    A state returned by an earlier call with the same integrator continues that run
    without running the init again: its momenta, thermostat and barostat variables,
    init settings and random stream carry over, so two calls of n steps match one of
    2n. ``temperature``, ``timestep`` and the step kwargs are those of the new call,
    while init kwargs raise: write a stored setting on the state instead, in internal
    units, e.g. ``state.tau_p = 0.5 * ts.units.MetalUnits.time``. Defaults derived
    from the timestep (e.g. ``tau_p``) keep the first call's timestep, and resuming
    re-evaluates the model, so positions edited between calls take effect.
    With an autobatcher, batches after the first get new random seeds on each call,
    so a stochastic integrator then continues with different noise.

    With one replica per device, workers draw the next batch as they finish. Seeds
    and settings follow each batch. Different device types can draw different noise
    from the same seed. To use more devices, lower the autobatcher's
    ``max_memory_scaler`` so there is at least one batch per device. The result is
    returned on the first replica's device. Custom callbacks must be thread-safe.

    Args:
        system (StateLike): Input system to simulate
        model (ModelInterface | Sequence[ModelInterface]): Model, or replicas of one
            model on different devices, which need an autobatcher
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
        autobatcher (BinningAutoBatcher | bool): Optional autobatcher to use
        pbar (bool | dict[str, Any], optional): Show a progress bar. If a dict is given,
            it's passed to `tqdm` as kwargs.
        stop_when: Stop the whole run when this predicate returns true on the
            initial state or after any step. Requires autobatching to be disabled.
            For example, stop BXDE after any system places five boundaries with
            ``lambda state: bool((state.n_floors >= 5).any())``.
        **integrator_kwargs: Settings of the integrator's init or step function

    Returns:
        T: Final state after integration
    """
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        models = _multi_device.as_replicas(model, autobatcher=autobatcher)
        model = models[0]
        if stop_when is not None and autobatcher:
            raise ValueError("stop_when requires autobatcher=False and a single model")
        if trajectory and trajectory.stateful and autobatcher:
            raise ValueError(
                "Stateful quantities must see one fixed batch, use autobatcher=False "
                "and a single model"
            )
        if n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {n_steps}")
        unit_system = UnitSystem.metal

        initial_state: SimState = ts.initialize_state(system, model.device, model.dtype)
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
            torch.as_tensor(
                timestep, dtype=initial_state.dtype, device=initial_state.device
            )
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
            _integrator_batch_kwargs(
                func,
                kwargs,
                initial_state,
                batching=bool(autobatcher),
            )
            for kwargs, func in ((init_kwargs, init_func), (step_kwargs, step_func))
        )
        if step_func is npt_langevin_step:
            _check_langevin_targets(kTs, step_kwargs["external_pressure"])
            step_func = _npt_langevin_step
        batch_iterator = _configure_batches_iterator(
            initial_state, models, autobatcher=autobatcher
        )

        record = (
            stack.enter_context(trajectory.open(initial_state.n_systems))
            if trajectory
            else None
        )
        if record:
            record.check_resumable()
        initial_step = _determine_initial_step_for_integrate(record)

        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        tqdm_pbar = (
            _progress_bar(stack, pbar, total=initial_state.n_systems, desc="Integrate")
            if autobatcher
            else None
        )

        def run_batch(
            model: ModelInterface,
            batch_state: SimState,
            system_indices: list[int],
            record: _Recorder[T] | None,
        ) -> T:
            """Integrate one batch with its own settings and recorder."""
            device = batch_state.device
            batch_kT = kTs
            if system_indices and kTs.ndim == 2 and kTs.shape[1] > 1:
                batch_kT = kTs[:, system_indices]
            # Broadcast only after slicing and transferring the compact schedule.
            batch_kT = batch_kT.to(device)
            if batch_kT.ndim == 2:
                batch_kT = batch_kT.expand(max(n_steps, 1), batch_state.n_systems)
            else:
                batch_kT = batch_kT.expand(max(n_steps, 1))
            batch_dt = dt[system_indices] if system_indices and dt.numel() > 1 else dt
            inputs = {"dt": batch_dt.to(device), "kT": batch_kT[0]}
            batch_init_kwargs = init_for_batch(system_indices)
            batch_step_kwargs = step_for_batch(system_indices)
            if device != initial_state.device:
                batch_init_kwargs = _multi_device.to_device(batch_init_kwargs, device)
                batch_step_kwargs = _multi_device.to_device(batch_step_kwargs, device)
            state = init_func(
                state=batch_state,
                model=model,
                **{key: inputs[key] for key in init_keys},
                **batch_init_kwargs,
            )
            if record and autobatcher:
                record.select(system_indices)
            _write_initial_state(record, state)
            budget = 0 if stop_when is not None and stop_when(state) else n_steps
            steps = range(initial_step, initial_step + budget)
            if len(models) == 1 and pbar is not False:
                desc = (
                    f"Batch systems {system_indices}" if system_indices else "Integrate"
                )
                steps = tqdm(steps, **{"desc": desc, "leave": False, **pbar_kwargs})
            for step in steps:
                _multi_device.check_stop()
                inputs["kT"] = batch_kT[step - initial_step]
                state = step_func(
                    state=state,
                    model=model,
                    **{key: inputs[key] for key in step_keys},
                    **batch_step_kwargs,
                )
                stop = stop_when is not None and stop_when(state)
                if record:
                    record(state, step, final=stop or step == initial_step + n_steps - 1)
                if stop:
                    break
            _snapshot_predictions(state, batch_iterator)
            if tqdm_pbar:
                with tqdm_pbar.get_lock():
                    tqdm_pbar.update(state.n_systems)
            return state

        final_states = _multi_device.map_batches(
            models, batch_iterator, run_batch, record
        )

    if isinstance(batch_iterator, BinningAutoBatcher):
        reordered = batch_iterator.restore_original_order(final_states)
        result = ts.concatenate_states(reordered)
        logger.info("integrate: complete, %d systems returned", result.n_systems)
        return result

    logger.info("integrate: complete")
    return final_states[0]


def _configure_in_flight_autobatcher(
    state: SimState,
    model: ModelInterface,
    *,
    autobatcher: InFlightAutoBatcher | bool,
) -> InFlightAutoBatcher:
    """The in-flight autobatcher for optimize, which caps the steps itself.

    The batcher's own ``max_iterations`` is cleared: it counts the swaps of one call,
    so it would retire resumed systems at the wrong step, and without a warning.
    Without autobatching, all systems fit into a single batch.
    """
    if isinstance(autobatcher, InFlightAutoBatcher):
        autobatcher.max_iterations = None
        return autobatcher
    if not isinstance(autobatcher, bool):
        autobatcher_type = type(autobatcher).__name__
        cls_name = InFlightAutoBatcher.__name__
        raise TypeError(f"Invalid {autobatcher_type=}, must be bool or {cls_name}.")
    return InFlightAutoBatcher(
        model=model,
        max_memory_scaler=None if autobatcher else state.n_atoms + 1,
        memory_scales_with=model.memory_scales_with if autobatcher else "n_atoms",
        max_memory_padding=0.9,
    )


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

    def select(system_indices: list[int]) -> dict[str, Any]:
        if not indexed:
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

    return select


def _chunked_apply[T: SimState](
    fn: Callable[..., T],
    states: SimState,
    models: list[ModelInterface],
    init_kwargs: dict[str, Any],
    **batcher_kwargs: Any,
) -> tuple[T, float | None]:
    """Apply a function to a state in autobatched chunks, so large inputs fit in memory.

    Args:
        fn (Callable): The state function to apply
        states (SimState): The states to apply the function to
        models (list[ModelInterface]): The model replicas whose devices share the
            chunks
        init_kwargs (dict[str, Any]): Unpacked into state init function. Tensors of
            kwargs annotated ``PerSystemArg``/``PerGroupArg`` are sliced to each batch.
        **batcher_kwargs: Additional keyword arguments for the autobatcher

    Returns:
        tuple[T, float | None]: A state with the function applied, and the
            max_memory_scaler of the autobatcher, given or estimated, so that
            callers can reuse it instead of estimating it again.
    """
    autobatcher = BinningAutoBatcher(
        model=_multi_device.probe_model(models), **batcher_kwargs
    )
    autobatcher.load_states(states)
    # optimizer inits forward their extra kwargs to the cell filter init
    kwarg_scopes = _kwarg_scopes(cell_filter_settings) | _kwarg_scopes(fn)
    init_for_batch = _prepare_batch_kwargs(init_kwargs, kwarg_scopes, states)

    def run_batch(
        model: ModelInterface,
        system: SimState,
        system_indices: list[int],
        _record: None,
    ) -> T:
        kwargs = init_for_batch(system_indices)
        if system.device != states.device:
            kwargs = _multi_device.to_device(kwargs, system.device)
        # Holding a graph-carrying energy (e.g. UMA) would pin the entire forward
        # graph of every bin until the device fills.
        state = detach_state_graph(fn(model=model, state=system, **kwargs))
        _snapshot_predictions(state, autobatcher)
        return state

    initialized_states = _multi_device.map_batches(models, autobatcher, run_batch, None)
    ordered_states = autobatcher.restore_original_order(initialized_states)
    return ts.concatenate_states(ordered_states), autobatcher.max_memory_scaler


def generate_force_convergence_fn[T: MDState | FireState](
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

    def convergence_fn(
        state: T,
        last_energy: torch.Tensor | None = None,  # noqa: ARG001
    ) -> torch.Tensor:
        """Per-system convergence mask of shape (n_systems,)."""
        force_conv = ts.system_wise_max_force(state) < force_tol

        if include_cell_forces:
            if (cell_forces := getattr(state, "cell_forces", None)) is None:
                raise ValueError("cell_forces not found in state")
            cell_forces_norm, _ = cell_forces.norm(dim=2).max(dim=1)
            cell_force_conv = cell_forces_norm < force_tol
            return force_conv & cell_force_conv

        return force_conv

    return convergence_fn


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

    def convergence_fn(state: T, last_energy: torch.Tensor) -> torch.Tensor:
        """Per-system convergence mask of shape (n_systems,)."""
        return torch.abs(state.energy - last_energy) < energy_tol

    return convergence_fn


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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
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
    autobatcher: InFlightAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> T: ...


def optimize[T: OptimState](
    system: StateLike,
    model: ModelLike,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory: Recording[T] | None = None,
    autobatcher: InFlightAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> T:
    """Optimize a system using a model and optimizer.

    With one replica per device, workers draw optimizer groups from a shared
    queue as their own groups converge. Each group keeps its convergence interval
    and step limit. Batch composition can change between runs. The result is
    returned in input order on the first device. Callbacks must be thread-safe
    and convergence criteria should be independent of other groups in the batch.

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface | Sequence[ModelInterface]): Model, or replicas of one
            model on different devices, which need an autobatcher
        optimizer (Optimizer | tuple): Optimization algorithm function
        convergence_fn (Callable | None): Condition for convergence, should return a
            boolean tensor of length n_systems. Defaults to an energy convergence
            with ``energy_tol=1e-3``.
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system) or ``in_memory`` (read its ``results``).
        autobatcher (InFlightAutoBatcher | bool): Optional autobatcher to use. If
            False, the system will assume
            infinite memory and will not batch, but will still remove converged
            structures from the batch. If True, the system will estimate the memory
            available and batch accordingly. If a InFlightAutoBatcher, the system
            will use the provided autobatcher, but will clear its max_iterations,
            since max_steps alone caps the steps.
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
        models = _multi_device.as_replicas(model, autobatcher=autobatcher)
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
        initial_state = ts.initialize_state(system, model.device, model.dtype)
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
        if initial_state.n_systems > 1 or autobatcher is not False:
            _require_reorderable_model(model)
        autobatcher = _configure_in_flight_autobatcher(
            initial_state, _multi_device.probe_model(models), autobatcher=autobatcher
        )

        if isinstance(optimizer, Optimizer):
            resume = _resumes_optimizer_state(initial_state, optimizer, optimizer_kwargs)
        else:
            resume = isinstance(initial_state, OptimState) and not optimizer_kwargs
        if resume:
            state = typing.cast("T", initial_state)  # this optimizer's own state
        else:
            logger.info(
                "optimize: initializing optimizer state via chunked apply "
                "(BinningAutoBatcher); InFlightAutoBatcher will be used for optimization"
            )
            # The in-flight batcher reuses the limit estimated for the init, instead of
            # probing the same systems again
            state, autobatcher.max_memory_scaler = _chunked_apply(
                init_fn,
                initial_state,
                models,
                init_kwargs=optimizer_kwargs,
                max_memory_scaler=autobatcher.max_memory_scaler,
                memory_scales_with=autobatcher.memory_scales_with,
                cutoff=autobatcher.cutoff,
                memory_scaling_factor=autobatcher.memory_scaling_factor,
                max_atoms_to_try=autobatcher.max_atoms_to_try,
                oom_error_message=autobatcher.oom_error_message,
                max_memory_padding=autobatcher.max_memory_padding,
            )

        models = models[: state.n_groups]
        autobatcher.load_states(state, n_devices=len(models))
        record = (
            stack.enter_context(trajectory.open(state.n_systems)) if trajectory else None
        )
        initial_steps = _optimizer_steps(state, record)
        tqdm_pbar = _progress_bar(
            stack, pbar, total=initial_state.n_systems, desc="Optimize"
        )
        run = functools.partial(
            _run_in_flight,
            initial_steps=initial_steps,
            step=initial_steps.clone(),
            step_fn=step_fn,
            convergence_fn=convergence_fn,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            tqdm_pbar=tqdm_pbar,
        )
        final_states_ordered, n_unconverged = _multi_device.run_in_flight(
            models, autobatcher, record, run
        )
    if n_unconverged:
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{n_unconverged} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    result = ts.concatenate_states(final_states_ordered)
    logger.info("optimize: complete, %d systems returned", result.n_systems)
    return result


def _optimizer_steps[T: OptimState](
    state: T, record: _Recorder[T] | None
) -> torch.Tensor:
    """Start empty trajectories at step zero and resume each existing file separately."""
    if record:
        record.check_resumable()
        previous = record.steps_at_open
        if not previous or None in previous:
            for idx, single in enumerate(state.split()):
                if not previous or previous[idx] is None:
                    record.select([idx])
                    record(single, 0)
        if previous:
            return torch.tensor([last or 0 for last in previous], device="cpu")
    return torch.zeros(state.n_systems, dtype=torch.long, device="cpu")


def _run_in_flight[T: OptimState](  # noqa: C901
    autobatcher: InFlightAutoBatcher[T],
    model: ModelInterface,
    record: _Recorder[T] | None,
    *,
    initial_steps: torch.Tensor,
    step: torch.Tensor,
    step_fn: Callable[..., T],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor],
    max_steps: int,
    steps_between_swaps: int,
    tqdm_pbar: tqdm | None,
) -> tuple[list[T], torch.Tensor | int]:
    """Return retired groups in completion order and the unconverged count.

    Workers update disjoint entries of the shared CPU step counters. Checking
    the budget once per swap avoids a host-device synchronization on every step.
    """
    state: T | None = None
    all_converged_states: list[T] = []
    convergence_tensor = None
    n_unconverged: torch.Tensor | int = 0
    while True:
        next_state, newly_converged = autobatcher.next_batch(state, convergence_tensor)
        if tqdm_pbar:
            with tqdm_pbar.get_lock():
                tqdm_pbar.update(sum(group.n_systems for group in newly_converged))
        if record and newly_converged:
            # Finish retiring systems before switching to the new batch's files.
            indices = autobatcher.system_indices(
                autobatcher.completed_idx_og_order[-len(newly_converged) :]
            )
            finished = (system for group in newly_converged for system in group.split())
            for idx, single in zip(indices, finished, strict=True):
                record.finish_system(idx, single, int(step[idx]))
        all_converged_states.extend(newly_converged)
        if next_state is None:  # all states have converged
            return all_converged_states, n_unconverged
        state = next_state
        active_og_sys_idx = autobatcher.system_indices(autobatcher.current_idx)

        if record:
            record.select(active_og_sys_idx)

        active = step[active_og_sys_idx]
        elapsed = active - initial_steps[active_og_sys_idx]
        until_check = steps_between_swaps - elapsed % steps_between_swaps
        budget = min(int(until_check.min()), max_steps - int(active.max()))
        last_energy = None
        for offset in range(budget):
            _multi_device.check_stop()
            if offset == budget - 1:
                last_energy = state.energy.clone()  # models may reuse output buffers
            state = step_fn(state=state, model=model)
            if record:
                record(state, (active + offset + 1).tolist())
        if last_energy is not None:
            active += budget
            step[active_og_sys_idx] = active

        # A group steps as one and retires when any member runs out of steps.
        out_of_steps = _sum_per_system(
            (active >= max_steps).to(device=state.device, dtype=torch.long),
            state.group_idx,
            state.n_groups,
        )
        exceeded = (out_of_steps > 0)[state.group_idx]
        if last_energy is None:
            convergence_tensor = torch.zeros_like(exceeded)
        else:
            # A neighbor's step limit may have cut this swap short. Only test
            # systems that reached their own check interval or step limit.
            due = (until_check == budget).to(state.device) | exceeded
            convergence_tensor = convergence_fn(state, last_energy) & due
        # Retire systems that exceeded max steps from the batch, counting the
        # groups that retire unconverged
        unconverged = _sum_per_system(
            (exceeded & ~convergence_tensor).long(), state.group_idx, state.n_groups
        )
        n_unconverged = n_unconverged + (unconverged > 0).sum()  # stays on device
        convergence_tensor = convergence_tensor | exceeded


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


def static(  # noqa: C901
    system: StateLike,
    model: ModelLike,
    *,
    trajectory: Recording[StaticState] | None = None,
    autobatcher: BinningAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
) -> list[dict[str, torch.Tensor]]:
    """Run single point calculations on a batch of systems.

    Return one dictionary per system, including extra model outputs. By default
    return potential energy and the model's enabled forces and stress. An explicit
    recording selects the quantities to evaluate at step zero.

    With a list of model replicas, one per device, the autobatcher's batches are
    evaluated on all of their devices at once, and the properties are returned on the
    first replica's device.

    Args:
        system (StateLike): Input system to calculate properties for
        model (ModelInterface | Sequence[ModelInterface]): Model, or replicas of one
            model on different devices, which need an autobatcher
        trajectory: Optional recording schedule from ``torch_sim.recording.to_file``
            (one filename per input system) or ``in_memory`` (read its ``results``).
        autobatcher (BinningAutoBatcher | bool): Optional autobatcher to use for
            batching calculations
        pbar (bool | dict[str, Any], optional): Show a progress bar.
            Only works with an autobatcher in interactive shell. If a dict is given,
            it's passed to `tqdm` as kwargs.

    Returns:
        list[dict[str, torch.Tensor]]: Maps of property names to tensors for all batches
    """
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        models = _multi_device.as_replicas(model, autobatcher=autobatcher)
        model = models[0]
        if trajectory and trajectory.stateful and autobatcher:
            raise ValueError(
                "Stateful quantities must see one fixed batch, use autobatcher=False "
                "and a single model"
            )
        if trajectory and not all(sch.due(0) for sch in trajectory.schedules):
            raise ValueError("static records step 0 only, so every schedule must be due")
        state: SimState = ts.initialize_state(system, model.device, model.dtype)
        logger.info("static: n_systems=%d", state.n_systems)
        batch_iterator = _configure_batches_iterator(
            state, models, autobatcher=autobatcher
        )

        if trajectory is None:
            predictions = []
            if model.compute_forces:
                predictions.append(qty.model.forces)
            if model.compute_stress:
                predictions.append(qty.model.stress)
            schedule = every(1, qty.potential_energy, *predictions)
            trajectory = Recording(filenames=(), schedules=(schedule,))
        record = stack.enter_context(trajectory.open(state.n_systems))

        tqdm_pbar = (
            _progress_bar(stack, pbar, total=state.n_systems, desc="Static")
            if autobatcher
            else None
        )

        multiple_bins = (
            isinstance(batch_iterator, BinningAutoBatcher)
            and len(batch_iterator.index_bins) > 1
        )

        def run_batch(
            model: ModelInterface,
            sub_state: SimState,
            system_indices: list[int],
            record: _Recorder[StaticState],
        ) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
            if autobatcher:
                record.select(system_indices)

            model_outputs = model(sub_state)
            if multiple_bins:
                # A model may overwrite these buffers on its next call. Copy once
                # per batch before splitting the predictions into per-system views.
                model_outputs = {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in model_outputs.items()
                }
            static_state = StaticState.from_state(
                state=sub_state,
                energy=model_outputs["energy"],
                # Scoped tensors must be splittable even when this prediction is
                # absent.
                _model_forces=model_outputs["forces"]
                if "forces" in model_outputs
                else sub_state.positions[:, :0],
                _model_stress=model_outputs["stress"]
                if "stress" in model_outputs
                else sub_state.cell[:, :0],
            )
            static_state.store_model_extras(model_outputs)

            props = record(static_state, 0, model_outputs=model_outputs)
            _add_extra_model_outputs(props, model_outputs, static_state)
            if tqdm_pbar:
                with tqdm_pbar.get_lock():
                    tqdm_pbar.update(static_state.n_systems)
            return system_indices, props

        results = _multi_device.map_batches(models, batch_iterator, run_batch, record)
        original_indices = [idx for indices, _ in results for idx in indices]
        all_props = [props for _, batch_props in results for props in batch_props]

    if isinstance(batch_iterator, BinningAutoBatcher):
        return _sorted_by_index(original_indices, all_props)
    return all_props
