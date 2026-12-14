"""High level runners: molecular dynamics, optimization and static calculations."""

import contextlib
import functools
import inspect
import logging
import sys
import typing
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from tqdm import tqdm

import torch_sim as ts
from torch_sim import multi_device
from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _sorted_by_index,
)
from torch_sim.integrators import INTEGRATOR_REGISTRY, Integrator
from torch_sim.integrators.bxd import _check_bxd, bxd_langevin_step
from torch_sim.integrators.md import MDState, _check_stress, _update_from_model
from torch_sim.integrators.npt import _check_system_shape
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
from torch_sim.optimizers.cell_filters import cell_filter_settings
from torch_sim.state import (
    _CANONICAL_MODEL_KEYS,
    SimState,
    _atom_indices,
    detach_state_graph,
)
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.typing import ScopeAnnotation, StateLike, scope_from_annotation
from torch_sim.units import UnitSystem, unit_factor_from_annotation


logger = logging.getLogger(__name__)


def _configure_reporter(
    trajectory_reporter: dict[str, Any],
    *,
    properties: list[str] | None = None,
    prop_frequency: int = 10,
    state_frequency: int = 100,
) -> TrajectoryReporter:
    """Open the reporter a runner's ``trajectory_reporter`` dict describes."""
    possible_properties = {
        "potential_energy": lambda state: state.energy,
        "forces": lambda state: state.forces,
        "stress": lambda state: state.stress,
        "kinetic_energy": lambda state: ts.calc_kinetic_energy(
            velocities=state.velocities,
            masses=state.masses,
            system_idx=state.system_idx,
            n_systems=state.n_systems,
        ),
        "temperature": lambda state: state.calc_temperature(),
        "max_force": ts.system_wise_max_force,
    }

    prop_calculators = {
        prop: calculator
        for prop, calculator in possible_properties.items()
        if prop in (properties or ())
    }

    # a shallow copy, so the caller's dict keeps its keys and stateful calculators
    # (e.g. VelocityAutoCorrelation) stay the caller's objects
    trajectory_reporter = dict(trajectory_reporter)
    return TrajectoryReporter(
        prop_calculators=trajectory_reporter.pop(
            "prop_calculators", {prop_frequency: prop_calculators}
        ),
        state_frequency=trajectory_reporter.pop("state_frequency", state_frequency),
        **trajectory_reporter,
    )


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
    """Batches to run: the loaded autobatcher, or the whole state as one batch.

    Several model replicas share the batches of an autobatcher, which estimates the
    memory limit on the device with the least free memory.
    """
    if autobatcher is False:
        if len(models) > 1:
            raise ValueError("Several model replicas need an autobatcher")
        return [(state, [])]
    for replica in models:
        _require_reorderable_model(replica)
    if autobatcher is True:
        autobatcher = BinningAutoBatcher[SimState](
            model=multi_device.probe_model(models), max_memory_padding=0.9
        )
    if not isinstance(autobatcher, BinningAutoBatcher):
        autobatcher_type = type(autobatcher).__name__
        raise TypeError(
            f"Invalid {autobatcher_type=}, must be bool or BinningAutoBatcher."
        )
    autobatcher.load_states(state, n_devices=len(models))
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
    ``external_pressure`` fails before it touches the reporter's files.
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


def _resumed_steps(trajectory_reporter: TrajectoryReporter | None) -> list[int]:
    """Last step each file of a reporter holds (0 if empty), [] without files.

    Read from the files rather than the reporter's mode: a reporter the caller
    reopened or already wrote to holds steps too, and new ones must follow them.
    """
    if trajectory_reporter is None:
        return []
    return [step or 0 for step in trajectory_reporter.last_written_steps]


def _determine_initial_step_for_integrate(
    trajectory_reporter: TrajectoryReporter | None,
) -> int:
    """First step of an integration: 1, or one past the steps already on file."""
    last_steps = _resumed_steps(trajectory_reporter)
    if len(set(last_steps)) > 1:
        raise ValueError(
            f"Trajectory files have different last steps: {set(last_steps)}. "
            "Cannot resume integration from inconsistent states. "
            "You can truncate the trajectories to the same step using:\n\n"
            "    reporter.truncate_to_step(min(reporter.last_written_steps))\n\n"
            "before calling integrate again."
        )
    last_step = last_steps[0] if last_steps else 0
    if last_step > 0:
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
    """Turn the temperature into a tensor of shape (n_steps,) or (n_steps, n_systems)."""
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
        return temps.reshape(()).expand(n_steps)

    if temps.ndim == 2:
        if temps.shape[0] != n_steps:
            raise ValueError("Temperature's first dimension must be n_steps.")
        if temps.shape[1] not in {1, initial_state.n_systems}:
            raise ValueError("Temperature's second dimension must be 1 or n_systems.")
        return temps.expand(n_steps, initial_state.n_systems)

    if temps.shape[0] == initial_state.n_systems == n_steps:
        msg = (
            "n_systems is equal to n_steps. Interpreting temperature array of length "
            "n_systems as temperatures for each system, broadcasted over steps."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)
        return temps.unsqueeze(0).expand(n_steps, -1)  # (n_steps, n_systems)

    if temps.shape[0] == initial_state.n_systems:
        # Interpret as single-step multi-system temperatures → broadcast over steps
        return temps.unsqueeze(0).expand(n_steps, -1)  # (n_steps, n_systems)

    if temps.shape[0] == n_steps:
        return temps

    raise ValueError(
        f"Temperature length ({temps.shape[0]}) must be either:\n"
        f" - n_steps ({n_steps}), or\n"
        f" - n_systems ({initial_state.n_systems}), or\n"
        f" - 1 (scalar),\n"
        f"but got {temps.shape[0]}."
    )


def _write_initial_state(
    trajectory_reporter: TrajectoryReporter | None,
    state: SimState,
    model: ModelInterface,
) -> None:
    """Write the initial state as step 0 if every trajectory file is empty."""
    if trajectory_reporter and all(
        traj.last_written_step is None for traj in trajectory_reporter.trajectories
    ):
        trajectory_reporter.report(state, 0, model=model, force=True)


def _write_final_states_for_converged(
    trajectory_reporter: TrajectoryReporter,
    converged_states: list[SimState],
    og_indices: list[int],
    og_filenames: list[str] | None,
    model: ModelInterface,
    step: torch.Tensor,
) -> None:
    """Write the final frame of each newly converged system.

    ``optimize`` pops converged systems out of the batch mid-run and immediately
    repoints the reporter at the remaining systems, so a single final write before
    ``finish()`` would miss every system that converged earlier. This must therefore
    be called while the reporter still holds open handles to the batch the systems
    converged out of.

    Args:
        trajectory_reporter (TrajectoryReporter): Reporter of the optimization
        converged_states (list[SimState]): Newly converged single-system states
        og_indices (list[int]): Original index of each converged state
        og_filenames (list[str] | None): Full list of trajectory filenames, indexed
            by original system index, or None if the reporter writes no files
        model (ModelInterface): Model used for optimization
        step (torch.Tensor): Per-system step counter, indexed by original index.
            Holds the *next* step, so the final written step is ``step - 1``.
    """
    if og_filenames is None:
        return
    open_filenames = trajectory_reporter.filenames or []
    position = {str(name): idx for idx, name in enumerate(open_filenames)}
    for og_idx, converged_state in zip(og_indices, converged_states, strict=True):
        idx = position.get(str(og_filenames[og_idx]))
        if idx is None:  # file not currently open, cannot write without reopening
            continue
        trajectory_reporter.report_final_frame(
            idx, converged_state, int(step[og_idx]) - 1, model=model
        )


def _progress_bar(
    pbar: bool | dict[str, Any],  # noqa: FBT001
    *,
    total: int,
    desc: str,
) -> tqdm | None:
    """Progress bar over all systems, configured by the runners' ``pbar`` argument."""
    if not pbar:
        return None
    pbar_kwargs = pbar if isinstance(pbar, dict) else {}
    return tqdm(total=total, **{"desc": desc, "disable": None, **pbar_kwargs})


def _map_batches[R](
    models: list[ModelInterface],
    batcher: BinningAutoBatcher,
    run_batches: Callable[
        [ModelInterface, Iterable[tuple[SimState, list[int]]], TrajectoryReporter | None],
        list[R],
    ],
    trajectory_reporter: TrajectoryReporter | None,
) -> list[R]:
    """Run ``run_batches`` on every replica's device, with a reporter of its own.

    The caller's reporter has created its files. It closes them, so the workers can
    reopen the files of their batches, and keeps them listed, so its ``filenames`` and
    ``last_written_steps`` cover all systems after the run.

    Returns:
        list[R]: One result per batch in the batcher's order, states moved to the
            first replica's device.
    """
    if trajectory_reporter is not None:
        trajectory_reporter.finish()

    def work(
        model: ModelInterface, batches: Iterable[tuple[SimState, list[int]]]
    ) -> list[R]:
        with multi_device.worker_reporter(trajectory_reporter) as reporter:
            return run_batches(model, batches, reporter)

    device = models[0].device
    return [
        multi_device.state_to_device(result, device)
        if isinstance(result, SimState)
        else multi_device.to_device(result, device)
        for result in multi_device.map_batches(models, batcher, work)
    ]


def integrate[T: SimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelInterface | Sequence[ModelInterface],
    *,
    integrator: Integrator | tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float | torch.Tensor,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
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

    With a list of model replicas, one per device, the autobatcher's batches run on all
    of their devices at once, see :mod:`torch_sim.multi_device`. Each batch keeps its
    seed and settings wherever it runs, so the results equal a single-device run over
    the same batches. The state is returned on the first replica's device.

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
        trajectory_reporter (TrajectoryReporter | dict | None): Optional reporter for
            tracking trajectory. If a dict, will be passed to the TrajectoryReporter
            constructor.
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
        if isinstance(trajectory_reporter, TrajectoryReporter):
            stack.enter_context(trajectory_reporter)
        models = multi_device.as_replicas(model)
        model = models[0]
        if len(models) > 1:
            multi_device.check_calculators(trajectory_reporter)
        if stop_when is not None and autobatcher:
            raise ValueError("stop_when requires autobatcher=False")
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
        batch_iterator = _configure_batches_iterator(
            initial_state, models, autobatcher=autobatcher
        )

        # a reporter dict opens its files only now: in the default "w" mode that wipes
        # them, which a call rejected above must not do
        if isinstance(trajectory_reporter, dict):
            trajectory_reporter = stack.enter_context(
                _configure_reporter(
                    trajectory_reporter,
                    properties=["kinetic_energy", "potential_energy", "temperature"],
                )
            )
        initial_step = _determine_initial_step_for_integrate(trajectory_reporter)

        og_filenames = trajectory_reporter.filenames if trajectory_reporter else None

        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        tqdm_pbar = (
            _progress_bar(pbar, total=initial_state.n_systems, desc="Integrate")
            if autobatcher
            else None
        )

        def run_batches(
            model: ModelInterface,
            batches: Iterable[tuple[SimState, list[int]]],
            trajectory_reporter: TrajectoryReporter | None,
        ) -> list[T]:
            """Integrate each batch on the model's device."""
            final_states: list[T] = []
            for batch_state, system_indices in batches:
                device = batch_state.device
                batch_kT = (
                    kTs[:, system_indices]
                    if (system_indices and len(kTs.shape) == 2)
                    else kTs
                ).to(device)
                batch_dt = (
                    dt[system_indices] if system_indices and dt.numel() > 1 else dt
                ).to(device)
                inputs = {"dt": batch_dt, "kT": batch_kT[0]}
                state = init_func(
                    state=batch_state,
                    model=model,
                    **{key: inputs[key] for key in init_keys},
                    **multi_device.to_device(init_for_batch(system_indices), device),
                )
                batch_step_kwargs = multi_device.to_device(
                    step_for_batch(system_indices), device
                )

                # point the reporter at the files of the batch's systems
                if (
                    autobatcher
                    and trajectory_reporter is not None
                    and og_filenames is not None
                ):
                    trajectory_reporter.reopen_trajectories(
                        filenames=[og_filenames[i] for i in system_indices]
                    )

                _write_initial_state(trajectory_reporter, state, model)
                inner_pbar_kwargs = {
                    "disable": pbar is False or len(models) > 1,
                    "desc": f"Batch systems {system_indices}"
                    if system_indices
                    else "Integrate",
                    "leave": False,
                    **pbar_kwargs,
                }
                budget = 0 if stop_when is not None and stop_when(state) else n_steps
                for step in tqdm(
                    range(initial_step, initial_step + budget), **inner_pbar_kwargs
                ):
                    multi_device.check_stop()
                    inputs["kT"] = batch_kT[step - initial_step]
                    state = step_func(
                        state=state,
                        model=model,
                        **{key: inputs[key] for key in step_keys},
                        **batch_step_kwargs,
                    )

                    if trajectory_reporter:
                        trajectory_reporter.report(state, step, model=model)
                    if stop_when is not None and stop_when(state):
                        break

                # record the final state and properties in the files even off their
                # cadence grids (arrays that already hold the step are skipped)
                if budget and trajectory_reporter and trajectory_reporter.filenames:
                    trajectory_reporter.report(state, step, model=model, force=True)

                final_states.append(state)
                if tqdm_pbar:
                    with tqdm_pbar.get_lock():
                        tqdm_pbar.update(state.n_systems)
            return final_states

        if isinstance(batch_iterator, BinningAutoBatcher) and len(models) > 1:
            final_states = _map_batches(
                models, batch_iterator, run_batches, trajectory_reporter
            )
        else:
            final_states = run_batches(model, batch_iterator, trajectory_reporter)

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
            chunks. The autobatcher probes the one with the least free memory.
        init_kwargs (dict[str, Any]): Unpacked into state init function. Tensors of
            kwargs annotated ``PerSystemArg``/``PerGroupArg`` are sliced to each batch.
        **batcher_kwargs: Additional keyword arguments for the autobatcher

    Returns:
        tuple[T, float | None]: A state with the function applied, and the
            max_memory_scaler of the autobatcher, given or estimated, so that
            callers can reuse it instead of estimating it again.
    """
    autobatcher = BinningAutoBatcher(
        model=multi_device.probe_model(models), **batcher_kwargs
    )
    autobatcher.load_states(states, n_devices=len(models))
    # optimizer inits forward their extra kwargs to the cell filter init
    kwarg_scopes = _kwarg_scopes(cell_filter_settings) | _kwarg_scopes(fn)
    init_for_batch = _prepare_batch_kwargs(init_kwargs, kwarg_scopes, states)

    def run_batches(
        model: ModelInterface,
        batches: Iterable[tuple[SimState, list[int]]],
        _reporter: TrajectoryReporter | None = None,
    ) -> list[T]:
        # The bins are held until all are done. Models such as UMA return a
        # graph-carrying energy, so without detaching, each held bin would pin its
        # forward graph until the device fills. Only the values are read downstream.
        return [
            detach_state_graph(
                fn(
                    model=model,
                    state=system,
                    **multi_device.to_device(
                        init_for_batch(system_indices), system.device
                    ),
                )
            )
            for system, system_indices in batches
        ]

    if len(models) == 1:
        initialized_states = run_batches(models[0], autobatcher)
    else:
        initialized_states = _map_batches(models, autobatcher, run_batches, None)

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


def optimize[T: OptimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelInterface | Sequence[ModelInterface],
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
    autobatcher: InFlightAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    **optimizer_kwargs: Any,
) -> T:
    """Optimize a system using a model and optimizer.

    With a list of model replicas, one per device, all devices share the in-flight
    autobatcher's queue of systems, each taking the next systems as its own converge.
    Systems step independently of their batch-mates, so the results equal a
    single-device run up to floating point, unless a system shares a batch with one
    that runs out of ``max_steps`` (which cuts its batch's last swap short). The state
    is returned on the first replica's device.

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface | Sequence[ModelInterface]): Model, or replicas of one
            model on different devices, which need an autobatcher
        optimizer (Optimizer | tuple): Optimization algorithm function
        convergence_fn (Callable | None): Condition for convergence, should return a
            boolean tensor of length n_systems. Defaults to an energy convergence
            with ``energy_tol=1e-3``.
        trajectory_reporter (TrajectoryReporter | dict | None): Optional reporter for
            tracking optimization trajectory. If a dict, will be passed to the
            TrajectoryReporter constructor.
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
        if isinstance(trajectory_reporter, TrajectoryReporter):
            stack.enter_context(trajectory_reporter)
        models = multi_device.as_replicas(model)
        model = models[0]
        if len(models) > 1:
            if autobatcher is False:
                raise ValueError("Several model replicas need an autobatcher")
            multi_device.check_calculators(trajectory_reporter)
        if steps_between_swaps < 1:  # a swap without steps would never retire a system
            raise ValueError(
                f"steps_between_swaps must be positive, got {steps_between_swaps}"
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
            for replica in models:
                _require_reorderable_model(replica)
        autobatcher = _configure_in_flight_autobatcher(
            initial_state, multi_device.probe_model(models), autobatcher=autobatcher
        )

        if isinstance(optimizer, Optimizer):
            resume = _resumes_optimizer_state(initial_state, optimizer, optimizer_kwargs)
        else:
            resume = isinstance(initial_state, OptimState) and not optimizer_kwargs
        if resume:
            state = initial_state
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
        autobatcher.load_states(state, n_devices=len(models))

        # a reporter dict opens its files only now: in the default "w" mode that wipes
        # them, which a call rejected above must not do
        if isinstance(trajectory_reporter, dict):
            trajectory_reporter = stack.enter_context(
                _configure_reporter(trajectory_reporter, properties=["potential_energy"])
            )

        # Per-system next step, continuing the steps already on file when resuming
        step = torch.ones(state.n_systems, dtype=torch.long, device=state.device)
        if resumed_steps := _resumed_steps(trajectory_reporter):
            step += torch.tensor(resumed_steps, dtype=torch.long, device=state.device)

        _write_initial_state(trajectory_reporter, state, model)

        og_filenames = trajectory_reporter.filenames if trajectory_reporter else None
        tqdm_pbar = _progress_bar(pbar, total=initial_state.n_systems, desc="Optimize")
        run = functools.partial(
            _run_in_flight,
            step_fn=step_fn,
            convergence_fn=convergence_fn,
            max_steps=max_steps,
            steps_between_swaps=steps_between_swaps,
            og_filenames=og_filenames,
            tqdm_pbar=tqdm_pbar,
        )
        if len(models) == 1:
            all_converged_states, n_unconverged = run(
                autobatcher, model, step, trajectory_reporter
            )
            final_states_ordered = autobatcher.restore_original_order(
                all_converged_states
            )
        else:
            final_states_ordered, n_unconverged = _run_in_flight_on_devices(
                autobatcher, models, step, trajectory_reporter, run
            )
    if n_unconverged:
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{int(n_unconverged)} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    result = ts.concatenate_states(final_states_ordered)
    logger.info("optimize: complete, %d systems returned", result.n_systems)
    return result


def _run_in_flight[T: OptimState](  # noqa: C901
    autobatcher: InFlightAutoBatcher[T],
    model: ModelInterface,
    step: torch.Tensor,
    trajectory_reporter: TrajectoryReporter | None,
    *,
    step_fn: Callable[..., T],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor],
    max_steps: int,
    steps_between_swaps: int,
    og_filenames: list[str] | None,
    tqdm_pbar: tqdm | None,
) -> tuple[list[T], torch.Tensor | int]:
    """Step the batches of a loaded in-flight batcher until all its groups retire.

    Args:
        autobatcher: The loaded batcher, or a replica on another device
        model: The model on the batcher's device
        step: Per-system next step, indexed by original index, on the model's device.
            Holds the steps already on file when resuming, and is advanced in place.
        trajectory_reporter: Reporter the batches' files are reopened through
        step_fn: Optimizer step
        convergence_fn: Per-system convergence check
        max_steps: Maximum number of steps per system
        steps_between_swaps: Steps between convergence checks and swaps
        og_filenames: Trajectory filenames by original system index, if any
        tqdm_pbar: Progress bar over the systems, if any

    Returns:
        tuple[list[T], torch.Tensor | int]: The retired groups' states, in the order
            of ``autobatcher.completed_idx_og_order``, and the number of groups that
            reached ``max_steps`` unconverged.
    """
    state: T | None = None
    last_energy = None
    all_converged_states: list[T] = []
    convergence_tensor = None
    n_unconverged: torch.Tensor | int = 0
    while True:
        next_state, newly_converged = autobatcher.next_batch(state, convergence_tensor)
        if tqdm_pbar:
            with tqdm_pbar.get_lock():
                tqdm_pbar.update(sum(group.n_systems for group in newly_converged))
        if trajectory_reporter is not None and newly_converged:
            # og indices of the systems that just converged, in the same order
            newly_converged_og_idx = autobatcher.system_indices(
                autobatcher.completed_idx_og_order[-len(newly_converged) :]
            )
            # must happen before reopen_trajectories, while the reporter still holds
            # open handles to the batch these systems converged out of
            _write_final_states_for_converged(
                trajectory_reporter,
                [system for group in newly_converged for system in group.split()],
                newly_converged_og_idx,
                og_filenames,
                model,
                step,
            )
        all_converged_states.extend(newly_converged)
        if next_state is None:  # all states have converged
            return all_converged_states, n_unconverged
        state = next_state
        active_og_sys_idx = autobatcher.system_indices(autobatcher.current_idx)

        # point the reporter at the files of the systems now in the batch
        if trajectory_reporter is not None and og_filenames is not None:
            active_filenames = [og_filenames[i] for i in active_og_sys_idx]
            if trajectory_reporter.filenames != active_filenames:
                trajectory_reporter.reopen_trajectories(filenames=active_filenames)

        stepped = False
        for _step in range(steps_between_swaps):
            multi_device.check_stop()
            # Checked before stepping, so no system steps past the limit: the
            # batch stops for the swap that retires a system out of steps, also one
            # that starts with none left (max_steps=0, or resumed at the limit)
            if (step[active_og_sys_idx] > max_steps).any():
                break
            if hasattr(state, "energy"):
                last_energy = state.energy.clone()  # models may reuse output buffers
            state = step_fn(state=state, model=model)
            stepped = True

            if trajectory_reporter:
                trajectory_reporter.report(
                    state, step[active_og_sys_idx].tolist(), model=model
                )
            step[active_og_sys_idx] += 1

        # a group steps as one, so it is out of steps once any of its systems is
        out_of_steps = _sum_per_system(
            (step[active_og_sys_idx] > max_steps).long(),
            state.group_idx,
            state.n_groups,
        )
        exceeded = (out_of_steps > 0)[state.group_idx]
        if not stepped:  # convergence can't be judged without a step
            convergence_tensor = torch.zeros_like(exceeded)
        elif last_energy is None:
            raise ValueError("last_energy cannot be None")
        else:
            convergence_tensor = convergence_fn(state, last_energy)
        # Retire systems that exceeded max steps from the batch, counting the
        # groups that retire unconverged
        unconverged = _sum_per_system(
            (exceeded & ~convergence_tensor).long(), state.group_idx, state.n_groups
        )
        n_unconverged = n_unconverged + (unconverged > 0).sum()  # stays on device
        convergence_tensor = convergence_tensor | exceeded


def _run_in_flight_on_devices[T: OptimState](
    autobatcher: InFlightAutoBatcher[T],
    models: list[ModelInterface],
    step: torch.Tensor,
    trajectory_reporter: TrajectoryReporter | None,
    run: Callable[..., tuple[list[T], torch.Tensor | int]],
) -> tuple[list[T], int]:
    """Share the groups of a loaded in-flight batcher among the replicas' devices.

    The batcher steps on the first replica's device, and replicas of it on the others
    admit groups from the same queue as their own retire.

    Returns:
        tuple[list[T], int]: The retired groups' states in their original order, on
            the first replica's device, and the number that retired unconverged.
    """
    batchers = {id(models[0]): autobatcher}
    for replica in models[1:]:
        # devices left without groups (fewer groups than devices) sit out
        if (batcher := autobatcher._replica(replica.device)) is not None:  # noqa: SLF001
            batchers[id(replica)] = batcher
    if trajectory_reporter is not None:
        trajectory_reporter.finish()  # the workers reopen the files of their batches

    def work(model: ModelInterface) -> tuple[list[T], list[int], int]:
        batcher = batchers[id(model)]
        with multi_device.worker_reporter(trajectory_reporter) as reporter:
            states, n_unconverged = run(batcher, model, step.to(model.device), reporter)
        return states, batcher.completed_idx_og_order, int(n_unconverged)

    workers = [model for model in models if id(model) in batchers]
    sample = autobatcher._first_batch[0]  # noqa: SLF001
    results = multi_device.run_workers(workers, work, sample)
    device = models[0].device
    group_ids = [group_id for _, ids, _ in results for group_id in ids]
    states = [
        multi_device.state_to_device(group_state, device)
        for group_states, _, _ in results
        for group_state in group_states
    ]
    return _sorted_by_index(group_ids, states), sum(n for *_, n in results)


def _add_extra_model_outputs(
    props: list[dict[str, torch.Tensor]],
    model_outputs: dict[str, torch.Tensor],
    state: SimState,
) -> None:
    """Add per-atom and per-system extra model outputs to each system's props."""
    extra_keys = {key for key in model_outputs if key not in _CANONICAL_MODEL_KEYS}
    for sys_idx, sys_props in enumerate(props):
        for key in extra_keys:
            val = model_outputs[key]
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            if val.shape[0] == state.n_atoms:
                sys_props[key] = val[state.system_idx == sys_idx]
            elif val.shape[0] == state.n_systems:
                sys_props[key] = val[sys_idx : sys_idx + 1]


def static(  # noqa: C901
    system: StateLike,
    model: ModelInterface | Sequence[ModelInterface],
    *,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
    autobatcher: BinningAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
) -> list[dict[str, torch.Tensor]]:
    """Run single point calculations on a batch of systems.

    Unlike the other runners, this function does not return a state. Instead, it
    returns a list of dictionaries, one for each system in the input state. Each
    dictionary contains the properties calculated for that system. It will also
    modify the state in place with the "energy", "forces", and "stress" properties
    if they are present in the model output.

    With a list of model replicas, one per device, the autobatcher's batches are
    evaluated on all of their devices at once, and the properties are returned on the
    first replica's device.

    Args:
        system (StateLike): Input system to calculate properties for
        model (ModelInterface | Sequence[ModelInterface]): Model, or replicas of one
            model on different devices, which need an autobatcher
        trajectory_reporter (TrajectoryReporter | dict | None): Optional reporter for
            tracking trajectory. If a dict, will be passed to the TrajectoryReporter
            constructor and must include at least the "filenames" key. Any prop
            calculators will be executed and the results will be returned in a list.
            Make sure that if multiple unique states are used, that the
            `variable_atomic_numbers` and `variable_masses` are set to `True` in the
            `state_kwargs` argument.
        autobatcher (BinningAutoBatcher | bool): Optional autobatcher to use for
            batching calculations
        pbar (bool | dict[str, Any], optional): Show a progress bar.
            Only works with an autobatcher in interactive shell. If a dict is given,
            it's passed to `tqdm` as kwargs.

    Returns:
        list[dict[str, torch.Tensor]]: Maps of property names to tensors for all batches
    """

    @dataclass(kw_only=True)
    class StaticState(SimState):
        energy: torch.Tensor
        forces: torch.Tensor
        stress: torch.Tensor

        _atom_attributes: ClassVar[set[str]] = {"forces"}
        _system_attributes: ClassVar[set[str]] = {"energy", "stress"}

    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        if isinstance(trajectory_reporter, TrajectoryReporter):
            stack.enter_context(trajectory_reporter)
        models = multi_device.as_replicas(model)
        model = models[0]
        if len(models) > 1:
            multi_device.check_calculators(trajectory_reporter)
        state: SimState = ts.initialize_state(system, model.device, model.dtype)
        logger.info("static: n_systems=%d", state.n_systems)
        batch_iterator = _configure_batches_iterator(
            state, models, autobatcher=autobatcher
        )

        if not isinstance(trajectory_reporter, TrajectoryReporter):
            properties = ["potential_energy"]
            if model.compute_forces:
                properties.append("forces")
            if model.compute_stress:
                properties.append("stress")
            reporter_dict = dict(trajectory_reporter or {"filenames": None})
            reporter_dict["state_kwargs"] = {
                "variable_atomic_numbers": True,
                "variable_masses": True,
                "save_forces": model.compute_forces,
                **(reporter_dict.get("state_kwargs") or {}),
            }
            # a reporter dict opens its files only now: in the default "w" mode that
            # wipes them, which a call rejected above must not do
            trajectory_reporter = stack.enter_context(
                _configure_reporter(reporter_dict, properties=properties)
            )
            # If forces are also a property, write them only from the property calculator
            calculators = trajectory_reporter.prop_calculators.values()
            if any("forces" in calcs for calcs in calculators):
                trajectory_reporter.state_kwargs["save_forces"] = False

        og_filenames = trajectory_reporter.filenames
        tqdm_pbar = (
            _progress_bar(pbar, total=state.n_systems, desc="Static")
            if autobatcher
            else None
        )

        def run_batches(
            model: ModelInterface,
            batches: Iterable[tuple[SimState, list[int]]],
            trajectory_reporter: TrajectoryReporter | None,
        ) -> list[tuple[list[int], list[dict[str, torch.Tensor]]]]:
            """Each batch's system indices and the properties of its systems."""
            if trajectory_reporter is None:
                raise ValueError("static always reports, if only to memory")
            results = []
            for sub_state, system_indices in batches:
                # point the reporter at the files of the batch's systems
                if autobatcher and og_filenames is not None:
                    trajectory_reporter.reopen_trajectories(
                        filenames=[og_filenames[idx] for idx in system_indices]
                    )

                multi_device.check_stop()
                model_outputs = model(sub_state)
                static_state = StaticState.from_state(
                    state=sub_state,
                    energy=model_outputs["energy"],
                    forces=(
                        model_outputs["forces"]
                        if model.compute_forces
                        else torch.full_like(sub_state.positions, fill_value=float("nan"))
                    ),
                    stress=(
                        model_outputs["stress"]
                        if model.compute_stress
                        else torch.full_like(sub_state.cell, fill_value=float("nan"))
                    ),
                )
                static_state.store_model_extras(model_outputs)

                props = trajectory_reporter.report(static_state, 0, model=model)
                _add_extra_model_outputs(props, model_outputs, static_state)
                results.append((system_indices, props))

                if tqdm_pbar:
                    with tqdm_pbar.get_lock():
                        tqdm_pbar.update(static_state.n_systems)
            return results

        if isinstance(batch_iterator, BinningAutoBatcher) and len(models) > 1:
            results = _map_batches(
                models, batch_iterator, run_batches, trajectory_reporter
            )
        else:
            results = run_batches(model, batch_iterator, trajectory_reporter)
        original_indices = [
            idx for system_indices, _ in results for idx in system_indices
        ]
        all_props = [props for _, batch_props in results for props in batch_props]

    if isinstance(batch_iterator, BinningAutoBatcher):
        return _sorted_by_index(original_indices, all_props)
    return all_props
