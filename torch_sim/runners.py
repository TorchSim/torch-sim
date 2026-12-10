"""High level runners for atomistic simulations.

This module provides functions for running molecular dynamics simulations and geometry
optimizations using various models and integrators. It includes utilities for
converting between different atomistic representations and handling simulation state.
"""

import copy
import inspect
import logging
import operator
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, TypeGuard

import torch
from tqdm import tqdm

import torch_sim as ts
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.integrators import INTEGRATOR_REGISTRY, Integrator
from torch_sim.integrators.md import MDState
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
from torch_sim.optimizers.cell_filters import (
    _init_cell_filter,
    _setup_cell_factor,
    get_cell_filter,
)
from torch_sim.optimizers.state import scope_from_annotation
from torch_sim.state import _CANONICAL_MODEL_KEYS, SimState, detach_state_graph
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.typing import StateLike
from torch_sim.units import UnitSystem, unit_factor_from_annotation


logger = logging.getLogger(__name__)


def _configure_reporter(
    trajectory_reporter: TrajectoryReporter | dict,
    *,
    properties: list[str] | None = None,
    prop_frequency: int = 10,
    state_frequency: int = 100,
) -> TrajectoryReporter:
    if isinstance(trajectory_reporter, TrajectoryReporter):
        return trajectory_reporter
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

    # ordering is important to ensure we can override defaults
    trajectory_reporter = copy.deepcopy(trajectory_reporter)
    return TrajectoryReporter(
        prop_calculators=trajectory_reporter.pop(
            "prop_calculators", {prop_frequency: prop_calculators}
        ),
        state_frequency=trajectory_reporter.pop("state_frequency", state_frequency),
        **trajectory_reporter,
    )


def _configure_batches_iterator(
    state: SimState,
    model: ModelInterface,
    *,
    autobatcher: BinningAutoBatcher | bool,
) -> BinningAutoBatcher[SimState] | list[tuple[SimState, list[int]]]:
    """Create a batches iterator for the integrate function.

    Args:
        model (ModelInterface): The model to use for the integration
        state (SimState): The state to use for the integration
        autobatcher (BinningAutoBatcher | bool): The autobatcher to use for integration

    Returns:
        A batches iterator
    """
    # load and properly configure the autobatcher
    if autobatcher is True:
        autobatcher = BinningAutoBatcher[SimState](
            model=model,
            max_memory_padding=0.9,
        )
        autobatcher.load_states(state)
        batches = autobatcher
    elif isinstance(autobatcher, BinningAutoBatcher):
        autobatcher.load_states(state)
        batches = autobatcher
    elif autobatcher is False:
        batches = [(state, [])]
    else:
        autobatcher_type = type(autobatcher).__name__
        raise TypeError(
            f"Invalid {autobatcher_type=}, must be bool or BinningAutoBatcher."
        )
    return batches


# State types each registered optimizer's init returns, without and with a cell filter
_OPTIM_STATE_TYPES: dict[Optimizer, tuple[type[OptimState], type[CellOptimState]]] = {
    Optimizer.gradient_descent: (GradientDescentState, CellGradientDescentState),
    Optimizer.fire: (FireState, CellFireState),
    Optimizer.lbfgs: (LBFGSState, CellLBFGSState),
    Optimizer.bfgs: (BFGSState, CellBFGSState),
}


_FILTER_KWARGS = (
    "cell_filter",
    "cell_factor",
    "scalar_pressure",
    "hydrostatic_strain",
    "constant_volume",
    "frechet_method",
)


def _stores_settings(state: SimState, init_kwargs: dict[str, Any]) -> bool:
    """Whether the optimizer settings in init_kwargs equal those ``state`` stores."""
    for name, value in init_kwargs.items():
        stored = getattr(state, name, None)
        if name in _FILTER_KWARGS or stored is None or value is None:
            continue
        if not isinstance(stored, torch.Tensor):
            if stored != value:
                return False
            continue
        given = torch.as_tensor(value, device=stored.device, dtype=stored.dtype)
        if given.ndim > 0 and given.numel() != stored.numel():
            return False
        if not bool((stored == given.reshape(-1 if given.ndim else ())).all()):
            return False
    return True


def _resumes_optimizer_state(
    state: SimState, optimizer: Optimizer, init_kwargs: dict[str, Any]
) -> bool:
    """Whether ``optimize`` continues from ``state`` instead of re-initializing.

    It continues only if ``state`` is what this optimizer's init would build with
    ``init_kwargs`` (state type, cell filter and every setting the state stores), so
    chunked runs keep their velocities/Hessians, while e.g. adding a cell filter in a
    second relaxation stage, changing the pressure, the FIRE flavor or ``max_step``,
    or switching optimizers re-initializes. Without ``init_kwargs`` any state of this
    optimizer continues. Settings that are not given keep the state's values, as do
    those the state doesn't store (FIRE's ``dt_start``, which only seeds ``dt``).
    """
    plain_type, cell_type = _OPTIM_STATE_TYPES[optimizer]
    if not init_kwargs:
        return type(state) in {plain_type, cell_type}
    if (cell_filter := init_kwargs.get("cell_filter")) is None:
        return type(state) is plain_type and _stores_settings(state, init_kwargs)
    if type(state) is not cell_type or state.cell_filter != get_cell_filter(cell_filter):
        return False
    # the cell filter settings the state stores, with the filter inits' defaults
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    pressure = init_kwargs.get("scalar_pressure", 0.0) * eye
    cell_factor = init_kwargs.get("cell_factor")
    cell_factor = _setup_cell_factor(state, cell_factor, state.device, state.dtype)
    return (
        _stores_settings(state, init_kwargs)
        and bool((state.pressure == pressure).all())
        and bool((state.cell_factor == cell_factor).all())
        and state.hydrostatic_strain == init_kwargs.get("hydrostatic_strain", False)
        and state.constant_volume == init_kwargs.get("constant_volume", False)
        and state.frechet_method == init_kwargs.get("frechet_method")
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


def _kwarg_scopes(func: Callable[..., Any]) -> dict[str, str]:
    """Map the kwargs of an optimizer init that take per-system or per-group values.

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


def _is_resuming(
    trajectory_reporter: TrajectoryReporter | None,
) -> TypeGuard[TrajectoryReporter]:
    """Whether the reporter appends to existing trajectory files."""
    return (
        trajectory_reporter is not None
        and trajectory_reporter.filenames is not None  # reporters may have no files
        and trajectory_reporter.mode == "a"
    )


def _determine_initial_step_for_integrate(
    trajectory_reporter: TrajectoryReporter | None,
) -> int:
    """Determine the initial step for resuming integration from trajectory files.

    Args:
        trajectory_reporter (TrajectoryReporter | None): The trajectory reporter to
            check for resume information

    Returns:
        int: The initial step to start from (1 if not resuming, otherwise the largest
            step recorded in any array of any trajectory + 1)
    """
    initial_step: int = 1
    if _is_resuming(trajectory_reporter):
        last_logged_steps = [
            step if step is not None else 0
            for step in trajectory_reporter.last_written_steps
        ]
        last_logged_step = min(last_logged_steps)
        initial_step = initial_step + last_logged_step
        if len(set(last_logged_steps)) != 1:
            raise ValueError(
                f"Trajectory files have different last steps: {set(last_logged_steps)} "
                "Cannot resume integration from inconsistent states."
                "You can truncate the trajectories to the same step using:\n\n"
                "    reporter.truncate_to_step(min(reporter.last_written_steps))\n\n"
                "before calling integrate again."
            )
        if last_logged_step > 0:
            logger.info(
                "Detected existing trajectory with last step %s. Resuming integration "
                "from step %s.",
                last_logged_step,
                initial_step,
            )
    return initial_step


def _determine_initial_step_for_optimize(
    trajectory_reporter: TrajectoryReporter | None,
    state: SimState,
) -> torch.Tensor:
    """Determine the initial steps for resuming optimization from trajectory files.

    Args:
        trajectory_reporter (TrajectoryReporter | None): The trajectory reporter to
            check for resume information
        state (SimState): The state being optimized

    Returns:
        torch.Tensor: Tensor of initial steps for each system (1 if not resuming,
            otherwise last_step + 1 for each system)
    """
    initial_step: torch.Tensor = torch.full(
        size=(state.n_systems,), fill_value=1, dtype=torch.long, device=state.device
    )
    if _is_resuming(trajectory_reporter):
        last_steps = trajectory_reporter.last_written_steps
        last_steps = [step if step is not None else 0 for step in last_steps]
        last_logged_steps = torch.tensor(
            last_steps, dtype=torch.long, device=state.device
        )
        initial_step = initial_step + last_logged_steps
    return initial_step


def _normalize_temperature_tensor(
    temperature: float | list | torch.Tensor, n_steps: int, initial_state: SimState
) -> torch.Tensor:
    """Turn the temperature into a tensor of shape (n_steps,) or (n_steps, n_systems).

    Args:
        temperature (float | list | torch.Tensor): Temperature input
        n_steps (int): Number of integration steps
        initial_state (SimState): Initial simulation state for dtype and device
    Returns:
        torch.Tensor: Normalized temperature tensor
    """
    # ---- Step 1: Convert to tensor ----
    temps = torch.as_tensor(
        temperature, dtype=initial_state.dtype, device=initial_state.device
    )

    # ---- Step 2: Determine how to broadcast ----
    temps = torch.atleast_1d(temps)
    if temps.ndim > 2:
        raise ValueError(f"Temperature tensor must be 1D or 2D, got shape {temps.shape}.")

    if temps.numel() == 1:
        # A single value
        return temps.expand(n_steps)

    if temps.ndim == 1 and temps.shape[0] == initial_state.n_systems == n_steps:
        msg = (
            "n_systems is equal to n_steps. Interpreting temperature array of length "
            "n_systems as temperatures for each system, broadcasted over steps."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)
        return temps.unsqueeze(0).expand(n_steps, -1)  # (n_steps, n_systems)

    if temps.shape[0] == initial_state.n_systems and initial_state.n_systems != n_steps:
        if temps.ndim == 2:
            raise ValueError(
                "If temperature tensor is 2D, first dimension must be n_steps."
            )
        # Interpret as single-step multi-system temperatures → broadcast over steps
        return temps.unsqueeze(0).expand(n_steps, -1)  # (n_steps, n_systems)

    if temps.shape[0] == n_steps:
        return temps  # already good: (n_steps,) or (n_steps, n_systems)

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
    """Write initial state (step 0) to trajectory if conditions are met.

    Only writes step 0 if:
    1. trajectory_reporter is provided
    2. All trajectories are empty (last_step returns None)

    Args:
        trajectory_reporter (TrajectoryReporter | None): Optional reporter
        state (SimState): Current simulation state
        model (ModelInterface): Model used for simulation
    """
    if trajectory_reporter:
        trajectories_empty = all(
            traj.last_written_step is None for traj in trajectory_reporter.trajectories
        )
        if trajectories_empty:
            trajectory_reporter.report(state, 0, model=model, force=True)


def _write_final_state(
    trajectory_reporter: TrajectoryReporter | None,
    state: SimState,
    model: ModelInterface,
    step: int,
) -> None:
    """Write the final state if the run ended off the ``state_frequency`` grid.

    Args:
        trajectory_reporter (TrajectoryReporter | None): Optional reporter
        state (SimState): Final simulation state
        model (ModelInterface): Model used for simulation
        step (int): Final step of the run
    """
    if not trajectory_reporter:
        return
    if all(
        traj.last_step is not None and traj.last_step >= step
        for traj in trajectory_reporter.trajectories
    ):
        return
    trajectory_reporter.report(state, step, model=model, force=True)


def _write_final_states_for_converged(
    trajectory_reporter: TrajectoryReporter | None,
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
        trajectory_reporter (TrajectoryReporter | None): Optional reporter
        converged_states (list[SimState]): Newly converged single-system states
        og_indices (list[int]): Original index of each converged state
        og_filenames (list[str] | None): Full list of trajectory filenames, indexed
            by original system index
        model (ModelInterface): Model used for optimization
        step (torch.Tensor): Per-system step counter, indexed by original index.
            Holds the *next* step, so the final written step is ``step - 1``.
    """
    if not trajectory_reporter or not converged_states or og_filenames is None:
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


def integrate[T: SimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelInterface,
    *,
    integrator: Integrator | tuple[Callable[..., T], Callable[..., T]],
    n_steps: int,
    temperature: float | list | torch.Tensor,
    timestep: float,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
    autobatcher: BinningAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    init_kwargs: dict[str, Any] | None = None,
    **integrator_kwargs: Any,
) -> T:
    """Simulate a system using a model and integrator.

    Args:
        system (StateLike): Input system to simulate
        model (ModelInterface): Neural network model module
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
        timestep (float): Integration time step
        trajectory_reporter (TrajectoryReporter | dict | None): Optional reporter for
            tracking trajectory. If a dict, will be passed to the TrajectoryReporter
            constructor.
        autobatcher (BinningAutoBatcher | bool): Optional autobatcher to use
        pbar (bool | dict[str, Any], optional): Show a progress bar. If a dict is given,
            it's passed to `tqdm` as kwargs.
        init_kwargs (dict[str, Any], optional): Additional keyword arguments for
            integrator init function.
        **integrator_kwargs: Additional keyword arguments for integrator step function

    Returns:
        T: Final state after integration
    """
    unit_system = UnitSystem.metal

    initial_state: SimState = ts.initialize_state(system, model.device, model.dtype)
    logger.info(
        "integrate: n_systems=%d, n_steps=%d, integrator=%s",
        initial_state.n_systems,
        n_steps,
        integrator,
    )
    dtype, device = initial_state.dtype, initial_state.device
    kTs = _normalize_temperature_tensor(temperature, n_steps, initial_state)

    # Handle both string names and direct function tuples
    if isinstance(integrator, Integrator):
        init_func, step_func = INTEGRATOR_REGISTRY[integrator]
    elif (
        isinstance(integrator, tuple)
        and len(integrator) == 2
        and {*map(callable, integrator)} == {True}
    ):
        init_func, step_func = integrator
    else:
        raise ValueError(
            f"integrator must be key from Integrator or a tuple of "
            f"(init_func, step_func), got {type(integrator)}"
        )

    # Convert unit-carrying kwargs to internal units per the init/step annotations
    init_kwargs = {} if init_kwargs is None else init_kwargs.copy()

    kTs = kTs * unit_system.temperature
    dt = torch.as_tensor(timestep * unit_system.time, dtype=dtype, device=device)
    for kwargs, func in ((init_kwargs, init_func), (integrator_kwargs, step_func)):
        for key, factor in _unit_kwargs(func).items():
            if kwargs.get(key) is not None:
                kwargs[key] = kwargs[key] * factor

    # batch_iterator will be a list if autobatcher is False
    batch_iterator = _configure_batches_iterator(
        initial_state, model, autobatcher=autobatcher
    )
    if trajectory_reporter is not None:
        trajectory_reporter = _configure_reporter(
            trajectory_reporter,
            properties=["kinetic_energy", "potential_energy", "temperature"],
        )
    # Auto-detect initial step from trajectory files for resuming integration
    initial_step = _determine_initial_step_for_integrate(trajectory_reporter)

    final_states: list[T] = []
    og_filenames = trajectory_reporter.filenames if trajectory_reporter else None

    # Extract pbar kwargs for both outer and inner progress bars
    pbar_kwargs = pbar if isinstance(pbar, dict) else {}

    tqdm_pbar = None
    if pbar and autobatcher:
        outer_pbar_kwargs = pbar_kwargs.copy()
        outer_pbar_kwargs.setdefault("desc", "Integrate")
        outer_pbar_kwargs.setdefault("disable", None)
        tqdm_pbar = tqdm(total=initial_state.n_systems, **outer_pbar_kwargs)

    # Handle both BinningAutoBatcher and list of tuples
    for batch_state, system_indices in batch_iterator:
        # Pass correct parameters based on integrator type
        batch_kT = (
            kTs[:, system_indices] if (system_indices and len(kTs.shape) == 2) else kTs
        )
        state = init_func(
            state=batch_state, model=model, kT=batch_kT[0], dt=dt, **init_kwargs
        )

        # set up trajectory reporters
        if autobatcher and trajectory_reporter is not None and og_filenames is not None:
            # we must remake the trajectory reporter for each system
            trajectory_reporter.reopen_trajectories(
                filenames=[og_filenames[i] for i in system_indices]
            )

        # Save initial state into step 0
        _write_initial_state(trajectory_reporter, state, model)

        # run the simulation
        inner_pbar_kwargs = pbar_kwargs.copy()
        inner_pbar_kwargs.setdefault("disable", pbar is False)
        inner_pbar_kwargs.setdefault(
            "desc", f"Batch systems {system_indices}" if system_indices else "Integrate"
        )
        inner_pbar_kwargs.setdefault("leave", False)
        for step in tqdm(
            range(initial_step, initial_step + n_steps), **inner_pbar_kwargs
        ):
            state = step_func(
                state=state,
                model=model,
                dt=dt,
                kT=batch_kT[step - initial_step],
                **integrator_kwargs,
            )

            if trajectory_reporter:
                trajectory_reporter.report(state, step, model=model)

        # ensure the final state is recorded even if it is off the cadence grid
        if n_steps > 0:
            _write_final_state(
                trajectory_reporter, state, model, initial_step + n_steps - 1
            )

        # finish the trajectory reporter
        final_states.append(state)
        if tqdm_pbar:
            tqdm_pbar.update(state.n_systems)

    if trajectory_reporter:
        trajectory_reporter.finish()

    if isinstance(batch_iterator, BinningAutoBatcher):
        reordered = batch_iterator.restore_original_order(final_states)
        result = ts.concatenate_states(reordered)
        logger.info("integrate: complete, %d systems returned", result.n_systems)
        return result

    logger.info("integrate: complete")
    return state


def _configure_in_flight_autobatcher(
    state: SimState,
    model: ModelInterface,
    *,
    autobatcher: InFlightAutoBatcher | bool,
    max_iterations: int,  # TODO: change name to max_iterations
) -> InFlightAutoBatcher:
    """Configure the hot swapping autobatcher for the optimize function.

    Args:
        model (ModelInterface): The model to use for the autobatcher
        state (SimState): The state to use for the autobatcher
        autobatcher (InFlightAutoBatcher | bool): The autobatcher to use for the
            autobatcher
        max_iterations (int): The maximum number of iterations for each state in
            the autobatcher.

    Returns:
        A hot swapping autobatcher
    """
    # load and properly configure the autobatcher
    if isinstance(autobatcher, InFlightAutoBatcher):
        autobatcher.max_iterations = max_iterations
    elif isinstance(autobatcher, bool):
        if autobatcher:
            memory_scales_with = model.memory_scales_with
            max_memory_scaler = None
        else:
            memory_scales_with = "n_atoms"
            max_memory_scaler = state.n_atoms + 1
        autobatcher = InFlightAutoBatcher(
            model=model,
            max_memory_scaler=max_memory_scaler,
            memory_scales_with=memory_scales_with,
            max_iterations=max_iterations,
            max_memory_padding=0.9,
        )
    else:
        autobatcher_type = type(autobatcher).__name__
        cls_name = InFlightAutoBatcher.__name__
        raise TypeError(f"Invalid {autobatcher_type=}, must be bool or {cls_name}.")
    return autobatcher


def _batch_init_kwargs(
    init_kwargs: dict[str, Any],
    kwarg_scopes: dict[str, str],
    states: SimState,
    system_indices: list[int],
) -> dict[str, Any]:
    """Select a batch's entries of the per-system and per-group tensors in init_kwargs.

    Batches hold whole optimizer groups, in an order of their own, so a tensor with one
    value per system or group of ``states`` has to follow its systems into the batch.
    Which kwargs take such values is declared by the init function's annotations
    (``kwarg_scopes``), other kwargs pass through.
    """
    system_idx = torch.as_tensor(system_indices, device=states.device)
    batch_idx = {
        "per-system": (system_idx, states.n_systems),
        "per-group": (
            torch.unique_consecutive(states.group_idx[system_idx]),
            states.n_groups,
        ),
    }

    def select(name: str, value: object) -> object:
        scope = kwarg_scopes.get(name)
        if scope is None or not isinstance(value, torch.Tensor) or value.ndim == 0:
            return value
        idx, n_values = batch_idx[scope]
        if value.numel() != n_values:
            raise ValueError(f"{name} must have {n_values} values, got {value.numel()}")
        return value.reshape(n_values)[idx.to(value.device)]

    return {name: select(name, value) for name, value in init_kwargs.items()}


def _chunked_apply[T: SimState](
    fn: Callable[..., T],
    states: SimState,
    model: ModelInterface,
    init_kwargs: dict[str, Any],
    **batcher_kwargs: Any,
) -> tuple[T, float | None]:
    """Apply a function to a state in chunks.

    This prevents us from running out of memory when applying a function to a large
    number of states.

    Args:
        fn (Callable): The state function to apply
        states (SimState): The states to apply the function to
        model (ModelInterface): The model to use for the autobatcher
        init_kwargs (dict[str, Any]): Unpacked into state init function. Tensors of
            kwargs annotated ``PerSystemArg``/``PerGroupArg`` are sliced to each batch.
        **batcher_kwargs: Additional keyword arguments for the autobatcher

    Returns:
        tuple[T, float | None]: A state with the function applied, and the
            max_memory_scaler of the autobatcher, given or estimated, so that
            callers can reuse it instead of estimating it again.
    """
    autobatcher = BinningAutoBatcher(model=model, **batcher_kwargs)
    autobatcher.load_states(states)
    # optimizer inits forward their extra kwargs to the cell filter init
    kwarg_scopes = _kwarg_scopes(fn) | _kwarg_scopes(_init_cell_filter)

    # Each initialized bin is accumulated and held until every bin is done, then
    # concatenated. Models such as UMA return a graph-carrying energy, so without
    # detaching, every accumulated state would pin its bin's full forward autograd
    # graph - live GPU memory then grows by roughly one graph per bin until the
    # device fills mid-pass (fatal here: BinningAutoBatcher has no OOM recovery).
    # The initialized states are only read for their values downstream, so
    # dropping the graph is safe. Mirrors the InFlightAutoBatcher fix.
    initialized_states = [
        detach_state_graph(
            fn(
                model=model,
                state=system,
                **_batch_init_kwargs(init_kwargs, kwarg_scopes, states, system_indices),
            )
        )
        for system, system_indices in autobatcher
    ]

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
        """Check if the system has converged.

        Returns:
            torch.Tensor: Boolean tensor of shape (n_systems,) indicating
                convergence status for each system.
        """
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
        """Check if the system has converged.

        Returns:
            torch.Tensor: Boolean tensor of shape (n_systems,) indicating
                convergence status for each system.
        """
        return torch.abs(state.energy - last_energy) < energy_tol

    return convergence_fn


def optimize[T: OptimState](  # noqa: C901, PLR0915
    system: StateLike,
    model: ModelInterface,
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

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface): Neural network model module
        optimizer (Optimizer | tuple): Optimization algorithm function
        convergence_fn (Callable | None): Condition for convergence, should return a
            boolean tensor of length n_systems
        trajectory_reporter (TrajectoryReporter | dict | None): Optional reporter for
            tracking optimization trajectory. If a dict, will be passed to the
            TrajectoryReporter constructor.
        autobatcher (InFlightAutoBatcher | bool): Optional autobatcher to use. If
            False, the system will assume
            infinite memory and will not batch, but will still remove converged
            structures from the batch. If True, the system will estimate the memory
            available and batch accordingly. If a InFlightAutoBatcher, the system
            will use the provided autobatcher, but will reset the max_iterations to
            max_steps // steps_between_swaps.
        max_steps (int): Maximum number of total optimization steps
        steps_between_swaps: Number of steps to take before checking convergence
            and swapping out states.
        pbar (bool | dict[str, Any], optional): Show a progress bar.
            Only works with an autobatcher in interactive shell. If a dict is given,
            it's passed to `tqdm` as kwargs.
        **optimizer_kwargs: Keyword arguments for the optimizer's init function, which
            stores every setting on the state (e.g. ``cell_filter``, ``fire_flavor``,
            ``max_step``). Settings that take one value per system or optimizer group
            may be tensors in the order of ``system``. An optimizer state ``system``
            is not re-initialized if it's what this optimizer's init would build with
            these kwargs: its own state type, with a cell filter only if one is given,
            and with the same value for every given setting (any state of this
            optimizer if no kwargs are given). Custom (init, step) tuples continue
            from any optimizer state unless kwargs are given.

    Returns:
        T: Optimized system state

    Notes:
        The state is returned even if max_steps was reached before
        `convergence_fn` was satisfied. To check per-system convergence,
        evaluate `convergence_fn(final_state)` on the returned state
    """
    # create a default convergence function if one is not provided
    # TODO: document this behavior
    if convergence_fn is None:
        convergence_fn = generate_energy_convergence_fn(energy_tol=1e-3)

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
        and {*map(callable, optimizer)} == {True}
    ):
        init_fn, step_fn = optimizer
    else:
        optimizer_type = type(optimizer).__name__
        raise TypeError(
            f"Invalid {optimizer_type=}, must be key from Optimizer or a tuple of "
            f"(init_func, step_func), got {optimizer_type}"
        )

    max_iterations = max_steps // steps_between_swaps
    # the autobatcher retires groups after max(max_iterations, 1) swaps, which is
    # before max_steps when max_steps isn't a multiple of steps_between_swaps
    step_limit = min(max_steps, max(max_iterations, 1) * steps_between_swaps)
    autobatcher = _configure_in_flight_autobatcher(
        initial_state, model, autobatcher=autobatcher, max_iterations=max_iterations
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
            model,
            init_kwargs=optimizer_kwargs,
            max_memory_scaler=autobatcher.max_memory_scaler,
            memory_scales_with=autobatcher.memory_scales_with,
            cutoff=autobatcher.cutoff,
            memory_scaling_factor=autobatcher.memory_scaling_factor,
            max_atoms_to_try=autobatcher.max_atoms_to_try,
            oom_error_message=autobatcher.oom_error_message,
            max_memory_padding=autobatcher.max_memory_padding,
        )
    autobatcher.load_states(state)
    if trajectory_reporter is not None:
        trajectory_reporter = _configure_reporter(
            trajectory_reporter, properties=["potential_energy"]
        )

    # Auto-detect initial step from trajectory files for resuming optimizations
    step = _determine_initial_step_for_optimize(trajectory_reporter, state)

    # Save initial state into step 0
    _write_initial_state(trajectory_reporter, state, model)

    last_energy = None
    all_converged_states: list[T] = []
    convergence_tensor = None
    og_filenames = trajectory_reporter.filenames if trajectory_reporter else None

    tqdm_pbar = None
    if pbar and autobatcher:
        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        pbar_kwargs.setdefault("desc", "Optimize")
        pbar_kwargs.setdefault("disable", None)
        tqdm_pbar = tqdm(total=initial_state.n_systems, **pbar_kwargs)

    n_unconverged = 0
    while True:
        result = autobatcher.next_batch(state, convergence_tensor)
        newly_converged = result[1]
        if tqdm_pbar:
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
        next_state, converged_states = result
        all_converged_states.extend(converged_states)
        if next_state is None:  # all states have converged
            break
        state = next_state
        active_og_sys_idx = autobatcher.system_indices(autobatcher.current_idx)

        # point the reporter at the files of the systems now in the batch
        if trajectory_reporter is not None and og_filenames is not None:
            active_filenames = [og_filenames[i] for i in active_og_sys_idx]
            if trajectory_reporter.filenames != active_filenames:
                trajectory_reporter.reopen_trajectories(filenames=active_filenames)

        for _step in range(steps_between_swaps):
            if hasattr(state, "energy"):
                last_energy = state.energy
            state = step_fn(state=state, model=model)

            if trajectory_reporter:
                trajectory_reporter.report(
                    state, step[active_og_sys_idx].tolist(), model=model
                )
            step[active_og_sys_idx] += 1
            exceeded_max_steps = step > step_limit
            # systems outside the batch never step, so only the batch decides
            if exceeded_max_steps[active_og_sys_idx].all():
                break

        if last_energy is None:
            raise ValueError("last_energy cannot be None")
        convergence_tensor = convergence_fn(state, last_energy)
        # Retire systems that exceeded max steps from the batch, counting the
        # groups that retire unconverged
        exceeded = exceeded_max_steps[active_og_sys_idx]
        unconverged = torch.zeros(
            state.n_groups, dtype=torch.long, device=state.device
        ).index_add(0, state.group_idx, (exceeded & ~convergence_tensor).long())
        n_unconverged = n_unconverged + (unconverged > 0).sum()  # stays on device
        convergence_tensor = convergence_tensor | exceeded

    if trajectory_reporter:
        trajectory_reporter.finish()
    if n_unconverged:
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{int(n_unconverged)} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    if autobatcher:
        final_states_ordered = autobatcher.restore_original_order(all_converged_states)
        result = ts.concatenate_states(final_states_ordered)
        logger.info("optimize: complete, %d systems returned", result.n_systems)
        return result

    # Unreachable: _configure_in_flight_autobatcher always returns InFlightAutoBatcher
    raise RuntimeError(
        "autobatcher is always truthy after _configure_in_flight_autobatcher"
    )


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


def static(
    system: StateLike,
    model: ModelInterface,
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

    Args:
        system (StateLike): Input system to calculate properties for
        model (ModelInterface): Neural network model module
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
    state: SimState = ts.initialize_state(system, model.device, model.dtype)
    logger.info("static: n_systems=%d", state.n_systems)

    batch_iterator = _configure_batches_iterator(state, model, autobatcher=autobatcher)
    properties = ["potential_energy"]
    if model.compute_forces:
        properties.append("forces")
    if model.compute_stress:
        properties.append("stress")
    from_dict = isinstance(trajectory_reporter, dict)
    if from_dict:
        traj_dict = dict(copy.deepcopy(trajectory_reporter))
        traj_dict["state_kwargs"] = {
            "variable_atomic_numbers": True,
            "variable_masses": True,
            "save_forces": model.compute_forces,
            **(traj_dict.get("state_kwargs") or {}),
        }
        trajectory_reporter = traj_dict
    trajectory_reporter = _configure_reporter(
        trajectory_reporter or {"filenames": None},
        properties=properties,
    )
    # If forces are also a property, write them only from the property calculator
    calculators = trajectory_reporter.prop_calculators.values()
    if from_dict and any("forces" in calcs for calcs in calculators):
        trajectory_reporter.state_kwargs["save_forces"] = False

    @dataclass(kw_only=True)
    class StaticState(SimState):
        energy: torch.Tensor
        forces: torch.Tensor
        stress: torch.Tensor

        _atom_attributes: ClassVar[set[str]] = {"forces"}
        _system_attributes: ClassVar[set[str]] = {
            "energy",
            "stress",
        }

    all_props: list[dict[str, torch.Tensor]] = []
    og_filenames = trajectory_reporter.filenames

    tqdm_pbar = None
    if pbar and autobatcher:
        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        pbar_kwargs.setdefault("desc", "Static")
        pbar_kwargs.setdefault("disable", None)
        tqdm_pbar = tqdm(total=state.n_systems, **pbar_kwargs)

    original_indices: list[int] = []
    # Handle both BinningAutoBatcher and list of tuples
    for sub_state, system_indices in batch_iterator:
        original_indices.extend(system_indices)
        # set up trajectory reporters
        if autobatcher and trajectory_reporter and og_filenames is not None:
            # we must remake the trajectory reporter for each system
            trajectory_reporter.reopen_trajectories(
                filenames=[og_filenames[idx] for idx in system_indices]
            )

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
        all_props.extend(props)

        if tqdm_pbar:
            tqdm_pbar.update(static_state.n_systems)

    trajectory_reporter.finish()

    if isinstance(batch_iterator, BinningAutoBatcher):
        # reorder properties to match original order of states
        indexed_props = list(zip(original_indices, all_props, strict=True))
        return [prop for _, prop in sorted(indexed_props, key=operator.itemgetter(0))]

    return all_props
