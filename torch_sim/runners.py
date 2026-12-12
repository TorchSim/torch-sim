"""High level runners: molecular dynamics, optimization and static calculations."""

import contextlib
import inspect
import logging
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from tqdm import tqdm

import torch_sim as ts
from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _sorted_by_index,
)
from torch_sim.integrators import INTEGRATOR_REGISTRY, Integrator
from torch_sim.integrators.bxd import bxd_langevin_step
from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_step
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import (
    OPTIM_REGISTRY,
    BFGSState,
    CellBFGSState,
    CellFireState,
    CellLBFGSState,
    CellOptimState,
    FireState,
    LBFGSState,
    Optimizer,
    OptimState,
)
from torch_sim.optimizers.cell_filters import _setup_cell_factor, get_cell_filter
from torch_sim.state import _CANONICAL_MODEL_KEYS, SimState, detach_state_graph
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.typing import StateLike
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
    model: ModelInterface,
    *,
    autobatcher: BinningAutoBatcher | bool,
) -> BinningAutoBatcher[SimState] | list[tuple[SimState, list[int]]]:
    """Batches to run: the loaded autobatcher, or the whole state as one batch."""
    if autobatcher is False:
        return [(state, [])]
    _require_reorderable_model(model)
    if autobatcher is True:
        autobatcher = BinningAutoBatcher[SimState](model=model, max_memory_padding=0.9)
    if not isinstance(autobatcher, BinningAutoBatcher):
        autobatcher_type = type(autobatcher).__name__
        raise TypeError(
            f"Invalid {autobatcher_type=}, must be bool or BinningAutoBatcher."
        )
    autobatcher.load_states(state)
    return autobatcher


# State types each registered optimizer's init returns, without and with a cell filter
_OPTIM_STATE_TYPES: dict[Optimizer, tuple[type[OptimState], type[CellOptimState]]] = {
    Optimizer.gradient_descent: (OptimState, CellOptimState),
    Optimizer.fire: (FireState, CellFireState),
    Optimizer.lbfgs: (LBFGSState, CellLBFGSState),
    Optimizer.bfgs: (BFGSState, CellBFGSState),
}


def _resumes_optimizer_state(
    state: SimState, optimizer: Optimizer, init_kwargs: dict[str, Any] | None
) -> bool:
    """Whether ``optimize`` continues from ``state`` instead of re-initializing.

    It continues only if ``state`` is what this optimizer's init would build with
    ``init_kwargs`` (state type, cell filter and the settings it stores), so
    chunked runs keep their velocities/Hessians, while e.g. adding a cell filter in a
    second relaxation stage, changing the pressure or switching optimizers
    re-initializes. Without ``init_kwargs`` any state of this optimizer continues.
    Other init kwargs (e.g. FIRE's ``dt_start``, BFGS's ``max_step``) keep the
    state's values when continuing: pass ``SimState.from_state(state)`` to
    re-initialize with new ones.
    """
    plain_type, cell_type = _OPTIM_STATE_TYPES[optimizer]
    if not init_kwargs:
        return type(state) in {plain_type, cell_type}
    if (cell_filter := init_kwargs.get("cell_filter")) is None:
        return type(state) is plain_type
    if type(state) is not cell_type or state.cell_filter != get_cell_filter(cell_filter):
        return False
    # the cell filter settings the state stores, with the filter inits' defaults
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    pressure = init_kwargs.get("scalar_pressure", 0.0) * eye
    cell_factor = init_kwargs.get("cell_factor")
    cell_factor = _setup_cell_factor(state, cell_factor, state.device, state.dtype)
    return (
        bool((state.pressure == pressure).all())
        and bool((state.cell_factor == cell_factor).all())
        and state.hydrostatic_strain == init_kwargs.get("hydrostatic_strain", False)
        and state.constant_volume == init_kwargs.get("constant_volume", False)
        and state.frechet_method == init_kwargs.get("frechet_method")
    )


def _unit_kwargs(func: Callable[..., Any]) -> dict[str, float]:
    """Map the unit-annotated kwargs of an integrator function to their unit factors.

    Reads ``TimeArg``/``InverseTimeArg``/``PressureArg``/``InversePressureArg``
    annotations, including through ``functools.partial`` and decorators. String
    annotations (``from __future__ import annotations``) are evaluated in the
    function's globals; names imported only under ``TYPE_CHECKING`` can't carry a
    unit and are skipped, quoted or not (lazy annotations on Python 3.14+).
    """
    func_globals = getattr(inspect.unwrap(getattr(func, "func", func)), "__globals__", {})
    if sys.version_info >= (3, 14):
        import annotationlib

        sig = inspect.signature(func, annotation_format=annotationlib.Format.FORWARDREF)
    else:
        sig = inspect.signature(func)
    factors: dict[str, float] = {}
    for name, param in sig.parameters.items():
        hint = param.annotation
        if isinstance(hint, str):
            try:
                hint = eval(hint, func_globals)  # noqa: S307
            except (NameError, AttributeError):
                continue
        if (factor := unit_factor_from_annotation(hint)) is not None:
            factors[name] = factor
    return factors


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

    A state returned by an earlier call with the same integrator continues that run:
    its momenta, thermostat and barostat variables and random stream carry over,
    while ``temperature``, ``timestep`` and the kwargs are those of the new call.
    With an autobatcher, batches after the first get new random seeds on each call,
    so a stochastic integrator then continues with different noise.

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
    # close the trajectory files however the run ends, so a failed run can be retried
    with contextlib.ExitStack() as stack:
        if isinstance(trajectory_reporter, TrajectoryReporter):
            stack.enter_context(trajectory_reporter)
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
        dtype, device = initial_state.dtype, initial_state.device
        # at least one step's temperature, so n_steps=0 can still initialize the state
        kTs = _normalize_temperature_tensor(temperature, max(n_steps, 1), initial_state)
        kTs = kTs * unit_system.temperature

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

        # Convert unit-carrying kwargs to internal units per the init/step annotations
        init_kwargs = {} if init_kwargs is None else init_kwargs.copy()
        dt = torch.as_tensor(timestep * unit_system.time, dtype=dtype, device=device)
        for kwargs, func in ((init_kwargs, init_func), (integrator_kwargs, step_func)):
            for key, factor in _unit_kwargs(func).items():
                if kwargs.get(key) is not None:
                    kwargs[key] = kwargs[key] * factor

        batch_iterator = _configure_batches_iterator(
            initial_state, model, autobatcher=autobatcher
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

        final_states: list[T] = []
        og_filenames = trajectory_reporter.filenames if trajectory_reporter else None

        pbar_kwargs = pbar if isinstance(pbar, dict) else {}
        tqdm_pbar = (
            _progress_bar(pbar, total=initial_state.n_systems, desc="Integrate")
            if autobatcher
            else None
        )

        for batch_state, system_indices in batch_iterator:
            batch_kT = (
                kTs[:, system_indices]
                if (system_indices and len(kTs.shape) == 2)
                else kTs
            )
            state = init_func(
                state=batch_state, model=model, kT=batch_kT[0], dt=dt, **init_kwargs
            )

            # Friction is per system for the Langevin integrators. A custom
            # integrator may use the same kwarg name for something else.
            batch_step_kwargs = integrator_kwargs
            gamma = integrator_kwargs.get("gamma")
            if (
                system_indices
                and (step_func is nvt_langevin_step or step_func is bxd_langevin_step)
                and isinstance(gamma, torch.Tensor)
                and gamma.shape == (initial_state.n_systems,)
            ):
                batch_step_kwargs = {**integrator_kwargs, "gamma": gamma[system_indices]}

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
                "disable": pbar is False,
                "desc": f"Batch systems {system_indices}"
                if system_indices
                else "Integrate",
                "leave": False,
                **pbar_kwargs,
            }
            for step in tqdm(
                range(initial_step, initial_step + n_steps), **inner_pbar_kwargs
            ):
                state = step_func(
                    state=state,
                    model=model,
                    dt=dt,
                    kT=batch_kT[step - initial_step],
                    **batch_step_kwargs,
                )

                if trajectory_reporter:
                    trajectory_reporter.report(state, step, model=model)

            # record the final state and properties in the files even off their cadence
            # grids (arrays that already hold the step are skipped)
            if n_steps > 0 and trajectory_reporter and trajectory_reporter.filenames:
                final_step = initial_step + n_steps - 1
                trajectory_reporter.report(state, final_step, model=model, force=True)

            final_states.append(state)
            if tqdm_pbar:
                tqdm_pbar.update(state.n_systems)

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


def _batch_init_kwargs(
    init_kwargs: dict[str, Any], states: SimState, system_indices: list[int]
) -> dict[str, Any]:
    """Select a batch's entries of the per-system and per-group tensors in init_kwargs.

    Batches hold whole optimizer groups, in an order of their own, so a tensor with one
    value per system or group of ``states`` has to follow its systems into the batch.
    """
    system_idx = torch.as_tensor(system_indices, device=states.device)
    group_idx = torch.unique_consecutive(states.group_idx[system_idx])

    def select(value: object) -> object:
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            return value
        if len(value) == states.n_systems:
            return value[system_idx.to(value.device)]
        if len(value) == states.n_groups:
            return value[group_idx.to(value.device)]
        return value

    return {key: select(value) for key, value in init_kwargs.items()}


def _chunked_apply[T: SimState](
    fn: Callable[..., T],
    states: SimState,
    model: ModelInterface,
    init_kwargs: Any,
    **batcher_kwargs: Any,
) -> tuple[T, float | None]:
    """Apply a function to a state in autobatched chunks, so large inputs fit in memory.

    Args:
        fn (Callable): The state function to apply
        states (SimState): The states to apply the function to
        model (ModelInterface): The model to use for the autobatcher
        init_kwargs (Any): Unpacked into state init function.
        **batcher_kwargs: Additional keyword arguments for the autobatcher

    Returns:
        tuple[T, float | None]: A state with the function applied, and the
            max_memory_scaler of the autobatcher, given or estimated, so that
            callers can reuse it instead of estimating it again.
    """
    autobatcher = BinningAutoBatcher(model=model, **batcher_kwargs)
    autobatcher.load_states(states)

    # The bins are held until all are done. Models such as UMA return a graph-carrying
    # energy, so without detaching, each held bin would pin its forward graph until
    # the device fills. Only the values are read downstream.
    initialized_states = [
        detach_state_graph(
            fn(
                model=model,
                state=system,
                **_batch_init_kwargs(init_kwargs, states, system_indices),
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
    model: ModelInterface,
    *,
    optimizer: Optimizer | tuple[Callable[..., T], Callable[..., T]],
    convergence_fn: Callable[[T, torch.Tensor], torch.Tensor] | None = None,
    max_steps: int = 10_000,
    steps_between_swaps: int = 5,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
    autobatcher: InFlightAutoBatcher | bool = False,
    pbar: bool | dict[str, Any] = False,
    init_kwargs: dict[str, Any] | None = None,
    **optimizer_kwargs: Any,
) -> T:
    """Optimize a system using a model and optimizer.

    Args:
        system (StateLike): Input system to optimize (ASE Atoms, Pymatgen Structure, or
            SimState)
        model (ModelInterface): Neural network model module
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
        init_kwargs (dict[str, Any], optional): Additional keyword arguments for optimizer
            init function. An optimizer state ``system`` is not re-initialized if
            it's what this optimizer's init would build: its own state type, with a
            cell filter only if init_kwargs set one (any cell filter state if no
            init_kwargs are given). Custom (init, step) tuples continue from any
            optimizer state unless init_kwargs are given.
        **optimizer_kwargs: Additional keyword arguments for optimizer step function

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
            _require_reorderable_model(model)
        autobatcher = _configure_in_flight_autobatcher(
            initial_state, model, autobatcher=autobatcher
        )

        if isinstance(optimizer, Optimizer):
            resume = _resumes_optimizer_state(initial_state, optimizer, init_kwargs)
        else:
            resume = isinstance(initial_state, OptimState) and not init_kwargs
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
                init_kwargs=init_kwargs or {},
                max_memory_scaler=autobatcher.max_memory_scaler,
                memory_scales_with=autobatcher.memory_scales_with,
                cutoff=autobatcher.cutoff,
                memory_scaling_factor=autobatcher.memory_scaling_factor,
                max_atoms_to_try=autobatcher.max_atoms_to_try,
                oom_error_message=autobatcher.oom_error_message,
                max_memory_padding=autobatcher.max_memory_padding,
            )
        autobatcher.load_states(state)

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

        last_energy = None
        all_converged_states: list[T] = []
        convergence_tensor = None
        og_filenames = trajectory_reporter.filenames if trajectory_reporter else None

        tqdm_pbar = _progress_bar(pbar, total=initial_state.n_systems, desc="Optimize")

        n_unconverged = 0
        while True:
            next_state, newly_converged = autobatcher.next_batch(
                state, convergence_tensor
            )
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
            all_converged_states.extend(newly_converged)
            if next_state is None:  # all states have converged
                break
            state = next_state
            active_og_sys_idx = autobatcher.system_indices(autobatcher.current_idx)

            # point the reporter at the files of the systems now in the batch
            if trajectory_reporter is not None and og_filenames is not None:
                active_filenames = [og_filenames[i] for i in active_og_sys_idx]
                if trajectory_reporter.filenames != active_filenames:
                    trajectory_reporter.reopen_trajectories(filenames=active_filenames)

            stepped = False
            for _step in range(steps_between_swaps):
                # Checked before stepping, so no system steps past the limit: the
                # batch stops for the swap that retires a system out of steps, also one
                # that starts with none left (max_steps=0, or resumed at the limit)
                if (step[active_og_sys_idx] > max_steps).any():
                    break
                if hasattr(state, "energy"):
                    last_energy = state.energy
                state = step_fn(state=state, model=model, **optimizer_kwargs)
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
    if n_unconverged:
        grouped = initial_state.n_groups < initial_state.n_systems
        msg = (
            f"{int(n_unconverged)} of {initial_state.n_groups} "
            f"{'optimizer groups' if grouped else 'systems'} reached the maximum "
            f"number of steps ({max_steps}) without converging."
        )
        warnings.warn(msg, stacklevel=2)
        logger.warning(msg)

    final_states_ordered = autobatcher.restore_original_order(all_converged_states)
    result = ts.concatenate_states(final_states_ordered)
    logger.info("optimize: complete, %d systems returned", result.n_systems)
    return result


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
        state: SimState = ts.initialize_state(system, model.device, model.dtype)
        logger.info("static: n_systems=%d", state.n_systems)
        batch_iterator = _configure_batches_iterator(
            state, model, autobatcher=autobatcher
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

        all_props: list[dict[str, torch.Tensor]] = []
        og_filenames = trajectory_reporter.filenames
        tqdm_pbar = (
            _progress_bar(pbar, total=state.n_systems, desc="Static")
            if autobatcher
            else None
        )
        original_indices: list[int] = []
        for sub_state, system_indices in batch_iterator:
            original_indices.extend(system_indices)
            # point the reporter at the files of the batch's systems
            if autobatcher and og_filenames is not None:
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

    if isinstance(batch_iterator, BinningAutoBatcher):
        return _sorted_by_index(original_indices, all_props)
    return all_props
