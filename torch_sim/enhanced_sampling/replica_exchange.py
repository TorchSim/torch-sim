"""Parallel tempering: replica exchange molecular dynamics in one batch.

The replicas of a physical system are systems of one batch that form a *ladder*: an
optimizer group (``state.group_idx``) of consecutive systems ordered by increasing
temperature, or at one temperature by pressure under constant pressure. A single
forward pass advances every replica of every ladder. Every ``exchange_interval``
steps neighboring replicas of each ladder try to swap their configurations with the
Metropolis criterion of Sugita and Okamoto [1]_, alternating between the pairs
starting at even and odd ladder positions [2]_.

Each replica keeps its temperature, its integrator settings and its trajectory file,
so the files of ``ts.integrate`` hold one temperature each. What moves is the
configuration, the *walker*: positions, cell, momenta, forces, energy and model
extras. Momenta that move from temperature T_j to T_i are scaled by sqrt(T_i/T_j), so
the kinetic energies cancel from the acceptance probability. Thermostat variables,
such as a Nosé-Hoover chain, belong to the heat bath and stay with the replica, so
the Nosé-Hoover invariant jumps at accepted exchanges. Trajectory files don't store
extras, so record ``state.replica_walker`` with a prop calculator at the state cadence
to follow a walker through the ladder with :func:`demux_walkers`. At constant volume
all replicas of a ladder share one cell.

Batching keeps the systems of a group in one batch, so each ladder runs
in a single batch and its replicas share every step. A whole ladder must fit in
memory.

Example::

    import torch_sim as ts
    from torch_sim.enhanced_sampling import (
        exchange_acceptance,
        parallel_tempering,
        replica_ladder,
    )

    ladder, temperatures = replica_ladder(state, [300, 400, 530, 700])
    final = ts.integrate(
        ladder,
        model,
        integrator=parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=100),
        temperature=temperatures,
        timestep=0.002,
        n_steps=10_000,
    )
    exchange_acceptance(final)  # pair (i, i + 1) at index i, NaN at the ladder tops

References:
    .. [1] Y. Sugita and Y. Okamoto, "Replica-exchange molecular dynamics method for
       protein folding", Chem. Phys. Lett. 314, 141-151 (1999).
    .. [2] S. Syed, A. Bouchard-Côté, G. Deligiannidis and A. Doucet, "Non-reversible
       parallel tempering: a scalable highly parallel MCMC scheme", J. R. Stat. Soc.
       B 84, 321-350 (2022).
"""

import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from torch_sim._duecredit import dcite
from torch_sim.integrators import INTEGRATOR_REGISTRY, Integrator
from torch_sim.integrators.md import MDState, _check_stress, _update_from_model
from torch_sim.integrators.npt import NPTState
from torch_sim.models.interface import ModelInterface
from torch_sim.state import (
    SimState,
    _copies,
    _declared_attrs,
    _draw,
    _take,
    concatenate_states,
)
from torch_sim.steered_md import _require_energy
from torch_sim.typing import SystemExtras


WALKER, STEP = SystemExtras.REPLICA_WALKER, SystemExtras.REPLICA_STEP
ATTEMPTS, ACCEPTS = SystemExtras.REPLICA_ATTEMPTS, SystemExtras.REPLICA_ACCEPTS
_COUNTERS = (STEP, ATTEMPTS, ACCEPTS)

# Fields that stay with the replica in an exchange: thermostat and barostat settings
# and variables. Everything else of a system moves with its configuration.
_REPLICA_FIELDS: dict[Integrator, frozenset[str]] = {
    Integrator.nvt_langevin: frozenset(),
    Integrator.nvt_vrescale: frozenset(),
    Integrator.nvt_nose_hoover: frozenset({"chain"}),
    Integrator.npt_crescale_isotropic: frozenset(
        {
            "isothermal_compressibility",
            "tau_p",
            "initial_cell",
            "initial_cell_inv",
            "initial_volume",
        }
    ),
}
# Inputs that define each system's Hamiltonian, which a ladder's replicas must share
_HAMILTONIAN_EXTRAS = (
    SystemExtras.CHARGE,
    SystemExtras.SPIN,
    SystemExtras.TOTAL_CHARGE,
    SystemExtras.TOTAL_SPIN,
    SystemExtras.EXTERNAL_E_FIELD,
    SystemExtras.EXTERNAL_H_FIELD,
)


def _ladder_layout(state: SimState) -> tuple[torch.Tensor, torch.Tensor]:
    """Position of each system in its ladder and the index of its ladder's bottom."""
    sizes = torch.bincount(state.group_idx, minlength=state.n_groups)
    bottom = (torch.cumsum(sizes, 0) - sizes)[state.group_idx]
    return torch.arange(state.n_systems, device=state.device) - bottom, bottom


def _atom_partners(state: SimState, partner: torch.Tensor) -> torch.Tensor:
    """Index of the atom each atom takes its values from when systems swap."""
    counts = state.n_atoms_per_system
    starts = torch.cumsum(counts, 0) - counts
    local = torch.arange(state.n_atoms, device=state.device) - starts[state.system_idx]
    return starts[partner[state.system_idx]] + local


def _check_ladders(state: SimState, kT: torch.Tensor, *, constant_volume: bool) -> None:
    """Raise unless each ladder holds replicas of one system at ordered temperatures.

    Temperatures rise strictly at constant volume, where the replicas must also share
    their cell. At constant pressure they may stay level, for ladders of pressures.
    """
    if state.constraints:
        raise ValueError("Parallel tempering does not support constraints")
    sizes = torch.bincount(state.group_idx, minlength=state.n_groups)
    if bool((sizes < 2).any()):
        raise ValueError(
            "Every ladder (optimizer group) needs at least two replicas, build ladders "
            "with replica_ladder"
        )
    position, bottom = _ladder_layout(state)
    falling = kT[1:] <= kT[:-1] if constant_volume else kT[1:] < kT[:-1]
    if bool(falling[position[1:] > 0].any()):
        raise ValueError(
            "Temperatures must increase strictly along each ladder at constant volume, "
            "level temperatures need a constant-pressure integrator"
            if constant_volume
            else "Temperatures must not decrease along a ladder"
        )
    counts = state.n_atoms_per_system
    if not torch.equal(counts, counts[bottom]):
        raise ValueError("All replicas of a ladder must have the same atoms")
    reference = _atom_partners(state, bottom)
    shared = {
        "atomic_numbers": (state.atomic_numbers, reference),
        "masses": (state.masses, reference),
        "pbc": (state.pbc, bottom),
    }
    if constant_volume:
        shared["cell"] = (state.cell, bottom)
    shared |= {
        key: (state.system_extras[key], bottom)
        for key in _HAMILTONIAN_EXTRAS
        if key in state.system_extras
    }
    for name, (values, index) in shared.items():
        if not torch.equal(values, values[index]):
            raise ValueError(f"All replicas of a ladder must have the same {name}")


def _swap_systems(state: SimState, partner: torch.Tensor, keep: frozenset[str]) -> None:
    """Give each system the attributes and extras of ``partner``, except ``keep``.

    The exchange counters always stay with their replica.
    """
    atom_partner = _atom_partners(state, partner)
    keep |= frozenset(_COUNTERS) | {"_rng_streams"}
    for scope, index in (("per-atom", atom_partner), ("per-system", partner)):
        for name, value in _declared_attrs(state, scope):
            if name not in keep:
                setattr(state, name, _take(value, index))
    for extras, index in (
        (state.atom_extras, atom_partner),
        (state.system_extras, partner),
    ):
        for key, value in extras.items():
            if key not in keep:
                extras[key] = value[index]


def _replica_temperatures(kT: Any, state: SimState) -> torch.Tensor:
    """``kT`` as a tensor, raising unless it holds one temperature per replica."""
    kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
    if kT.shape != (state.n_systems,):
        raise ValueError(
            f"Parallel tempering needs one temperature per replica, i.e. shape "
            f"({state.n_systems},), got {tuple(kT.shape)}"
        )
    return kT


@dcite("10.1016/S0009-2614(99)01123-9")
def _exchange[T: MDState](
    state: T,
    kT: torch.Tensor,
    lower: torch.Tensor,
    external_pressure: torch.Tensor | None,
    replica_fields: frozenset[str],
) -> T:
    r"""Swap the configurations of the pairs (i, i + 1) of the ``lower`` replicas i.

    A pair swaps with probability

    .. math::

        \min\left(1, \exp\left[(\beta_i - \beta_{i+1})(U_i - U_{i+1})
            + (\beta_i P_i - \beta_{i+1} P_{i+1})(V_i - V_{i+1})\right]\right)

    with potential energies U, volumes V and, at constant pressure, external
    pressures P. Accepted pairs swap all attributes and extras except
    ``replica_fields`` and the counters, and momenta are scaled by
    sqrt(kT_new / kT_old).
    """
    beta = 1 / kT
    log_ratio = (beta - beta.roll(-1)) * (state.energy - state.energy.roll(-1))
    if external_pressure is not None:
        beta_p = beta * external_pressure.expand(state.n_systems)
        log_ratio += (beta_p - beta_p.roll(-1)) * (state.volume - state.volume.roll(-1))
    # Only the lower slot of each proposed pair draws from its stream. A neighboring
    # ladder on a different schedule must not advance this ladder's streams.
    uniform = _draw(state, (state.n_systems,), uniform=True, advance=lower)
    accepted = lower & (torch.log(uniform) < log_ratio)
    systems = torch.arange(state.n_systems, device=state.device)
    partner = torch.where(
        accepted, systems + 1, torch.where(accepted.roll(1), systems - 1, systems)
    )
    _swap_systems(state, partner, replica_fields | {"group_idx", "system_idx"})
    scale = torch.sqrt(kT / kT[partner])[state.system_idx]
    state.momenta = state.momenta * scale.unsqueeze(-1)
    state.system_extras[ATTEMPTS] = state.system_extras[ATTEMPTS] + lower
    state.system_extras[ACCEPTS] = state.system_extras[ACCEPTS] + accepted
    return state


def parallel_tempering(
    integrator: Integrator, *, exchange_interval: int
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Wrap an integrator to run the ladders of a batch as parallel tempering.

    Returns an ``(init, step)`` pair for the ``integrator`` argument of
    ``ts.integrate``. They take the integrator's own arguments, with one temperature
    per replica. Every ``exchange_interval`` steps, neighboring replicas of each
    ladder try to swap configurations with the Metropolis criterion of Sugita and
    Okamoto, plus (β_i P_i − β_j P_j)(V_i − V_j) at constant pressure, alternating
    between pairs at even and odd ladder positions. The state's extras record the
    walker in each replica (``state.replica_walker``), the steps since
    initialization (``state.replica_step``) and the attempted and accepted swaps of
    each replica with the next (:func:`exchange_acceptance`). Each proposal draws
    from the lower replica's stream if the state is seeded, otherwise from torch's
    global generator. A pair is proposed every second attempt, so in a ladder
    of two replicas every ``2 * exchange_interval`` steps.

    Build ladders with :func:`replica_ladder`. Under constant pressure a ladder may
    also hold one temperature at several pressures: repeat the temperature and pass
    one ``external_pressure`` per replica, ordered by pressure. Replicas at equal
    temperature and pressure accept every swap and add nothing. Replicas of a ladder
    must share their atoms and Hamiltonian, including any per-system parameters of
    the model. A state returned by a run with the same integrator continues that run,
    like a registered integrator does: its walkers, counters and thermostat carry
    over, and init settings can't be passed. Deciding whether a step exchanges reads
    one value from the device per step.

    Args:
        integrator: ``nvt_langevin``, ``nvt_vrescale``, ``nvt_nose_hoover`` or
            ``npt_crescale_isotropic``
        exchange_interval: Number of MD steps between exchange attempts

    Returns:
        The init and step functions

    Raises:
        ValueError: For other integrators or an ``exchange_interval`` that isn't a
            positive integer
    """
    if integrator not in _REPLICA_FIELDS:
        raise ValueError(
            f"Parallel tempering supports {', '.join(sorted(_REPLICA_FIELDS))}, got "
            f"{integrator}. "
            "Langevin and Nosé-Hoover NPT carry barostat momenta and kT-dependent "
            "masses, triclinic C-Rescale samples an anisotropic stress the exchange "
            "criterion lacks, NVE has no temperature and BXDE's energy floors belong "
            "to each walker."
        )
    if not isinstance(exchange_interval, int) or exchange_interval < 1:
        raise ValueError(
            f"exchange_interval must be a positive integer, got {exchange_interval}"
        )
    return _TemperingInit(integrator), _TemperingStep(integrator, exchange_interval)


@dataclass(frozen=True)
class _TemperingInit:
    """The init of parallel tempering, which pickles to run in a model's process."""

    integrator: Integrator

    @property
    def __wrapped__(self) -> Callable[..., Any]:  # noqa: PLW3201 (read by inspect)
        """The integrator's init, whose signature runners read."""
        return INTEGRATOR_REGISTRY[self.integrator][0]

    def __call__(
        self, *, state: SimState, model: ModelInterface, **kwargs: Any
    ) -> SimState:
        """Initialize the integrator and the replica extras."""
        base_init = self.__wrapped__
        state_cls = typing.get_type_hints(base_init)["return"]
        return _init(base_init, state_cls, state, model, **kwargs)


@dataclass(frozen=True)
class _TemperingStep:
    """The step of parallel tempering, which pickles to run in a model's process."""

    integrator: Integrator
    exchange_interval: int

    @property
    def __wrapped__(self) -> Callable[..., Any]:  # noqa: PLW3201 (read by inspect)
        """The integrator's step, whose signature runners read."""
        return INTEGRATOR_REGISTRY[self.integrator][1]

    def __call__(
        self, *, state: MDState, model: ModelInterface, **kwargs: Any
    ) -> MDState:
        """Step, then try exchanges where they are due."""
        state = self.__wrapped__(state=state, model=model, **kwargs)
        steps = state.system_extras[STEP] + 1
        state.system_extras[STEP] = steps
        due = steps % self.exchange_interval == 0
        if not bool(due.any()):
            return state
        position, _ = _ladder_layout(state)
        parity = (steps // self.exchange_interval - 1) % 2
        has_next = torch.cat(
            [state.group_idx[1:] == state.group_idx[:-1], torch.zeros_like(due[:1])]
        )
        pressure = kwargs.get("external_pressure")
        if pressure is not None:
            pressure = torch.as_tensor(pressure, device=state.device, dtype=state.dtype)
        return _exchange(
            state,
            _replica_temperatures(kwargs["kT"], state),
            due & has_next & (position % 2 == parity),
            pressure,
            _REPLICA_FIELDS[self.integrator],
        )


def _init(
    base_init: Callable[..., MDState],
    state_cls: type[MDState],
    state: SimState,
    model: ModelInterface,
    **kwargs: Any,
) -> MDState:
    """Initialize a run, or continue one of a ``state_cls`` with replica extras."""
    if model.md_biases:
        raise ValueError("Parallel tempering does not support history-dependent biases")
    _require_energy(model)
    _check_stress(state_cls, model)
    kT = _replica_temperatures(kwargs["kT"], state)
    _check_ladders(state, kT, constant_volume=not issubclass(state_cls, NPTState))
    if type(state) is state_cls and WALKER in state.system_extras:
        if settings := sorted(kwargs.keys() - {"kT", "dt"}):
            raise ValueError(
                f"A parallel tempering state continues its run with the init settings "
                f"it stores, so {settings} can't be applied to it. Pass "
                "SimState.from_state(state) to start a new run."
            )
        return _update_from_model(state, model, initial=True)
    md_state = base_init(state=state, model=model, **kwargs)
    position, _ = _ladder_layout(md_state)
    md_state.system_extras[WALKER] = position
    for key in _COUNTERS:
        md_state.system_extras[key] = torch.zeros_like(position)
    return md_state


def replica_ladder(
    state: SimState, temperatures: Sequence[float] | torch.Tensor
) -> tuple[SimState, torch.Tensor]:
    """Repeat each system of ``state`` once per temperature as a ladder of replicas.

    Each ladder is an optimizer group of consecutive replicas, so autobatching keeps
    it in one batch. Only the configurations and extras are kept, so integrators
    sample momenta at each replica's temperature. Replica-exchange extras of an
    earlier run are dropped. For ladders of pressures under constant pressure, repeat
    a temperature and pass ``external_pressure`` per replica in the same layout, e.g.
    ``torch.tensor(pressures).repeat(state.n_systems)``.

    Args:
        state: Systems to sample, without constraints
        temperatures: Non-decreasing temperatures in K, at least two

    Returns:
        The ladders and the temperature of each replica in K, for the
        ``temperature`` argument of ``ts.integrate``
    """
    temps = torch.as_tensor(temperatures, device=state.device, dtype=state.dtype)
    if temps.ndim != 1 or len(temps) < 2 or bool((temps.diff() < 0).any()):
        raise ValueError(
            f"Need at least two non-decreasing temperatures, got {temperatures}"
        )
    state = SimState.from_state(state)
    for key in (WALKER, *_COUNTERS):
        state.system_extras.pop(key, None)
    ladder = concatenate_states([_copies(system, len(temps)) for system in state.split()])
    ladder.group_idx = torch.arange(
        state.n_systems, device=state.device
    ).repeat_interleave(len(temps))
    return ladder, temps.repeat(state.n_systems)


def exchange_acceptance(state: SimState) -> torch.Tensor:
    """Acceptance rate of swaps between each replica and the next, NaN if never tried."""
    attempts = state.system_extras[ATTEMPTS].to(state.dtype)
    return state.system_extras[ACCEPTS] / attempts.where(attempts > 0, torch.nan)


def demux_walkers(values: torch.Tensor, walkers: torch.Tensor) -> torch.Tensor:
    """Reorder one ladder's frames from replicas to walkers.

    Args:
        values: Frames of each replica [n_frames, n_replicas, ...], e.g. the
            positions read from the replicas' trajectory files, stacked on dim 1
        walkers: Walker in each replica and frame [n_frames, n_replicas], as
            recorded from ``state.replica_walker``

    Returns:
        The frames of each walker [n_frames, n_walkers, ...]

    Raises:
        ValueError: Unless each frame's walkers are 0, ..., n_replicas - 1, as for
            the replicas of one ladder
    """
    values, walkers = torch.as_tensor(values), torch.as_tensor(walkers)
    walker_ids = torch.arange(walkers.shape[1], device=walkers.device)
    if not torch.equal(walkers.sort(dim=1).values, walker_ids.expand_as(walkers)):
        raise ValueError("Demux one ladder at a time: walkers must be 0, ..., n - 1")
    replica_of_walker = torch.argsort(walkers, dim=1)
    index = replica_of_walker.view(*walkers.shape, *[1] * (values.ndim - 2))
    return values.gather(1, index.expand_as(values))
