import functools
import io
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import pytest
import torch
from ase.build.bulk import bulk

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.constraints import FixAtoms
from torch_sim.integrators.md import (
    MDState,
    NoseHooverChain,
    PerSystemPressureVectorArg,
    TimeArg,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.pair_potential import PairPotentialModel
from torch_sim.properties.correlations import VelocityAutoCorrelation
from torch_sim.runners import _prepare_batch_kwargs, _unit_kwargs
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter
from torch_sim.typing import PerSystemArg, ScopeAnnotation, scope_from_annotation


if TYPE_CHECKING:
    # TYPE_CHECKING-only on purpose: _unit_kwargs must skip unresolvable annotations
    from torch_sim.models.interface import ModelInterface  # noqa: TC004


def ke_reporter(filenames: list[Path]) -> TrajectoryReporter:
    """Reporter writing each state and its kinetic energy, one file per system."""
    return TrajectoryReporter(
        filenames=filenames,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    momenta=state.momenta,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )


@pytest.mark.parametrize(
    ("state_name", "integrator", "max_rel_std"),
    [
        ("ar_supercell_sim_state", ts.Integrator.nve, 0.1),
        ("ar_supercell_sim_state", ts.Integrator.nvt_langevin, 0.2),
        ("ar_double_sim_state", ts.Integrator.nvt_langevin, 0.2),
    ],
    ids=["nve", "nvt", "nvt-double"],
)
def test_integrate_kinetic_energy_fluctuations(
    request: pytest.FixtureRequest,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    state_name: str,
    integrator: ts.Integrator,
    max_rel_std: float,
) -> None:
    """Each system's kinetic energy fluctuates within 10% in NVE and 20% in NVT."""
    state = request.getfixturevalue(state_name)
    traj_files = [tmp_path / f"md_{idx}.h5md" for idx in range(state.n_systems)]
    final_state = ts.integrate(
        system=state,
        model=lj_model,
        integrator=integrator,
        n_steps=10,
        temperature=100.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=ke_reporter(traj_files),
    )

    assert isinstance(final_state, SimState)
    assert final_state.n_atoms == state.n_atoms
    assert not torch.isnan(final_state.energy).any()
    for traj_file in traj_files:
        with TorchSimTrajectory(traj_file) as traj:
            energies = traj.get_array("ke")
        assert np.std(energies) / np.mean(energies) < max_rel_std


@pytest.mark.parametrize("as_tuple", [False, True])
def test_integrate_converts_init_kwarg(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, *, as_tuple: bool
) -> None:
    """integrate converts Nose-Hoover `tau` like `timestep`, also for tuples (#579)."""
    tau = 0.1  # ps, same convention as `timestep`
    integrator = ts.Integrator.nvt_nose_hoover
    final = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.integrators.INTEGRATOR_REGISTRY[integrator]
        if as_tuple
        else integrator,
        n_steps=1,
        temperature=100.0,
        timestep=0.002,
        tau=tau,
    )
    expected = tau * ts.units.MetalUnits.time
    assert torch.allclose(final.chain.tau, torch.full_like(final.chain.tau, expected))


def test_unit_kwargs_read_from_annotations() -> None:
    """Unit factors come from annotations, also through partials and string hints."""
    time = ts.units.MetalUnits.time
    nh_init, nh_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_nose_hoover]
    # kT carries a unit annotation with factor 1 (temperature is converted separately)
    assert _unit_kwargs(nh_init) == {"kT": 1.0, "dt": time, "tau": time}
    assert _unit_kwargs(nh_step) == {"kT": 1.0, "dt": time}
    _, langevin_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]
    langevin_units = {"kT": 1.0, "dt": time, "gamma": 1 / time}
    assert _unit_kwargs(langevin_step) == langevin_units
    assert _unit_kwargs(functools.partial(langevin_step, gamma=1.0)) == langevin_units

    # string annotations, as with `from __future__ import annotations`, resolve in the
    # function's globals (TimeArg is imported above); names imported only under
    # TYPE_CHECKING can't be resolved and carry no unit
    def user_step(
        state: SimState,
        model: "ModelInterface",
        *,
        dt: "TimeArg",
        tau: "TimeArg | None" = None,
    ) -> SimState:
        del model, dt, tau
        return state

    assert _unit_kwargs(user_step) == {"dt": time, "tau": time}

    if sys.version_info >= (3, 14):  # unquoted, lazily evaluated annotations

        def lazy_step(state: SimState, model: ModelInterface, *, dt: TimeArg) -> SimState:
            del model, dt
            return state

        assert _unit_kwargs(lazy_step) == {"dt": time}


def test_integrate_converts_step_kwarg(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """integrate divides inverse-time step kwargs like Langevin `gamma` by time."""
    gamma = 10.0  # 1/ps, same time convention as `timestep`
    # gamma never reaches the state, so spy on the step call. The spy keeps the
    # step's annotations, which integrate reads the units from.
    received: dict[str, object] = {}
    init, real_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]

    @functools.wraps(real_step)
    def spy_step(**kwargs: object) -> MDState:
        received["gamma"] = kwargs["gamma"]
        return real_step(**kwargs)

    ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=(init, spy_step),
        n_steps=1,
        temperature=100.0,
        timestep=0.002,
        gamma=gamma,
    )
    assert received["gamma"] == gamma / ts.units.MetalUnits.time


def test_integrate_double_nvt_multiple_temperatures(
    ar_double_sim_state: SimState,
    mixed_double_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Per-system temperatures as lists or (n_steps, n_systems) tensors."""
    n_steps = 5
    integrate = functools.partial(
        ts.integrate,
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        timestep=0.001,  # ps
    )
    batcher = ts.autobatching.BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=ar_double_sim_state[0].n_atoms,
    )
    integrate(temperature=[100.0, 200.0])  # K
    integrate(temperature=[100.0, 200.0], autobatcher=batcher)
    temperatures = torch.tensor([100.0, 200.0])[None, :].repeat(n_steps, 1)
    integrate(temperature=temperatures, autobatcher=batcher)
    # (n_systems, n_steps) is the wrong way around
    with pytest.raises(ValueError, match="first dimension must be n_steps"):
        integrate(temperature=temperatures.T, autobatcher=batcher)
    with pytest.raises(ValueError, match="second dimension"):
        integrate(temperature=torch.ones(n_steps, 3), autobatcher=batcher)
    # even without steps, the state is initialized at a temperature
    with pytest.raises(ValueError, match="Temperature must not be empty"):
        integrate(temperature=temperatures[:0], n_steps=0)

    # n_steps == n_systems: 1D temperatures are per system, 2D are (n_steps, n_systems)
    init, real_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]
    step_kTs: list[tuple[int, list[float]]] = []  # (n_atoms, temperatures in K)

    def spy_step(**kwargs: Any) -> MDState:
        kelvin = kwargs["kT"] / ts.units.MetalUnits.temperature
        step_kTs.append((kwargs["state"].n_atoms, kelvin.round().tolist()))
        return real_step(**kwargs)

    temps = torch.tensor([100.0, 200.0], dtype=DTYPE, device=DEVICE)
    schedule = torch.tensor([[100.0, 200.0], [300.0, 400.0]], dtype=DTYPE, device=DEVICE)
    n_ar, n_si = mixed_double_sim_state.n_atoms_per_system.tolist()
    one_per_batch = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=n_ar
    )
    per_system = [(n_ar + n_si, [100.0, 200.0])] * 2
    for temperature, autobatcher, expected in (
        (temps, False, per_system),
        (temps.expand(2, 2), False, per_system),
        (schedule, False, [(n_ar + n_si, row) for row in schedule.tolist()]),
        (
            schedule[:, :1],
            one_per_batch,
            [(n_ar, [100.0]), (n_ar, [300.0]), (n_si, [100.0]), (n_si, [300.0])],
        ),
        # each batch steps through its own system's column of the schedule
        (
            schedule,
            one_per_batch,
            [(n_ar, [100.0]), (n_ar, [300.0]), (n_si, [200.0]), (n_si, [400.0])],
        ),
    ):
        step_kTs.clear()
        with (
            pytest.warns(UserWarning, match="n_systems is equal to n_steps")
            if temperature.ndim == 1
            else nullcontext()
        ):
            ts.integrate(
                system=mixed_double_sim_state,
                model=lj_model,
                integrator=(init, spy_step),
                n_steps=2,
                temperature=temperature,
                timestep=0.001,
                autobatcher=autobatcher,
            )
        assert step_kTs == expected


def test_integrate_many_nvt(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """Identical systems in a batch end with the same energy, different ones don't."""
    triple_state = ts.initialize_state(
        [ar_supercell_sim_state, ar_supercell_sim_state, fe_supercell_sim_state],
        lj_model.device,
        lj_model.dtype,
    )
    trajectory_files = [
        tmp_path / f"nvt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]

    final_state = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=ke_reporter(trajectory_files),
    )

    assert isinstance(final_state, SimState)
    assert all(traj_file.is_file() for traj_file in trajectory_files)
    assert not torch.isnan(final_state.energy).any()
    assert not torch.isnan(final_state.positions).any()
    assert not torch.isnan(final_state.momenta).any()

    assert torch.allclose(final_state.energy[0], final_state.energy[1], atol=1e-2)
    assert not torch.allclose(final_state.energy[0], final_state.energy[2], atol=1e-2)


DETERMINISTIC_INTEGRATORS = (
    ts.Integrator.nve,
    ts.Integrator.nvt_nose_hoover,
    ts.Integrator.npt_nose_hoover_isotropic,
)


@pytest.mark.parametrize(
    ("integrator", "autobatched", "final_temperature"),
    [
        *((integrator, False, 80) for integrator in ts.Integrator),
        *((integrator, False, 120) for integrator in DETERMINISTIC_INTEGRATORS),
        # an autobatcher seeds its later batches anew on every call, so there only
        # integrators that draw no noise continue the same run
        *((integrator, True, 80) for integrator in DETERMINISTIC_INTEGRATORS),
    ],
)
def test_integrate_continues_its_own_state(
    integrator: ts.Integrator,
    autobatched: bool,  # noqa: FBT001
    final_temperature: int,
    ar_double_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Two integrate calls end where one call with all their steps does."""

    one_system_per_batch = BinningAutoBatcher(
        lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=ar_double_sim_state.n_atoms / 2,
    )

    step_kwargs: dict[str, Any] = (
        {"external_pressure": 0.0} if integrator.startswith("npt") else {}
    )

    def run(*chunks: tuple[int, int | list[int]]) -> SimState:
        state = ar_double_sim_state.clone()
        state.rng = 0
        for n_steps, temperature in chunks:
            state = ts.integrate(
                state,
                lj_model,
                integrator=integrator,
                n_steps=n_steps,
                temperature=temperature,
                timestep=0.002,
                autobatcher=one_system_per_batch if autobatched else False,
                **step_kwargs,
            )
        return state

    def float_tensors(state: SimState) -> dict[str, torch.Tensor]:
        tensors = {}
        for name, value in state.attributes.items():
            fields = vars(value) if isinstance(value, NoseHooverChain) else {"": value}
            for field, tensor in fields.items():
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                    tensors[f"{name}.{field}"] = tensor
        return tensors

    resumed = float_tensors(run((10, 80), (10, final_temperature)))
    schedule = 80 if final_temperature == 80 else [80] * 10 + [final_temperature] * 10
    uninterrupted = float_tensors(run((20, schedule)))
    assert {"positions.", "momenta.", "cell."} <= resumed.keys() == uninterrupted.keys()
    for name, expected in uninterrupted.items():
        # Refreshing model outputs must preserve the dynamic state exactly.
        assert torch.equal(resumed[name], expected), name


def test_integrate_refreshes_forces_on_resume(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """The first half kick after editing a resumed state uses the current forces."""
    state = ts.nve_init(ar_supercell_sim_state, lj_model, kT=0.01)
    state.positions[0, 0] += 0.4
    expected = state.clone()
    expected.forces = lj_model(expected)["forces"]
    ts.nve_step(expected, lj_model, dt=0.002 * ts.units.MetalUnits.time)
    actual = ts.integrate(
        state,
        lj_model,
        integrator=ts.Integrator.nve,
        n_steps=1,
        temperature=80,
        timestep=0.002,
    )
    assert torch.equal(actual.positions, expected.positions)
    assert torch.equal(actual.momenta, expected.momenta)


def test_integrate_resume_keeps_init_settings_and_rejects_new_ones(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """A resumed state keeps its init settings, takes new step settings, and raises
    for init settings, which used to reset omitted ones to their defaults."""
    kwargs: dict[str, Any] = {
        "integrator": ts.Integrator.npt_langevin_isotropic,
        "n_steps": 2,
        "temperature": 80,
        "timestep": 0.002,
    }
    first = ts.integrate(
        ar_double_sim_state, lj_model, alpha=7.0, external_pressure=0.0, **kwargs
    )
    expected_alpha = torch.full_like(first.alpha, 7.0 / ts.units.MetalUnits.time)
    torch.testing.assert_close(first.alpha, expected_alpha, rtol=1e-15, atol=0)
    resumed = ts.integrate(first, lj_model, external_pressure=1.0, **kwargs)
    assert torch.equal(resumed.alpha, first.alpha)
    with pytest.raises(ValueError, match=r"so \['alpha'\] can't be applied to it"):
        ts.integrate(first, lj_model, alpha=7.0, external_pressure=0.0, **kwargs)
    # another integrator's state starts a new run with the given settings
    nve_state = ts.integrate(
        ar_double_sim_state,
        lj_model,
        integrator=ts.Integrator.nve,
        n_steps=2,
        temperature=80,
        timestep=0.002,
    )
    restarted = ts.integrate(
        nve_state, lj_model, alpha=3.0, external_pressure=0.0, **kwargs
    )
    expected_alpha = torch.full_like(first.alpha, 3.0 / ts.units.MetalUnits.time)
    torch.testing.assert_close(restarted.alpha, expected_alpha, rtol=1e-15, atol=0)
    # only the exact state type resumes: an NVEState is an MDState subclass, so
    # nvt_langevin, whose init builds a plain MDState, initializes it
    langevin = ts.integrate(
        nve_state,
        lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=1,
        temperature=80,
        timestep=0.002,
    )
    assert type(langevin) is MDState
    nose = ts.nvt_nose_hoover_init(ar_double_sim_state, lj_model, kT=0.01, dt=0.1)
    original_tau = nose.chain.tau[1].item()
    nose.chain.tau[0] = 2 * original_tau
    assert nose.chain.tau[1] == original_tau
    with pytest.raises(ValueError, match="chain"):
        nose.chain = nose[0].chain


_PRESSURES = torch.tensor([[0.0, 1.0, 2.0], [1.0, 3.0, 4.0], [2.0, 4.0, 5.0]])


@pytest.mark.parametrize("max_memory_scaler", [100, 35])  # one bin, or two
@pytest.mark.parametrize(
    ("integrator", "pressure", "shared"),
    [  # three systems, so a shared value of one system's shape has a dim of 3 as well
        (ts.Integrator.npt_crescale_isotropic, _PRESSURES[0], False),
        (ts.Integrator.npt_langevin_anisotropic, _PRESSURES[0], True),
        (ts.Integrator.npt_langevin_anisotropic, _PRESSURES[:1], True),
        (ts.Integrator.npt_langevin_anisotropic, _PRESSURES, False),
        (ts.Integrator.npt_crescale_triclinic, _PRESSURES[0], False),
        (ts.Integrator.npt_crescale_triclinic, _PRESSURES, True),
        (ts.Integrator.npt_crescale_triclinic, _PRESSURES[None], True),
        (
            ts.Integrator.npt_crescale_triclinic,
            _PRESSURES * torch.arange(1, 4)[:, None, None],
            False,
        ),
    ],
)
def test_integrate_per_system_kwargs_follow_their_systems(
    lj_model: LennardJonesModel,
    max_memory_scaler: float,
    integrator: ts.Integrator,
    pressure: torch.Tensor,
    *,
    shared: bool,
) -> None:
    """Per-system init (tau_p) and step (external_pressure) settings reach their own
    systems, also when the autobatcher reorders them in one bin or splits them, and
    a pressure of one system's shape reaches every system."""
    systems = [
        bulk("Ar", "fcc", a=5.26, cubic=True).repeat(reps) for reps in (2, 1, (2, 1, 1))
    ]
    state = ts.io.atoms_to_state(systems, device=DEVICE, dtype=DTYPE)
    n_atoms = state.n_atoms_per_system.tolist()
    tau_p = torch.tensor([0.1, 0.2, 0.3], dtype=DTYPE)
    pressure = pressure.to(DTYPE) * 1e-4
    init_fn, step_fn = ts.INTEGRATOR_REGISTRY[integrator]
    pressure_by_n_atoms: dict[int, list[float]] = {}
    one_value = shared and pressure.shape[:1] != (1,)
    value_shape = pressure.shape if one_value else pressure.shape[1:]

    @functools.wraps(step_fn)
    def recording_step(state: SimState, model: LennardJonesModel, **kwargs: Any) -> Any:
        batch_pressure = kwargs["external_pressure"] / ts.units.MetalUnits.pressure
        if shared:  # passed through unsliced
            assert batch_pressure.shape == pressure.shape
            batch_pressure = batch_pressure.reshape(value_shape).expand(
                state.n_systems, *value_shape
            )
        for system_n_atoms, system_pressure in zip(
            state.n_atoms_per_system.tolist(), batch_pressure, strict=True
        ):
            pressure_by_n_atoms[system_n_atoms] = system_pressure.tolist()
        return step_fn(state, model, **kwargs)

    init_kwargs: dict[str, Any] = {"tau_p": tau_p} if "crescale" in integrator else {}
    batcher = BinningAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=max_memory_scaler
    )
    final = ts.integrate(
        state,
        lj_model,
        integrator=(init_fn, recording_step),
        n_steps=1,
        temperature=80,
        timestep=0.002,
        autobatcher=batcher,
        external_pressure=pressure,
        **init_kwargs,
    )
    if "crescale" in integrator:
        torch.testing.assert_close(
            final.tau_p / ts.units.MetalUnits.time, tau_p, rtol=1e-15, atol=0
        )
    per_system = (
        pressure.reshape(value_shape).expand(3, *value_shape) if shared else pressure
    )
    expected = dict(zip(n_atoms, per_system.tolist(), strict=True))
    assert pressure_by_n_atoms.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_allclose(pressure_by_n_atoms[key], values, rtol=1e-14, atol=0)


def test_batch_kwargs_reads_lists_like_tensors(si_sim_state: SimState) -> None:
    """A list of one system's ndim is shared like a tensor, one more dim is per system,
    and a hint with conflicting scope annotations raises."""
    states = ts.concatenate_states([si_sim_state] * 3)
    scopes = {"pressure": ScopeAnnotation("per-system", value_ndim=1)}
    shared = [1.0, 2.0, 3.0]
    for value in (shared, torch.tensor(shared)):
        batch = _prepare_batch_kwargs({"pressure": value}, scopes, states)([2, 0])
        assert batch["pressure"].tolist() == shared
    rows = [[1.0] * 3, [2.0] * 3, [3.0] * 3]
    batch = _prepare_batch_kwargs({"pressure": rows}, scopes, states)([2, 0])
    assert batch["pressure"].tolist() == [rows[2], rows[0]]
    for shared_value in (torch.tensor(1.0), np.array(1.0)):
        assert (
            _prepare_batch_kwargs({"scale": shared_value}, {}, states)([2, 0])["scale"]
            == 1
        )
    global_scope = {"axes": ScopeAnnotation("global")}
    assert (
        _prepare_batch_kwargs({"axes": shared}, global_scope, states)([2, 0])["axes"]
        == shared
    )
    with pytest.raises(TypeError, match="conflicting scopes"):
        scope_from_annotation(PerSystemArg | PerSystemPressureVectorArg)


@pytest.mark.parametrize("required_by", ["builtin", "init", "step"])
def test_integrate_checks_required_kwargs_before_writing(
    ar_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    required_by: str,
) -> None:
    """Missing required settings raise before opening files, including with **kwargs."""

    def requires_pressure(
        state: SimState,
        model: LennardJonesModel,
        *,
        external_pressure: float,
        **kwargs: Any,
    ) -> NoReturn:
        del state, model, external_pressure, kwargs
        raise AssertionError("Should fail before calling the integrator")

    integrators = {
        "builtin": ts.Integrator.npt_langevin_isotropic,
        "init": (requires_pressure, ts.nve_step),
        "step": (ts.nve_init, requires_pressure),
    }
    filename = tmp_path / "md.h5"
    filename.write_bytes(b"earlier run")
    with pytest.raises(TypeError, match=r"requires \['external_pressure'\]"):
        ts.integrate(
            ar_double_sim_state,
            lj_model,
            integrator=integrators[required_by],
            n_steps=0,
            temperature=80,
            timestep=0.002,
            trajectory_reporter={"filenames": filename, "state_frequency": 1},
        )
    assert filename.read_bytes() == b"earlier run"


@pytest.mark.parametrize("max_memory_scaler", [25, 9])
@pytest.mark.parametrize(
    "integrator", [ts.Integrator.nvt_nose_hoover, ts.Integrator.npt_nose_hoover_isotropic]
)
def test_integrate_atom_inputs_follow_reordered_systems(
    max_memory_scaler: int, integrator: ts.Integrator
) -> None:
    """Nosé-Hoover momenta follow their systems into reordered or split bins, and the
    energy is that of the state's own species."""
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    state = ts.io.atoms_to_state([atoms, atoms.repeat((2, 1, 1))], DEVICE, DTYPE)
    momenta = (
        torch.arange(state.n_atoms * 3, device=DEVICE, dtype=DTYPE).view(-1, 3).square()
    )
    numbers = torch.arange(1, state.n_atoms + 1, device=DEVICE)
    state.atomic_numbers = numbers
    model = PairPotentialModel(
        pair_fn=lambda distances, first, second: (first + second) * distances.square(),
        cutoff=4.0,
        device=DEVICE,
        dtype=DTYPE,
        compute_stress=True,
    )
    kwargs: dict[str, Any] = {
        "integrator": integrator,
        "n_steps": 0,
        "temperature": 80,
        "timestep": [0.001, 0.004],  # a list of per-system timesteps
        "momenta": momenta,
    }
    if integrator == ts.Integrator.npt_nose_hoover_isotropic:
        kwargs["external_pressure"] = 0.0
    expected = ts.integrate(state, model, **kwargs)
    batcher = BinningAutoBatcher(
        model, memory_scales_with="n_atoms", max_memory_scaler=max_memory_scaler
    )
    actual = ts.integrate(state, model, **kwargs, autobatcher=batcher)
    assert torch.equal(actual.atomic_numbers, numbers)
    assert torch.equal(actual.momenta, expected.momenta)
    assert torch.equal(actual.energy, model(actual)["energy"])
    chain = "thermostat" if integrator.startswith("npt") else "chain"
    assert torch.equal(getattr(actual, chain).tau, getattr(expected, chain).tau)


@pytest.mark.parametrize(
    ("integrator", "kwargs", "match"),
    [
        (
            ts.Integrator.nvt_langevin,
            {"gama": 1.0},
            r"Unexpected integrator kwargs \['gama'\]",
        ),
        (ts.Integrator.nve, {"state": None}, "Pass state to integrate as system"),
        (ts.Integrator.nve, {"gamma": 1.0}, r"Unexpected integrator kwargs \['gamma'\]"),
        (ts.Integrator.nvt_langevin, {"kT": 1.0}, "Pass kT to integrate as temperature"),
        (ts.Integrator.nvt_langevin, {"dt": 1.0}, "Pass dt to integrate as timestep"),
    ],
)
def test_integrate_rejects_unknown_and_reserved_kwargs(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    integrator: ts.Integrator,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Kwargs no init or step takes raise, and dt/kT come from timestep/temperature."""
    with pytest.raises(TypeError, match=match):
        ts.integrate(
            ar_supercell_sim_state,
            lj_model,
            integrator=integrator,
            n_steps=1,
            temperature=100.0,
            timestep=0.002,
            **kwargs,
        )


@pytest.mark.parametrize("autobatcher", [True, False])
@pytest.mark.parametrize(
    ("integrator", "settings", "match"),
    [
        (
            ts.Integrator.nvt_langevin,
            {"gamma": [1.0, 2.0, 3.0]},
            r"gamma must have one of the shapes \[\(\), \(1,\), \(2,\)\], got \(3,\)",
        ),
        (
            ts.Integrator.nvt_langevin,
            {"gamma": torch.ones(1, 2)},
            r"gamma must have one of the shapes .* got \(1, 2\)",
        ),
        (
            ts.Integrator.npt_crescale_triclinic,
            {"external_pressure": torch.zeros(2, 2)},
            "external_pressure",
        ),
        (
            ts.Integrator.npt_langevin_anisotropic,
            {"external_pressure": torch.zeros(2)},
            "external_pressure",
        ),
    ],
)
def test_invalid_integrator_lengths(
    integrator: ts.Integrator,
    settings: dict[str, Any],
    match: str,
    ar_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    *,
    autobatcher: bool,
) -> None:
    """Invalid friction or pressure shapes fail before opening the trajectory."""
    filename = tmp_path / "md.h5"
    filename.write_bytes(b"earlier run")
    with pytest.raises(ValueError, match=match):
        ts.integrate(
            ar_double_sim_state,
            lj_model,
            integrator=integrator,
            n_steps=1,
            temperature=80,
            timestep=0.002,
            **settings,
            autobatcher=BinningAutoBatcher(
                lj_model, memory_scales_with="n_atoms", max_memory_scaler=10000
            )
            if autobatcher
            else False,
            trajectory_reporter={"filenames": [filename, tmp_path / "other.h5"]},
        )
    assert filename.read_bytes() == b"earlier run"


def test_integrate_routes_kwargs_to_init_and_step(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """chain_length goes to the init and external_pressure to the step of NPT."""
    final = ts.integrate(
        ar_supercell_sim_state,
        lj_model,
        integrator=ts.Integrator.npt_nose_hoover_isotropic,
        n_steps=1,
        temperature=100.0,
        timestep=0.002,
        chain_length=4,
        external_pressure=0.0,
    )
    assert final.barostat.positions.shape[-1] == 4


@pytest.fixture
def ar_fe_ar_states(
    ar_supercell_sim_state: SimState, fe_supercell_sim_state: SimState
) -> list[SimState]:
    """Ar, Fe and Ar supercells, to batch together."""
    return [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]


def assert_moved_in_order(final_states: SimState, states: list[SimState]) -> None:
    """Each final system keeps the atoms of its initial state but has moved them."""
    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)


def read_trajectory_energies(
    final_states: SimState, states: list[SimState], traj_files: list[Path]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Check each system's trajectory ends in its final state, return its pe and steps."""
    energies_and_steps = []
    for init_state, final_state, traj_file in zip(
        states, final_states.split(), traj_files, strict=True
    ):
        assert traj_file.is_file()
        with TorchSimTrajectory(traj_file) as traj:
            traj_state = traj.get_state(
                -1, device=init_state.device, dtype=init_state.dtype
            )
            energies_and_steps.append((traj.get_array("pe"), traj.get_steps("pe")))
        # trajectories store float32: a few ulp of 10 A coordinates
        torch.testing.assert_close(
            traj_state.positions, final_state.positions, rtol=0, atol=1e-5
        )
        assert torch.any(traj_state.positions != init_state.positions)
    return energies_and_steps


def test_integrate_with_autobatcher(
    ar_supercell_sim_state: SimState,
    ar_fe_ar_states: list[SimState],
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """integrate batches with a given autobatcher or, if True, an estimated limit."""
    monkeypatch.setattr(
        "torch_sim.autobatching.estimate_max_memory_scaler", lambda *_a, **_k: 10_000.0
    )
    triple_state = ts.initialize_state(ar_fe_ar_states, lj_model.device, lj_model.dtype)
    given = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260
    )
    for autobatcher in (given, True):
        final_states = ts.integrate(
            system=triple_state,
            model=lj_model,
            integrator=ts.Integrator.nve,
            n_steps=10,
            temperature=300.0,
            timestep=0.001,
            autobatcher=autobatcher,
        )
        assert_moved_in_order(final_states, ar_fe_ar_states)

    # Replicas in different batches get different noise, reproducibly for a seed
    replicas = ts.initialize_state(
        [ar_supercell_sim_state] * 2, lj_model.device, lj_model.dtype
    )
    replicas.rng = 7
    one_per_batch = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=40
    )
    runs = [
        ts.integrate(
            system=replicas.clone(),
            model=lj_model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=5,
            temperature=300.0,
            timestep=0.001,
            autobatcher=one_per_batch,
        ).positions
        for _ in range(2)
    ]
    n_atoms = ar_supercell_sim_state.n_atoms
    assert not torch.equal(runs[0][:n_atoms], runs[0][n_atoms:])
    torch.testing.assert_close(runs[0], runs[1])


@pytest.mark.parametrize("group_idx", [None, [0, 1, 1]])
def test_integrate_with_autobatcher_and_reporting(
    ar_fe_ar_states: list[SimState],
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
) -> None:
    """Each system's trajectory ends in its final state, also in multi-system groups."""
    triple_state = ts.initialize_state(ar_fe_ar_states, lj_model.device, lj_model.dtype)
    if group_idx is not None:
        triple_state.group_idx = torch.tensor(group_idx, device=triple_state.device)
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=300,
    )
    trajectory_files = [
        tmp_path / f"nvt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"pe": lambda state: state.energy}},
    )
    final_states = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,
        timestep=0.001,
        trajectory_reporter=reporter,
        autobatcher=autobatcher,
    )

    assert_moved_in_order(final_states, ar_fe_ar_states)
    for energies, energy_steps in read_trajectory_energies(
        final_states, ar_fe_ar_states, trajectory_files
    ):
        # includes initial state at step 0, hence 10 + 1
        assert len(energies) == len(energy_steps) == 11


@pytest.mark.parametrize(
    "convergence_fn",
    [ts.generate_force_convergence_fn(force_tol=1e-1), None],
    ids=["force", "default"],
)
def test_optimize_fire(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    convergence_fn: Callable | None,
) -> None:
    """FIRE lowers forces and energy, with force or the default energy convergence."""
    traj_file = tmp_path / "opt.h5md"
    reporter = TrajectoryReporter(
        filenames=traj_file,
        prop_calculators={1: {"energy": lambda state: state.energy}},
    )
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    original_state = ar_supercell_sim_state.clone()

    final_state = ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=convergence_fn,
        trajectory_reporter=reporter,
        cell_filter=ts.CellFilter.unit,
    )

    with TorchSimTrajectory(traj_file) as traj:
        energies = traj.get_array("energy")
    assert torch.all(final_state.forces.abs() < 3e-1)
    assert energies.shape[0] >= 11
    assert energies[0] > energies[-1]
    assert not torch.allclose(original_state.positions, final_state.positions)


def test_batched_optimize_fire(
    ar_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """Test batched FIRE optimization with LJ potential."""
    trajectory_files = [
        tmp_path / f"nvt_{idx}.h5md" for idx in range(ar_double_sim_state.n_systems)
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    velocities=state.velocities,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.optimize(
        system=ar_double_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-5),
        trajectory_reporter=reporter,
        max_steps=500,
        cell_filter=ts.CellFilter.unit,
    )

    assert torch.all(final_state.forces.abs() < 1e-4)


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize("group_idx", [[0, 1, 2], [0, 0, 1]])
def test_optimize_per_system_kwargs_follow_their_systems(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    group_idx: list[int],
) -> None:
    """Per-system and per-group tensors reach their systems and stay with them, although
    the state is initialized in memory-sorted batches."""
    state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state, si_sim_state])
    state.group_idx = torch.tensor(group_idx, device=DEVICE)
    cell_factor = torch.tensor([10.0, 20.0, 30.0], device=DEVICE, dtype=DTYPE)
    dt_start = torch.tensor([0.01, 0.02, 0.03], device=DEVICE, dtype=DTYPE)
    dt_start = dt_start[: state.n_groups]
    max_step = 2 * dt_start
    cell_filters = [ts.CellFilter.unit, ts.CellFilter.frechet, ts.CellFilter.unit]
    final_state = ts.optimize(
        state,
        lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=1,
        cell_filter=cell_filters,
        cell_factor=cell_factor,
        dt_start=dt_start,
        max_step=max_step,
    )
    assert final_state.cell_filter.tolist() == [
        ts.CellFilter.unit,
        ts.CellFilter.frechet,
        ts.CellFilter.unit,
    ]
    assert torch.equal(final_state.cell_factor.flatten(), cell_factor)
    assert torch.equal(final_state.dt, dt_start)  # FIRE's first step keeps dt
    assert torch.equal(final_state.max_step, max_step)
    with pytest.raises(ValueError, match="dt_start must have"):
        ts.optimize(state, lj_model, optimizer=ts.Optimizer.fire, dt_start=torch.ones(4))
    from_numpy = ts.optimize(  # numpy arrays follow their systems like tensors
        state,
        lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=1,
        cell_filter=np.array([option.name for option in cell_filters]),
        cell_factor=cell_factor.numpy(),
        max_step=[0.3],
    )
    assert torch.equal(from_numpy.cell_factor.flatten(), cell_factor)
    assert torch.equal(from_numpy.cell_filter, final_state.cell_filter)
    assert from_numpy.max_step.tolist() == [0.3] * state.n_groups
    # a leading dim of 1 is shared by all groups, and a (1, n) row, which used to be
    # reshaped into the order of the batch it reached, raises
    shared = ts.optimize(
        state,
        lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=1,
        max_step=torch.tensor([0.3], device=DEVICE, dtype=DTYPE),
    )
    assert shared.max_step.tolist() == [0.3] * state.n_groups
    with pytest.raises(
        ValueError, match=r"max_step must have \d values.*got shape \(1, \d\)"
    ):
        ts.optimize(state, lj_model, optimizer=ts.Optimizer.fire, max_step=max_step[None])

    # values of unannotated kwargs can't follow their systems, so they raise
    def custom_init(
        state: SimState, model: LennardJonesModel, *, dt_start: torch.Tensor
    ) -> ts.optimizers.FireState:
        return ts.fire_init(state, model, dt_start=dt_start)

    with pytest.raises(TypeError, match="doesn't annotate it as PerSystemArg"):
        ts.optimize(
            state,
            lj_model,
            optimizer=(custom_init, ts.fire_step),
            max_steps=1,
            dt_start=torch.full((state.n_systems,), 0.01, device=DEVICE, dtype=DTYPE),
        )


def test_optimize_reused_energy_buffer(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An energy buffer reused by a calculator must not trigger false convergence."""
    state = ar_supercell_sim_state
    state.positions[0, 0] += 0.4
    buffer = torch.empty(1, dtype=state.dtype, device=state.device)
    forward = lj_model.forward

    def reuse_energy(state: SimState) -> dict[str, torch.Tensor]:
        output = forward(state)
        output["energy"] = buffer.copy_(output["energy"])
        return output

    monkeypatch.setattr(lj_model, "forward", reuse_energy)
    with pytest.warns(UserWarning, match="reached the maximum"):
        ts.optimize(
            state,
            lj_model,
            optimizer=ts.Optimizer.gradient_descent,
            max_steps=2,
            steps_between_swaps=2,
            convergence_fn=ts.generate_energy_convergence_fn(energy_tol=1e-12),
        )


def test_optimize_with_autobatcher(
    ar_fe_ar_states: list[SimState],
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """optimize batches with a given autobatcher or, if True, an estimated limit."""
    monkeypatch.setattr(
        "torch_sim.autobatching.determine_max_batch_size", lambda *_a, **_k: 200
    )
    triple_state = ts.initialize_state(ar_fe_ar_states, lj_model.device, lj_model.dtype)
    given = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260
    )
    for autobatcher in (given, True):
        final_states = ts.optimize(
            system=triple_state,
            model=lj_model,
            optimizer=ts.Optimizer.fire,
            convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
            autobatcher=autobatcher,
            cell_filter=ts.CellFilter.unit,
        )
        assert_moved_in_order(final_states, ar_fe_ar_states)


@pytest.mark.parametrize("group_idx", [None, [0, 1, 1]])
def test_optimize_with_autobatcher_and_reporting(
    ar_fe_ar_states: list[SimState],
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
) -> None:
    """Each trajectory ends in its converged state, also in multi-system groups."""
    triple_state = ts.initialize_state(ar_fe_ar_states, lj_model.device, lj_model.dtype)
    triple_state.positions += torch.randn_like(triple_state.positions) * 0.1
    if group_idx is not None:
        triple_state.group_idx = torch.tensor(group_idx, device=triple_state.device)

    autobatcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=300
    )
    trajectory_files = [
        tmp_path / f"opt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]
    # off the cadence, final states come from the write for newly converged systems
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1000,
        prop_calculators={1: {"pe": lambda state: state.energy}},
    )

    optimize = functools.partial(
        ts.optimize,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        cell_filter=ts.CellFilter.unit,
    )
    final_states = optimize(
        triple_state.clone(), trajectory_reporter=reporter, autobatcher=autobatcher
    )

    assert_moved_in_order(final_states, ar_fe_ar_states)
    assert torch.all(final_states.forces.abs() < 1e-1)
    # Swapping systems in and out changes neither their results nor their order:
    # measured bit-identical to the unbatched run, where swapping the two (differently
    # rattled) Ar supercells would be off by 0.3 A
    unbatched = optimize(triple_state.clone())
    for name in ("positions", "cell", "energy"):
        torch.testing.assert_close(
            getattr(final_states, name), getattr(unbatched, name), rtol=0, atol=1e-10
        )
    for energies, energy_steps in read_trajectory_energies(
        final_states, ar_fe_ar_states, trajectory_files
    ):
        assert len(energy_steps) > 0
        assert len(energies) > 0
        assert energies[0] > energies[-1]  # optimization lowers the energy


@pytest.mark.parametrize("state_name", ["ar_supercell_sim_state", "ar_double_sim_state"])
def test_static(
    request: pytest.FixtureRequest,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    state_name: str,
) -> None:
    """static returns a prop dict per system and writes it as one frame per file."""
    state = request.getfixturevalue(state_name)
    trajectory_files = [tmp_path / f"static_{idx}.h5md" for idx in range(state.n_systems)]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
        state_kwargs={"save_forces": True},
    )

    props = ts.static(system=state, model=lj_model, trajectory_reporter=reporter)

    assert isinstance(props, list)
    assert len(props) == state.n_systems
    for system_props, traj_file, n_atoms in zip(
        props, trajectory_files, state.n_atoms_per_system.tolist(), strict=True
    ):
        with TorchSimTrajectory(traj_file) as traj:
            saved_energy = traj.get_array("potential_energy")
            assert len(saved_energy) == 1  # static calc = single frame
            np.testing.assert_allclose(
                saved_energy[0], system_props["potential_energy"].numpy()
            )
            assert traj.get_array("atomic_numbers").shape == (1, n_atoms)
            assert traj.get_array("masses").shape == (1, n_atoms)
            assert "forces" in traj.array_registry


@pytest.mark.parametrize(
    ("reporter_kwargs", "expect_forces"),
    [
        ({}, True),  # Default forces property
        ({"state_kwargs": None}, True),
        ({"model_properties": {1: ["forces", "stress"]}}, True),
        ({"prop_calculators": {1: {"energy": lambda state: state.energy}}}, True),
        (
            {
                "prop_calculators": {1: {"energy": lambda state: state.energy}},
                "state_kwargs": {"save_forces": False},
            },
            False,
        ),
    ],
)
def test_static_dict_reporter_forces(
    *,
    rattled_ar_supercell_stretched_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    reporter_kwargs: dict,
    expect_forces: bool,
) -> None:
    """Test that a dict reporter writes forces once unless the user disables them."""
    state = rattled_ar_supercell_stretched_sim_state
    traj_file = tmp_path / "static.h5md"
    ts.static(
        system=state,
        model=lj_model,
        trajectory_reporter=dict(filenames=[traj_file], **reporter_kwargs),
    )

    with TorchSimTrajectory(traj_file) as traj:
        assert ("forces" in traj.array_registry) == expect_forces
        if expect_forces:
            np.testing.assert_allclose(
                traj.get_array("forces"),
                lj_model(state)["forces"][None].numpy(),
            )


@pytest.mark.parametrize(
    "options",
    [
        {"prop_calculators": {1: {"forces": lambda state: state.forces}}},
        {"state_kwargs": {"save_forces": True}},
        {"model_properties": {1: ["forces"], 2: ["forces"]}},
    ],
)
def test_model_property_conflict(tmp_path: Path, options: dict) -> None:
    """Reject duplicate writers before the reporter opens an existing file."""
    filename = tmp_path / "existing.h5"
    filename.write_bytes(b"untouched")
    kwargs: dict[str, Any] = {"model_properties": {2: ["forces"]}, **options}
    with pytest.raises(ValueError, match="Property 'forces' is already scheduled"):
        TrajectoryReporter(filename, **kwargs)
    assert filename.read_bytes() == b"untouched"


@pytest.mark.parametrize(
    "runner", ["static", "nvt_langevin", "nvt_nose_hoover", "optimize"]
)
def test_report_model_properties(
    runner: str,
    ar_supercell_sim_state: SimState,
    si_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report each system's raw predictions, even off cadence, with one call per step."""
    state = ts.concatenate_states([ar_supercell_sim_state, si_sim_state])
    state.rng = 536
    files = [tmp_path / f"model_{idx}.h5" for idx in range(state.n_systems)]
    calls = 0

    def forward(batch: SimState) -> dict[str, torch.Tensor]:
        nonlocal calls
        # Distinguish the two systems and every model call, including the initial one.
        per_atom = batch.atomic_numbers + calls
        per_system = batch.n_atoms_per_system + calls
        calls += 1
        return {
            "energy": per_system.to(batch.dtype),
            "forces": per_atom.to(batch.dtype)[:, None].repeat(1, 3),
            "stress": per_system.to(batch.dtype)[:, None, None].repeat(1, 3, 3),
            "energies": per_atom.to(batch.dtype),
            "score": per_system,
            "unscheduled": per_atom * 2,
        }

    monkeypatch.setattr(lj_model, "forward", forward)
    reporter = TrajectoryReporter(
        files,
        model_properties={2: ["energy", "forces", "stress", "energies", "score"]},
        prop_calculators={2: {"potential_energy": lambda state: state.energy}},
    )
    if runner == "static":
        props = ts.static(state, lj_model, trajectory_reporter=reporter)
        for item, single in zip(props, state.split(), strict=True):
            assert torch.equal(item["energies"], single.atomic_numbers)
            assert torch.equal(item["unscheduled"], 2 * single.atomic_numbers)
    elif runner == "optimize":
        state.constraints = FixAtoms(atom_idx=[0])
        optimized = ts.optimize(
            state,
            lj_model,
            optimizer=ts.Optimizer.gradient_descent,
            trajectory_reporter=reporter,
            steps_between_swaps=3,
            convergence_fn=ts.generate_force_convergence_fn(force_tol=100),
        )
        assert optimized.forces[0].count_nonzero() == 0
    else:
        ts.integrate(
            state,
            lj_model,
            integrator=ts.Integrator(runner),
            trajectory_reporter=reporter,
            n_steps=3,
            temperature=100,
            timestep=0.001,
        )

    assert calls == (1 if runner == "static" else 4)
    steps = np.array([0] if runner == "static" else [0, 2, 3])
    for filename, single in zip(files, state.split(), strict=True):
        atom_rows = steps[:, None] + single.atomic_numbers.cpu().numpy()
        system_rows = steps[:, None] + single.n_atoms
        with TorchSimTrajectory(filename) as traj:
            assert "unscheduled" not in traj.array_registry
            for name in ("energy", "potential_energy", "score"):
                np.testing.assert_array_equal(traj.get_array(name), system_rows)
            np.testing.assert_array_equal(traj.get_steps("stress"), steps)
            np.testing.assert_array_equal(
                traj.get_array("stress")[:, :, 0, 0], system_rows
            )
            np.testing.assert_array_equal(traj.get_array("energies"), atom_rows)
            np.testing.assert_array_equal(traj.get_array("forces")[:, :, 0], atom_rows)


@pytest.mark.parametrize(
    ("group_idx", "max_memory_scaler"), [(None, 10), ([0, 1, 2, 2], 12)]
)
def test_static_with_autobatcher_and_reporting(
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
    max_memory_scaler: float,
) -> None:
    """Autobatched static returns and writes props in input order, also of groups."""
    # Atom counts: Ar(4), Fe(8), Cu(8), Ar(4, different lattice)
    all_atoms = (
        bulk("Ar", "fcc", a=5.2, cubic=True),
        bulk("Fe", "bcc", a=2.8, cubic=True).repeat((2, 2, 1)),
        bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1)),
        bulk("Ar", "fcc", a=5.3, cubic=True),
    )
    initial_sim_states: list[SimState] = []
    for idx, atoms in enumerate(all_atoms):
        sim_state = ts.initialize_state(
            atoms, device=lj_model.device, dtype=lj_model.dtype
        )
        torch.manual_seed(idx)  # different perturbations for each state
        sim_state.positions += torch.randn_like(sim_state.positions) * 0.05
        initial_sim_states.append(sim_state)

    batched_initial_state = ts.initialize_state(
        initial_sim_states, lj_model.device, lj_model.dtype
    )
    if group_idx is not None:
        batched_initial_state.group_idx = torch.tensor(
            group_idx, device=batched_initial_state.device
        )
    split_initial_states = batched_initial_state.split()

    expected_energies = [
        lj_model(state)["energy"].item() for state in split_initial_states
    ]
    assert len(set(expected_energies)) == len(expected_energies), (
        f"Need unique energies for robust ordering test. Got: {expected_energies}"
    )

    # Atom counts: 4, 8, 8, 4, so systems are batched like [4,4], [8], [8] and the
    # groups of 4, 8 and 12 atoms like [12], [8, 4], a bin that reverses their order
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=max_memory_scaler,
    )

    trajectory_files = [
        tmp_path / f"static_merged_reorder_{idx}.h5md"
        for idx in range(len(split_initial_states))
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
    )

    returned_props = ts.static(
        system=batched_initial_state,
        model=lj_model,
        autobatcher=autobatcher,
        trajectory_reporter=reporter,
    )

    assert len(returned_props) == len(expected_energies)
    for idx, traj_file in enumerate(trajectory_files):
        err_msg = f"mismatch for original state {idx} in {traj_file.name}"
        np.testing.assert_allclose(
            returned_props[idx]["potential_energy"].cpu(),
            expected_energies[idx],
            rtol=1e-5,
            err_msg=err_msg,
        )
        assert traj_file.is_file()
        with TorchSimTrajectory(traj_file) as traj:
            saved_energies = traj.get_array("potential_energy")
            assert len(saved_energies) == 1
            np.testing.assert_allclose(
                saved_energies[0], expected_energies[idx], rtol=1e-5, err_msg=err_msg
            )
            np.testing.assert_equal(
                traj.get_array("atomic_numbers")[0],
                split_initial_states[idx].atomic_numbers[0].cpu(),
                err_msg=err_msg,
            )
    # without a reporter, the same props come back in the same order
    unreported = ts.static(batched_initial_state, lj_model, autobatcher=autobatcher)
    for props, reported in zip(unreported, returned_props, strict=True):
        assert torch.equal(props["potential_energy"], reported["potential_energy"])


def test_runners_progress_bars(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Autobatched runners count finished systems; `pbar` kwargs override defaults."""
    n_atoms = si_double_sim_state.n_atoms
    binning = BinningAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=n_atoms
    )
    in_flight = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=n_atoms
    )
    runs: dict[str, Callable[..., object]] = {
        "Static": functools.partial(ts.static, autobatcher=binning),
        "Optimize": functools.partial(
            ts.optimize, optimizer=ts.Optimizer.fire, max_steps=5, autobatcher=in_flight
        ),
    }
    for default_desc, run in runs.items():
        for desc in (default_desc, "custom"):
            stream = io.StringIO()
            pbar = {"file": stream, "disable": False}
            if desc == "custom":
                pbar["desc"] = desc
            run(si_double_sim_state.clone(), lj_model, pbar=pbar)
            assert f"{desc}: 100%" in stream.getvalue()
            assert "2/2" in stream.getvalue()


def test_failed_runs_close_trajectory_files(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run failing in setup or midway closes the caller's reporter. A reporter dict
    opens its files after setup, so a rejected call leaves an earlier run's files
    intact, and its stateful calculators stay the caller's objects.
    """

    def out_of_memory(*_args: object, **_kwargs: object) -> NoReturn:
        raise RuntimeError("out of memory")

    nve = ts.Integrator.nve
    md_init, _ = ts.integrators.INTEGRATOR_REGISTRY[nve]
    opt_init, opt_step = ts.optimizers.OPTIM_REGISTRY[ts.Optimizer.fire]
    md_kwargs = {"n_steps": 2, "temperature": 300.0, "timestep": 0.001}
    integrate = functools.partial(ts.integrate, **md_kwargs)
    # run, error message, whether it fails in setup (before a reporter dict is opened)
    runs: dict[str, tuple[Callable[..., object], str, bool]] = {
        "integrate_negative_steps": (
            functools.partial(integrate, integrator=nve, n_steps=-1),
            "n_steps must be non-negative, got -1",
            True,
        ),
        "integrate_setup": (
            functools.partial(integrate, integrator=(md_init,)),
            "integrator must be key from Integrator",
            True,
        ),
        "integrate_step": (
            functools.partial(integrate, integrator=(md_init, out_of_memory)),
            "out of memory",
            False,
        ),
        "optimize_no_steps_per_swap": (
            functools.partial(
                ts.optimize, optimizer=ts.Optimizer.fire, steps_between_swaps=0
            ),
            "steps_between_swaps must be positive, got 0",
            True,
        ),
        "optimize_init": (  # runs before the first step, during setup
            functools.partial(ts.optimize, optimizer=(out_of_memory, opt_step)),
            "out of memory",
            True,
        ),
        "optimize_step": (
            functools.partial(ts.optimize, optimizer=(opt_init, out_of_memory)),
            "out of memory",
            False,
        ),
        "static_setup": (  # the state exceeds the memory limit
            functools.partial(
                ts.static,
                autobatcher=BinningAutoBatcher(
                    lj_model, memory_scales_with="n_atoms", max_memory_scaler=1.0
                ),
            ),
            "is greater than max_metric",
            True,
        ),
        "static_forward": (ts.static, "out of memory", False),
    }
    errors = (RuntimeError, ValueError)
    for name, (run, match, in_setup) in runs.items():
        if name == "static_forward":
            monkeypatch.setattr(lj_model, "forward", out_of_memory)
        reporter = TrajectoryReporter(tmp_path / f"{name}.h5", state_frequency=1)
        with pytest.raises(errors, match=match):
            run(ar_supercell_sim_state, lj_model, trajectory_reporter=reporter)
        assert not any(traj.is_open for traj in reporter.trajectories), name
        if not in_setup:
            continue

        vacf = VelocityAutoCorrelation(window_size=2, device=DEVICE)
        reporter_dict = {
            "filenames": tmp_path / f"{name}_earlier.h5",
            "state_frequency": 1,
            "prop_calculators": {1: {"vacf": vacf}},
        }
        reporter_keys = set(reporter_dict)
        integrate(
            ar_supercell_sim_state,
            lj_model,
            integrator=nve,
            trajectory_reporter=reporter_dict,
        )
        assert vacf.window_count == 1, name  # sampled at steps 0, 1 and 2
        with pytest.raises(errors, match=match):
            run(ar_supercell_sim_state, lj_model, trajectory_reporter=reporter_dict)
        assert set(reporter_dict) == reporter_keys
        with TorchSimTrajectory(reporter_dict["filenames"]) as traj:
            assert traj.get_steps("positions").tolist() == [0, 1, 2], name


@pytest.mark.parametrize("mode", ["w", "a"])
def test_runners_with_reporter_without_filenames(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, mode: str
) -> None:
    """static, integrate and optimize accept a reporter with property calculators only."""
    reporter = TrajectoryReporter(
        filenames=None,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
        model_properties={2: ["stress"]},
        trajectory_kwargs={"mode": mode},
    )

    props = ts.static(
        system=ar_supercell_sim_state, model=lj_model, trajectory_reporter=reporter
    )

    assert isinstance(props, list)
    assert len(props) == 1
    assert "potential_energy" in props[0]
    assert isinstance(props[0]["potential_energy"], torch.Tensor)
    assert props[0]["stress"].shape == (1, 3, 3)

    md_state = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=3,
        temperature=300.0,
        timestep=0.002,
        trajectory_reporter=reporter,
    )
    assert isinstance(md_state, MDState)
    # Explicit model outputs take precedence over cached predictions at due steps.
    stress = torch.ones_like(md_state.cell)
    assert "stress" not in reporter.report(md_state, 1, model_outputs={})[0]
    supplied = reporter.report(md_state, 2, model_outputs={"stress": stress})
    assert torch.equal(supplied[0]["stress"], stress)
    with pytest.raises(ValueError, match="Model did not return property 'stress'"):
        reporter.report(md_state, 2, model_outputs={})
    # Stale extras on the input state are not predictions of this model.
    md_state.system_extras["score"] = torch.ones_like(md_state.energy)
    with pytest.raises(ValueError, match="Model did not return property 'score'"):
        TrajectoryReporter(None, model_properties={1: ["score"]}).report(md_state, 1)
    opt_state = ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=3,
        steps_between_swaps=1,
        trajectory_reporter=reporter,
    )
    assert isinstance(opt_state, ts.optimizers.FireState)


@pytest.mark.parametrize(
    ("group_idx", "unconverged"),
    [(None, "4 of 4 systems"), ([0, 0, 1, 1], "2 of 2 optimizer groups")],
)
def test_optimize_resumes_with_partial_batch(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
    unconverged: str,
) -> None:
    """Resuming with only some systems in flight reports to just their files, and
    warns how many systems or groups ran out of steps. max_steps counts from the
    first run and is the only limit, so max_steps=0 and systems resumed at the limit
    take no step, also when their batch mates still have some.
    """
    n_systems = 4
    systems = ts.concatenate_states([ar_supercell_sim_state] * n_systems)
    if group_idx is not None:
        systems.group_idx = torch.tensor(group_idx, device=systems.device)
    generator = torch.Generator(device=systems.device).manual_seed(0)
    systems.positions += 0.05 * torch.randn(
        systems.positions.shape,
        generator=generator,
        dtype=systems.dtype,
        device=systems.device,
    )
    filenames = [tmp_path / f"resume_{idx}.h5" for idx in range(n_systems)]
    never_converged = lambda state, _energy: torch.zeros(  # noqa: E731
        state.n_systems, dtype=torch.bool, device=state.device
    )

    def optimize(max_steps: int, mode: str) -> SimState:
        autobatcher = InFlightAutoBatcher(  # 2 of 4 systems fit
            lj_model,
            memory_scales_with="n_atoms",
            max_memory_scaler=2 * ar_supercell_sim_state.n_atoms,
            max_iterations=1,  # cleared: it would retire systems after one swap
        )
        match = rf"{unconverged} reached the maximum number of steps \({max_steps}\)"
        with pytest.warns(UserWarning, match=match):
            final_state = ts.optimize(
                systems,
                lj_model,
                optimizer=ts.Optimizer.fire,
                convergence_fn=never_converged,
                max_steps=max_steps,
                steps_between_swaps=5,
                autobatcher=autobatcher,
                trajectory_reporter={
                    "filenames": filenames,
                    "state_frequency": 1,
                    "trajectory_kwargs": {"mode": mode},
                },
            )
        assert autobatcher.max_iterations is None
        return final_state

    def last_steps() -> list[int]:
        steps = []
        for filename in filenames:
            with TorchSimTrajectory(filename, mode="r") as traj:
                file_steps = traj.get_steps("positions").tolist()
            assert file_steps == list(range(len(file_steps)))  # no step skipped
            steps.append(file_steps[-1])
        return steps

    # the last two calls resume, the last one already at the limit
    for max_steps, mode in ((0, "w"), (10, "w"), (20, "a"), (20, "a")):
        final_state = optimize(max_steps, mode)
        if max_steps == 0:
            assert torch.equal(final_state.positions, systems.positions)
        assert last_steps() == [max_steps] * n_systems

    # one system falls behind its batch mate, which is at the limit and must not step.
    # On its own it catches up, but in a group, which steps as one, it can't
    with TorchSimTrajectory(filenames[0], mode="a") as traj:
        traj.truncate_to_step(10)
    optimize(20, "a")
    assert last_steps() == [10 if group_idx else 20, 20, 20, 20]


FRECHET = {"cell_filter": ts.CellFilter.frechet}
FIRE, CELL_FIRE = ts.optimizers.FireState, ts.optimizers.CellFireState
UNIT = {"cell_filter": ts.CellFilter.unit}
FIRE_OPT = ts.Optimizer.fire


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize(
    ("first_kwargs", "second_optimizer", "second_kwargs", "expected_type", "reinit"),
    [
        pytest.param(None, FIRE_OPT, None, FIRE, False, id="resume-fire"),
        pytest.param(FRECHET, FIRE_OPT, None, CELL_FIRE, False, id="resume-cell"),
        pytest.param(
            None, ts.Optimizer.bfgs, None, ts.optimizers.BFGSState, True, id="to-bfgs"
        ),
        pytest.param(
            None,
            ts.Optimizer.bfgs,
            FRECHET,
            ts.optimizers.CellBFGSState,
            True,
            id="to-cell-bfgs",
        ),
        *(  # settings for a state of the same optimizer are ambiguous, so they raise
            pytest.param(first, FIRE_OPT, second, ValueError, False, id=name)
            for name, first, second in (
                ("same-filter", FRECHET, FRECHET),
                ("add-filter", None, FRECHET),
                ("drop-filter", FRECHET, {"cell_filter": None}),
                ("change-setting", None, {"max_step": 0.1}),
                ("seed-dt", None, {"dt_start": 0.05}),
            )
        ),
    ],
)
def test_optimize_from_optimizer_state(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    *,
    first_kwargs: dict | None,
    second_optimizer: ts.Optimizer,
    second_kwargs: dict | None,
    expected_type: type,
    reinit: bool,
) -> None:
    """optimize resumes its own optimizer's states, rejects settings for them and
    initializes other states, also after SimState.from_state."""
    expanded = ar_supercell_sim_state.clone()
    expanded.set_cell(1.05 * expanded.cell, scale_atoms=True)
    run = functools.partial(ts.optimize, model=lj_model, max_steps=20)
    first = run(expanded, optimizer=FIRE_OPT, **(first_kwargs or {}))
    init_fn, step_fn = ts.optimizers.OPTIM_REGISTRY[second_optimizer]
    n_init_calls = 0

    def counting_init(**kwargs: object) -> ts.optimizers.OptimState:
        nonlocal n_init_calls
        n_init_calls += 1
        return init_fn(**kwargs)

    monkeypatch.setitem(
        ts.optimizers.OPTIM_REGISTRY, second_optimizer, (counting_init, step_fn)
    )
    if expected_type is ValueError:
        with pytest.raises(ValueError, match="resumes with the settings it stores"):
            run(first, optimizer=second_optimizer, **(second_kwargs or {}))
        assert n_init_calls == 0
        # starting over from a plain state applies the settings
        restarted = run(
            SimState.from_state(first),
            optimizer=second_optimizer,
            **(second_kwargs or {}),
        )
        assert n_init_calls > 0
        assert isinstance(restarted, ts.optimizers.FireState)
        return
    second = run(first, optimizer=second_optimizer, **(second_kwargs or {}))
    assert type(second) is expected_type
    assert (n_init_calls > 0) == reinit
    if isinstance(second, ts.optimizers.CellOptimState):  # the filter it was run with
        kwargs = second_kwargs or first_kwargs or {}
        assert second.cell_filter.tolist() == [kwargs["cell_filter"]]


@pytest.mark.parametrize(
    "convergence_fn", [None, ts.generate_force_convergence_fn()], ids=["default", "force"]
)
def test_static_after_optimize(
    si_sim_state: SimState, lj_model: LennardJonesModel, convergence_fn: Callable | None
) -> None:
    """Tests that we can calculate static properties after an optimize run."""
    final_state = ts.optimize(
        system=si_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=convergence_fn,
        max_steps=100,
    )

    results = ts.static(system=final_state, model=lj_model)
    assert results[0]["potential_energy"] == final_state.energy


def test_readme_example(lj_model: LennardJonesModel, tmp_path: Path) -> None:
    """The README example runs, with LJ in place of MACE: update both together."""
    cu_atoms = bulk("Cu", "fcc", a=3.58, cubic=True).repeat((2, 2, 2))
    many_cu_atoms = [cu_atoms] * 5
    trajectory_files = [
        tmp_path / f"Cu_traj_{idx}.h5md" for idx in range(len(many_cu_atoms))
    ]

    # run them all simultaneously with batching
    final_state = ts.integrate(
        system=many_cu_atoms,
        model=lj_model,  # using LJ instead of MACE for testing
        n_steps=50,
        timestep=0.002,
        temperature=1000,
        integrator=ts.Integrator.nvt_langevin,
        trajectory_reporter={"filenames": trajectory_files, "state_frequency": 10},
    )

    # extract the final energy from the trajectory file
    final_energies = []
    for filename in trajectory_files:
        with ts.TorchSimTrajectory(filename) as traj:
            final_energies.append(traj.get_array("potential_energy")[-1])

    assert len(final_energies) == len(trajectory_files)

    # relax all of the high temperature states
    relaxed_state = ts.optimize(
        system=final_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        # autobatcher left off for the CPU-based LJ model in this test
        cell_filter=ts.CellFilter.frechet,
    )

    assert relaxed_state.energy.shape == (final_state.n_systems,)


@pytest.mark.parametrize(
    ("include_cell_forces", "has_cell_forces"),
    [(True, True), (False, False), (True, False)],
)
def test_generate_force_convergence_fn(
    *,
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    include_cell_forces: bool,
    has_cell_forces: bool,
) -> None:
    """A bool per system, ignoring last_energy, or an error without needed cell forces."""
    model_output = lj_model(ar_supercell_sim_state)
    ar_md_state = MDState.from_state(
        ar_supercell_sim_state,
        energy=model_output["energy"],
        forces=model_output["forces"],
        momenta=torch.zeros_like(ar_supercell_sim_state.positions),
    )
    if has_cell_forces:
        ar_md_state.cell_forces = torch.randn(1, 3, 3, device=DEVICE, dtype=DTYPE)
    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=1e-2, include_cell_forces=include_cell_forces
    )

    if include_cell_forces and not has_cell_forces:
        with pytest.raises(ValueError, match="cell_forces not found in state"):
            convergence_fn(ar_md_state)
        return
    result = convergence_fn(ar_md_state)
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.bool
    assert result.shape == (ar_md_state.n_systems,)
    for last_energy in (None, torch.tensor([1.0])):
        assert torch.equal(convergence_fn(ar_md_state, last_energy=last_energy), result)


@pytest.mark.parametrize(
    ("atomic_forces", "cell_forces", "force_tol", "expected_convergence"),
    [
        ([0.05, 0.05], [0.05, 0.05], 0.1, [True, True]),  # Both converged
        ([0.15, 0.05], [0.05, 0.05], 0.1, [False, True]),  # Only second converged
        ([0.05, 0.05], [0.15, 0.05], 0.1, [False, True]),  # Cell forces block first
        ([0.15, 0.15], [0.15, 0.15], 0.1, [False, False]),  # None converged
    ],
)
def test_generate_force_convergence_fn_logic(
    atomic_forces: list[float],
    cell_forces: list[float],
    force_tol: float,
    expected_convergence: list[bool],
) -> None:
    """Systems converge when atom and, if included, cell forces are below force_tol."""
    n_systems, n_atoms = len(atomic_forces), 8
    system_idx = torch.repeat_interleave(torch.arange(n_systems), n_atoms // n_systems)
    forces = torch.zeros(n_atoms, 3, device=DEVICE, dtype=DTYPE)
    forces[:, 0] = torch.tensor(atomic_forces, device=DEVICE, dtype=DTYPE)[system_idx]
    cell_forces_tensor = torch.zeros(n_systems, 3, 3, device=DEVICE, dtype=DTYPE)
    cell_forces_tensor[:, 0, 0] = torch.tensor(cell_forces, device=DEVICE, dtype=DTYPE)
    state = SimpleNamespace(
        forces=forces,
        cell_forces=cell_forces_tensor,
        system_idx=system_idx,
        n_systems=n_systems,
        device=DEVICE,
        dtype=DTYPE,
    )

    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=force_tol, include_cell_forces=True
    )
    assert convergence_fn(state).tolist() == expected_convergence
    # by default, cell forces are left out
    default_fn = ts.generate_force_convergence_fn(force_tol=force_tol)
    assert default_fn(state).tolist() == [force < force_tol for force in atomic_forces]
