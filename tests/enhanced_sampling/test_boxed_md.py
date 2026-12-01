import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.constraints import FixCom
from torch_sim.enhanced_sampling.boxed_md import BoxedMD, run_boxed_md, velocity_inversion
from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init
from torch_sim.models.interface import ModelInterface


class TestVelocityInversion:
    def _random_inputs(self, n_atoms: int = 6) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(0)
        momenta = torch.randn(n_atoms, 3, dtype=DTYPE)
        forces = torch.randn(n_atoms, 3, dtype=DTYPE)
        masses = torch.rand(n_atoms, dtype=DTYPE) + 0.5
        return momenta, forces, masses

    def test_reverses_gradient_projection(self) -> None:
        # grad(phi) = grad(E) = -F, so a valid reflection must flip grad(phi).v,
        # equivalently F . v' == -(F . v).
        momenta, forces, masses = self._random_inputs()
        velocities = momenta / masses.unsqueeze(-1)
        new_momenta = velocity_inversion(momenta, forces, masses)
        new_velocities = new_momenta / masses.unsqueeze(-1)

        f_dot_v = (forces * velocities).sum()
        f_dot_v_new = (forces * new_velocities).sum()
        torch.testing.assert_close(f_dot_v_new, -f_dot_v)

    def test_conserves_kinetic_energy(self) -> None:
        # The mass-metric reflection is elastic: KE = 1/2 sum p^2 / m is preserved.
        momenta, forces, masses = self._random_inputs()
        new_momenta = velocity_inversion(momenta, forces, masses)
        ke = (momenta.pow(2) / masses.unsqueeze(-1)).sum()
        ke_new = (new_momenta.pow(2) / masses.unsqueeze(-1)).sum()
        torch.testing.assert_close(ke_new, ke)

    def test_idempotent_pair(self) -> None:
        # Applying the inversion twice (with the same forces) returns the original.
        momenta, forces, masses = self._random_inputs()
        once = velocity_inversion(momenta, forces, masses)
        twice = velocity_inversion(once, forces, masses)
        torch.testing.assert_close(twice, momenta)


class TestRunBoxedMD:
    def test_rejects_multiple_systems(self, harmonic_model: ModelInterface) -> None:
        two = ts.io.atoms_to_state([molecule("CH3CH2OH"), molecule("H2O")], DEVICE, DTYPE)
        with pytest.raises(ValueError, match="single system"):
            run_boxed_md(
                two,
                harmonic_model,
                n_steps=10,
                i_samp=2,
                timestep=0.001,
                temperature=300,
            )

    def test_rejects_negative_step_budget(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        with pytest.raises(ValueError, match="n_steps"):
            run_boxed_md(
                ethanol_state,
                harmonic_model,
                n_steps=-1,
                i_samp=2,
                timestep=0.001,
                temperature=300,
            )

    def test_runs_and_returns_finite_state(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        final_state, floors = run_boxed_md(
            ethanol_state,
            harmonic_model,
            n_steps=200,
            i_samp=5,
            timestep=0.001,
            temperature=300,
            seed=1,
        )
        assert torch.isfinite(final_state.positions).all()
        assert torch.isfinite(final_state.energy).all()
        assert floors.ndim == 1

    def test_floors_monotonically_increase(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        _, floors = run_boxed_md(
            ethanol_state,
            harmonic_model,
            n_steps=500,
            i_samp=3,
            timestep=0.001,
            temperature=500,
            seed=2,
        )
        assert floors.numel() >= 2
        # each new box raises (never lowers) the accessible-energy floor
        assert (floors[1:] >= floors[:-1]).all()


class TestBoxedMDController:
    def _init(
        self, model: ModelInterface, state: ts.SimState
    ) -> tuple[MDState, float, float]:
        state.rng = 0
        kT = 300 * ts.units.UnitSystem.metal.temperature
        dt = 0.001 * ts.units.UnitSystem.metal.time
        return nvt_langevin_init(state, model, kT=kT), kT, dt

    def test_step_limit_then_resume(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        md_state, kT, dt = self._init(harmonic_model, ethanol_state)
        controller = BoxedMD(harmonic_model, i_samp=10_000, dt=dt, kT=kT)

        # i_samp is huge, so no boundary can be placed within a small budget
        state, used, status = controller.run_epoch(md_state, max_steps=5)
        assert used == 5
        assert status == BoxedMD.STEP_LIMIT
        assert controller.total_steps == 5
        assert controller.i == 5  # all accepted (no floor yet), window advanced

        # resuming continues the same window rather than restarting it
        controller.run_epoch(state, max_steps=3)
        assert controller.total_steps == 8
        assert controller.i == 8

    def test_new_boundary_status_and_record(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        md_state, kT, dt = self._init(harmonic_model, ethanol_state)
        controller = BoxedMD(harmonic_model, i_samp=3, dt=dt, kT=kT)

        _state, _used, status = controller.run_epoch(md_state, max_steps=500)
        assert status == BoxedMD.NEW_BOUNDARY
        assert controller.v_bxde is not None
        assert len(controller.floors) == 1
        assert controller.i == 0  # window counter reset for the next box

    def test_run_epoch_rejects_multiple_systems(
        self, make_harmonic_model: type[ModelInterface]
    ) -> None:
        two = ts.io.atoms_to_state([molecule("CH3CH2OH"), molecule("H2O")], DEVICE, DTYPE)
        model = make_harmonic_model(two.positions.clone(), k=2.0)
        kT = 300 * ts.units.UnitSystem.metal.temperature
        controller = BoxedMD(model, i_samp=3, dt=0.001, kT=kT)
        with pytest.raises(ValueError, match="single system"):
            controller.run_epoch(nvt_langevin_init(two, model, kT=kT), max_steps=1)

    def test_rollback_restores_snapshot_and_extras(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        # start off-centre so the well exerts a net force and the reflection
        # actually changes the momenta
        ethanol_state.positions = ethanol_state.positions + 0.3
        md_state, kT, dt = self._init(harmonic_model, ethanol_state)
        md_state.system_extras["tag"] = torch.tensor([0.0], dtype=DTYPE)
        md_state.atom_extras["flag"] = torch.zeros(md_state.n_atoms, dtype=DTYPE)
        prev = {
            k: getattr(md_state, k).clone()
            for k in ("positions", "momenta", "forces", "energy", "masses")
        }
        floor = md_state.energy.clone()

        def step_below_floor(
            state: MDState, _model: object, **_kwargs: object
        ) -> MDState:
            # every step crosses the boundary and scribbles over the whole snapshot
            state.positions = state.positions + 1.0
            state.momenta = state.momenta * 2.0
            state.forces = state.forces * 3.0
            state.energy = floor - 1.0
            state.system_extras["tag"] = torch.tensor([1.0], dtype=DTYPE)
            state.atom_extras["flag"] = torch.ones(state.n_atoms, dtype=DTYPE)
            return state

        controller = BoxedMD(
            harmonic_model, i_samp=1, dt=dt, kT=kT, step_fn=step_below_floor
        )
        controller.v_bxde = floor
        state, used, status = controller.run_epoch(md_state, max_steps=1)
        assert (used, status, controller.n_inversions) == (1, BoxedMD.STEP_LIMIT, 1)
        torch.testing.assert_close(state.positions, prev["positions"])
        torch.testing.assert_close(state.forces, prev["forces"])
        torch.testing.assert_close(state.energy, prev["energy"])
        expected_momenta = velocity_inversion(
            prev["momenta"], prev["forces"], prev["masses"]
        )
        torch.testing.assert_close(state.momenta, expected_momenta)
        assert float(state.system_extras["tag"]) == 0.0
        assert state.atom_extras["flag"].abs().max() == 0

    def test_rollback_applies_momentum_constraints(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        ethanol_state.positions = ethanol_state.positions + 0.3  # net force != 0
        md_state, kT, dt = self._init(harmonic_model, ethanol_state)
        md_state.constraints = [FixCom([0])]
        floor = md_state.energy.clone()
        # the bare reflection would give the molecule a net momentum ...
        bare = velocity_inversion(md_state.momenta, md_state.forces, md_state.masses)
        assert bare.sum(dim=0).abs().max() > 1e-6

        def step_below_floor(
            state: MDState, _model: object, **_kwargs: object
        ) -> MDState:
            state.energy = floor - 1.0
            return state

        controller = BoxedMD(
            harmonic_model, i_samp=1, dt=dt, kT=kT, step_fn=step_below_floor
        )
        controller.v_bxde = floor
        state, _used, _status = controller.run_epoch(md_state, max_steps=1)
        assert controller.n_inversions == 1
        # ... which the rollback removes by going through the constraint hooks
        torch.testing.assert_close(
            state.momenta.sum(dim=0), torch.zeros(3, dtype=DTYPE), atol=1e-10, rtol=0
        )

    def test_reset(
        self, harmonic_model: ModelInterface, ethanol_state: ts.SimState
    ) -> None:
        md_state, kT, dt = self._init(harmonic_model, ethanol_state)
        controller = BoxedMD(harmonic_model, i_samp=3, dt=dt, kT=kT)
        controller.run_epoch(md_state, max_steps=500)
        controller.reset()
        assert controller.v_bxde is None
        assert controller.total_steps == 0
        assert controller.floors.is_empty
