"""Tests for the SumModel composite models and validate_model_outputs."""

from collections.abc import Callable
from typing import Any

import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, reuse_outputs
from tests.models.conftest import make_validate_model_outputs_test
from torch_sim.models.interface import (
    ModelInterface,
    SerialSumModel,
    SumModel,
    validate_model_outputs,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.morse import MorseModel
from torch_sim.models.polarization import UniformPolarizationModel


class _ToyModel(ModelInterface):
    """Model without forces or stress, for testing how SerialSumModel passes outputs."""

    def __init__(self, device: torch.device = DEVICE, dtype: torch.dtype = DTYPE) -> None:
        super().__init__()
        self._device = device
        self._dtype = dtype
        self._compute_stress = False
        self._compute_forces = False


class ExtraProducerModel(_ToyModel):
    def forward(self, state: ts.SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        del kwargs
        latent = state.positions[:, 0] + 2.0
        return {
            "energy": torch.ones(state.n_systems, device=state.device, dtype=state.dtype),
            "latent": latent,
        }


class ExtraConsumerModel(_ToyModel):
    seen_latent: torch.Tensor | None = None

    def forward(self, state: ts.SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        del kwargs
        self.seen_latent = state.latent.clone()
        energy = torch.zeros(state.n_systems, device=state.device, dtype=state.dtype)
        energy.scatter_add_(0, state.system_idx, state.latent)
        return {"energy": energy}


class ReadOnlyFlagsModel(ExtraProducerModel):
    """Model whose compute flags are getter-only properties, like MACE's."""

    flag = False
    compute_stress = property(  # ty: ignore[incompatible-property-override]
        lambda self: self.flag
    )
    compute_forces = property(  # ty: ignore[incompatible-property-override]
        lambda self: self.flag
    )


class OverwriteExtrasModel(_ToyModel):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, state: ts.SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        del kwargs
        energy = torch.full(
            (state.n_systems,), self.value, device=state.device, dtype=state.dtype
        )
        return {"energy": energy, "label": energy[:, None].repeat(1, 3)}


@pytest.fixture
def lj_model_a() -> LennardJonesModel:
    return LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=2.5 * 3.405,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


@pytest.fixture
def morse_model() -> MorseModel:
    return MorseModel(
        sigma=2.55,
        epsilon=0.436,
        alpha=1.359,
        cutoff=6.0,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )


@pytest.fixture
def sum_model(lj_model_a: LennardJonesModel, morse_model: MorseModel) -> SumModel:
    return SumModel(lj_model_a, morse_model)


@pytest.fixture
def serial_sum_model(
    lj_model_a: LennardJonesModel, morse_model: MorseModel
) -> SerialSumModel:
    return SerialSumModel(lj_model_a, morse_model)


test_sum_model_outputs = make_validate_model_outputs_test("sum_model")
test_serial_sum_model_outputs = make_validate_model_outputs_test("serial_sum_model")


def test_sum_model_requires_two_models(lj_model_a: LennardJonesModel) -> None:
    with pytest.raises(ValueError, match="at least two"):
        SumModel(lj_model_a)


@pytest.mark.parametrize(
    ("attr", "value", "match"),
    [
        ("_device", torch.device("meta"), "Device mismatch"),
        ("_dtype", torch.float32, "Dtype mismatch"),
    ],
)
def test_sum_model_rejects_mismatch(attr: str, value: object, match: str) -> None:
    """Children with different devices or dtypes are rejected."""
    m1 = LennardJonesModel(cutoff=2.5, device=torch.device("cpu"), dtype=torch.float64)
    m2 = LennardJonesModel(cutoff=2.5, device=torch.device("cpu"), dtype=torch.float64)
    setattr(m2, attr, value)
    with pytest.raises(ValueError, match=match):
        SumModel(m1, m2)


@pytest.mark.parametrize("sum_cls", [SumModel, SerialSumModel])
@pytest.mark.parametrize("per_atom", [False, True])
def test_sum_model_additivity(
    sum_cls: type[SumModel], rattled_si_sim_state: ts.SimState, *, per_atom: bool
) -> None:
    """Outputs, incl. per-atom energies and stresses, are summed over children."""
    si_sim_state = rattled_si_sim_state  # unrattled forces vanish by symmetry
    kwargs: dict[str, Any] = {"device": DEVICE, "dtype": DTYPE, "compute_stress": True}
    kwargs |= {"per_atom_energies": per_atom, "per_atom_stresses": per_atom}
    lj = LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, **kwargs)
    morse = MorseModel(sigma=2.55, epsilon=0.436, alpha=1.359, cutoff=6.0, **kwargs)
    lj_out, morse_out = lj(si_sim_state), morse(si_sim_state)
    sum_out = sum_cls(lj, morse)(si_sim_state)
    assert min(out["forces"].abs().max() for out in (lj_out, morse_out)) > 1e-3
    per_atom_keys = ["energies", "stresses"] if per_atom else []
    for key in ["energy", "forces", "stress", *per_atom_keys]:
        torch.testing.assert_close(sum_out[key], lj_out[key] + morse_out[key])


@pytest.mark.parametrize("sum_cls", [SumModel, SerialSumModel])
def test_sum_model_partial_additive_outputs(
    sum_cls: type[SumModel], si_sim_state: ts.SimState
) -> None:
    """An additive output only some children produce is dropped if off, else raises."""
    kwargs: dict[str, Any] = {"sigma": 3.4, "epsilon": 0.01, "cutoff": 8.5}
    kwargs |= {"device": DEVICE, "dtype": DTYPE}
    lj_no_stress = LennardJonesModel(**kwargs, compute_stress=False)
    lj_stresses = LennardJonesModel(**kwargs, compute_stress=True, per_atom_stresses=True)
    out = sum_cls(lj_no_stress, lj_stresses)(si_sim_state)
    assert "stress" not in out
    assert "stresses" not in out
    assert lj_stresses.compute_stress  # children keep their own settings
    lj_no_forces = LennardJonesModel(**kwargs, compute_forces=False, compute_stress=False)
    assert "forces" not in sum_cls(lj_no_forces, lj_stresses)(si_sim_state)

    lj_per_atom = LennardJonesModel(
        **kwargs, compute_stress=False, per_atom_energies=True
    )
    with pytest.raises(ValueError, match="Only some child models output 'energies'"):
        sum_cls(lj_per_atom, lj_stresses)(si_sim_state)


def test_sum_model_setters(
    lj_model_a: LennardJonesModel, morse_model: MorseModel
) -> None:
    """compute_* flags can be switched off and back on, also with children whose
    flags are read-only; retain_graph propagates to children."""
    read_only = ReadOnlyFlagsModel()
    read_only.flag = True
    for sm in (SumModel(lj_model_a, morse_model), SumModel(lj_model_a, read_only)):
        for attr in ("compute_stress", "compute_forces"):
            assert getattr(sm, attr) is True
            setattr(sm, attr, False)
            assert getattr(sm, attr) is False
            setattr(sm, attr, True)  # the children never stopped computing it
            assert getattr(sm, attr) is True
    # a child that can't compute forces keeps the sum from claiming them
    with pytest.raises(AttributeError, match="has no setter"):
        SumModel(lj_model_a, ReadOnlyFlagsModel()).compute_forces = True

    # the sum scales like its most demanding child
    polarization = UniformPolarizationModel(device=DEVICE, dtype=DTYPE)
    assert polarization.memory_scales_with == "n_atoms"
    for children in ((lj_model_a, polarization), (polarization, lj_model_a)):
        assert SumModel(*children).memory_scales_with == "n_atoms_x_density"

    sm = SumModel(lj_model_a, morse_model)
    assert sm.retain_graph is False
    sm.retain_graph = True
    assert lj_model_a.retain_graph is True
    assert morse_model.retain_graph is True
    assert sm.retain_graph is True


def test_serial_sum_model_exposes_extras_to_later_models(
    si_double_sim_state: ts.SimState,
) -> None:
    producer = ExtraProducerModel()
    consumer = ExtraConsumerModel()
    serial_model = SerialSumModel(producer, consumer)
    state = si_double_sim_state.clone()
    expected_latent = state.positions[:, 0] + 2.0
    expected_energy = torch.ones(state.n_systems, device=state.device, dtype=state.dtype)
    expected_energy = expected_energy.scatter_add(
        0,
        state.system_idx,
        expected_latent,
    )

    output = serial_model(state)

    assert consumer.seen_latent is not None
    torch.testing.assert_close(consumer.seen_latent, expected_latent)
    torch.testing.assert_close(output["latent"], expected_latent)
    torch.testing.assert_close(output["energy"], expected_energy)
    assert not state.has_extras("latent")


def test_serial_sum_model_overwrites_noncanonical_outputs(
    si_double_sim_state: ts.SimState,
) -> None:
    model = SerialSumModel(OverwriteExtrasModel(1.0), OverwriteExtrasModel(2.0))

    output = model(si_double_sim_state)

    n_systems = si_double_sim_state.n_systems
    torch.testing.assert_close(
        output["energy"], torch.full((n_systems,), 3.0, dtype=DTYPE, device=DEVICE)
    )
    torch.testing.assert_close(
        output["label"], torch.full((n_systems, 3), 2.0, dtype=DTYPE, device=DEVICE)
    )


Flaw = Callable[[dict[str, torch.Tensor], ts.SimState], object]
# Interface violations and the validator error each must trigger
FLAWS: dict[str, tuple[Flaw, str]] = {
    "squeezed": (
        lambda out, _state: out.update(energy=out["energy"].squeeze()),
        "energy shape",
    ),
    "mutates_input": (
        lambda _out, state: state.positions.add_(1e-3),
        r"mutated state\.positions",
    ),
    "attached": (lambda out, _state: out["energy"].requires_grad_(), "not detached"),
    "missing_forces": (
        lambda out, _state: out.pop("forces"),
        "batched forces not in model output",
    ),
    "missing_single_system_stress": (
        lambda out, state: state.n_systems == 1 and out.pop("stress"),
        "Si8 stress not in model output",
    ),
    "batch_dependent": (
        lambda out, state: out["energy"].add_(state.n_systems),
        "single-system energy",
    ),
    "permuted_forces": (
        lambda out, _state: out.update(forces=out["forces"].flip(0)),
        "single-system forces",
    ),
    "permuted_stress": (
        lambda out, _state: out.update(stress=out["stress"].flip(0)),
        "single-system stress",
    ),
    "ignores_pbc": (
        lambda out, state: out["energy"].index_add_(
            0, state.system_idx, state.positions.sum(dim=1)
        ),
        "energy changed after a lattice-vector shift",
    ),
    "forces_ignore_pbc": (
        lambda out, state: out["forces"].add_(1e-3 * state.positions),
        "forces changed after a lattice-vector shift",
    ),
    "stress_ignores_pbc": (
        lambda out, state: out["stress"][:, 0, 0].index_add_(
            0, state.system_idx, 1e-3 * state.positions.sum(dim=1)
        ),
        "stress changed after a lattice-vector shift",
    ),
    "mutates_cell": (
        lambda _out, state: state.cell.mul_(1.001),
        r"mutated state\.cell",
    ),
    "mutates_atomic_numbers": (
        lambda _out, state: state.atomic_numbers.add_(1),
        r"mutated state\.atomic_numbers",
    ),
    "squeezed_single_atom": (  # only the forces of a 1-atom system lose a dimension
        lambda out, _state: out.update(forces=out["forces"].squeeze(0)),
        "Fe forces shape",
    ),
    "wrong_without_pbc": (
        lambda out, state: state.pbc.any() or out.update(forces=out["forces"][:-1]),
        "C6H6 forces shape",
    ),
}


class FlawedModel(_ToyModel):
    """Lennard-Jones model with one deliberate interface violation."""

    def __init__(self, flaw: Flaw) -> None:
        super().__init__()
        self.flaw = flaw
        self.lj_model = LennardJonesModel(
            sigma=2.0,
            epsilon=0.01,
            cutoff=5.0,
            dtype=DTYPE,
            compute_stress=True,
            device=DEVICE,
        )
        self._compute_forces = self._compute_stress = True

    @ModelInterface.compute_forces.setter
    def compute_forces(self, value: bool) -> None:  # noqa: FBT001
        self._compute_forces = value

    @ModelInterface.compute_stress.setter
    def compute_stress(self, value: bool) -> None:  # noqa: FBT001
        self._compute_stress = value

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        output = self.lj_model(state)
        self.flaw(output, state)
        return output


@pytest.mark.parametrize("flaw_name", FLAWS)
def test_validate_model_outputs_rejects_flawed_models(flaw_name: str) -> None:
    """Each interface violation raises its own validator error."""
    flaw, match = FLAWS[flaw_name]
    model = FlawedModel(flaw)
    if "pbc" in flaw_name:  # also if the outputs to compare share a buffer
        reuse_outputs(model)
    with pytest.raises(ValueError, match=match):
        validate_model_outputs(model, DEVICE, DTYPE)


def test_validate_model_outputs_accepts_valid_models() -> None:
    """Sound models pass, also ones that compute neither forces nor stress or whose
    flags are read-only, and get their compute flags back as they were."""
    model = FlawedModel(lambda _out, _state: None)
    for flags in (True, False):  # switched on to validate, then back off
        model.compute_forces = model.compute_stress = flags
        validate_model_outputs(model, DEVICE, DTYPE)
        assert (model.compute_forces, model.compute_stress) == (flags, flags)
    validate_model_outputs(ExtraProducerModel(), DEVICE, DTYPE)
    validate_model_outputs(ReadOnlyFlagsModel(), DEVICE, DTYPE)
    for retain_graph in (False, True):  # an energy alone has no graph to retain
        energy_only = LennardJonesModel(
            sigma=2.0,
            epsilon=0.01,
            cutoff=5.0,
            dtype=DTYPE,
            compute_forces=False,
            retain_graph=retain_graph,
            device=DEVICE,
        )
        validate_model_outputs(energy_only, DEVICE, DTYPE)
