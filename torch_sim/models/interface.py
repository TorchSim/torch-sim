"""Core interfaces for all models in TorchSim.

This module defines the abstract base class that all TorchSim models must implement.
It establishes a common API for interacting with different force and energy models,
ensuring consistent behavior regardless of the underlying implementation. The module
also provides validation utilities to verify model conformance to the interface.

Example::

    # Creating a custom model that implements the interface
    class MyModel(ModelInterface):
        def __init__(self, device=None, dtype=torch.float64):
            self._device = device or torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._dtype = dtype
            self._compute_stress = True
            self._compute_forces = True

        def forward(self, positions, cell, batch, atomic_numbers=None, **kwargs):
            # Implementation that returns energy, forces, and stress
            return {"energy": energy, "forces": forces, "stress": stress}

Notes:
    Models must explicitly declare support for stress computation through the
    compute_stress property, as some integrators require stress calculations.
"""

from __future__ import annotations

import traceback
import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

import torch_sim as ts
from torch_sim.state import _CANONICAL_MODEL_KEYS


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.enhanced_sampling.metadynamics import RMSDBiasModel
    from torch_sim.state import SimState
    from torch_sim.typing import MemoryScaling


VALIDATE_ATOL = 1e-4

_MEMORY_SCALING_PRIORITY: dict[MemoryScaling, int] = {
    "n_atoms": 0,
    "n_atoms_x_density": 1,
    "n_edges": 2,
}


# Outputs summed across SumModel children: the canonical keys plus the per-atom
# energies and stresses that decompose them
_ADDITIVE_KEYS = (*sorted(_CANONICAL_MODEL_KEYS), "energies", "stresses")


class ModelInterface(torch.nn.Module, ABC):
    """Abstract base class for all simulation models in TorchSim.

    This interface provides a common structure for all energy and force models,
    ensuring they implement the required methods and properties. It defines how
    models should process atomic positions and system information to compute energies,
    forces, and stresses.

    Attributes:
        device (torch.device): Device where the model runs computations.
        dtype (torch.dtype): Data type used for tensor calculations.
        compute_stress (bool): Whether the model calculates stress tensors.
        compute_forces (bool): Whether the model calculates atomic forces.
        memory_scales_with (MemoryScaling): The metric
            that the model scales with. "n_atoms" uses only atom count and is suitable
            for models that have a fixed number of neighbors. "n_atoms_x_density" uses
            atom count multiplied by number density and is better for models with
            radial cutoffs. Defaults to "n_atoms_x_density".
        conserves_momentum (bool): Whether the forces on each system add up to zero, as
            they do if the energy doesn't change when the system is translated. Set it to
            False for external potentials such as walls and tethers. NVE, V-Rescale
            and Nose-Hoover then keep the center-of-mass motion, and its 3 degrees of
            freedom count towards temperatures. Defaults to True.

    Examples:
        ```py
        # Using a model that implements ModelInterface
        model = LennardJonesModel(device=torch.device("cuda"))

        # Forward pass with a simulation state
        output = model(sim_state)

        # Access computed properties
        energy = output["energy"]  # Shape: [n_systems]
        forces = output["forces"]  # Shape: [n_atoms, 3]
        stress = output["stress"]  # Shape: [n_systems, 3, 3]
        ```
    """

    _device: torch.device
    _dtype: torch.dtype
    _compute_stress: bool
    _compute_forces: bool
    # True for models with parameters or history bound to an ordered batch.
    requires_fixed_batch: bool = False
    conserves_momentum: bool = True

    @property
    def md_biases(self) -> tuple[RMSDBiasModel, ...]:
        """Biases that MD seeds and advances independently of model evaluations."""
        return ()

    @property
    def device(self) -> torch.device:
        """The device of the model."""
        return self._device

    @device.setter
    def device(self, device: torch.device) -> None:
        raise NotImplementedError(
            "No device setter has been defined for this model"
            " so the device cannot be changed after initialization."
        )

    @property
    def dtype(self) -> torch.dtype:
        """The data type of the model."""
        return self._dtype

    @dtype.setter
    def dtype(self, dtype: torch.dtype) -> None:
        raise NotImplementedError(
            "No dtype setter has been defined for this model"
            " so the dtype cannot be changed after initialization."
        )

    @property
    def compute_stress(self) -> bool:
        """Whether the model computes stresses."""
        return self._compute_stress

    @compute_stress.setter
    def compute_stress(self, compute_stress: bool) -> None:
        raise NotImplementedError(
            "No compute_stress setter has been defined for this model"
            " so compute_stress cannot be set after initialization."
        )

    @property
    def compute_forces(self) -> bool:
        """Whether the model computes forces."""
        return self._compute_forces

    @compute_forces.setter
    def compute_forces(self, compute_forces: bool) -> None:
        raise NotImplementedError(
            "No compute_forces setter has been defined for this model"
            " so compute_forces cannot be set after initialization."
        )

    @property
    def memory_scales_with(self) -> MemoryScaling:
        """The metric that the model scales with.

        Models with radial neighbor cutoffs scale with "n_atoms_x_density",
        while models with a fixed number of neighbors scale with "n_atoms".
        Default is "n_atoms_x_density" because most models are radial cutoff based.
        """
        return getattr(self, "_memory_scales_with", "n_atoms_x_density")

    def __call__(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run :meth:`forward` and copy its outputs, as it may reuse its buffers."""
        return {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in super().__call__(state, **kwargs).items()
        }

    @abstractmethod
    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Calculate energies, forces, and stresses for a atomistic system.

        This is the main computational method that all model implementations must provide.
        It takes atomic positions and system information as input and returns a dictionary
        containing computed physical properties. Call the model itself to run it: that
        copies the outputs, so this method may return the same tensors on every call.

        Args:
            state (SimState): Simulation state containing:
                - positions: Atomic positions with shape [n_atoms, 3]
                - cell: Unit cell vectors with shape [n_systems, 3, 3]
                - system_idx: System indices for each atom with shape [n_atoms]
                - atomic_numbers: Atomic numbers with shape [n_atoms] (optional)
            **kwargs: Additional model-specific parameters.

        Returns:
            dict[str, torch.Tensor]: Computed properties:
                - "energy": Potential energy with shape [n_systems]
                - "forces": Atomic forces with shape [n_atoms, 3]
                - "stress": Stress tensor with shape [n_systems, 3, 3] (if
                    compute_stress=True). Systems with zero cell volume get zero stress.
                - May include additional model-specific outputs

        Examples:
            ```py
            # Compute energies and forces with a model
            output = model(state)

            energy = output["energy"]
            forces = output["forces"]
            stress = output.get("stress", None)
            ```
        """


class SumModel(ModelInterface):
    """Additive composition of multiple :class:`ModelInterface` models.

    Calls each child model's :meth:`forward`. Energy, forces and stress, and the
    per-atom ``energies`` and ``stresses``, are combined additively, while other
    outputs are treated as full updated values and later models replace earlier
    ones. An additive output only some children produce raises, unless the
    ``compute_stress``/``compute_forces`` flag turns it off. This is the standard
    way to layer a dispersion correction (e.g. DFT-D3), an Ewald electrostatic
    term, or a local pair potential on top of a primary machine-learning potential.

    Args:
        models: Two or more :class:`ModelInterface` instances that share the
            same ``device`` and ``dtype``.

    Raises:
        ValueError: If fewer than two models are given or if ``device``/``dtype``
            do not match across all models. :meth:`forward` raises if only some
            children produce an additive output that is not turned off.

    Examples:
        ```py
        sum_model = SumModel(mace_model, d3_model)
        output = sum_model(sim_state)
        ```
    """

    def __init__(self, *models: ModelInterface) -> None:
        """Initialize the sum model.

        Args:
            models: Two or more :class:`ModelInterface` instances. All must
                share the same ``device`` and ``dtype``.
        """
        super().__init__()
        if len(models) < 2:
            raise ValueError("SumModel requires at least two child models")
        first = models[0]
        for i, m in enumerate(models[1:], start=1):
            if m.device != first.device:
                raise ValueError(
                    f"Device mismatch: model 0 has {first.device}, "
                    f"model {i} has {m.device}"
                )
            if m.dtype != first.dtype:
                raise ValueError(
                    f"Dtype mismatch: model 0 has {first.dtype}, model {i} has {m.dtype}"
                )
        self.models = torch.nn.ModuleList(models)
        self._device = first.device
        self._dtype = first.dtype
        self._compute_stress = all(m.compute_stress for m in models)
        self._compute_forces = all(m.compute_forces for m in models)
        self.requires_fixed_batch = any(model.requires_fixed_batch for model in models)

    @cached_property
    def md_biases(self) -> tuple[RMSDBiasModel, ...]:
        """Advance a shared history only once, even in nested sums."""
        return tuple(
            dict.fromkeys(bias for model in self._children() for bias in model.md_biases)
        )

    @property
    def conserves_momentum(self) -> bool:  # ty: ignore[incompatible-property-override]
        """Whether the forces of every child model add up to zero."""
        return all(model.conserves_momentum for model in self._children())

    def _children(self) -> list[ModelInterface]:
        """Return child models with proper typing for static analysis."""
        return [m for m in self.models.children() if isinstance(m, ModelInterface)]

    def _set_on_children(self, attr: str, value: bool) -> None:  # noqa: FBT001
        """Set ``attr`` on all children, ignoring those that can't turn it off."""
        for m in self._children():
            if getattr(m, attr) == value:
                continue
            try:
                setattr(m, attr, value)
            except (NotImplementedError, AttributeError):  # no setter, or read-only
                if value:
                    raise
        setattr(self, f"_{attr}", value)

    @ModelInterface.compute_stress.setter
    def compute_stress(self, value: bool) -> None:  # noqa: FBT001
        """Propagate ``compute_stress`` to all child models that support it."""
        self._set_on_children("compute_stress", value)

    @ModelInterface.compute_forces.setter
    def compute_forces(self, value: bool) -> None:  # noqa: FBT001
        """Propagate ``compute_forces`` to all child models that support it."""
        self._set_on_children("compute_forces", value)

    @property
    def retain_graph(self) -> bool:
        """Whether all child models retain the computation graph."""
        return all(getattr(m, "retain_graph", False) for m in self._children())

    @retain_graph.setter
    def retain_graph(self, value: bool) -> None:
        for m in self._children():
            if hasattr(m, "retain_graph"):
                m.retain_graph = value  # ty: ignore[invalid-assignment]

    @property
    def memory_scales_with(self) -> MemoryScaling:
        """Most conservative memory-scaling among all child models."""
        scalings = (m.memory_scales_with for m in self._children())
        return max(scalings, key=_MEMORY_SCALING_PRIORITY.__getitem__)

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Sum the outputs of all child models.

        Each child model is called with the same ``state`` and ``**kwargs``.
        Additive outputs are summed element-wise. Other outputs are replaced by
        later models so they behave like full state updates rather than deltas.

        Args:
            state: Simulation state (see :class:`ModelInterface`).
            **kwargs: Forwarded to every child model.

        Returns:
            Combined output dictionary with summed tensors.
        """
        return self._combine([model(state, **kwargs) for model in self._children()])

    def _combine(self, outputs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Sum additive outputs over children; later children replace other outputs.

        Additive outputs that ``compute_forces``/``compute_stress`` turn off are
        dropped. Any other additive output that only some children produce raises,
        since the sum would silently miss the other children's contributions.
        """
        off = set() if self.compute_forces else {"forces"}
        off |= set() if self.compute_stress else {"stress", "stresses"}
        combined: dict[str, torch.Tensor] = {}
        for output in outputs:
            combined |= {k: v for k, v in output.items() if k not in _ADDITIVE_KEYS}
        for key in (key for key in _ADDITIVE_KEYS if key not in off):
            values = [output[key] for output in outputs if key in output]
            if 0 < len(values) < len(outputs):
                missing = [
                    type(model).__name__
                    for model, output in zip(self._children(), outputs, strict=True)
                    if key not in output
                ]
                raise ValueError(
                    f"Only some child models output {key!r}, so their sum would be "
                    f"partial. Missing from: {missing}"
                )
            if values:
                combined[key] = sum(values[1:], start=values[0])
        return combined


class SerialSumModel(SumModel):
    """Serial additive composition of multiple :class:`ModelInterface` models.

    Unlike :class:`SumModel`, child models do not all see the same input state.
    Instead, each child runs after the previous child's non-canonical outputs have
    been stored into a cloned :class:`~torch_sim.state.SimState` via
    :meth:`torch_sim.state.SimState.store_model_extras`. This lets earlier models
    expose per-atom or per-system features that later models can consume.
    Additive outputs are summed as in :class:`SumModel`, while repeated auxiliary
    outputs are treated as full updated values from the latest stage.

    Examples:
        ```py
        serial_model = SerialSumModel(polarization_model, dispersion_model)
        output = serial_model(sim_state)
        ```
    """

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run child models serially, exposing extras from earlier models."""
        outputs: list[dict[str, torch.Tensor]] = []
        serial_state = state.clone()
        for model in self._children():
            outputs.append(model(serial_state, **kwargs))
            serial_state.store_model_extras(outputs[-1])
        return self._combine(outputs)


def _warn_import_failure(package: str) -> None:
    """Warn with the traceback of the ImportError currently being handled."""
    warnings.warn(f"{package} import failed: {traceback.format_exc()}", stacklevel=3)


class _ImportFailedModel(ModelInterface):
    """Placeholder for a model whose package failed to import.

    Subclasses set ``import_error``, raised on instantiation.
    """

    import_error: ImportError

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        """Raise the import error for any call signature."""
        raise self.import_error

    def forward(self, *_args: Any, **_kwargs: Any) -> Any:
        """Unreachable, since ``__init__`` always raises."""
        raise NotImplementedError


def _check_output_detached(
    output: dict[str, torch.Tensor], model: ModelInterface
) -> None:
    """Check output tensors require grad iff ``model.retain_graph`` is True."""
    retain_graph = getattr(model, "retain_graph", False)
    for key, tensor in output.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if retain_graph and not tensor.requires_grad:
            raise ValueError(
                f"Output tensor '{key}' does not have gradients but model.retain_graph "
                "is True. Ensure the tensor is part of the computation graph."
            )
        if not retain_graph and tensor.requires_grad:
            raise ValueError(
                f"Output tensor '{key}' is not detached from the computation graph. "
                "Call .detach() on the tensor before returning it, or set "
                "model.retain_graph = True if graph retention is intentional."
            )


def validate_model_outputs(
    model: ModelInterface,
    device: torch.device,
    dtype: torch.dtype,
    *,
    check_detached: bool = True,
    state_modifier: Callable[[SimState], SimState] | None = None,
) -> None:
    """Validate the outputs of a model implementation against the interface requirements.

    Runs a series of tests to ensure a model implementation correctly follows the
    ModelInterface contract. The tests include creating sample systems, running
    forward passes, and verifying output shapes and consistency.

    Args:
        model (ModelInterface): Model implementation to validate.
        device (torch.device): Device to run the validation tests on.
        dtype (torch.dtype): Data type to use for validation tensors.
        check_detached (bool): If ``True``, assert that all output tensors are
            detached from the autograd graph, unless the model has a
            ``retain_graph`` attribute set to ``True``. Defaults to ``True``.
        state_modifier: If provided, applied to every ``SimState`` created
            during validation before the model sees it.  Must return the
            (possibly new) state.

    Raises:
        ValueError: If the model doesn't conform to the required interface,
            including issues with output shapes, types, or behavior consistency.

    Example::

        # Create a new model implementation
        model = MyCustomModel(device=torch.device("cuda"))

        # Validate that it correctly implements the interface
        validate_model_outputs(model, device=torch.device("cuda"), dtype=torch.float64)

    Notes:
        This validator creates small test systems (rattled diamond silicon and HCP
        magnesium, and primitive BCC iron) for validation. It tests both single and
        multi-batch processing capabilities. ``compute_stress`` and
        ``compute_forces`` are switched on where the model allows it, and back off
        afterwards.
    """
    for attr in ("dtype", "device", "compute_stress", "compute_forces"):
        if not hasattr(model, attr):
            raise ValueError(f"model.{attr} is not set")

    output_keys, switched_on = ["energy"], []
    for key, attr in (("forces", "compute_forces"), ("stress", "compute_stress")):
        try:
            if not getattr(model, attr):
                setattr(model, attr, True)
                switched_on.append(attr)
            output_keys.append(key)
        except (NotImplementedError, AttributeError):  # no setter, or read-only
            pass
    try:
        _validate_outputs(
            model,
            device,
            dtype,
            output_keys,
            check_detached=check_detached,
            state_modifier=state_modifier,
        )
    finally:
        for attr in switched_on:
            setattr(model, attr, False)


def _validate_outputs(  # noqa: C901, PLR0915
    model: ModelInterface,
    device: torch.device,
    dtype: torch.dtype,
    output_keys: list[str],
    *,
    check_detached: bool,
    state_modifier: Callable[[SimState], SimState] | None,
) -> None:
    """The checks of :func:`validate_model_outputs` on the model's ``output_keys``."""
    from ase.build import bulk, molecule

    def _modify(state: SimState) -> SimState:
        return state_modifier(state) if state_modifier is not None else state

    def _check_shapes(
        output: dict[str, torch.Tensor],
        label: str,
        n_systems: int,
        n_atoms: int,
        keys: list[str],
    ) -> None:
        expected = {
            "energy": (n_systems,),
            "forces": (n_atoms, 3),
            "stress": (n_systems, 3, 3),
        }
        for key in keys:
            if key not in output:
                raise ValueError(f"{label} {key} not in model output")
            if (shape := tuple(output[key].shape)) != expected[key]:
                raise ValueError(f"{label} {key} shape {shape} != {expected[key]}")

    si_atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    mg_atoms = bulk("Mg", "hcp", a=3.21, c=5.21).repeat([3, 2, 1])
    fe_atoms = bulk("Fe", "bcc", a=2.87)
    for atoms in (si_atoms, mg_atoms):  # rattled, so forces don't vanish by symmetry
        atoms.rattle(stdev=0.05, seed=0)
    sim_state = _modify(
        ts.io.atoms_to_state([si_atoms, mg_atoms, fe_atoms], device, dtype)
    )
    input_attrs = ("positions", "cell", "system_idx", "atomic_numbers")
    og_inputs = {attr: getattr(sim_state, attr).clone() for attr in input_attrs}

    # A model that computes no derivative has no graph to keep, so it is only checked
    # for detached outputs
    keeps_graph = len(output_keys) > 1
    if check_detached and keeps_graph and hasattr(model, "retain_graph"):
        # sets plain retain_graph attributes (properties ignore it), then restores them
        og_retain_graph = model.__dict__.get("retain_graph")
        model.__dict__["retain_graph"] = True
        try:
            _check_output_detached(model(sim_state), model)
        finally:
            if og_retain_graph is None:
                del model.__dict__["retain_graph"]
            else:
                model.__dict__["retain_graph"] = og_retain_graph

    model_output = model(sim_state)

    if check_detached and (keeps_graph or not getattr(model, "retain_graph", False)):
        _check_output_detached(model_output, model)

    for attr, og_value in og_inputs.items():
        if not torch.allclose(og_value, value := getattr(sim_state, attr)):
            raise ValueError(f"model mutated state.{attr}: {og_value=} != {value=}")

    _check_shapes(model_output, "batched", 3, 21, output_keys)

    # Each system alone must reproduce its slice of the batched outputs. The 1-atom Fe
    # cell catches models that squeeze away singleton dimensions.
    atom_start, single_runs = 0, []
    for sys_idx, atoms in enumerate((si_atoms, mg_atoms, fe_atoms)):
        single_state = _modify(ts.io.atoms_to_state([atoms], device, dtype))
        single_output = model(single_state)
        single_runs.append((single_state, single_output))
        name, n_atoms = atoms.get_chemical_formula(), len(atoms)
        _check_shapes(single_output, name, 1, n_atoms, output_keys)
        for key in output_keys:
            batched = model_output[key]
            if key == "forces":
                expected = batched[atom_start : atom_start + n_atoms]
            else:
                expected = batched[sys_idx : sys_idx + 1]
            value = single_output[key]
            if not torch.allclose(value, expected, atol=VALIDATE_ATOL):
                raise ValueError(f"{name}: single-system {key} {value} != {expected=}")
        atom_start += n_atoms

    si_state, si_model_output = single_runs[0]
    # Translating one atom by a full lattice vector should not change outputs.
    # This catches models that fail to apply periodic boundary conditions.
    shifted_state = si_state.clone()
    lattice_vec = shifted_state.cell[0, :, 0]  # column convention
    shifted_state.positions[0] = shifted_state.positions[0] + 3 * lattice_vec
    shifted_output = model(shifted_state)
    for key in output_keys:
        shifted, unshifted = shifted_output[key], si_model_output[key]
        if not torch.allclose(shifted, unshifted, atol=VALIDATE_ATOL):
            max_diff = (shifted - unshifted).abs().max()
            raise ValueError(f"{key} changed after a lattice-vector shift: {max_diff=}")

    # Non-periodic molecule (benzene), whose stress is left unchecked
    benzene_state = _modify(ts.io.atoms_to_state([molecule("C6H6")], device, dtype))
    benzene_keys = [key for key in output_keys if key != "stress"]
    _check_shapes(model(benzene_state), "C6H6", 1, 12, benzene_keys)
