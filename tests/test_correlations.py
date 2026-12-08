"""Tests for the correlations module.

Test time series correlation functionality provided by
the correlations module. It includes tests for `CircularBuffer`
and `CorrelationCalculator`, using idealized signals
with known correlation properties.
"""

import math
from collections.abc import Callable
from operator import itemgetter

import numpy as np
import pytest
import torch
from ase.cluster import Icosahedron

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.models.interface import SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.properties import correlations
from torch_sim.properties.correlations import (
    CircularBuffer,
    CorrelationCalculator,
    HeatFluxAutoCorrelation,
    VelocityAutoCorrelation,
)


class MockState:
    """Mock state class for testing correlation calculations.

    Provides a minimal implementation of SimState interface with only
    the components needed for correlation calculations.
    """

    def __init__(
        self,
        velocities: torch.Tensor,
        device: torch.device,
        masses: torch.Tensor | None = None,
    ) -> None:
        """Initialize mock state with provided data."""
        self.velocities = velocities
        self.masses = (
            torch.ones(velocities.shape[0], device=device, dtype=velocities.dtype)
            if masses is None
            else masses
        )
        self.device = device
        # Required for TrajectoryReporter
        self.n_systems = 1
        self.n_atoms = velocities.shape[0]
        self.n_atoms_per_system = torch.tensor([self.n_atoms], device=device)
        self.system_idx = torch.zeros(
            velocities.shape[0], device=device, dtype=torch.int64
        )
        self.atomic_numbers = torch.ones_like(self.system_idx)

    def split(self) -> list["MockState"]:
        """Split state into multiple systems."""
        # Just return self since 1 system
        return [self]


@pytest.fixture
def buffer() -> CircularBuffer:
    """Fixture for CircularBuffer instance."""
    return CircularBuffer(size=10, device=DEVICE)


@pytest.fixture
def mock_state_factory() -> Callable[[torch.Tensor], MockState]:
    """Factory fixture for creating mock state objects."""

    def create_mock_state(velocities: torch.Tensor) -> MockState:
        """Create mock state with given data tensor."""
        return MockState(velocities, DEVICE)

    return create_mock_state


@pytest.fixture
def corr_calc() -> CorrelationCalculator:
    """Fixture for creating a CorrelationCalculator instance."""
    window_size = 5

    def velocity_getter(state: MockState) -> torch.Tensor:
        return state.velocities

    properties = {"velocity": velocity_getter}

    return CorrelationCalculator(
        window_size=window_size,
        properties=properties,
        device=DEVICE,
        normalize=True,
    )


class TestCircularBuffer:
    """Test suite for CircularBuffer functionality."""

    def test_circular_buffer_operations(self) -> None:
        """Test core buffer operations including append, retrieval,
        and wraparound.

        Tests initialization, data append, retrieval and circular wrapping.
        """
        buffer = CircularBuffer(size=3, device=DEVICE)

        # Test initialization state
        assert buffer.size == 3
        assert buffer.head == 0
        assert buffer.count == 0
        assert buffer.buffer is None
        assert not buffer.is_full

        # Test append and retrieval
        buffer.append(torch.tensor([1.0], device=DEVICE))
        buffer.append(torch.tensor([2.0], device=DEVICE))

        assert buffer.count == 2
        assert buffer.head == 2

        result = buffer.get_array()
        expected = torch.tensor([[1.0], [2.0]], device=DEVICE)
        assert torch.allclose(result, expected)

        # Test wraparound behavior
        buffer.append(torch.tensor([3.0], device=DEVICE))
        assert buffer.is_full

        buffer.append(torch.tensor([4.0], device=DEVICE))
        assert buffer.count == 3
        assert buffer.head == 1

        result = buffer.get_array()
        expected = torch.tensor([[2.0], [3.0], [4.0]], device=DEVICE)
        assert torch.allclose(result, expected)


class TestCorrelationCalculator:
    """Test suite for CorrelationCalculator.

    Tests focus on validating the calculator's ability to compute accurate
    autocorrelation functions for idealized signals with known properties.
    """

    @pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
    @pytest.mark.parametrize("normalize", [False, True])
    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is not available"
                ),
            ),
        ],
    )
    def test_single_component_autocorrelation(
        self, shape: tuple[int, ...], device: str, *, normalize: bool
    ) -> None:
        """A single component retains its shape and correlates along time."""
        calc = CorrelationCalculator(
            window_size=4,
            properties={"value": lambda state: state},
            device=torch.device(device),
            normalize=normalize,
        )
        values = torch.tensor([1, 2, 4, 8, 16], dtype=torch.float64, device=device)
        for value in values:
            calc.update(value.reshape(shape))

        window = values[-4:]
        expected = torch.stack(
            [(window[lag:] * window[: len(window) - lag]).mean() for lag in range(4)]
        )
        if normalize:
            expected = expected / expected[0]
        actual = calc.get_auto_correlations()["value"]
        assert actual.shape == (4, *shape)
        torch.testing.assert_close(actual.reshape(-1), expected)

    def test_initialization(self, corr_calc: CorrelationCalculator) -> None:
        """Test that calculator is initialized with correct properties."""
        assert corr_calc.window_size == 5
        assert "velocity" in corr_calc.properties
        assert corr_calc.normalize is True

    def test_update_frequency(
        self, corr_calc: CorrelationCalculator, mock_state_factory: Callable
    ) -> None:
        """Test update frequency functionality.

        Verify calculator processes updates when called.
        """
        corr_calc = CorrelationCalculator(
            window_size=3,
            properties={"velocity": lambda s: s.velocities},
            device=corr_calc.device,
        )

        v1 = torch.ones((2, 3), device=corr_calc.device)
        state1 = mock_state_factory(v1)

        # First update
        corr_calc.update(state1)
        assert corr_calc.buffers["velocity"].count == 1

        # Second update
        corr_calc.update(state1)
        assert corr_calc.buffers["velocity"].count == 2

    def test_constant_signal(self, mock_state_factory: Callable) -> None:
        """A constant signal has a flat, unbiased ACF equal to its square."""
        win_size = 4
        corr_calc = CorrelationCalculator(
            window_size=win_size,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=False,
        )

        const_vel = torch.full((2, 3), 2.0, device=DEVICE)

        # Identical states
        for _ in range(win_size):
            state = mock_state_factory(const_vel)
            corr_calc.update(state)

        # a biased estimator would decay linearly with lag instead
        acf = corr_calc.get_auto_correlations()["velocity"]
        torch.testing.assert_close(acf, torch.full_like(acf, 4.0))

    def test_white_noise(self, mock_state_factory: Callable) -> None:
        """Test autocorrelation of white noise.

        White noise should have a delta function as its autocorrelation.
        """
        win_size = 10
        corr_calc = CorrelationCalculator(
            window_size=win_size,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=True,
        )

        torch.manual_seed(42)

        # White noise
        for _ in range(win_size):
            noise = torch.randn(4, 3, device=DEVICE)
            state = mock_state_factory(noise)
            corr_calc.update(state)

        # ACF and average over atoms/dimensions
        acf = corr_calc.get_auto_correlations()["velocity"]
        acf_mean = torch.mean(acf, dim=(1, 2))

        # Delta function
        assert torch.isclose(acf_mean[0], torch.tensor(1.0, device=DEVICE))
        assert torch.all(torch.abs(acf_mean[1:]) < 0.3)

    def test_sinusoidal(self, mock_state_factory: Callable) -> None:
        """Test autocorrelation of sinusoidal signals.

        Sine waves should have a cosine-like acf.
        """
        window_size = 32
        period = 8
        corr_calc = CorrelationCalculator(
            window_size=window_size,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=True,
        )

        t = torch.arange(window_size, device=DEVICE)
        freq = 2 * math.pi / period

        # Sine
        for idx in range(window_size):
            phase = freq * t[idx]
            signal_val = torch.sin(phase)

            # Expand to shape [2, 3]
            data = signal_val.expand(2, 3)
            state = mock_state_factory(data)
            corr_calc.update(state)

        acf = corr_calc.get_auto_correlations()["velocity"]
        acf_mean = torch.mean(acf, dim=(1, 2))

        assert torch.isclose(acf_mean[0], torch.tensor(1.0, device=DEVICE))

        half_period = period // 2
        assert acf_mean[half_period] < 0

        assert acf_mean[period] > 0.5

    def test_reset(
        self, corr_calc: CorrelationCalculator, mock_state_factory: Callable
    ) -> None:
        """Test reset functionality."""

        vel = torch.ones((2, 3), device=corr_calc.device)
        state = mock_state_factory(vel)

        for _ in range(3):
            corr_calc.update(state)

        corr_calc.reset()

        assert corr_calc.buffers["velocity"].count == 0
        assert corr_calc.get_auto_correlations() == {}

    def test_normalization(self, mock_state_factory: Callable) -> None:
        """Test normalization of correlation functions.

        Validates that normalized correlations have first lag = 1.0.
        """
        corr_calc_norm = CorrelationCalculator(
            window_size=5,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=True,
        )

        corr_calc_no_norm = CorrelationCalculator(
            window_size=5,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=False,
        )

        torch.manual_seed(42)

        for _ in range(5):
            vel = torch.randn((2, 3), device=DEVICE)

            # Reuse data
            state = mock_state_factory(vel)
            corr_calc_norm.update(state)
            corr_calc_no_norm.update(state)

        corr_norm = corr_calc_norm.get_auto_correlations()["velocity"]
        corr_no_norm = corr_calc_no_norm.get_auto_correlations()["velocity"]

        norm_first = torch.mean(corr_norm[0])
        assert torch.isclose(norm_first, torch.tensor(1.0, device=DEVICE))

        no_norm_first = torch.mean(corr_no_norm[0])
        assert not torch.allclose(no_norm_first, torch.ones_like(no_norm_first))

        for a in range(corr_norm.shape[1]):
            for d in range(corr_norm.shape[2]):
                scale_factor = corr_no_norm[0, a, d].item()
                if abs(scale_factor) > 1e-5:
                    expected = corr_no_norm[:, a, d] / scale_factor
                    assert torch.allclose(corr_norm[:, a, d], expected, atol=1e-5)

    @pytest.mark.parametrize("normalize", [False, True])
    @pytest.mark.parametrize("n_late", [0, 10])
    def test_cross_correlation(self, *, normalize: bool, n_late: int) -> None:
        """Cross-correlation <a(t + k) b(t)> of component means matches np.correlate.

        A property added after ``n_late`` steps correlates over the most recent
        samples both buffers hold.
        """
        window_size, lead = 40, 2
        gen = torch.Generator().manual_seed(0)
        signal = torch.randn(window_size + lead, 1, 3, dtype=torch.float64, generator=gen)
        corr_calc = CorrelationCalculator(
            window_size=window_size,
            properties={"a": itemgetter(0)},
            device=torch.device("cpu"),
            normalize=normalize,
        )
        for step in range(window_size):  # b(t) = a(t + lead), so C_ab peaks at k = lead
            if step == n_late:
                corr_calc.add_property("b", itemgetter(1))
            corr_calc.update((signal[step], signal[step + lead]))

        n_steps = window_size - n_late
        a = signal[n_late:window_size].mean(dim=(1, 2)).numpy()
        b = signal[n_late + lead :].mean(dim=(1, 2)).numpy()
        expected = np.correlate(a, b, mode="full")[n_steps - 1 :]
        expected /= n_steps - np.arange(n_steps)
        if normalize:
            expected /= np.sqrt(np.mean(a**2) * np.mean(b**2))

        ccf = corr_calc.get_cross_correlations()["a", "b"]
        np.testing.assert_allclose(ccf.numpy(), expected, rtol=1e-12, atol=1e-15)
        assert ccf[: n_steps // 2].abs().argmax() == lead  # large lags are noisy

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_device_migration(self, mock_state_factory: Callable) -> None:
        """Test migration between CPU and GPU devices.

        Validate that the calculator can be moved between devices.
        """
        cpu_device = torch.device("cpu")
        corr_calc = CorrelationCalculator(
            window_size=3,
            properties={"velocity": lambda s: s.velocities},
            device=cpu_device,
        )

        vel = torch.ones((2, 3), device=cpu_device)
        state = mock_state_factory(vel)

        for _ in range(3):
            corr_calc.update(state)

        cuda_device = torch.device("cuda:0")
        corr_calc = corr_calc.to(cuda_device)

        assert corr_calc.device == cuda_device
        assert corr_calc.buffers["velocity"].device == cuda_device
        if corr_calc.buffers["velocity"].buffer is not None:
            assert corr_calc.buffers["velocity"].buffer.device == cuda_device


def test_velocity_autocorrelation(mock_state_factory: Callable) -> None:
    """VACF of cosine velocities follows the cosine."""
    window_size, period = 32, 8

    vacf_calc = VelocityAutoCorrelation(
        window_size=window_size,
        device=DEVICE,
        use_running_average=False,
        normalize=True,
    )

    # Cosine velocity pattern
    t = torch.arange(window_size, device=DEVICE)
    freq = 2 * math.pi / period

    velocities = []
    for idx in range(window_size):
        # cos(ωt) pattern
        val = torch.cos(freq * t[idx])
        vel = torch.tensor([[val, val, val]], device=DEVICE)
        velocities.append(vel)

    for vel in velocities:
        state = mock_state_factory(vel)
        vacf_calc(state)

    vacf = vacf_calc.vacf
    assert vacf is not None

    # The unbiased estimator is exactly 1 at multiples of the period and tracks
    # cos(wt) elsewhere, up to edge terms that grow at large lags with few samples
    torch.testing.assert_close(vacf[::period], torch.ones(window_size // period))
    torch.testing.assert_close(
        vacf[: window_size // 2],
        torch.cos(freq * t[: window_size // 2]),
        atol=0.06,
        rtol=0,
    )


@pytest.mark.parametrize("use_running_average", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_mass_weighted_velocity_autocorrelation(
    *, normalize: bool, use_running_average: bool
) -> None:
    """Test that atomic masses weight each atom's ACF."""
    window_size = 8
    masses = torch.tensor([1.0, 4.0], device=DEVICE)
    t = torch.arange(window_size, device=DEVICE)

    velocity_history = torch.zeros(window_size, 2, 3, device=DEVICE)
    velocity_history[:, 0] = torch.cos(2 * math.pi * t / 4).unsqueeze(-1)
    velocity_history[:, 1] = torch.cos(2 * math.pi * t / 8).unsqueeze(-1)

    vacf_calc = VelocityAutoCorrelation(
        window_size=window_size,
        device=DEVICE,
        use_running_average=use_running_average,
        normalize=normalize,
        mass_weighted=True,
    )
    # three windows with different ACFs: the running average is their plain mean
    windows = [velocity_history, velocity_history**3, 2 * velocity_history]
    for velocities in torch.cat(windows):
        # MockState duck-types the MDState that __call__ is annotated with
        vacf_calc(MockState(velocities, DEVICE, masses))  # ty: ignore[invalid-argument-type]

    window_acfs = [
        torch.stack(
            [
                torch.mean(window[: window_size - lag] * window[lag:], dim=0)
                for lag in range(window_size)
            ]
        )
        for window in windows
    ]
    expected_acf = (
        torch.stack(window_acfs).mean(dim=0) if use_running_average else window_acfs[-1]
    )
    expected = (
        torch.sum(expected_acf.mean(dim=2) * masses.unsqueeze(0), dim=1) / masses.sum()
    )
    if normalize:  # normalize the mass-weighted average, not each atom's ACF
        expected = expected / expected[0]

    assert vacf_calc.vacf is not None
    assert torch.allclose(vacf_calc.vacf, expected, atol=1e-5)


@pytest.mark.parametrize("cols_per_chunk", [None, 7])
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
@pytest.mark.parametrize("cross", [False, True])
def test_correlate_matches_direct_sum(
    monkeypatch: pytest.MonkeyPatch,
    cols_per_chunk: int | None,
    dtype: torch.dtype,
    *,
    cross: bool,
) -> None:
    """_correlate equals the direct unbiased sum, in column chunks or not."""
    n_steps = 12
    if cols_per_chunk:  # 5 * 3 = 15 columns in chunks of 7, 7 and 1
        monkeypatch.setattr(correlations, "_FFT_CHUNK_SIZE", cols_per_chunk * n_steps)
    gen = torch.Generator().manual_seed(0)
    data1, data2 = (10 * torch.randn(2, n_steps, 5, 3, generator=gen)).to(dtype)
    result = correlations._correlate(data1, data2 if cross else None)

    x1, x2 = data1.double(), (data2 if cross else data1).double()
    expected = torch.stack(
        [
            (x1[lag:] * x2[: n_steps - lag]).sum(0) / (n_steps - lag)
            for lag in range(n_steps)
        ]
    )
    assert result.is_floating_point()  # integer data isn't truncated
    tol = 1e-12 if dtype == torch.float64 else 1e-5  # ints give default-dtype floats
    torch.testing.assert_close(result.double(), expected, rtol=tol, atol=tol * 100)


def test_velocity_autocorrelation_is_unbiased() -> None:
    """VACF of an AR(1) process matches its exact exp(-t/tau) and Green-Kubo integral."""
    window_size, tau, n_atoms = 100, 10.0, 500
    gen = torch.Generator().manual_seed(0)
    phi = torch.exp(torch.tensor(-1 / tau, dtype=torch.float64))
    vacf_calc = VelocityAutoCorrelation(
        window_size=window_size, device=torch.device("cpu")
    )
    velocities = torch.randn(n_atoms, 3, dtype=torch.float64, generator=gen)
    for _ in range(4 * window_size):
        noise = torch.randn(n_atoms, 3, dtype=torch.float64, generator=gen)
        velocities = phi * velocities + (1 - phi**2).sqrt() * noise
        vacf_calc(MockState(velocities, torch.device("cpu")))  # ty: ignore[invalid-argument-type]

    exact = phi ** torch.arange(window_size, dtype=torch.float64)
    # sampling noise is ~0.01 here; per-window centering and the missing 1 / (N - k)
    # made lag 10 come out at 0.14 instead of 0.37 and the integral 4x too small
    lags = slice(0, 5 * int(tau))
    torch.testing.assert_close(vacf_calc.vacf[lags], exact[lags], atol=0.03, rtol=0)
    torch.testing.assert_close(
        vacf_calc.vacf[lags].sum(), exact[lags].sum(), rtol=0.05, atol=0
    )


def test_velocity_autocorrelation_with_trajectory_reporter(
    mock_state_factory: Callable,
) -> None:
    """Only scheduled reports advance the VACF window."""
    window_size = 4
    vacf_calc = VelocityAutoCorrelation(
        window_size=window_size, device=DEVICE, use_running_average=True
    )

    reporter = ts.TrajectoryReporter(
        None,  # Don't write file
        state_frequency=100,
        prop_calculators={5: {"vacf": vacf_calc}},
    )

    torch.manual_seed(42)
    n_steps = 25
    for step in range(n_steps):
        # Mock state
        velocities = torch.randn(4, 3, device=DEVICE)
        state = mock_state_factory(velocities)

        props = reporter.report(state, step)

        if step % 5 == 0:
            assert isinstance(props[0]["vacf"], torch.Tensor)
            assert props[0]["vacf"].shape == (1,)
            n_samples = step // 5 + 1  # Includes step zero.
            assert props[0]["vacf"].item() == n_samples // window_size
        else:
            assert props == [{}]

    reporter.close()


def test_velocity_autocorrelation_batched(
    lj_model: LennardJonesModel,
    si_sim_state: ts.SimState,
    ar_supercell_sim_state: ts.SimState,
) -> None:
    """Batched VACF matches the VACFs of each system computed separately."""
    window_size = 8
    batched_state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state])
    state = ts.nve_init(batched_state, lj_model, kT=0.01)
    batched_calc = VelocityAutoCorrelation(window_size=window_size, device=DEVICE)
    single_calcs = [
        VelocityAutoCorrelation(window_size=window_size, device=DEVICE)
        for _ in range(state.n_systems)
    ]

    for _ in range(2 * window_size):  # two windows to cover the running average
        state.momenta = torch.randn_like(state.momenta)
        batched_calc(state)
        for calc, single_state in zip(single_calcs, state.split(), strict=True):
            calc(single_state)

    single_vacfs = [calc.vacf for calc in single_calcs]
    # the shape check also fails if any vacf is None
    expected = torch.stack([vacf for vacf in single_vacfs if vacf is not None])
    assert expected.shape == (state.n_systems, window_size)
    batched_vacf = batched_calc.vacf
    assert batched_vacf is not None
    assert batched_vacf.shape == (state.n_systems, window_size)
    torch.testing.assert_close(batched_vacf, expected)

    # autobatched runs swap systems in and out, which would mix their samples
    with pytest.raises(ValueError, match=r"atoms per system \[8\] after \[8, 32\]"):
        batched_calc(state.split()[0])
    swapped = state.clone()  # equally sized systems, other elements
    swapped.atomic_numbers = swapped.atomic_numbers.flip(0)
    with pytest.raises(ValueError, match="or other atomic numbers"):
        batched_calc(swapped)


@pytest.fixture
def per_atom_lj_model() -> LennardJonesModel:
    """Lennard-Jones model returning per-atom energies and stresses."""
    return LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=2.5 * 3.405,
        device=DEVICE,
        dtype=DTYPE,
        compute_stress=True,
        per_atom_energies=True,
        per_atom_stresses=True,
    )


@pytest.mark.parametrize("per_atom", [False, True])
@pytest.mark.parametrize("compute_stress", [False, True])
def test_heat_flux_autocorrelation_requires_per_atom_outputs(
    ar_supercell_sim_state: ts.SimState, *, per_atom: bool, compute_stress: bool
) -> None:
    """HFACF reads per-atom energies and stresses from any model, incl. SumModel."""

    def make_lj() -> LennardJonesModel:
        return LennardJonesModel(
            sigma=3.405, epsilon=0.0104, cutoff=8.5, dtype=DTYPE,
            compute_stress=compute_stress, per_atom_energies=per_atom,
            per_atom_stresses=per_atom,
        )  # fmt: skip

    child = make_lj()
    model = SumModel(child, make_lj())
    hfacf = HeatFluxAutoCorrelation(model=model, window_size=4, device=DEVICE)
    state = ts.nve_init(ar_supercell_sim_state, child, kT=0.01)
    if per_atom and compute_stress:
        assert hfacf(state).tolist() == [0]
    else:  # the model's flags are left alone
        with pytest.raises(ValueError, match="compute_stress=True, per_atom_energies"):
            hfacf(state)
        assert child.per_atom_energies is per_atom


def test_heat_flux_is_energy_moment_derivative() -> None:
    """Heat current of an isolated cluster equals d/dt sum_i r_i e_i."""
    atoms = Icosahedron("Ar", noshells=2)  # 13 atoms
    atoms.rattle(0.1, seed=1)
    atoms.set_cell([60, 60, 60])
    atoms.center()
    atoms.pbc = True
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=20.0,  # every pair in the cluster, no periodic images in the 60 A box
        dtype=torch.float64,
        compute_stress=True,
        per_atom_energies=True,
        per_atom_stresses=True,
    )
    sim_state = ts.io.atoms_to_state(atoms, torch.device("cpu"), torch.float64)
    sim_state.rng = 0
    state = ts.nve_init(sim_state, model, kT=0.02)
    hfacf_calc = HeatFluxAutoCorrelation(
        model=model, window_size=4, device=torch.device("cpu")
    )
    heat_flux = hfacf_calc.corr_calc.properties["heat_flux"](state)[0]

    def energy_moment(positions: torch.Tensor, velocities: torch.Tensor) -> torch.Tensor:
        moved = state.clone()
        moved.positions = positions
        kinetic = 0.5 * state.masses * (velocities**2).sum(dim=1)
        return (positions * (model(moved)["energies"] + kinetic)[:, None]).sum(dim=0)

    # central difference along the exact trajectory to second order in the step
    velocities = state.velocities
    accelerations = model(state)["forces"] / state.masses[:, None]
    step = 0.01
    forward, backward = (
        energy_moment(
            state.positions + sign * velocities * step + 0.5 * accelerations * step**2,
            velocities + sign * accelerations * step,
        )
        for sign in (1, -1)
    )
    # finite-difference error is ~5e-8 here; |J| ~ 3e-3
    torch.testing.assert_close(
        heat_flux, (forward - backward) / (2 * step), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("n_systems", [1, 2])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("use_running_average", [False, True])
def test_heat_flux_autocorrelation(
    per_atom_lj_model: LennardJonesModel,
    ar_double_sim_state: ts.SimState,
    n_systems: int,
    *,
    normalize: bool,
    use_running_average: bool,
) -> None:
    """HFACF preserves independent systems and runs one forward per update."""
    window_size = 4
    hfacf_calc = HeatFluxAutoCorrelation(
        model=per_atom_lj_model,
        window_size=window_size,
        device=DEVICE,
        normalize=normalize,
        use_running_average=use_running_average,
    )
    sim_state = ar_double_sim_state if n_systems == 2 else ar_double_sim_state.split()[0]
    state = ts.nve_init(sim_state, per_atom_lj_model, kT=0.01)
    single_calcs = [
        HeatFluxAutoCorrelation(
            model=per_atom_lj_model,
            window_size=window_size,
            device=DEVICE,
            normalize=normalize,
            use_running_average=use_running_average,
        )
        for _ in range(n_systems)
    ]
    heat_flux = hfacf_calc.corr_calc.properties["heat_flux"](state)
    assert heat_flux.shape == (state.n_systems, 3)
    assert heat_flux.abs().sum() > 0

    n_forward_calls = 0

    def count_forward(*_args: object) -> None:
        nonlocal n_forward_calls
        n_forward_calls += 1

    hook = per_atom_lj_model.register_forward_hook(count_forward)
    for step in range(2 * window_size):
        state.momenta = torch.randn_like(state.momenta)
        calls_before = n_forward_calls
        n_windows = hfacf_calc(state)
        assert n_forward_calls == calls_before + 1
        for calc, single_state in zip(single_calcs, state.split(), strict=True):
            calc(single_state)

        if (step + 1) % window_size == 0:
            expected = torch.stack([calc.hfacf for calc in single_calcs])
            if n_systems == 1:
                expected = expected.squeeze(0)
            assert hfacf_calc.hfacf.shape == expected.shape
            assert hfacf_calc.hfacf.dtype == heat_flux.dtype
            torch.testing.assert_close(hfacf_calc.hfacf, expected)

    hook.remove()
    assert n_windows.tolist() == [2] * n_systems  # one row per system
    assert torch.isfinite(hfacf_calc.hfacf).all()
    if normalize:
        torch.testing.assert_close(
            hfacf_calc.hfacf[..., 0], torch.ones_like(hfacf_calc.hfacf[..., 0])
        )
