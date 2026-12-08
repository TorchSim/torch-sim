"""Tests for the correlations module.

Test time series correlation functionality provided by
the correlations module. It includes tests for `CircularBuffer`
and `CorrelationCalculator`, using idealized signals
with known correlation properties.
"""

import math
from collections.abc import Callable

import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.models.lennard_jones import LennardJonesModel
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
        self.system_idx = torch.zeros(
            velocities.shape[0], device=device, dtype=torch.int64
        )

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

        centered = values[-4:] - values[-4:].mean()
        expected = torch.stack(
            [(centered[lag:] * centered[: len(centered) - lag]).sum() for lag in range(4)]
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
        """Test correlation of constant signals.

        Mean-centered constant signals should have zero autocorrelation.
        """
        win_size = 4
        corr_calc = CorrelationCalculator(
            window_size=win_size,
            properties={"velocity": lambda s: s.velocities},
            device=DEVICE,
            normalize=False,
        )

        # Constant signal
        const_vel = torch.ones((2, 3), device=DEVICE)

        # Identical states
        for _ in range(win_size):
            state = mock_state_factory(const_vel)
            corr_calc.update(state)

        # ACF should be zeros here
        acf = corr_calc.get_auto_correlations()["velocity"]
        assert torch.allclose(acf, torch.zeros_like(acf), atol=1e-5)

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

        # Buffer empty?
        assert corr_calc.buffers["velocity"].count == 0
        assert corr_calc.correlations == {}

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

    def test_cross_correlation_basics(self, mock_state_factory: Callable) -> None:
        """Test basic cross-correlation."""
        window_size = 10
        corr_calc = CorrelationCalculator(
            window_size=window_size,
            properties={
                "signal_a": lambda s: s.velocities[:1],
                "signal_b": lambda s: s.velocities[1:],
            },
            device=DEVICE,
            normalize=True,
        )

        # Generate data where signal_a and signal_b are different but related
        torch.manual_seed(42)

        # Initialize prev_signal_a
        prev_signal_a = torch.randn(1, 3, device=DEVICE)

        for idx in range(window_size):
            signal_a = torch.randn(1, 3, device=DEVICE)
            if idx > 0:
                signal_b = prev_signal_a * 0.7 + torch.randn(1, 3, device=DEVICE) * 0.3
            else:
                signal_b = torch.randn(1, 3, device=DEVICE)

            prev_signal_a = signal_a.clone()

            velocities = torch.cat([signal_a, signal_b], dim=0)
            state = mock_state_factory(velocities)
            corr_calc.update(state)

        cross_corrs = corr_calc.get_cross_correlations()
        assert ("signal_a", "signal_b") in cross_corrs

        cross_corr = cross_corrs["signal_a", "signal_b"]
        assert len(cross_corr) == window_size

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
    """Test VACF calculation with cosine pattern velocities.

    Test checks:
    1. Normalized VACF(0) = 1.0
    2. Expected periodicity
    3. Exhibits sign changes at specific locations
    """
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

    # 1. First lag is 1.0
    assert torch.isclose(vacf[0], torch.tensor(1.0))

    # 2. Check periodicity expect
    # positive peaks at t=0, t=8, t=16, ...
    assert vacf[period] >= 0.5
    assert vacf[2 * period] >= 0.5

    # 3. Check negative regions
    assert vacf[period // 2] <= -0.5
    assert vacf[3 * period // 2] <= -0.5

    # 4. Check zero-crossings expect
    # around t=period/4, t=3*period/4, ...
    assert abs(vacf[period // 4]) < 0.2
    assert abs(vacf[3 * period // 4]) < 0.2

    # 5. Verify the general shape
    # min/max at [-1.0, 1.0]
    assert torch.max(vacf) <= 1.0 + 1e-2
    assert torch.min(vacf) >= -1.0 - 1e-2


@pytest.mark.parametrize("normalize", [False, True])
def test_mass_weighted_velocity_autocorrelation(*, normalize: bool) -> None:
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
        use_running_average=False,
        normalize=normalize,
        mass_weighted=True,
    )

    for velocities in velocity_history:
        # MockState duck-types the MDState that __call__ is annotated with
        vacf_calc(MockState(velocities, DEVICE, masses))  # ty: ignore[invalid-argument-type]

    centered = velocity_history - velocity_history.mean(dim=0, keepdim=True)
    expected_acf = torch.stack(
        [
            torch.sum(centered[: window_size - lag] * centered[lag:], dim=0)
            for lag in range(window_size)
        ]
    )
    if normalize:
        zero_lag = expected_acf[0:1]
        expected_acf = torch.where(
            zero_lag.abs() > 1e-10,
            expected_acf / zero_lag,
            expected_acf,
        )
    expected = (
        torch.sum(expected_acf.mean(dim=2) * masses.unsqueeze(0), dim=1) / masses.sum()
    )

    assert vacf_calc.vacf is not None
    assert torch.allclose(vacf_calc.vacf, expected, atol=1e-5)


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


@pytest.mark.parametrize("n_systems", [1, 2])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("use_running_average", [False, True])
def test_heat_flux_autocorrelation(
    lj_model: LennardJonesModel,
    ar_double_sim_state: ts.SimState,
    n_systems: int,
    *,
    normalize: bool,
    use_running_average: bool,
) -> None:
    """HFACF preserves independent systems and runs one forward per update."""
    window_size = 4
    hfacf_calc = HeatFluxAutoCorrelation(
        model=lj_model,
        window_size=window_size,
        device=DEVICE,
        normalize=normalize,
        use_running_average=use_running_average,
    )
    sim_state = ar_double_sim_state if n_systems == 2 else ar_double_sim_state.split()[0]
    state = ts.nve_init(sim_state, lj_model, kT=0.01)
    single_calcs = [
        HeatFluxAutoCorrelation(
            model=lj_model,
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

    hook = lj_model.register_forward_hook(count_forward)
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
    assert n_windows.tolist() == [2]
    assert torch.isfinite(hfacf_calc.hfacf).all()
    if normalize:
        torch.testing.assert_close(
            hfacf_calc.hfacf[..., 0], torch.ones_like(hfacf_calc.hfacf[..., 0])
        )
