"""Tests for the math module. Adapted from https://github.com/abhijeetgangan/torch_matfunc"""

import math

import numpy as np
import pytest
import scipy
import torch
from numpy.testing import assert_allclose

import torch_sim.math as fm
from tests.conftest import DTYPE


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize(
    ("n_systems", "expected"),
    [(None, [208, 212, 420]), (3, [208, 212, 420]), (5, [208, 212, 420, 0, 0])],
)
def test_batched_vdot_known_size(n_systems: int | None, expected: list[int]) -> None:
    x = torch.arange(18, dtype=DTYPE, device=device).reshape(6, 3)
    y = x.flip(0)
    indices = torch.tensor([0, 0, 1, 2, 2, 2], device=device)
    result = fm.batched_vdot(x, y, indices, n_systems=n_systems)
    expected_tensor = torch.tensor(expected, dtype=DTYPE, device=device)
    torch.testing.assert_close(result, expected_tensor)


def test_batched_vdot_known_size_empty() -> None:
    x = torch.empty((0, 3), dtype=DTYPE, device=device)
    indices = torch.empty(0, dtype=torch.int64, device=device)
    result = fm.batched_vdot(x, x, indices, n_systems=2)
    torch.testing.assert_close(result, torch.zeros(2, dtype=DTYPE, device=device))


@pytest.mark.parametrize("trailing_shape", [(), (3,), (3, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_sum_per_system_matches_loop(
    trailing_shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    """_sum_per_system sums unsorted rows per index, leaving empty systems at zero."""
    index = torch.tensor([2, 0, 2, 2, 0, 4], device=device)
    values = torch.randint(-9, 9, (6, *trailing_shape), device=device).to(dtype)
    result = fm._sum_per_system(values, index, 6)
    expected = torch.stack([values[index == sys_idx].sum(dim=0) for sys_idx in range(6)])
    assert result.dtype == dtype
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


class TestExpmFrechet:
    """Test suite for expm_frechet for 3x3 matrices."""

    @pytest.mark.parametrize(
        ("A", "E"),
        [
            ([[1, 2, 0], [5, 6, 0], [0, 0, 1]], [[3, 4, 0], [7, 8, 0], [0, 0, 0]]),
            (  # small norm
                [[0.1, 0.2, 0], [0.5, 0.6, 0], [0, 0, 0.1]],
                [[0.3, 0.4, 0], [0.7, 0.8, 0], [0, 0, 0]],
            ),
        ],
    )
    def test_expm_frechet(self, A: list[list[float]], E: list[list[float]]) -> None:
        """expm_frechet matches scipy to atol=1e-14."""
        expected_expm = scipy.linalg.expm(np.array(A))
        expected_frechet = scipy.linalg.expm_frechet(np.array(A), np.array(E))[1]

        observed_expm, observed_frechet = fm.expm_frechet(
            torch.tensor(A, device=device, dtype=DTYPE),
            torch.tensor(E, device=device, dtype=DTYPE),
        )
        assert_allclose(expected_expm, observed_expm.detach().cpu().numpy(), atol=1e-14)
        assert_allclose(
            expected_frechet, observed_frechet.detach().cpu().numpy(), atol=1e-14
        )

    def test_fuzz(self) -> None:
        """Both methods match scipy on random inputs with 1-norms from 3e-4 to 20."""
        rng = np.random.default_rng(1726500908359153)
        # None is a fixed 1-norm of 20: without SPS squaring its error is 1e-8, not 3e-15
        for norm_scale in (*(1e-3, 0.1, 0.5, 1, 3) * 4, None):
            target_norm_1 = 20.0 if norm_scale is None else norm_scale * rng.exponential()
            A_original = rng.standard_normal((3, 3))
            E_original = rng.standard_normal((3, 3))
            scale = target_norm_1 / scipy.linalg.norm(A_original, 1)
            A = scale * A_original
            E = scale * E_original
            expected_expm = scipy.linalg.expm(A)
            expected_frechet = scipy.linalg.expm_frechet(A, E)[1]
            A = torch.from_numpy(A).to(device=device, dtype=DTYPE).unsqueeze(0)
            E = torch.from_numpy(E).to(device=device, dtype=DTYPE).unsqueeze(0)
            for method in ("SPS", "BE"):
                observed_expm, observed_frechet = fm.expm_frechet(A, E, method=method)
                # measured max error 1.9e-13 of the largest entry, at 1-norm 6.7
                for observed, expected in (
                    (observed_expm, expected_expm),
                    (observed_frechet, expected_frechet),
                ):
                    atol = 1e-12 * np.abs(expected).max()
                    assert_allclose(
                        observed[0].cpu().numpy(), expected, rtol=0, atol=atol
                    )

    @pytest.mark.parametrize(
        ("A_shape", "E_shape", "method", "match"),
        [
            ((3, 3), (2, 3, 3), "SPS", "expected A and E to be the same shape"),
            ((3, 3), (3, 3), "bogus", "Unknown method='bogus'"),
            ((3, 3), (3, 3), None, "Unknown method=None"),
            ((3, 3), (3, 3), "blockEnlarge", "Unknown method='blockEnlarge'"),
            ((3, 3), (3, 3), "BE", r"expected A to be \(B, N, N\)"),
            ((2, 2), (2, 2), "SPS", r"expected A, E to be \(3, 3\) or \(B, 3, 3\)"),
        ],
    )
    def test_invalid_inputs_raise(
        self, A_shape: tuple, E_shape: tuple, method: str, match: str
    ) -> None:
        """Mismatched shapes, unknown methods and non-finite values raise ValueError."""
        A = torch.ones(A_shape, dtype=DTYPE, device=device)
        E = torch.ones(E_shape, dtype=DTYPE, device=device)
        with pytest.raises(ValueError, match=match):
            fm.expm_frechet(A, E, method=method)
        for bad in (torch.nan, torch.inf):
            for args, name in (((A * bad, E), "A"), ((A, E * bad), "E")):
                with pytest.raises(ValueError, match=f"Matrix {name} contains non-fin"):
                    fm.expm_frechet(*args, method=method)

    @pytest.mark.parametrize("case", ["problematic", "medium"])
    def test_block_enlarge(self, case: str) -> None:
        """Block-enlarge method matches scipy on a past bug matrix and a 1000x1000 one."""
        if case == "problematic":  # this matrix previously uncovered a bug
            A = np.array([[1.50591997, 1.93537998], [0.41203263, 0.23443516]])
            E = np.array([[1.87864034, 2.07055038], [1.34102727, 0.67341123]])
        else:
            n = 1000
            rng = np.random.default_rng(seed=0)
            # scaled to spectral radius ~1, else expm overflows and inf == inf passes
            A = rng.exponential(size=(n, n)) / n
            E = rng.exponential(size=(n, n))
        sps_expm = scipy.linalg.expm(A)
        sps_frechet = scipy.linalg.expm_frechet(A, E)[1]
        assert np.isfinite(sps_frechet).all()
        A = torch.from_numpy(A).to(device=device, dtype=DTYPE)
        E = torch.from_numpy(E).to(device=device, dtype=DTYPE)
        block_expm, block_frechet = fm.expm_frechet(
            A.unsqueeze(0), E.unsqueeze(0), method="BE"
        )
        assert_allclose(sps_expm, block_expm[0].detach().cpu().numpy())
        assert_allclose(sps_frechet, block_frechet[0].detach().cpu().numpy())


E_VAL = math.e
LOGM_REFERENCE_CASES = {
    # Analytical solutions from https://link.springer.com/article/10.1007/s10659-008-9169-x
    # Case 1b: all eigenvalues equal with q(T) = (T - λI)²
    "1b": (
        [[E_VAL, 1.0, 0.0], [0.0, E_VAL, 0.0], [0.0, 0.0, E_VAL]],
        [[1.0, 1.0 / E_VAL, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ),
    # Case 1c: all eigenvalues equal with q(T) = (T - λI)³
    "1c": (
        [[E_VAL, 1.0, 1.0], [0.0, E_VAL, 1.0], [0.0, 0.0, E_VAL]],
        [
            [1.0, 1.0 / E_VAL, (2 * E_VAL - 1) / (2 * E_VAL**2)],
            [0.0, 1.0, 1.0 / E_VAL],
            [0.0, 0.0, 1.0],
        ],
    ),
    # Case 2b: two distinct eigenvalues with q(T) = (T - μI)(T - λI)²
    "2b": (
        [[E_VAL, 1.0, 1.0], [0.0, E_VAL**2, 1.0], [0.0, 0.0, E_VAL**2]],
        [
            [
                1.0,
                1.0 / (E_VAL * (E_VAL - 1.0)),
                (E_VAL**3 - E_VAL**2 - 1) / (E_VAL**3 * (E_VAL - 1.0) ** 2),
            ],
            [0.0, 2.0, 1.0 / E_VAL**2],
            [0.0, 0.0, 2.0],
        ],
    ),
    "identity": (torch.eye(3).tolist(), [[0.0] * 3] * 3),
    # Case 3: diagonal with distinct eigenvalues
    "diagonal": (
        torch.diag(torch.tensor([2.0, 3.0, 4.0])).tolist(),
        torch.diag(torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64).log()).tolist(),
    ),
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, "overflow"])
def test_matrix_exp_isolates_non_finite_matrices(
    value: float | str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-finite 1-norm gives NaN only for the affected matrix."""
    matrix_exp = torch.matrix_exp

    def checked_exp(batch: torch.Tensor) -> torch.Tensor:
        # Fail instead of hanging the test process on an unguarded torch.matrix_exp.
        assert not batch.abs().sum(dim=-2).isinf().any()
        return matrix_exp(batch)

    monkeypatch.setattr(torch, "matrix_exp", checked_exp)
    matrices = torch.eye(3, dtype=dtype, device=device).repeat(2, 1, 1)
    if isinstance(value, str):
        matrices[0, :, 1] = torch.finfo(dtype).max / 2
        assert matrices.isfinite().all()
    else:
        matrices[0, 0, 1] = value
    diverged, finite = fm.matrix_exp(matrices)
    assert diverged.isnan().all()
    tol = 1e-15 if dtype == torch.float64 else 5 * torch.finfo(dtype).eps
    torch.testing.assert_close(finite, math.e * matrices[1], rtol=tol, atol=0)


class TestLogM33:
    """3x3 matrix logarithm against analytical solutions, scipy and edge cases."""

    @pytest.mark.parametrize(
        ("matrix", "expected"), LOGM_REFERENCE_CASES.values(), ids=LOGM_REFERENCE_CASES
    )
    def test_logm_33_reference(
        self, matrix: list[list[float]], expected: list[list[float]]
    ) -> None:
        """_matrix_log_33 matches the analytical log and scipy's logm."""
        matrix_t = torch.tensor(matrix, dtype=DTYPE, device=device)
        expected_t = torch.tensor(expected, dtype=DTYPE, device=device)
        result = fm._matrix_log_33(matrix_t)
        torch.testing.assert_close(result, expected_t, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(
            result, fm.matrix_log_scipy(matrix_t), rtol=1e-5, atol=1e-8
        )

    def test_random_float(self) -> None:
        """matrix_log_33 matches scipy on a random matrix with a real logarithm."""
        torch.manual_seed(1234)
        M = torch.linalg.matrix_exp(torch.randn(3, 3, dtype=DTYPE, device=device))
        M_logm = fm.matrix_log_33(M)
        scipy_logm = scipy.linalg.logm(M.detach().cpu().numpy())
        torch.testing.assert_close(
            M_logm, torch.tensor(scipy_logm, dtype=DTYPE, device=device)
        )

    @pytest.mark.parametrize(
        "matrix",
        [
            [[-1.0, 0, 0], [0, 2, 0], [0, 0, 3]],  # real eigenvalues
            [[0.0, -1, 0], [1, 0, 0], [0, 0, -2]],  # eigenvalues +-i and -2
        ],
    )
    @pytest.mark.filterwarnings("ignore:logm result may be inaccurate:RuntimeWarning")
    def test_no_real_logarithm_raises(self, matrix: list[list[float]]) -> None:
        """Matrices with a negative real eigenvalue have no real principal logarithm."""
        M = torch.tensor(matrix, dtype=DTYPE, device=device)
        with pytest.raises(ValueError, match="system 1: principal matrix logarithm"):
            fm.matrix_log_33(torch.stack([torch.eye(3, dtype=DTYPE, device=device), M]))
        # scipy leaves ~1e-5 imaginary round-off for this float32 rotation by 3.1 rad
        generator = torch.zeros(3, 3, dtype=torch.float64, device=device)
        generator[0, 1], generator[1, 0] = -3.1, 3.1
        rotation = torch.linalg.matrix_exp(generator).float()
        log_rotation = fm.matrix_log_scipy(rotation)
        torch.testing.assert_close(log_rotation, generator.float(), atol=1e-4, rtol=0)

    @pytest.mark.parametrize(
        "matrix",
        [
            [[1, 1, 1e-6], [0, 1, 1], [0, 0, 1]],
            [[1.1, 0.125, 0], [0, 1.100007, 0.125], [0, 0, 1.100014]],
        ],
    )
    def test_nearly_degenerate(self, matrix: list[list[float]]) -> None:
        """Repeated and closely spaced eigenvalues in a sheared cell match scipy."""
        mat = torch.tensor(matrix, dtype=torch.float64, device=device)
        ref = scipy.linalg.logm(mat.cpu().numpy())
        result = fm._matrix_log_33(mat)
        assert_allclose(result.cpu().numpy(), ref, rtol=0, atol=1e-13)
        batch = torch.stack([mat, 2 * torch.eye(3, dtype=mat.dtype, device=device)])
        torch.testing.assert_close(
            fm._matrix_log_33(batch)[0], result, rtol=0, atol=1e-13
        )

    def test_small_deformations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A stretch and a scaled rotation at the cutoff match SciPy without fallback."""

        def unexpected_scipy(_matrix: torch.Tensor) -> None:
            pytest.fail("Small deformations should not fall back to SciPy")

        monkeypatch.setattr(fm, "matrix_log_scipy", unexpected_scipy)
        mats = torch.tensor(
            [
                [[0.75, 0, 0], [0, 1, 0], [0, 0, 1.25]],
                [[1, -0.25, 0], [0.25, 1, 0], [0, 0, 1]],
            ],
            dtype=torch.float64,
            device=device,
        )
        ref = np.stack([scipy.linalg.logm(mat) for mat in mats.cpu().numpy()])
        assert_allclose(fm.matrix_log_33(mats).cpu().numpy(), ref, rtol=0, atol=1e-14)

    @pytest.mark.filterwarnings("ignore:logm result may be inaccurate")  # scipy ref
    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
    @pytest.mark.parametrize("rel_gap", [0.0, 1e-12, 1e-8, 1e-6, 1e-5])
    def test_repeated_eigenvalues_symmetric(self, rel_gap: float, scale: float) -> None:
        """Symmetric matrices with a (near-)repeated eigenvalue match scipy logm."""
        gen = torch.Generator().manual_seed(0)
        rotations, _ = torch.linalg.qr(
            torch.randn(50, 3, 3, dtype=torch.float64, generator=gen)
        )
        a_val, b_val = scale * (
            0.5 + 1.5 * torch.rand(2, 50, dtype=torch.float64, generator=gen)
        )
        eigvals = torch.stack([a_val, a_val * (1 + rel_gap), b_val], dim=1)
        mats = rotations @ torch.diag_embed(eigvals) @ rotations.mT
        log_mats = fm.matrix_log_33(mats).numpy()
        ref = np.stack([scipy.linalg.logm(mat).real for mat in mats.numpy()])
        # measured max relative error 9e-12, at gaps just past the eps**(1/3) threshold
        max_abs = np.abs(ref).max(axis=(1, 2), keepdims=True)
        assert_allclose(log_mats / max_abs, ref / max_abs, rtol=0, atol=2e-11)
        assert_allclose(
            log_mats / max_abs, log_mats.swapaxes(-1, -2) / max_abs, rtol=0, atol=2e-11
        )

    @pytest.mark.parametrize(
        "eigvals", [(1e-6, 3e-6, 1.0), (1e-6, 1e-6 * (1 + 1e-9), 1.0), (1e-3, 1.0, 1.0)]
    )
    def test_mixed_magnitude_eigenvalues(
        self, eigvals: tuple[float, float, float]
    ) -> None:
        """Eigenvalue clustering is relative to each eigenvalue, not the matrix norm."""
        gen = torch.Generator().manual_seed(1)
        rotation, _ = torch.linalg.qr(
            torch.randn(3, 3, dtype=torch.float64, generator=gen)
        )
        mat = (
            rotation @ torch.diag(torch.tensor(eigvals, dtype=torch.float64)) @ rotation.T
        )
        ref = scipy.linalg.logm(mat.numpy()).real
        # measured 4e-11 relative for (1e-6, 3e-6, 1), the closest distinct pair
        assert_allclose(
            fm.matrix_log_33(mat).numpy(), ref, rtol=0, atol=1e-10 * np.abs(ref).max()
        )

    def test_batched_positive_definite(self) -> None:
        """Batched logs of SPD matrices match scipy and round-trip through exp."""
        rng = np.random.default_rng(42)
        L = rng.standard_normal((3, 3, 3))
        M_np = L @ L.swapaxes(-1, -2) + 0.5 * np.eye(3)
        log_torch = fm.matrix_log_33(torch.tensor(M_np, dtype=torch.float64))
        for log_mat, mat in zip(log_torch, M_np, strict=True):
            assert_allclose(log_mat.numpy(), scipy.linalg.logm(mat).real, atol=1e-12)
            assert_allclose(torch.matrix_exp(log_mat).numpy(), mat, atol=1e-10)


class TestFrechetCellFilterIntegration:
    """Integration tests for the Frechet cell filter pipeline."""

    def test_frechet_derivatives_vs_scipy(self) -> None:
        """Frechet derivatives of small deformations in all 9 directions match scipy."""
        n_systems = 2
        torch.manual_seed(42)
        deform_log = torch.randn(n_systems, 3, 3, dtype=torch.float64) * 0.01
        directions = torch.eye(9, dtype=torch.float64).reshape(9, 3, 3)
        A_batch = deform_log.unsqueeze(1).expand(n_systems, 9, 3, 3).reshape(-1, 3, 3)
        E_batch = directions.unsqueeze(0).expand(n_systems, 9, 3, 3).reshape(-1, 3, 3)
        _, frechet_torch = fm.expm_frechet(A_batch, E_batch)
        frechet_torch = frechet_torch.reshape(n_systems, 9, 3, 3)
        for sys_idx in range(n_systems):
            for dir_idx in range(9):
                A_np = deform_log[sys_idx].numpy()
                E_np = directions[dir_idx].numpy()
                _, frechet_scipy = scipy.linalg.expm_frechet(A_np, E_np)
                assert_allclose(
                    frechet_torch[sys_idx, dir_idx].numpy(), frechet_scipy, atol=1e-12
                )
