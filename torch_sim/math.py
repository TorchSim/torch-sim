"""Mathematical operations and utilities. Adapted from https://github.com/abhijeetgangan/torch_matfunc."""

from typing import Final

import torch

from torch_sim._duecredit import dcite


def matrix_exp(matrices: torch.Tensor) -> torch.Tensor:
    """Matrix exponential of a batch of matrices, shape (n, d, d).

    ``torch.matrix_exp`` evaluates a single matrix on a separate code path that is far
    less accurate than its batched one: float64 3x3 matrices with a 1-norm of 0.01 to
    0.2 come out with relative errors up to 7e-11 (torch 2.13), against 7e-16 when the
    same matrix sits in a batch. A lone matrix is therefore evaluated as a batch of
    two, so that a system gets the same result alone and in a batch.

    An infinite 1-norm can hang ``torch.matrix_exp`` even when every entry is finite.
    Replace only matrices with non-finite norms by NaN.
    """
    norm = matrices.abs().sum(dim=-2).amax(dim=-1)
    matrices = torch.where(norm.isfinite()[:, None, None], matrices, torch.nan)
    if matrices.shape[0] == 1:
        return torch.matrix_exp(matrices.expand(2, -1, -1))[:1]
    return torch.matrix_exp(matrices)


def expm_frechet(
    A: torch.Tensor,
    E: torch.Tensor,
    method: str = "SPS",
    *,
    check_finite: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frechet derivative of the matrix exponential of A in the direction E.

    SPS accepts a single 3x3 matrix or a batch of them. BE requires a batch
    of square matrices, including a leading dimension of 1 for a single matrix.

    Method notes:
        - ``SPS`` uses scaling-Pade-squaring for the matrix exponential and its
          Frechet derivative. See :func:`expm_frechet_sps`.
        - ``BE`` uses the block matrix identity
          exp([[A, E], [0, A]]) = [[exp(A), L_exp(A, E)], [0, exp(A)]].
          See :func:`expm_frechet_block_enlarge`.

    Args:
        A: Input of shape (3, 3) or (B, 3, 3) for SPS, (B, N, N) for BE.
        E: Direction of the Frechet derivative. Must have the same shape as A.
        method: Choice of algorithm, one of
            - `SPS` - Scaling-Pade-squaring (default)
            - `BE` - Block-enlarge
        check_finite: bool, optional. Whether to check that the input matrix contains
            only finite numbers. Disabling may give a performance gain, but may result
            in problems (crashes, non-termination) if the inputs do contain
            infinities or NaNs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            expm_A: Matrix exponential of A.
            expm_frechet_AE: Frechet derivative of the matrix exponential of A
                in the direction E.
    """
    if check_finite:
        if not torch.isfinite(A).all():
            raise ValueError("Matrix A contains non-finite values")
        if not torch.isfinite(E).all():
            raise ValueError("Matrix E contains non-finite values")

    if A.shape != E.shape:
        raise ValueError("expected A and E to be the same shape")

    if method == "BE":
        if A.dim() != 3 or A.shape[1] != A.shape[2]:
            raise ValueError("expected A to be (B, N, N)")
        return expm_frechet_block_enlarge(A, E)

    if method == "SPS":
        return expm_frechet_sps(A, E)
    raise ValueError(f"Unknown {method=}")


@dcite("10.1137/080716426", "Fréchet derivative of the matrix exponential")
def expm_frechet_sps(
    A: torch.Tensor, E: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaling-Pade-squaring helper for Frechet derivative of exp(A) on 3x3 matrices.

    References:
        - Awad H. Al-Mohy and Nicholas J. Higham (2009), "Computing the Fréchet
        Derivative of the Matrix Exponential, with an Application to Condition
        Number Estimation", SIAM J. Matrix Anal. Appl. 30(4):1639-1657.
        https://doi.org/10.1137/080716426
    """
    unbatched = A.dim() == 2
    if unbatched:
        A, E = A.unsqueeze(0), E.unsqueeze(0)
    if A.dim() != 3 or A.shape[1:] != (3, 3):
        raise ValueError("expected A, E to be (3, 3) or (B, 3, 3) with same shape")

    batch_size = A.shape[0]
    device, dtype = A.device, A.dtype
    ident = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, 3, 3)

    A_norm_1 = torch.norm(A, p=1, dim=(-2, -1))
    scale_val = torch.log2(
        torch.clamp(A_norm_1.max() / ell_table_61[13], min=1.0, max=2.0**64)
    )
    s = max(0, min(int(torch.ceil(scale_val).item()), 64))
    A = A * 2.0**-s
    E = E * 2.0**-s

    A2 = torch.matmul(A, A)
    M2 = torch.matmul(A, E) + torch.matmul(E, A)
    A4 = torch.matmul(A2, A2)
    M4 = torch.matmul(A2, M2) + torch.matmul(M2, A2)
    A6 = torch.matmul(A2, A4)
    M6 = torch.matmul(A4, M2) + torch.matmul(M4, A2)

    b = (
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    )
    W1 = b[13] * A6 + b[11] * A4 + b[9] * A2
    W2 = b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * ident
    Z1 = b[12] * A6 + b[10] * A4 + b[8] * A2
    Z2 = b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * ident
    W = torch.matmul(A6, W1) + W2
    U = torch.matmul(A, W)
    V = torch.matmul(A6, Z1) + Z2

    Lw1 = b[13] * M6 + b[11] * M4 + b[9] * M2
    Lw2 = b[7] * M6 + b[5] * M4 + b[3] * M2
    Lz1 = b[12] * M6 + b[10] * M4 + b[8] * M2
    Lz2 = b[6] * M6 + b[4] * M4 + b[2] * M2
    Lw = torch.matmul(A6, Lw1) + torch.matmul(M6, W1) + Lw2
    Lu = torch.matmul(A, Lw) + torch.matmul(E, W)
    Lv = torch.matmul(A6, Lz1) + torch.matmul(M6, Z1) + Lz2

    R = torch.linalg.solve(-U + V, U + V)
    L = torch.linalg.solve(-U + V, Lu + Lv + torch.matmul(Lu - Lv, R))

    for _ in range(s):
        L = torch.matmul(R, L) + torch.matmul(L, R)
        R = torch.matmul(R, R)

    if unbatched:
        return R.squeeze(0), L.squeeze(0)
    return R, L


@dcite("10.1137/1.9780898717778", "Functions of matrices")
def expm_frechet_block_enlarge(
    A: torch.Tensor, E: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-enlarge helper for Frechet derivative via matrix exponential.

    Builds M = [[A, E], [0, A]], computes exp(M), and extracts:
    - exp(A) from the top-left block
    - L_exp(A, E) from the top-right block

    Reference:
        Nicholas J. Higham (2008), "Functions of Matrices: Theory and
        Computation", SIAM. (Frechet derivative block-matrix identity.)

    Args:
        A: (B, N, N) Batch of input matrices.
        E: (B, N, N) Batch of direction matrices. Must have same shape as A.

    Returns:
        expm_A: Matrix exponential of A
        expm_frechet_AE: torch.Tensor
            Frechet derivative of the matrix exponential of A in the direction E
    """
    batch, n, _ = A.shape
    # Create block matrix M = [[A, E], [0, A]] of shape (B, 2N, 2N)
    M = torch.zeros((batch, 2 * n, 2 * n), dtype=A.dtype, device=A.device)
    M[:, :n, :n] = A
    M[:, :n, n:] = E
    M[:, n:, n:] = A

    # Use matrix exponential (supports batched input)
    expm_M = matrix_exp(M)
    return expm_M[:, :n, :n], expm_M[:, :n, n:]


# Maximal values ell_m of ||2**-s A|| such that the backward error bound
# does not exceed 2**-53.
ell_table_61: Final = (
    None,
    # 1
    2.11e-8,
    3.56e-4,
    1.08e-2,
    6.49e-2,
    2.00e-1,
    4.37e-1,
    7.83e-1,
    1.23e0,
    1.78e0,
    2.42e0,
    # 11
    3.13e0,
    3.90e0,
    4.74e0,
    5.63e0,
    6.56e0,
    7.52e0,
    8.53e0,
    9.56e0,
    1.06e1,
    1.17e1,
)


def _matrix_log_case1c(
    T: torch.Tensor, lambda_val: torch.Tensor, num_tol: float = 1e-16
) -> torch.Tensor:
    """Compute log(T) when q(T) = (T - λI)³.

    This holds whenever all three eigenvalues coincide, whether T is a Jordan block
    of size 3 or diagonalizable. T has shape (n, 3, 3), lambda_val (n, 1, 1).

    Args:
        T: The matrix whose logarithm is to be computed
        lambda_val: The eigenvalue of T
        num_tol: Numerical tolerance for stability checks, default=1e-16

    Returns:
        The logarithm of T
    """
    identity = torch.eye(3, dtype=T.dtype, device=T.device)
    T_minus_lambdaI = T - lambda_val * identity
    T_minus_lambdaI_squared = torch.bmm(T_minus_lambdaI, T_minus_lambdaI)
    lambda_squared = lambda_val * lambda_val
    term1 = torch.log(lambda_val) * identity
    term2 = T_minus_lambdaI / torch.clamp(lambda_val.abs(), min=num_tol)
    term3 = T_minus_lambdaI_squared / torch.clamp(2 * lambda_squared, min=num_tol)
    return term1 + term2 - term3


def _matrix_log_case2b(
    T: torch.Tensor, lambda_val: torch.Tensor, mu: torch.Tensor, num_tol: float = 1e-16
) -> torch.Tensor:
    """Compute log(T) when q(T) = (T - μI)(T - λI)² with λ≠μ.

    This is the case with one eigenvalue of multiplicity 2 and one distinct.
    T has shape (n, 3, 3), lambda_val and mu (n, 1, 1).

    Formula: log T = log μ((T - λI)²/(λ - μ)²) -
             log λ((T - μI)(T - (2λ - μ)I)/(λ - μ)²) +
             ((T - λI)(T - μI)/(λ(λ - μ)))

    Args:
        T: The matrix whose logarithm is to be computed
        lambda_val: The repeated eigenvalue of T
        mu: The non-repeated eigenvalue of T
        num_tol: Numerical tolerance for stability checks, default=1e-16

    Returns:
        The logarithm of T

    Raises:
        ValueError: If λ and μ are too close or λ≈0
    """
    identity = torch.eye(3, dtype=T.dtype, device=T.device)
    lambda_minus_mu = lambda_val - mu
    if (torch.abs(lambda_minus_mu) < num_tol).any():
        raise ValueError("λ and μ are too close, computation may be unstable")
    if (torch.abs(lambda_val) < num_tol).any():
        raise ValueError("λ is too close to zero, computation may be unstable")
    lambda_minus_mu_squared = lambda_minus_mu * lambda_minus_mu
    T_minus_lambdaI = T - lambda_val * identity
    T_minus_muI = T - mu * identity
    T_minus_lambdaI_squared = torch.bmm(T_minus_lambdaI, T_minus_lambdaI)
    T_minus_2lambda_plus_muI = T - (2 * lambda_val - mu) * identity
    term2_mat = torch.bmm(T_minus_muI, T_minus_2lambda_plus_muI)
    term1 = torch.log(mu) * (T_minus_lambdaI_squared / lambda_minus_mu_squared)
    term2 = -torch.log(lambda_val) * (term2_mat / lambda_minus_mu_squared)
    term3_mat = torch.bmm(T_minus_lambdaI, T_minus_muI)
    term3 = term3_mat / (lambda_val * lambda_minus_mu)
    return term1 + term2 + term3


def _matrix_log_case3(
    T: torch.Tensor,
    lambda_val: torch.Tensor,
    mu: torch.Tensor,
    nu: torch.Tensor,
    num_tol: float = 1e-16,
) -> torch.Tensor:
    """Compute log(T) when q(T) = (T - λI)(T - μI)(T - νI) with λ≠μ≠ν≠λ.

    This is the case with three distinct eigenvalues.
    T has shape (n, 3, 3), lambda_val, mu and nu (n, 1, 1).

    Formula: log T = log λ((T - μI)(T - νI)/((λ - μ)(λ - ν)))
                    + log μ((T - λI)(T - νI)/((μ - λ)(μ - ν)))
                    + log ν((T - λI)(T - μI)/((ν - λ)(ν - μ)))

    Args:
        T: The matrix whose logarithm is to be computed
        lambda_val: First eigenvalue of T
        mu: Second eigenvalue of T
        nu: Third eigenvalue of T
        num_tol: Numerical tolerance for stability checks, default=1e-16

    Returns:
        The logarithm of T

    Raises:
        ValueError: If eigenvalues are too close
    """
    identity = torch.eye(3, dtype=T.dtype, device=T.device)
    min_diff = torch.minimum(
        torch.minimum(
            torch.abs(lambda_val - mu),
            torch.abs(lambda_val - nu),
        ),
        torch.abs(mu - nu),
    )
    if (min_diff < num_tol).any():
        raise ValueError("Eigenvalues are too close, computation may be unstable")
    T_minus_lambdaI = T - lambda_val * identity
    T_minus_muI = T - mu * identity
    T_minus_nuI = T - nu * identity
    lambda_term_num = torch.bmm(T_minus_muI, T_minus_nuI)
    lambda_term = torch.log(lambda_val) * (
        lambda_term_num / ((lambda_val - mu) * (lambda_val - nu))
    )
    mu_term_num = torch.bmm(T_minus_lambdaI, T_minus_nuI)
    mu_term = torch.log(mu) * (mu_term_num / ((mu - lambda_val) * (mu - nu)))
    nu_term_num = torch.bmm(T_minus_lambdaI, T_minus_muI)
    nu_term = torch.log(nu) * (nu_term_num / ((nu - lambda_val) * (nu - mu)))
    return lambda_term + mu_term + nu_term


def _process_matrix_log_case(
    n_distinct: int,
    T_sub: torch.Tensor,
    sorted_sub: torch.Tensor,
    num_tol: float,
) -> torch.Tensor:
    """Compute the matrix logs of systems with the same number of distinct eigenvalues.

    Repeated eigenvalues use the confluent formulas (1c, 2b), which also hold when
    T is diagonalizable.

    Args:
        n_distinct: Number of distinct eigenvalues (1-3), or 0 for the scipy fallback
        T_sub: Matrices of shape (n, 3, 3)
        sorted_sub: Sorted eigenvalues of shape (n, 3), exactly equal within a cluster
        num_tol: Numerical tolerance

    Returns:
        Computed matrix logarithms for the subset
    """
    eig = sorted_sub.unsqueeze(-1).to(T_sub.dtype)  # (n, 3, 1)
    if n_distinct == 0:  # scipy fallback, e.g. for complex eigenvalues
        return torch.stack(
            [matrix_log_scipy(mat.cpu()).to(T_sub.device) for mat in T_sub]
        )
    if n_distinct == 1:
        return _matrix_log_case1c(T_sub, eig[:, 0:1], num_tol)
    if n_distinct == 2:
        low_repeated = eig[:, 1:2] == eig[:, 0:1]
        lam_rep = torch.where(low_repeated, eig[:, 0:1], eig[:, 2:3])
        mu_val = torch.where(low_repeated, eig[:, 2:3], eig[:, 0:1])
        return _matrix_log_case2b(T_sub, lam_rep, mu_val, num_tol)
    return _matrix_log_case3(T_sub, eig[:, 0:1], eig[:, 1:2], eig[:, 2:3], num_tol)


@dcite("10.1137/1.9780898717778", "Functions of matrices")
def _log_near_identity(delta: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    """Gregory series for log(I + delta) when ||delta||_inf <= 1/4.

    Reference:
        Higham (2008), Functions of Matrices, Section 11.3, Eq. (11.16)
    """
    # X = (T + I)^-1 (T - I) has norm at most 1/7, so the tail after X^17 is < 1e-17
    x = torch.linalg.solve_ex(2 * eye + delta, delta).result
    x2 = x @ x
    series = term = x
    for power in range(3, 18, 2):
        term = term @ x2
        series = series + term / power
    return 2 * series


@dcite("10.1007/s10659-008-9169-x", "Logarithm of a tensor")
def _log_by_eigenvalues(T: torch.Tensor) -> torch.Tensor:
    """Compute the logarithm of a batch of 3x3 matrices using their eigenvalues."""
    num_tol = 1e-16 if T.dtype == torch.float64 else 1e-8
    eigenvalues = torch.linalg.eigvals(T)

    # Check for complex eigenvalues - require scipy fallback
    imag_magnitude = torch.abs(torch.imag(eigenvalues))
    has_complex_eig = (imag_magnitude > num_tol).any(dim=1)
    eigenvalues_real = torch.real(eigenvalues)

    # Sort eigenvalues once for all systems
    sorted_eig, _ = torch.sort(eigenvalues_real, dim=1)
    # Eigenvalues closer than a relative tolerance count as repeated and are replaced
    # by their cluster mean, so the confluent formulas apply. The distinct-eigenvalue
    # formulas divide by eigenvalue gaps, losing ~eps/gap, while treating a cluster
    # as repeated costs ~gap**2. eps**(1/3) balances the two.
    rel_tol = torch.finfo(T.dtype).eps ** (1 / 3)
    pair_scale = torch.maximum(sorted_eig[:, 1:].abs(), sorted_eig[:, :-1].abs())
    repeated = sorted_eig.diff(dim=1) <= rel_tol * pair_scale
    cluster = torch.cat([torch.zeros_like(repeated[:, :1]), ~repeated], dim=1).cumsum(1)
    same_cluster = (cluster.unsqueeze(-1) == cluster.unsqueeze(-2)).to(T.dtype)
    sorted_eig = (same_cluster @ sorted_eig.unsqueeze(-1)).squeeze(-1)
    sorted_eig = sorted_eig / same_cluster.sum(dim=-1)
    n_unique = 1 + (~repeated).sum(dim=1)
    # non-positive real eigenvalues have no real logarithm: let scipy raise on them
    positive = (eigenvalues_real > 0).all(dim=1)
    valid = ~has_complex_eig & torch.isfinite(eigenvalues_real).all(dim=1) & positive

    # Number of distinct eigenvalues per system, 0 for the scipy fallback
    case_indices = torch.where(valid, n_unique, 0)
    out = torch.zeros_like(T)
    for n_distinct in case_indices.unique().tolist():
        idx_t = (case_indices == n_distinct).nonzero(as_tuple=True)[0]
        out[idx_t] = _process_matrix_log_case(
            n_distinct, T[idx_t], sorted_eig[idx_t], num_tol
        )

    return out


def _matrix_log_33(T: torch.Tensor) -> torch.Tensor:
    """Compute log(T) per matrix, even when a batch mixes small and large strains."""
    unbatched = T.dim() == 2
    if unbatched:
        T = T.unsqueeze(0)
    if T.dim() != 3 or T.shape[1:] != (3, 3):
        raise ValueError("Input must have shape (3, 3) or (n_systems, 3, 3)")

    eye = torch.eye(3, dtype=T.dtype, device=T.device)
    delta = T - eye
    near = (delta.abs().sum(dim=-1) <= 0.25).all(dim=-1)
    if near.all():
        out = _log_near_identity(delta, eye)
    elif not near.any():
        out = _log_by_eigenvalues(T)
    else:
        out = torch.empty_like(T)
        out[near] = _log_near_identity(delta[near], eye)
        out[~near] = _log_by_eigenvalues(T[~near])
    return out.squeeze(0) if unbatched else out


def matrix_log_scipy(matrix: torch.Tensor) -> torch.Tensor:
    """Compute the matrix logarithm of a square matrix using scipy.linalg.logm.

    This function handles tensors on CPU or GPU and preserves gradients.

    Args:
        matrix: A square matrix tensor

    Returns:
        torch.Tensor: The matrix logarithm of the input matrix

    Raises:
        ValueError: If the principal logarithm is not real, e.g. for a negative real
            eigenvalue. A real non-principal logarithm (as for ``diag(-1, -1, 2)``) is
            not searched for.
    """
    import scipy.linalg

    result = torch.from_numpy(scipy.linalg.logm(matrix.detach().cpu().numpy()))
    if result.is_complex():
        # round-off leaves imaginary parts near sqrt(eps), while a negative real
        # eigenvalue puts O(pi) into them
        imag_max = result.imag.abs().max().item()
        tol = torch.finfo(matrix.dtype).eps ** 0.5
        if imag_max > tol * max(1.0, result.real.abs().max().item()):
            raise ValueError(f"principal matrix logarithm is not real ({imag_max=:.3g})")
        result = result.real
    # scipy cuts the autograd graph, but the output requires grad like the input
    return result.to(matrix).requires_grad_(matrix.requires_grad)


def matrix_log_33(
    matrix: torch.Tensor,
    sim_dtype: torch.dtype = torch.float64,
    *,
    fallback_warning: bool = False,
) -> torch.Tensor:
    """Compute the matrix logarithm of a square 3x3 matrix.

    Also supports batched input of shape (n_systems, 3, 3).

    Args:
        matrix: A square 3x3 matrix tensor, or batch of shape (n_systems, 3, 3)
        sim_dtype: Simulation dtype, default=torch.float64
        fallback_warning: Whether to print a warning when falling back to scipy,
            default=False

    Returns:
        The matrix logarithm of the input matrix

    For matrices close to the identity, use a truncated Gregory series. For other
    matrices, use the eigenvalue formulas with a SciPy fallback. Non-finite matrices
    give NaN without affecting others in the batch.
    """
    matrix = matrix.to(torch.float64)  # double precision for stability
    finite = matrix.isfinite().all(dim=-1).all(dim=-1)[..., None, None]
    if not finite.all():
        eye = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
        log = matrix_log_33(
            torch.where(finite, matrix, eye),
            sim_dtype,
            fallback_warning=fallback_warning,
        )
        return torch.where(finite, log, torch.nan)
    try:
        return _matrix_log_33(matrix).to(sim_dtype)
    except (ValueError, RuntimeError) as exc:
        if fallback_warning:
            print(f"_matrix_log_33 failed with {exc}, falling back to scipy")  # noqa: T201
        if matrix.dim() == 3:
            out = torch.zeros_like(matrix, dtype=sim_dtype)
            for i in range(matrix.shape[0]):
                try:
                    out[i] = matrix_log_scipy(matrix[i].cpu()).to(matrix.device)
                except ValueError as err:
                    raise ValueError(f"system {i}: {err}") from err
            return out
        return matrix_log_scipy(matrix).to(sim_dtype)


def batched_vdot(
    x: torch.Tensor,
    y: torch.Tensor,
    system_idx: torch.Tensor,
    *,
    n_systems: int | None = None,
) -> torch.Tensor:
    """Computes batched vdot (sum of element-wise product) for groups of vectors.

    Args:
        x: Tensor of shape [N_total_entities, D] (e.g., forces, velocities).
        y: Tensor of shape [N_total_entities, D].
        system_idx: System index of each entity, shape [N_total_entities].
        n_systems: Known output size. When provided, system_idx are assumed to
            lie in [0, n_systems), avoiding scalar validation and size inference
            that synchronize CUDA tensors with the CPU.

    Returns:
        Tensor: shape [n_systems] where each element is the sum(x_i * y_i)
    for entities belonging to that batch,
        summed over all components D and all entities in the batch.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or system_idx.ndim != 1
        or x.shape != y.shape
        or x.shape[0] != system_idx.shape[0]
    ):
        raise ValueError(f"Invalid input shapes: {x.shape=}, {system_idx.shape=}")

    if n_systems is None:
        if system_idx.min() < 0:
            raise ValueError("system_idx must be non-negative")
        n_systems = int(system_idx.max()) + 1

    return _sum_per_system((x * y).sum(dim=1), system_idx, n_systems)


def _sum_per_system(
    values: torch.Tensor, system_idx: torch.Tensor, n_systems: int
) -> torch.Tensor:
    """Sum rows of ``values`` sharing a ``system_idx`` (or group index) entry.

    Returns shape ``(n_systems, *values.shape[1:])``; empty systems sum to zero.
    """
    return values.new_zeros((n_systems, *values.shape[1:])).index_add(
        0, system_idx, values
    )
