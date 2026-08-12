"""
Linear algebra, stdlib only.

Two routines are needed to close the gaps in the estimator library: a symmetric
eigendecomposition (for PCA and for checking covariance validity) and a
multivariate least-squares solve (for factor loadings). Both are implemented
directly rather than delegated, for the same reason the rest of this project is
dependency-free -- the guarantee should not rest on a library's version-dependent
behaviour, and a hand-rolled numerical kernel that we test against closed-form
answers is more auditable than an opaque one we do not.

That said, this is a real trusted component and it is treated as one. Both
routines below are verified in tests/test_fin_factors.py against matrices with
analytically known spectra and against regression problems with exact solutions.

Reference for the Jacobi rotation: the angle is chosen as
theta = 0.5*atan2(2*a_pq, a_qq - a_pp), which follows from setting the (p,q) entry
of J^T A J to zero. The method converges quadratically and works for every real
symmetric matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Matrix = list[list[float]]
Vector = list[float]


class SingularMatrixError(ValueError):
    """Raised when a system has no unique solution -- surfaced, never silently patched."""


# ---------------------------------------------------------------------------
# Basic operations
# ---------------------------------------------------------------------------


def transpose(A: Sequence[Sequence[float]]) -> Matrix:
    return [list(col) for col in zip(*A)] if A else []


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> Matrix:
    if not A or not B:
        return []
    n, k, m = len(A), len(B), len(B[0])
    if len(A[0]) != k:
        raise ValueError(f"shape mismatch: ({n},{len(A[0])}) x ({k},{m})")
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def matvec(A: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def is_symmetric(A: Sequence[Sequence[float]], tol: float = 1e-9) -> bool:
    n = len(A)
    return all(
        abs(A[i][j] - A[j][i]) <= tol * max(1.0, abs(A[i][j]))
        for i in range(n)
        for j in range(i + 1, n)
    )


def frobenius_offdiag(A: Sequence[Sequence[float]]) -> float:
    n = len(A)
    return math.sqrt(sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j))


# ---------------------------------------------------------------------------
# Symmetric eigendecomposition -- cyclic Jacobi
# ---------------------------------------------------------------------------


def jacobi_eigen(
    A: Sequence[Sequence[float]], *, tol: float = 1e-12, max_sweeps: int = 100
) -> tuple[Vector, Matrix]:
    """
    Eigenvalues and eigenvectors of a real symmetric matrix.

    Returns (eigenvalues, eigenvectors) sorted in DESCENDING eigenvalue order, with
    eigenvectors as COLUMNS of the returned matrix: V[i][j] is component i of
    eigenvector j. Descending order is chosen because PCA wants the leading
    component first, and fixing the convention here prevents every caller from
    re-sorting differently.

    Each sweep annihilates every off-diagonal entry once. Convergence is quadratic
    and, for matrices of the sizes portfolios produce, complete within a handful of
    sweeps.

    Sign convention: eigenvector signs are arbitrary (v and -v are both valid), so
    each column is normalized to have a non-negative first non-zero component. Without
    this, results are unstable across platforms and the tests would be untestable.
    """
    n = len(A)
    if n == 0:
        return [], []
    if not is_symmetric(A):
        raise ValueError(
            "jacobi_eigen requires a symmetric matrix; asymmetry usually means the "
            "covariance was built incorrectly rather than that a general eigensolver "
            "is needed"
        )

    a: Matrix = [list(row) for row in A]
    V: Matrix = identity(n)

    for _sweep in range(max_sweeps):
        off = frobenius_offdiag(a)
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = 0.5 * math.atan2(2.0 * apq, a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)

                # A <- J^T A J, applied in place to rows/columns p and q only.
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                # V <- V J
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq

    eigenvalues = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: eigenvalues[i], reverse=True)
    vals = [eigenvalues[i] for i in order]
    vecs: Matrix = [[V[i][order[j]] for j in range(n)] for i in range(n)]

    # Canonical sign per column.
    for j in range(n):
        for i in range(n):
            if abs(vecs[i][j]) > 1e-12:
                if vecs[i][j] < 0:
                    for k in range(n):
                        vecs[k][j] = -vecs[k][j]
                break
    return vals, vecs


def eigenvalues_only(A: Sequence[Sequence[float]]) -> Vector:
    return jacobi_eigen(A)[0]


def condition_number(A: Sequence[Sequence[float]]) -> float:
    """
    True spectral condition number lambda_max / lambda_min.

    This replaces the diagonal-ratio proxy used in fin/tensor.py. It matters because
    a minimum-variance optimizer loads onto the SMALLEST eigenvalue -- the direction
    the sample estimates worst -- so the condition number is a direct measure of how
    unstable the resulting weights will be.
    """
    vals = eigenvalues_only(A)
    if not vals:
        return 0.0
    lo = min(abs(v) for v in vals)
    hi = max(abs(v) for v in vals)
    return hi / lo if lo > 1e-300 else math.inf


def is_positive_definite(A: Sequence[Sequence[float]], tol: float = 1e-12) -> bool:
    return all(v > tol for v in eigenvalues_only(A))


def is_positive_semidefinite(A: Sequence[Sequence[float]], tol: float = 1e-10) -> bool:
    return all(v > -tol for v in eigenvalues_only(A))


def nearest_psd(A: Sequence[Sequence[float]], tol: float = 0.0) -> Matrix:
    """
    Project a symmetric matrix onto the PSD cone by clipping negative eigenvalues
    to zero and reassembling V diag(lambda+) V'.

    Needed because shrunk, blended, or manually-overridden correlation matrices
    routinely come back slightly indefinite, and an indefinite Sigma makes
    w'Sigma w negative for some w -- a "negative variance", which breaks the
    optimizer in ways that are hard to diagnose from the output.
    """
    vals, vecs = jacobi_eigen(A)
    n = len(vals)
    clipped = [max(v, tol) for v in vals]
    out: Matrix = [[0.0] * n for _ in range(n)]
    for k in range(n):
        if clipped[k] == 0.0:
            continue
        for i in range(n):
            for j in range(n):
                out[i][j] += clipped[k] * vecs[i][k] * vecs[j][k]
    for i in range(n):
        for j in range(i + 1, n):
            m = 0.5 * (out[i][j] + out[j][i])
            out[i][j] = out[j][i] = m
    return out


# ---------------------------------------------------------------------------
# Linear solve and least squares
# ---------------------------------------------------------------------------


def solve(A: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Gaussian elimination with partial pivoting."""
    n = len(A)
    M: Matrix = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            raise SingularMatrixError(
                f"matrix is singular at column {col}; for a factor regression this "
                f"usually means two factors are collinear"
            )
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (M[i][n] - s) / M[i][i]
    return x


@dataclass(frozen=True)
class OLSResult:
    """
    Regression output as a typed object rather than a dict.

    The dict version type-checked as `dict[str, object]`, which meant every caller
    had to cast on the way out and mypy could not verify that `coefficients` was a
    list of floats rather than, say, the residual variance. Callers were papering
    over that with `# type: ignore`, which is exactly the pattern that hides a real
    mismatch until runtime.
    """

    intercept: float
    coefficients: list[float]
    std_errors: list[float]
    intercept_se: float
    fitted: list[float]
    residuals: list[float]
    r_squared: float
    adj_r_squared: float
    residual_variance: float
    n_obs: int
    n_params: int


def ols(
    X: Sequence[Sequence[float]], y: Sequence[float], *, add_intercept: bool = True
) -> OLSResult:
    """
    Multivariate least squares via the normal equations (X'X)b = X'y.

    Returns coefficients, intercept, fitted values, residuals, R^2, adjusted R^2,
    residual variance and coefficient standard errors.

    A note on method: the normal equations square the condition number of X, so for
    badly collinear designs a QR or SVD approach is numerically preferable. For
    factor regressions -- typically 3 to 10 roughly orthogonal factors -- this is
    not the binding constraint, and a collinear design raises SingularMatrixError
    rather than returning a quietly meaningless answer. That trade is stated rather
    than hidden.
    """
    T = len(y)
    if T == 0:
        raise ValueError("no observations")
    design: Matrix = [
        ([1.0] if add_intercept else []) + list(X[t]) for t in range(T)
    ]
    p = len(design[0])
    if T <= p:
        raise ValueError(
            f"{T} observations for {p} parameters: the regression is not identified"
        )

    XtX = matmul(transpose(design), design)
    Xty = matvec(transpose(design), list(y))
    beta = solve(XtX, Xty)

    fitted = [sum(design[t][j] * beta[j] for j in range(p)) for t in range(T)]
    resid = [y[t] - fitted[t] for t in range(T)]

    ybar = sum(y) / T
    ss_tot = sum((v - ybar) ** 2 for v in y)
    ss_res = sum(v * v for v in resid)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    dof = T - p
    adj_r2 = 1.0 - (1.0 - r2) * (T - 1) / dof if dof > 0 else 0.0
    sigma2 = ss_res / dof if dof > 0 else 0.0

    # Coefficient standard errors: sqrt(sigma^2 * diag((X'X)^-1)).
    se: Vector = []
    try:
        for j in range(p):
            e = [1.0 if i == j else 0.0 for i in range(p)]
            col = solve(XtX, e)
            se.append(math.sqrt(max(sigma2 * col[j], 0.0)))
    except SingularMatrixError:
        se = [math.nan] * p

    return OLSResult(
        intercept=beta[0] if add_intercept else 0.0,
        coefficients=beta[1:] if add_intercept else beta,
        std_errors=se[1:] if add_intercept else se,
        intercept_se=se[0] if add_intercept else 0.0,
        fitted=fitted,
        residuals=resid,
        r_squared=r2,
        adj_r_squared=adj_r2,
        residual_variance=sigma2,
        n_obs=T,
        n_params=p,
    )
