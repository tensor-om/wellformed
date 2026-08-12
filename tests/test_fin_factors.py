"""
Verification of the linear algebra and factor-structure layers.

The eigensolver and the OLS routine are hand-rolled numerical kernels, which makes
them a real trusted component. They are therefore tested against matrices whose
spectra are known analytically and against regression problems with exact
solutions, not merely against themselves.

Analytic cases used below:
  * [[2,1],[1,2]] has eigenvalues 3 and 1 with eigenvectors (1,1)/sqrt2, (1,-1)/sqrt2
  * [[a,b],[b,a]] has eigenvalues a+b and a-b for any a, b
  * any 2x2 symmetric matrix has eigenvalues (tr +/- sqrt(tr^2 - 4det))/2
  * a rank-one matrix vv' has one non-zero eigenvalue equal to |v|^2
  * trace and determinant are preserved: sum(lambda) = tr, prod(lambda) = det
"""

from __future__ import annotations

import math

import pytest

from fin import factors as F
from fin import linalg as LA


# ---------------------------------------------------------------------------
# Eigendecomposition against analytic spectra
# ---------------------------------------------------------------------------


def test_two_by_two_known_spectrum():
    vals, vecs = LA.jacobi_eigen([[2.0, 1.0], [1.0, 2.0]])
    assert abs(vals[0] - 3.0) < 1e-12
    assert abs(vals[1] - 1.0) < 1e-12
    r = math.sqrt(0.5)
    assert abs(abs(vecs[0][0]) - r) < 1e-12 and abs(abs(vecs[1][0]) - r) < 1e-12
    assert abs(vecs[0][1] * vecs[0][0] + vecs[1][1] * vecs[1][0]) < 1e-12  # orthogonal


@pytest.mark.parametrize("a,b", [(2.0, 1.0), (5.0, 3.0), (1.0, 0.25), (10.0, -4.0)])
def test_symmetric_two_by_two_general_form(a, b):
    """[[a,b],[b,a]] has eigenvalues a+b and a-b, exactly."""
    vals, _ = LA.jacobi_eigen([[a, b], [b, a]])
    assert abs(max(vals) - max(a + b, a - b)) < 1e-12
    assert abs(min(vals) - min(a + b, a - b)) < 1e-12


def test_two_by_two_quadratic_formula():
    """Eigenvalues of any 2x2 symmetric matrix: (tr +/- sqrt(tr^2-4det))/2."""
    A = [[4.0, 1.5], [1.5, 2.0]]
    tr, det = 6.0, 4.0 * 2.0 - 1.5 * 1.5
    disc = math.sqrt(tr * tr - 4 * det)
    vals, _ = LA.jacobi_eigen(A)
    assert abs(vals[0] - (tr + disc) / 2) < 1e-12
    assert abs(vals[1] - (tr - disc) / 2) < 1e-12


def test_diagonal_matrix_returns_its_diagonal_sorted():
    vals, _ = LA.jacobi_eigen([[5.0, 0, 0], [0, 3.0, 0], [0, 0, 1.0]])
    assert vals == [5.0, 3.0, 1.0]


def test_identity_has_unit_spectrum():
    vals, _ = LA.jacobi_eigen(LA.identity(4))
    assert all(abs(v - 1.0) < 1e-12 for v in vals)


def test_rank_one_matrix_has_one_nonzero_eigenvalue():
    """vv' has eigenvalues (|v|^2, 0, ..., 0)."""
    v = [1.0, 2.0, 2.0]  # |v|^2 = 9
    A = [[v[i] * v[j] for j in range(3)] for i in range(3)]
    vals, _ = LA.jacobi_eigen(A)
    assert abs(vals[0] - 9.0) < 1e-10
    assert all(abs(x) < 1e-10 for x in vals[1:])


def test_trace_is_preserved():
    A = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
    vals, _ = LA.jacobi_eigen(A)
    assert abs(sum(vals) - (4.0 + 3.0 + 2.0)) < 1e-10


def test_determinant_is_preserved():
    A = [[4.0, 1.0], [1.0, 3.0]]
    vals, _ = LA.jacobi_eigen(A)
    assert abs(vals[0] * vals[1] - (4.0 * 3.0 - 1.0)) < 1e-10


def test_eigenvectors_are_orthonormal():
    A = [[6.0, 2.0, 1.0], [2.0, 5.0, 1.5], [1.0, 1.5, 4.0]]
    _, V = LA.jacobi_eigen(A)
    n = 3
    for j in range(n):
        norm = sum(V[i][j] ** 2 for i in range(n))
        assert abs(norm - 1.0) < 1e-10
        for k in range(j + 1, n):
            dot = sum(V[i][j] * V[i][k] for i in range(n))
            assert abs(dot) < 1e-10


def test_reconstruction_identity():
    """A = V Lambda V' must hold to machine precision."""
    A = [[6.0, 2.0, 1.0], [2.0, 5.0, 1.5], [1.0, 1.5, 4.0]]
    vals, V = LA.jacobi_eigen(A)
    n = 3
    for i in range(n):
        for j in range(n):
            recon = sum(vals[k] * V[i][k] * V[j][k] for k in range(n))
            assert abs(recon - A[i][j]) < 1e-9


def test_eigenvector_equation_holds():
    """A v = lambda v for every pair."""
    A = [[6.0, 2.0, 1.0], [2.0, 5.0, 1.5], [1.0, 1.5, 4.0]]
    vals, V = LA.jacobi_eigen(A)
    for k in range(3):
        v = [V[i][k] for i in range(3)]
        Av = LA.matvec(A, v)
        for i in range(3):
            assert abs(Av[i] - vals[k] * v[i]) < 1e-9


def test_eigenvalues_returned_in_descending_order():
    A = [[1.0, 0.3, 0.1], [0.3, 9.0, 0.2], [0.1, 0.2, 4.0]]
    vals, _ = LA.jacobi_eigen(A)
    assert vals == sorted(vals, reverse=True)


def test_asymmetric_input_is_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        LA.jacobi_eigen([[1.0, 2.0], [3.0, 4.0]])


def test_sign_convention_is_deterministic():
    A = [[2.0, 1.0], [1.0, 2.0]]
    _, V1 = LA.jacobi_eigen(A)
    _, V2 = LA.jacobi_eigen(A)
    assert V1 == V2


def test_condition_number_of_known_matrix():
    """[[2,1],[1,2]] has eigenvalues 3 and 1, so kappa = 3."""
    assert abs(LA.condition_number([[2.0, 1.0], [1.0, 2.0]]) - 3.0) < 1e-12


def test_condition_number_of_identity_is_one():
    assert abs(LA.condition_number(LA.identity(5)) - 1.0) < 1e-12


def test_positive_definite_detection():
    assert LA.is_positive_definite([[2.0, 1.0], [1.0, 2.0]])
    assert not LA.is_positive_definite([[1.0, 1.0], [1.0, 1.0]])  # singular
    assert LA.is_positive_semidefinite([[1.0, 1.0], [1.0, 1.0]])
    assert not LA.is_positive_semidefinite([[1.0, 5.0], [5.0, 1.0]])  # indefinite


def test_nearest_psd_clips_negative_eigenvalues():
    indefinite = [[1.0, 5.0], [5.0, 1.0]]  # eigenvalues 6, -4
    fixed = LA.nearest_psd(indefinite)
    assert LA.is_positive_semidefinite(fixed)
    vals, _ = LA.jacobi_eigen(fixed)
    assert abs(vals[0] - 6.0) < 1e-9 and abs(vals[1]) < 1e-9


def test_nearest_psd_leaves_psd_matrices_alone():
    A = [[4.0, 1.0], [1.0, 3.0]]
    out = LA.nearest_psd(A)
    assert all(abs(out[i][j] - A[i][j]) < 1e-9 for i in range(2) for j in range(2))


# ---------------------------------------------------------------------------
# Linear solve and OLS
# ---------------------------------------------------------------------------


def test_solve_exact_system():
    # 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
    x = LA.solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
    assert abs(x[0] - 1.0) < 1e-12 and abs(x[1] - 3.0) < 1e-12


def test_solve_raises_on_singular():
    with pytest.raises(LA.SingularMatrixError):
        LA.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_ols_recovers_exact_coefficients():
    """Noiseless y = 1 + 2*x1 + 3*x2 must be recovered to machine precision."""
    X = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0], [3.0, 2.0]]
    y = [1 + 2 * a + 3 * b for a, b in X]
    fit = LA.ols(X, y)
    assert abs(fit.intercept - 1.0) < 1e-10
    assert abs(fit.coefficients[0] - 2.0) < 1e-10
    assert abs(fit.coefficients[1] - 3.0) < 1e-10
    assert abs(fit.r_squared - 1.0) < 1e-12
    assert all(abs(r) < 1e-10 for r in fit.residuals)


def test_ols_simple_regression_matches_covariance_formula():
    """Univariate slope must equal cov(x,y)/var(x)."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]
    fit = LA.ols([[v] for v in x], y)
    xbar, ybar = sum(x) / 6, sum(y) / 6
    slope = sum((x[i] - xbar) * (y[i] - ybar) for i in range(6)) / sum(
        (v - xbar) ** 2 for v in x
    )
    assert abs(fit.coefficients[0] - slope) < 1e-10
    assert abs(fit.intercept - (ybar - slope * xbar)) < 1e-10


def test_ols_residuals_are_orthogonal_to_regressors():
    """The defining property of a least-squares fit: X'e = 0."""
    X = [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 7.0], [6.0, 5.0]]
    y = [3.1, 2.9, 7.2, 6.8, 12.1, 10.5]
    fit = LA.ols(X, y)
    e = fit.residuals
    assert abs(sum(e)) < 1e-9  # orthogonal to the intercept
    for j in range(2):
        assert abs(sum(X[t][j] * e[t] for t in range(6))) < 1e-9


def test_ols_r_squared_bounds():
    X = [[float(t)] for t in range(20)]
    y = [0.5 * t + (1.0 if t % 3 == 0 else -1.0) for t in range(20)]
    fit = LA.ols(X, y)
    assert 0.0 <= fit.r_squared <= 1.0
    assert fit.adj_r_squared <= fit.r_squared


def test_ols_rejects_underdetermined_system():
    with pytest.raises(ValueError, match="not identified"):
        LA.ols([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0])


def test_ols_rejects_collinear_design():
    X = [[float(t), 2.0 * t] for t in range(10)]  # second column is 2x the first
    y = [float(t) for t in range(10)]
    with pytest.raises(LA.SingularMatrixError):
        LA.ols(X, y)


# ---------------------------------------------------------------------------
# Factor model
# ---------------------------------------------------------------------------


def _factor_data(T=300, n_assets=4):
    """
    Construct assets with KNOWN loadings on two orthogonal factors plus
    idiosyncratic noise, so the fitted model can be checked against truth.
    """
    seed = 4242

    def lcg():
        nonlocal seed
        seed = (1103515245 * seed + 12345) % (2**31)
        return seed / (2**31) - 0.5

    f1 = [0.02 * lcg() for _ in range(T)]
    f2 = [0.015 * lcg() for _ in range(T)]
    true_B = [[1.2, 0.3], [0.8, -0.5], [1.0, 0.9], [0.2, 0.1]]
    assets: dict[str, list[float]] = {}
    for i in range(n_assets):
        name = f"A{i}"
        assets[name] = [
            true_B[i][0] * f1[t] + true_B[i][1] * f2[t] + 0.004 * lcg() for t in range(T)
        ]
    return assets, {"F1": f1, "F2": f2}, true_B


def test_factor_model_recovers_known_loadings():
    assets, factors, true_B = _factor_data(T=800)
    m = F.fit_factor_model(assets, factors, asset_order=["A0", "A1", "A2", "A3"])
    for i in range(4):
        assert abs(m.loadings[i][0] - true_B[i][0]) < 0.05, f"asset {i} F1 loading"
        assert abs(m.loadings[i][1] - true_B[i][1]) < 0.05, f"asset {i} F2 loading"


def test_factor_model_shapes():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors)
    assert m.n_assets == 4 and m.n_factors == 2
    assert len(m.loadings) == 4 and all(len(r) == 2 for r in m.loadings)
    assert len(m.factor_cov) == 2 and len(m.factor_cov[0]) == 2
    assert len(m.specific_var) == 4


def test_implied_covariance_is_symmetric_and_psd():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors)
    S = m.implied_covariance()
    assert LA.is_symmetric(S)
    assert LA.is_positive_semidefinite(S)


def test_implied_covariance_diagonal_exceeds_specific_variance():
    """Total variance = systematic + specific, so the diagonal must exceed Delta."""
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors)
    S = m.implied_covariance()
    for i in range(m.n_assets):
        assert S[i][i] >= m.specific_var[i] - 1e-12


def test_factor_covariance_is_symmetric():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors)
    assert abs(m.factor_cov[0][1] - m.factor_cov[1][0]) < 1e-15


def test_portfolio_exposure_is_B_transpose_w():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors, asset_order=["A0", "A1", "A2", "A3"])
    w = [0.4, 0.3, 0.2, 0.1]
    exp = m.portfolio_exposures(w)
    for j, fname in enumerate(m.factor_names):
        manual = sum(w[i] * m.loadings[i][j] for i in range(4))
        assert abs(exp[fname] - manual) < 1e-12


def test_risk_decomposition_parts_sum_to_total():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors, asset_order=["A0", "A1", "A2", "A3"])
    w = [0.4, 0.3, 0.2, 0.1]
    d = m.risk_decomposition(w)
    assert abs(d["systematic_variance"] + d["specific_variance"] - d["total_variance"]) < 1e-15
    assert abs(d["systematic_share"] + d["specific_share"] - 1.0) < 1e-12


def test_risk_decomposition_matches_implied_covariance():
    """
    The identity that ties the two views together: w'(B Omega B' + Delta)w must equal
    the systematic-plus-specific decomposition. If either side is wrong, they diverge.
    """
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors, asset_order=["A0", "A1", "A2", "A3"])
    w = [0.4, 0.3, 0.2, 0.1]
    S = m.implied_covariance()
    quad = sum(w[i] * S[i][j] * w[j] for i in range(4) for j in range(4))
    assert abs(quad - m.risk_decomposition(w)["total_variance"]) < 1e-14


def test_factor_variance_contributions_sum_to_systematic():
    assets, factors, _ = _factor_data()
    m = F.fit_factor_model(assets, factors, asset_order=["A0", "A1", "A2", "A3"])
    w = [0.25] * 4
    d = m.risk_decomposition(w)
    assert abs(sum(d["factor_variance_contribution"].values()) - d["systematic_variance"]) < 1e-15


def test_high_r_squared_when_noise_is_small():
    assets, factors, _ = _factor_data(T=600)
    m = F.fit_factor_model(assets, factors)
    assert sum(m.r_squared) / len(m.r_squared) > 0.6


def test_factor_model_rejects_underdetermined_fit():
    assets = {"A": [0.01, 0.02, 0.03]}
    factors = {"F1": [0.01, 0.02, 0.03], "F2": [0.02, 0.01, 0.04]}
    with pytest.raises(ValueError, match="not identified"):
        F.fit_factor_model(assets, factors)


def test_single_factor_beta_matches_ols_beta():
    """A one-factor model's loading is exactly the CAPM beta cov(r,m)/var(m)."""
    from fin.stats import beta_ols

    assets, factors, _ = _factor_data(T=400)
    m = F.fit_factor_model({"A0": assets["A0"]}, {"F1": factors["F1"]})
    assert abs(m.loadings[0][0] - beta_ols(assets["A0"], factors["F1"])) < 1e-9


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def test_pca_variance_explained_sums_to_one():
    cov = [[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.0225]]
    p = F.pca(cov)
    assert abs(sum(p.variance_explained()) - 1.0) < 1e-12


def test_pca_cumulative_is_monotone_and_ends_at_one():
    cov = [[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.0225]]
    c = F.pca(cov).cumulative_variance_explained()
    assert all(c[i] <= c[i + 1] + 1e-15 for i in range(len(c) - 1))
    assert abs(c[-1] - 1.0) < 1e-12


def test_pca_of_diagonal_gives_variance_shares():
    cov = [[0.09, 0.0], [0.0, 0.01]]
    ve = F.pca(cov).variance_explained()
    assert abs(ve[0] - 0.9) < 1e-12 and abs(ve[1] - 0.1) < 1e-12


def test_pca_total_variance_equals_trace():
    cov = [[0.04, 0.01], [0.01, 0.09]]
    assert abs(F.pca(cov).total_variance - 0.13) < 1e-12


def test_pc_risk_contributions_sum_to_portfolio_variance():
    """
    Orthogonality of the components means their risk contributions sum exactly to
    w'Sigma w with no cross terms. This is the identity that justifies using PCA
    as a basis for counting bets.
    """
    cov = [[0.04, 0.012, 0.006], [0.012, 0.09, 0.015], [0.006, 0.015, 0.0225]]
    w = [0.5, 0.3, 0.2]
    p = F.pca(cov)
    quad = sum(w[i] * cov[i][j] * w[j] for i in range(3) for j in range(3))
    # Relative tolerance: the eigendecomposition accumulates round-off, so an
    # absolute bound tighter than ~1e-12 tests floating-point luck, not the identity.
    assert abs(sum(p.risk_contributions(w)) - quad) < 1e-12 * max(quad, 1.0)


def test_perfectly_correlated_assets_give_one_component():
    """A rank-one covariance has a single non-zero eigenvalue: one bet, not three."""
    v = [0.2, 0.2, 0.2]
    cov = [[v[i] * v[j] for j in range(3)] for i in range(3)]
    p = F.pca(cov)
    assert abs(p.variance_explained()[0] - 1.0) < 1e-9
    assert p.n_components_for(0.90) == 1


def test_uncorrelated_equal_variance_gives_full_effective_bets():
    """n independent equal-risk assets at equal weight = exactly n bets."""
    n = 4
    cov = [[0.04 if i == j else 0.0 for j in range(n)] for i in range(n)]
    w = [1.0 / n] * n
    assert abs(F.pca(cov).effective_number_of_bets(w) - n) < 1e-9


def test_effective_bets_collapses_for_correlated_book():
    """
    The headline diagnostic: many holdings, one bet. Fifty perfectly-correlated
    names give an effective holdings count of 50 and an effective bet count of 1.
    """
    from fin.stats import effective_n

    n = 8
    cov = [[0.04 if i == j else 0.0399 for j in range(n)] for i in range(n)]
    w = [1.0 / n] * n
    assert abs(effective_n(w) - n) < 1e-9
    assert F.pca(cov).effective_number_of_bets(w) < 1.5


def test_effective_bets_never_exceeds_asset_count():
    cov = [[0.04, 0.01, 0.0], [0.01, 0.09, 0.005], [0.0, 0.005, 0.02]]
    w = [0.4, 0.35, 0.25]
    assert F.pca(cov).effective_number_of_bets(w) <= 3.0 + 1e-9


def test_absorption_ratio_bounds():
    cov = [[0.04, 0.02, 0.01, 0.005], [0.02, 0.09, 0.015, 0.008],
           [0.01, 0.015, 0.0225, 0.004], [0.005, 0.008, 0.004, 0.01]]
    ar = F.absorption_ratio(cov)
    assert 0.0 <= ar <= 1.0


def test_absorption_ratio_is_one_for_rank_one():
    v = [0.2, 0.15, 0.25, 0.1]
    cov = [[v[i] * v[j] for j in range(4)] for i in range(4)]
    assert abs(F.absorption_ratio(cov, n_components=1) - 1.0) < 1e-9


def test_pc1_share_rises_as_correlation_rises():
    """Correlations converging toward 1 is the same fact as PC1 absorbing more variance."""
    lo = [[0.04, 0.004, 0.004], [0.004, 0.04, 0.004], [0.004, 0.004, 0.04]]
    hi = [[0.04, 0.036, 0.036], [0.036, 0.04, 0.036], [0.036, 0.036, 0.04]]
    assert F.pc1_variance_explained(hi) > F.pc1_variance_explained(lo)


def test_components_for_90pct_of_identity_is_most_of_them():
    n = 10
    cov = LA.identity(n)
    assert F.components_for_90pct(cov) == 9  # each explains exactly 10%
