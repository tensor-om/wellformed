"""
Factor structure -- the family that was empty.

Two ways to find common structure in a set of return series:

  * **Fundamental / statistical factor models** regress assets on OBSERVED factor
    returns (market, size, value, momentum, sector, or any custom series). The
    factors are named and interpretable, and the loadings answer "how exposed is
    this book to value?"
  * **PCA** extracts UNOBSERVED orthogonal components from the covariance matrix
    itself. The components are statistically optimal in variance-explained terms
    and interpretable only by inspection.

Both produce the same decomposition of risk into systematic and specific parts:

    Sigma = B Omega B' + Delta

where B is the n x k loading matrix, Omega the k x k factor covariance, and Delta
the diagonal matrix of specific (idiosyncratic) variances. This is the standard
commercial risk-model form (Barra, Axioma) and the reason such models can produce
a usable covariance matrix for thousands of assets: it replaces n(n+1)/2 free
parameters with nk + k(k+1)/2 + n, which is why factor models exist at all.

For a portfolio w:
    factor exposure     b_p    = B' w                (k-vector)
    systematic variance        = b_p' Omega b_p
    specific variance          = w' Delta w = sum_i w_i^2 delta_i
    total variance             = systematic + specific

The systematic/specific split is what makes factor-neutral mandates expressible:
"beta-neutral" is b_p[market] = 0, a linear constraint on w, which drops straight
into the optimization algebra.

Formulas verified against the Fama-French specification
R_i - R_f = alpha_i + beta_i(R_m - R_f) + s_i SMB + h_i HML + e_i, and against the
standard Sigma = B Omega B' + D decomposition. See sources in DESIGN_FINANCE.md.

Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from fin.linalg import SingularMatrixError, jacobi_eigen, matmul, ols, transpose

Series = Sequence[float]
Matrix = list[list[float]]


# ===========================================================================
# Observed-factor model
# ===========================================================================


@dataclass
class FactorModel:
    """
    Fitted linear factor model.

    `loadings[i][j]` is asset i's exposure to factor j. `alphas[i]` is the
    intercept -- the part of asset i's mean return not explained by the factors,
    which is what "alpha" means precisely (and which is only as meaningful as the
    factor set is complete).
    """

    asset_names: tuple[str, ...]
    factor_names: tuple[str, ...]
    loadings: Matrix  # B, n x k
    alphas: list[float]  # n
    specific_var: list[float]  # diag(Delta), n
    factor_cov: Matrix  # Omega, k x k
    r_squared: list[float]  # per asset
    loading_se: Matrix  # standard errors of B
    n_obs: int

    @property
    def n_assets(self) -> int:
        return len(self.asset_names)

    @property
    def n_factors(self) -> int:
        return len(self.factor_names)

    # -- the decomposition ---------------------------------------------------

    def implied_covariance(self) -> Matrix:
        """
        Sigma = B Omega B' + Delta.

        The reconstructed matrix is guaranteed positive semidefinite whenever Omega
        is PSD and the specific variances are non-negative -- which is the practical
        reason factor models are used for large universes, where the sample
        covariance is singular by construction.
        """
        n = self.n_assets
        BOmega = matmul(self.loadings, self.factor_cov)
        systematic = matmul(BOmega, transpose(self.loadings))
        out = [[systematic[i][j] for j in range(n)] for i in range(n)]
        for i in range(n):
            out[i][i] += self.specific_var[i]
        # enforce exact symmetry against floating-point drift
        for i in range(n):
            for j in range(i + 1, n):
                m = 0.5 * (out[i][j] + out[j][i])
                out[i][j] = out[j][i] = m
        return out

    def portfolio_exposures(self, w: Series) -> dict[str, float]:
        """b_p = B' w -- the portfolio's exposure to each named factor."""
        return {
            self.factor_names[j]: sum(w[i] * self.loadings[i][j] for i in range(self.n_assets))
            for j in range(self.n_factors)
        }

    def risk_decomposition(self, w: Series) -> dict[str, Any]:
        """
        Split portfolio variance into systematic and specific parts, and attribute
        the systematic part across factors.

        The per-factor attribution uses the marginal (Euler) decomposition
        b_j * (Omega b)_j, which sums exactly to the total systematic variance.
        Contributions can be negative when a factor hedges another -- that is
        correct and informative, not an error.
        """
        b = [
            sum(w[i] * self.loadings[i][j] for i in range(self.n_assets))
            for j in range(self.n_factors)
        ]
        Ob = [
            sum(self.factor_cov[j][l] * b[l] for l in range(self.n_factors))
            for j in range(self.n_factors)
        ]
        systematic = sum(b[j] * Ob[j] for j in range(self.n_factors))
        specific = sum(w[i] ** 2 * self.specific_var[i] for i in range(self.n_assets))
        total = systematic + specific
        return {
            "total_variance": total,
            "total_volatility": math.sqrt(max(total, 0.0)),
            "systematic_variance": systematic,
            "specific_variance": specific,
            "systematic_share": systematic / total if total > 0 else 0.0,
            "specific_share": specific / total if total > 0 else 0.0,
            "factor_exposures": {self.factor_names[j]: b[j] for j in range(self.n_factors)},
            "factor_variance_contribution": {
                self.factor_names[j]: b[j] * Ob[j] for j in range(self.n_factors)
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_names": list(self.asset_names),
            "factor_names": list(self.factor_names),
            "loadings": self.loadings,
            "alphas": self.alphas,
            "specific_var": self.specific_var,
            "factor_cov": self.factor_cov,
            "r_squared": self.r_squared,
            "n_obs": self.n_obs,
        }


def fit_factor_model(
    asset_returns: dict[str, Series],
    factor_returns: dict[str, Series],
    *,
    risk_free: float = 0.0,
    asset_order: Optional[Sequence[str]] = None,
) -> FactorModel:
    """
    Fit r_i - rf = alpha_i + sum_j B_ij f_j + e_i by OLS, asset by asset.

    `risk_free` is subtracted from asset returns but NOT from factor returns: in
    the Fama-French convention the market factor is already an excess return
    (Rm - Rf) and SMB/HML are long-short spreads that need no adjustment. Getting
    this backwards shifts every alpha, which is why it is stated explicitly rather
    than left to the caller to infer.

    Specific variance is the residual variance from each regression, which assumes
    residuals are mutually uncorrelated -- the defining assumption of a factor
    model, and the one that fails when a factor is missing (an omitted sector
    factor shows up as correlated residuals among that sector's names).
    """
    names = list(asset_order) if asset_order else sorted(asset_returns)
    fnames = sorted(factor_returns)
    if not names or not fnames:
        raise ValueError("need at least one asset and one factor")

    T = min(
        min(len(asset_returns[a]) for a in names),
        min(len(factor_returns[f]) for f in fnames),
    )
    if T <= len(fnames) + 1:
        raise ValueError(
            f"{T} observations for {len(fnames)} factors plus an intercept: the "
            f"regression is not identified"
        )

    X: Matrix = [[float(factor_returns[f][t]) for f in fnames] for t in range(T)]

    loadings: Matrix = []
    loading_se: Matrix = []
    alphas: list[float] = []
    spec: list[float] = []
    r2: list[float] = []

    for a in names:
        y = [float(asset_returns[a][t]) - risk_free for t in range(T)]
        try:
            fit = ols(X, y, add_intercept=True)
        except SingularMatrixError as e:
            raise SingularMatrixError(
                f"factor design is collinear while fitting {a!r}: {e}"
            ) from e
        loadings.append(list(fit.coefficients))
        loading_se.append(list(fit.std_errors))
        alphas.append(fit.intercept)
        spec.append(fit.residual_variance)
        r2.append(fit.r_squared)

    # Factor covariance (sample, n-1).
    k = len(fnames)
    fmeans = [sum(X[t][j] for t in range(T)) / T for j in range(k)]
    Omega: Matrix = [
        [
            sum((X[t][i] - fmeans[i]) * (X[t][j] - fmeans[j]) for t in range(T)) / (T - 1)
            for j in range(k)
        ]
        for i in range(k)
    ]

    return FactorModel(
        asset_names=tuple(names),
        factor_names=tuple(fnames),
        loadings=loadings,
        alphas=alphas,
        specific_var=spec,
        factor_cov=Omega,
        r_squared=r2,
        loading_se=loading_se,
        n_obs=T,
    )


# ===========================================================================
# Principal component analysis
# ===========================================================================


@dataclass
class PCAResult:
    """
    Eigendecomposition of a covariance matrix, ordered by descending eigenvalue.

    `components[i][j]` is the loading of asset i on component j -- so column j is
    the j-th eigenvector.
    """

    asset_names: tuple[str, ...]
    eigenvalues: list[float]
    components: Matrix
    total_variance: float

    @property
    def n(self) -> int:
        return len(self.eigenvalues)

    def variance_explained(self) -> list[float]:
        t = self.total_variance
        return [v / t if t > 0 else 0.0 for v in self.eigenvalues]

    def cumulative_variance_explained(self) -> list[float]:
        out: list[float] = []
        run = 0.0
        for v in self.variance_explained():
            run += v
            out.append(run)
        return out

    def n_components_for(self, threshold: float = 0.90, tol: float = 1e-12) -> int:
        """
        How many components are needed to explain `threshold` of total variance.

        The tolerance is not cosmetic. Summing ten shares of exactly 0.1 gives
        0.8999999999999999, so a bare `>= 0.90` comparison reports ten components
        where nine suffice. Exact-boundary cases are common here because equal
        eigenvalues arise whenever assets are exchangeable, so the comparison is
        made tolerant rather than left to round-off.
        """
        for i, c in enumerate(self.cumulative_variance_explained()):
            if c >= threshold - tol:
                return i + 1
        return self.n

    def portfolio_exposures(self, w: Series) -> list[float]:
        """w' v_k for each component -- the book's loading on each principal axis."""
        return [
            sum(w[i] * self.components[i][k] for i in range(self.n)) for k in range(self.n)
        ]

    def risk_contributions(self, w: Series) -> list[float]:
        """
        Variance attributable to each principal component: lambda_k * (w'v_k)^2.

        Because the components are orthogonal these sum exactly to w'Sigma w, with
        no cross terms -- which is precisely what makes PCA the natural basis for
        counting independent bets.
        """
        e = self.portfolio_exposures(w)
        return [self.eigenvalues[k] * e[k] ** 2 for k in range(self.n)]

    def effective_number_of_bets(self, w: Series) -> float:
        """
        Meucci's diversification measure: exp of the entropy of the normalized
        principal-component risk contributions.

        This is the number that exposes concentration a holdings count cannot. Fifty
        equally-weighted technology stocks give an effective holdings count of 50 and
        an effective number of bets close to 1, because a single principal component
        carries nearly all the variance. The two numbers disagreeing is the finding.
        """
        rc = self.risk_contributions(w)
        total = sum(rc)
        if total <= 0:
            return 0.0
        p = [max(x, 0.0) / total for x in rc]
        h = -sum(x * math.log(x) for x in p if x > 1e-15)
        return math.exp(h)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_names": list(self.asset_names),
            "eigenvalues": self.eigenvalues,
            "variance_explained": self.variance_explained(),
            "cumulative_variance_explained": self.cumulative_variance_explained(),
            "components": self.components,
        }


def pca(
    cov: Sequence[Sequence[float]], asset_names: Optional[Sequence[str]] = None
) -> PCAResult:
    """
    Principal components of a covariance matrix.

    Note this operates on the COVARIANCE, not the correlation matrix. The
    distinction is substantive: PCA on covariance is dominated by the
    highest-variance assets, while PCA on correlation treats every asset equally.
    Neither is universally right -- covariance is correct when the volatility
    differences are real information, correlation when they are units artefacts.
    Pass `correlation_matrix(cov)` explicitly for the latter, so the choice is
    always visible at the call site.
    """
    vals, vecs = jacobi_eigen(cov)
    names = tuple(asset_names) if asset_names else tuple(f"a{i}" for i in range(len(vals)))
    return PCAResult(
        asset_names=names,
        eigenvalues=vals,
        components=vecs,
        total_variance=sum(vals),
    )


# ===========================================================================
# Estimator-library adapters
# ===========================================================================
#
# Thin wrappers returning a single float, so these can be registered in
# fin/stats.py alongside every other estimator and appear in the profiler.


def factor_r_squared(asset_returns: dict[str, Series], factor_returns: dict[str, Series]) -> float:
    """Average R^2 across assets -- how much of total variation the factor set explains."""
    m = fit_factor_model(asset_returns, factor_returns)
    return sum(m.r_squared) / len(m.r_squared) if m.r_squared else 0.0


def systematic_risk_share(
    w: Series, asset_returns: dict[str, Series], factor_returns: dict[str, Series],
    asset_order: Optional[Sequence[str]] = None,
) -> float:
    m = fit_factor_model(asset_returns, factor_returns, asset_order=asset_order)
    return float(m.risk_decomposition(w)["systematic_share"])


def pc1_variance_explained(cov: Sequence[Sequence[float]]) -> float:
    """
    Share of total variance in the first principal component.

    For a broad equity book this typically lands between 0.3 and 0.6 and rises
    sharply in a crisis -- correlations converging toward one is the same fact as
    the leading eigenvalue absorbing more variance.
    """
    p = pca(cov)
    ve = p.variance_explained()
    return ve[0] if ve else 0.0


def effective_bets(w: Series, cov: Sequence[Sequence[float]]) -> float:
    return pca(cov).effective_number_of_bets(w)


def components_for_90pct(cov: Sequence[Sequence[float]]) -> float:
    return float(pca(cov).n_components_for(0.90))


def absorption_ratio(cov: Sequence[Sequence[float]], n_components: int = 0) -> float:
    """
    Kritzman's absorption ratio: variance captured by the first k components,
    conventionally k = n/5.

    Interpreted as a systemic-fragility indicator -- a rising ratio means risk is
    concentrating into fewer independent sources, which historically precedes
    drawdowns. It is descriptive, not predictive, and should be read as a state
    variable rather than a signal.
    """
    p = pca(cov)
    k = n_components if n_components > 0 else max(1, p.n // 5)
    return sum(p.variance_explained()[:k])
