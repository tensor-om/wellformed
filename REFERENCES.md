# References

Sources consulted while building `fin/`. Organized by what each was actually used
for, with the specific formula or claim it verified.

**An honest distinction is drawn throughout:**

- **[VERIFIED]** — consulted online during development; the implementation was
  written or corrected against it, and there is a test pinning the result.
- **[BACKGROUND]** — appeared in search results and was read for context, but no
  formula was taken from it.
- **[STANDARD]** — textbook material not consulted online. Listed so a reader can
  check the work against the canonical treatment. These were written from prior
  knowledge, which makes them exactly the entries most worth an independent audit.

The distinction matters because it maps onto the trusted-base boundary described in
[DESIGN_FINANCE.md](DESIGN_FINANCE.md) §4. A [STANDARD] entry is a place where
correctness rests on unverified recall rather than a checked source.

---

## 1. Numerical linear algebra

### Jacobi eigenvalue algorithm — `fin/linalg.py::jacobi_eigen`

Used for: the rotation angle `θ = ½·atan2(2a_pq, a_qq − a_pp)`, the cyclic sweep
structure, the off-diagonal Frobenius convergence criterion, and the claim of
quadratic convergence.

- [VERIFIED] [Jacobi Eigenvalue Algorithm for Symmetric Real Matrices — Harvey Mudd College](https://pages.hmc.edu/ruye/MachineLearning/lectures/ch1/node2.html)
- [VERIFIED] [Trefethen & Bau, *Numerical Linear Algebra*, Lecture 30: Other Eigenvalue Algorithms (CMU course handout)](https://www.cs.cmu.edu/afs/cs/academic/class/15859n-f16/Handouts/TrefethenBau/EigenAlgorithms-30.pdf)
- [BACKGROUND] [Mastering Jacobi Eigenvalue Algorithm — Number Analytics](https://www.numberanalytics.com/blog/jacobi-eigenvalue-algorithm-matrix-computations)
- [BACKGROUND] [Jacobi Eigenvalue Algorithm — Every Algorithm](https://every-algorithm.github.io/2024/06/18/jacobi_eigenvalue_algorithm.html)
- [BACKGROUND] [Jacobi method for symmetric 4×4 matrices converges for every cyclic pivot strategy (arXiv 1701.02387)](https://arxiv.org/pdf/1701.02387)

Tests: `tests/test_fin_factors.py` — analytic spectra for `[[2,1],[1,2]]`,
`[[a,b],[b,a]]`, the 2×2 quadratic formula, rank-one matrices, trace/determinant
preservation, reconstruction `A = VΛV'`, and the eigenvector equation `Av = λv`.

### Ordinary least squares — `fin/linalg.py::ols`

- [STANDARD] Normal equations `(X'X)β = X'y`; Gaussian elimination with partial
  pivoting; coefficient standard errors `√(σ²·diag((X'X)⁻¹))`.

Known limitation, stated in the docstring: the normal equations square the
condition number of `X`. QR or SVD would be numerically preferable for badly
collinear designs. Collinear designs raise `SingularMatrixError` rather than
returning a quietly meaningless answer.

Tests: exact recovery on noiseless data, the univariate slope identity
`cov(x,y)/var(x)`, and residual orthogonality `X'e = 0`.

---

## 2. Factor models

### Fama-French specification — `fin/factors.py::fit_factor_model`

Used for: the regression form `R_i − R_f = α_i + β_i(R_m − R_f) + s_i·SMB + h_i·HML + ε_i`,
and the identification of the residual as idiosyncratic/specific risk.

- [VERIFIED] [Fama-French Three-Factor Model — Corporate Finance Institute](https://corporatefinanceinstitute.com/resources/valuation/fama-french-three-factor-model/)
- [VERIFIED] [Fama and French three-factor model — Bogleheads wiki](https://www.bogleheads.org/wiki/Fama_and_French_three-factor_model)
- [BACKGROUND] [Fama-French three-factor model analysis — Bogleheads](https://www.bogleheads.org/wiki/Fama-French_three-factor_model_analysis)
- [BACKGROUND] [Fama-French Three-Factor Model — QuestDB glossary](https://questdb.com/glossary/fama-french-three-factor-model/)
- [BACKGROUND] [Fama-French Model: Three & Five Factor Models Explained — Quantt](https://www.quantt.co.uk/resources/fama-french-model-explained)

This source settled one implementation decision explicitly: the risk-free rate is
subtracted from **asset** returns but not from **factor** returns, because the
market factor is already an excess return and SMB/HML are long-short spreads.
Reversing this shifts every alpha.

### Factor covariance decomposition — `fin/factors.py::FactorModel.implied_covariance`

Used for: `Σ = B Ω Bᵀ + Δ`, and the parameter-count argument that motivates factor
models (`nk + k(k+1)/2 + n` instead of `n(n+1)/2`).

- [VERIFIED] [MOSEK Portfolio Optimization Cookbook §5, Factor models](https://docs.mosek.com/portfolio-cookbook/factormodels.html)
- [VERIFIED] [Eric Zivot, *Factor Model Risk Analysis* — University of Washington](https://faculty.washington.edu/ezivot/research/factormodelrisklecture_handout.pdf)
- [BACKGROUND] [Eric Zivot, *Factor Models for Asset Returns*](https://faculty.washington.edu/ezivot/research/factormodellecture_handout.pdf)
- [BACKGROUND] [`covFactorModel::factorModel` documentation](https://rdrr.io/github/dppalomar/covFactorModel/man/factorModel.html)
- [BACKGROUND] [Barra Global Equity Risk Model Handbook](https://www.alacra.com/alacra/help/barra_handbook_gem.pdf)
- [BACKGROUND] [Asset and Factor Risk Budgeting: A Balanced Approach (arXiv 2312.11132)](https://arxiv.org/pdf/2312.11132)

Tests: `wᵀ(BΩBᵀ + Δ)w` equals the systematic-plus-specific decomposition to 1e-14;
per-factor Euler contributions sum to systematic variance to 1e-15; a one-factor
loading equals the CAPM beta `cov(r,m)/var(m)` to 1e-9.

### PCA and diversification measures — `fin/factors.py`

- [STANDARD] Meucci, *Managing Diversification* (2009) — effective number of bets as
  `exp` of the entropy of principal-component risk contributions.
- [STANDARD] Kritzman, Li, Page & Rigobon, *Principal Components as a Measure of
  Systemic Risk* (2011) — the absorption ratio, and the `n/5` component convention.

Both are [STANDARD] rather than [VERIFIED]: the formulas were written from prior
knowledge and are pinned by structural tests (orthogonal PC risk contributions sum
exactly to `wᵀΣw`; `n` independent equal-risk assets at equal weight give exactly
`n` bets), but the attribution and the conventional parameter choices were not
re-checked against the papers.

---

## 3. Option pricing and implied volatility

### Black-Scholes-Merton — `fin/implied.py::bs_price`

- [STANDARD] Black & Scholes (1973); Merton (1973). The dividend-adjusted form
  `C = S e^{−qT} N(d₁) − K e^{−rT} N(d₂)`.
- [STANDARD] Hull, *Options, Futures, and Other Derivatives* — the worked example
  used as a test fixture: S=42, K=40, r=10%, σ=20%, T=0.5 → call 4.76, put 0.81.

The Hull values are [STANDARD] (recalled, not looked up), which makes them a
deliberate audit target. They are cross-checked in the test suite against two
independent constraints that do not depend on the recalled numbers: exact put-call
parity to 1e-10, and the closed-form ATM zero-rate identity `C = S(2N(σ/2) − 1)`.
If the recalled figures were wrong, those identities would still hold — so an
auditor should verify 4.7594 and 0.8086 directly.

### Implied volatility inversion — `fin/implied.py::implied_volatility`

Used for: the Newton-Raphson-on-vega approach, its quadratic convergence, its
documented failure when vega is small (deep ITM/OTM, near expiry), and the
hybrid Newton-plus-bisection remedy.

- [VERIFIED] [Implied Volatility: Formulation, Computation, and Robust Numerical Methods — Interactive Brokers Quant](https://www.interactivebrokers.com/campus/ibkr-quant-news/implied-volatility-formulation-computation-and-robust-numerical-methods/)
- [VERIFIED] [A review on implied volatility calculation — *Journal of Computational and Applied Mathematics* (ScienceDirect)](https://www.sciencedirect.com/science/article/pii/S0377042717300602)
- [BACKGROUND] [Using the Newton-Raphson Method with Automatic Differentiation to Numerically Solve Implied Volatility (arXiv 2207.09033)](https://arxiv.org/html/2207.09033v3)
- [BACKGROUND] [An Improved Estimator For Black-Scholes-Merton Implied Volatility — Erasmus](https://repub.eur.nl/pub/1472/ERS%202004%20054%20FA.pdf)

### Brenner-Subrahmanyam approximation — `fin/implied.py::brenner_subrahmanyam`

Used for: `σ ≈ √(2π/T)·C/S`, and the equivalent statement that the ATM price is
approximately `0.4·S·σ·√T` (since `1/√(2π) = 0.3989`). Also for the documented
accuracy degradation away from the money.

- [VERIFIED] [Brenner and Subrahmanyam Approximation — SpotGamma](https://support.spotgamma.com/hc/en-us/articles/15246449280787-Brenner-and-Subrahmanyam-Approximation)
- [BACKGROUND] [Brenner and Subrahmanyan Formula — QuantLib blog](https://quantlib.wordpress.com/tag/brenner-and-subrahmanyan-formula/)
- [BACKGROUND] [Chance, *A Generalized Simple Formula to Compute the Implied Volatility*, Financial Review (1996)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6288.1996.tb00900.x)
- [BACKGROUND] [The Logistic Function and Implied Volatility — Warwick Business School WP 04-214](https://warwick.ac.uk/fac/soc/wbs/subjects/finance/research/wpaperseries/2004/04-214.pdf)

Tests: accurate to within 1% at the money with `r = 0`; error grows by more than 5×
at 150% moneyness, demonstrating the documented weakness rather than asserting it.

### Breeden-Litzenberger risk-neutral density — `fin/implied.py::breeden_litzenberger`

Used for: `∂²C/∂K² = e^{−rT} f_Q(K)`, the discrete butterfly approximation
`f(K) = e^{rT}[C(K+ΔK) − 2C(K) + C(K−ΔK)]/(ΔK)²`, and the model-free property.

- [VERIFIED] [Breeden–Litzenberger Formula — *Quant Finance with Python*](https://sungchullee.github.io/financial_math_book_writing/ch12/model_free_results/breeden_litzenberger_formula/)
- [VERIFIED] [Risk Neutral Density Estimation from Option Prices — Bocconi Students Investment Club](https://bsic.it/risk-neutral-density-estimation-from-option-prices/)
- [BACKGROUND] [Breeden-Litzenberger formula for risk-neutral densities — GitHub reference implementation](https://github.com/PavanAnanthSharma/Breeden-Litzenberger-formula-for-risk-neutral-densities)
- [BACKGROUND] [On the Predictive Power of Breeden-Litzenberger's Risk-Neutral-Distribution — Medium](https://medium.com/@ezhu1009/on-the-predictive-power-of-breeden-litzenbergers-risk-neutral-distribution-d6ad63c9db41)
- [STANDARD] Breeden & Litzenberger (1978), *Prices of State-Contingent Claims
  Implicit in Option Prices*, Journal of Business.

The implementation extends the uniform-grid formula to non-uniform strike spacing
(real option chains are not evenly spaced), which reduces to the standard form when
`h₁ = h₂`. That extension is [STANDARD] — the general finite-difference second
derivative on a non-uniform grid — not taken from the sources above.

Tests: a round trip through two independent pieces of mathematics — call prices
generated from Black-Scholes at a known σ, density extracted by second difference,
compared against the lognormal density Black-Scholes assumes (1e-4 across the body);
integrates to 1 within 1%; mean equals the forward within 1%; tail probability
matches `N(−d₂)` within 1%.

### Model-free implied variance (VIX construction) — `fin/implied.py::model_free_implied_variance`

- [STANDARD] CBOE VIX White Paper; Demeterfi, Derman, Kamal & Zou (1999),
  *More Than You Ever Wanted To Know About Volatility Swaps*.
  Formula: `σ² = (2e^{rT}/T)·Σᵢ(ΔKᵢ/Kᵢ²)Q(Kᵢ) − (1/T)(F/K₀ − 1)²`.

[STANDARD], so an audit target. Pinned by a structural test: on a dense OTM strip
generated from Black-Scholes at constant σ, the construction recovers σ² within 5%.
A constant-volatility world is a special case any model-free measure must reproduce.

---

## 4. Statistical estimators

Most of `fin/stats.py` is [STANDARD] textbook material implemented from prior
knowledge and pinned by closed-form or cross-estimator tests rather than by a cited
source. The tests are the verification; the citations below are for the reader.

| Estimator | Reference | How it is pinned in tests |
|---|---|---|
| Fisher-Pearson adjusted skewness | [STANDARD] | zero on symmetric data; matches Excel's SKEW convention |
| Excess kurtosis | [STANDARD] | zero on Gaussian samples |
| Jarque-Bera | [STANDARD] Jarque & Bera (1980) | below the 5.99 critical value on Gaussian data |
| Cornish-Fisher expansion | [STANDARD] Cornish & Fisher (1937) | reduces to Gaussian VaR when S = K = 0 |
| Expected Shortfall / CVaR coherence | [STANDARD] Artzner, Delbaen, Eber & Heath (1999) | subadditivity demonstrated numerically; ES ≥ VaR always |
| Gaussian ES closed form `φ(z)/(1−c)` | [STANDARD] | matches to 0.03 on a 5,000-point normal sample |
| Hill tail index | [STANDARD] Hill (1975) | recovers α = 3 from exact Pareto(3) data within 0.5 |
| EWMA / RiskMetrics, λ = 0.94 | [STANDARD] J.P. Morgan RiskMetrics Technical Document (1996) | responds more than sample variance to a terminal shock |
| GARCH(1,1) | [STANDARD] Bollerslev (1986) | rejects α + β ≥ 1 as non-stationary |
| Newey-West HAC variance | [STANDARD] Newey & West (1987) | equals sample variance at zero lags; exceeds it under positive autocorrelation |
| Ledoit-Wolf shrinkage | [STANDARD] Ledoit & Wolf (2004) | pulls extreme correlations toward the average; identity at zero intensity |
| Sortino ratio | [STANDARD] Sortino & Price (1994) | downside deviation = σ/√2 on symmetric zero-mean data |
| Omega ratio | [STANDARD] Keating & Shadwick (2002) | ≈ 1 at the median of symmetric data |
| Ulcer index | [STANDARD] Martin & McCann (1989) | bounded above by max drawdown; ≥ pain index by Jensen |
| Euler risk decomposition | [STANDARD] | contributions sum exactly to σ_p |
| Acklam inverse normal CDF | [STANDARD] Peter Acklam's rational approximation | matches known quantiles (1.959964 at 97.5%) to 1e-5 |
| Type-7 quantile definition | [STANDARD] Hyndman & Fan (1996) | the R/numpy default; stated because nine definitions exist and disagree in the tail |
| Modern Portfolio Theory | [STANDARD] Markowitz (1952) | — |
| CAPM / Sharpe ratio | [STANDARD] Sharpe (1964, 1966) | Sortino/Sharpe ratio identity on symmetric data |

---

## 5. What this list implies for the trusted base

Counting entries: the numerical *methods* that were hardest to get right (Jacobi
rotation, implied-vol inversion, Breeden-Litzenberger) are [VERIFIED] against
sources. The statistical *estimators* are overwhelmingly [STANDARD] — written from
recall and pinned by tests.

That is a defensible split, because a closed-form test is stronger evidence than a
citation: `test_hill_estimator_recovers_pareto_tail_index` demonstrates the
estimator works on data with a known answer, which no amount of citation does. But
it leaves one real gap, and it should be named rather than glossed:

**A formula can be self-consistently wrong.** If an estimator is implemented from a
misremembered definition and its test is written from the same misremembering, both
agree and both are wrong. The cross-estimator identities in
`tests/test_fin_stats.py` are the defense — they relate independently-derived
quantities, so a single wrong formula breaks them — but they do not cover every
estimator.

The entries most exposed to this, and therefore the highest-value audit targets:

1. **Hull's textbook option values** (4.7594 / 0.8086) — recalled, and used as a
   fixture. Mitigated by parity and ATM identity tests that hold regardless.
2. **The VIX / model-free implied variance formula** — recalled, pinned only by the
   constant-volatility special case.
3. **The Meucci and Kritzman attributions** — the mathematics is pinned structurally,
   but the attribution and conventional parameters are not verified.
4. **The `1.4826` MAD consistency constant and `√(6/n)`, `√(24/n)` standard errors** —
   recalled asymptotics used in the profiler's caveat text.

An hour spent checking those four against primary sources would retire most of the
residual risk in this library.

---

## 6. External validation artifacts (added to raise product completeness)

These anchor the vocabulary and the numeric side to citable public standards a
reviewer can check independently. They do **not** replace a desk sign-off — see the
honesty note at the end of this section — but they raise the floor from "one
author's assertion" to "matches a published standard," and let the pipeline run
over real data instead of only synthetic fixtures.

### 6.1 ISO 10962 — Classification of Financial Instruments (CFI)

Every asset primitive in `fin/phi_fin.py` is anchored to a first-character CFI
category, with an explicit `clean` / `approx` / `unanchored` flag.

- [VERIFIED] [ISO 10962 — Wikipedia](https://en.wikipedia.org/wiki/ISO_10962) —
  first-character categories: E equities, D debt, C collective investment vehicles,
  R entitlements, O options, F futures, S swaps, I spot, J forwards, M others.
- [VERIFIED] [ISO 10962:2021 official record](https://www.iso.org/standard/81140.html)
- [BACKGROUND] [FIX 5.0 SP2 CFI usage appendix — Onix Solutions](https://www.onixs.biz/fix-dictionary/5.0.sp2/app_6_d.html)

Clean anchors (single CFI category): `EQUITY→E`, `BOND→D`, `FUND→C`. Approximate
(span several): `REAL_ESTATE`, `DERIVATIVE`, `CASH`, `COMMODITY`, `FX`. Unanchored:
`CRYPTO` — ISO 10962 has no clean home for digital tokens; the separate
[ISO 24165 Digital Token Identifier](https://www.iso.org/standard/80601.html)
covers them, so it is left unanchored rather than forced.

### 6.2 SEC EDGAR Form 13F — real institutional holdings

`tools/fetch_13f.py` fetches a public 13F information table and converts it to a
holdings CSV, so the coverage audit can run over a real book.

- [VERIFIED] [SEC — Accessing EDGAR Data](https://www.sec.gov/os/accessing-edgar-data)
  — the fair-access rule: a declared `User-Agent` naming you and a contact email is
  required, 10 requests/second max, 403 without it. The tool enforces this.
- [VERIFIED] [EDGAR Form 13F XML Technical Specification](https://www.sec.gov/files/form_13f.pdf)
  — information-table fields: nameOfIssuer, titleOfClass, cusip, value (thousands of
  USD), shrsOrPrnAmt/{sshPrnamt, sshPrnamtType}, putCall.

**Found by running it:** the universal 13F abbreviation `COM` for common stock, and
the put/call option strings, were *unmapped* until a real-format filing exposed
them — coverage on the sample rose from 18.7% to 95.5% once they were added. This is
the audit loop working: real data → gap → standard-justified fix. The only thing
still unmapped is a genuinely desk-specific private placement, which correctly stays
refused.

### 6.3 Kenneth R. French Data Library — real factor returns

`tools/fetch_ff.py` fetches the Fama-French research factors so `fin/factors.py`
runs on real market history instead of synthetic series.

- [VERIFIED] [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
  — file format: ZIP-wrapped CSV, human-readable preamble, a monthly block then a
  blank line then an annual block, dates `YYYYMM`, returns in **percent**. The
  parser handles all of it and is tested offline against a real-format sample.

### 6.4 The honest boundary these do NOT cross

A CFI anchor says what the *standard* calls an instrument; it does not say what a
particular desk's export string means. A 13F run shows *coverage*, not
*correctness* of the mappings. Real factor data validates the *numeric* side, not
the *vocabulary*. So these move product completeness from "beautiful engine on
unvalidated vocabulary" toward "engine anchored to citable standards and exercised
on real data" — but the φ-table is still **0% signed off** by anyone who runs a
book, and `audit --signoff-status` still reports that plainly. External artifacts
raise the floor; only a desk raises the ceiling.

---

## 7. Pipeline conventions

These conventions are pinned by pipeline tests and gate behaviour. The citations
tell you *why* the refusals exist.

### 7.1 Return conventions

Arithmetic simple returns `r_t = (P_t - P_{t-1}) / P_{t-1}` and log returns
`ℓ_t = ln(P_t / P_{t-1})` are different estimators of the same object. They yield
different sample covariances even on identical prices. The pipeline takes
`convention` as a required argument with no default because choosing one silently
would be a semantic claim about data the system never saw.

- [STANDARD] Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets*
  (1997), Ch. 1 — definitions and the non-interchangeability of simple vs
  continuously compounded returns.

Tests: `test_arithmetic_and_log_returns_give_different_covariance` in
`tests/test_fin_horizon.py`; unstated convention → `FH-RETCONV`.

### 7.2 Horizon and time scaling

`Horizon` records the estimation frequency of a number (daily, monthly, …). The
`HORIZON` gate refuses to add or optimize with mismatched frequencies rather than
convert silently. When a supplied JSON file includes `expected_returns`, the
forecast's frequency and measure must be declared explicitly as `mu_periodicity`
and `mu_measure` in the payload or at the call site — the extractor will not
inherit Σ's horizon or measure as a silent claim about α. Volatility scales
approximately with √T under standard aggregation assumptions; variance scales
with T.

- [STANDARD] Andersen, Bollerslev, Christoffersen & Diebold, *Financial Risk
  Measurement for Financial Risk Management* (in *Handbook of Economic Forecasting*,
  2011) — volatility aggregation and scaling.
- [STANDARD] J.P. Morgan / Reuters, *RiskMetrics Technical Document* (1996) — the
  √252 daily-to-annual convention used throughout `fin/stats.py` scaling laws
  (cross-ref §4 EWMA entry).

Tests: `tests/test_fin_horizon.py`; supplied-risk-model horizon mismatch in
`tests/test_fin_pipeline_risk_model.py` and `benchmarks/research_validation.py`.

### 7.3 Physical vs risk-neutral measure

`Measure.PHYSICAL` (P) denotes moments estimated from realized history or stated
physical forecasts. `Measure.RISK_NEUTRAL` (Q) denotes moments implied from
derivative prices. Adding a P variance to a Q variance is dimensionally valid and
still wrong — the `MEASURE` gate refuses the mixture.

- [STANDARD] Hull, *Options, Futures, and Other Derivatives* — P for historical
  moments, Q for option-implied quantities.
- Cross-ref §3 Breeden-Litzenberger for the link between Q and the risk-neutral
  density extracted from option prices.

Tests: `tests/test_fin_measure.py`; supplied measure mismatch in
`tests/test_fin_pipeline_risk_model.py`.

### 7.4 Mean-variance objective and risk aversion

The textbook objective `max μᵀw − (λ/2) wᵀΣw` type-checks only when λ carries
units of RATE/VARIANCE (exchange rate between return and risk), not when λ is
treated as a dimensionless scalar.

- [STANDARD] Markowitz (1952), *Portfolio Selection* — already listed in §4;
  the dimensional reading follows from treating return (RATE) and variance
  (VARIANCE) as distinct quantities in `fin/algebra.py`.

Tests: dimensional homogeneity in `tests/test_fin_algebra.py`; mean-variance
translation in `tests/test_fin_translator.py`.

### 7.5 Supplied vendor covariance and `asset_order`

When Σ is supplied rather than estimated in-pipeline, row/column `i` binds to
`asset_order[i]`. Omitting order or misaligning it against the book is the silent
covariance misbind this boundary exists to stop. Origin is always `SUPPLIED`; the
payload cannot claim the system estimated the matrix.

- [BACKGROUND] [Barra Global Equity Risk Model Handbook](https://www.alacra.com/alacra/help/barra_handbook_gem.pdf)
  — vendor risk models bind exposures and covariances by instrument identifier
  (cross-ref §2 factor-model background).

Tests: `tests/test_fin_risk_model_input.py`, `tests/test_fin_pipeline_risk_model.py`.

### 7.6 KKT verification of QP solutions

After translation, `fin/solver.py` solves convex QPs and checks Karush-Kuhn-Tucker
conditions independently of the search path. `SolveResult.solved` is true only when
the program lowered in full and the point passed KKT.

- [STANDARD] Boyd & Vandenberghe, *Convex Optimization* (2004), Ch. 5 — KKT
  conditions for convex problems.

Tests: `tests/test_fin_solver.py`, `tests/test_fin_solver_honesty.py`.
