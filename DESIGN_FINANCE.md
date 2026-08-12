# Wellformed — Design

**Deterministic translation of portfolio composition into formal optimization algebra, with a machine-checked verification shell and an agentic proposal layer.**

Author: Om Patel. Companion to [README.md](README.md), [STATUS.md](STATUS.md) and [REFERENCES.md](REFERENCES.md).

---

## 1. The method

This system is built on six parts:

1. A **typed intermediate representation** that makes every implicit thing explicit,
   extracted once at a trusted boundary.
2. A **mapping table φ** asserting that a source symbol and a target symbol denote
   the same object, annotated with confidence.
3. An **admission gate** that refuses anything the table does not cover exactly.
4. A **deterministic emitter** — pure substitution, no search, no sampling.
5. A **machine-checked shell** that re-verifies properties of the output on every
   single item.
6. A **certificate** that states precisely what was checked and what was merely
   assumed.

None of those six are about Lean. Applied to finance they become:

| Part | Here | Job |
|---|---|---|
| Typed IR | `fin/ir.py` → `PortfolioBlueprint` | Every implicit thing made explicit |
| Trusted extraction | `fin/extractors.py` | Crossed exactly once, never re-read |
| φ | `fin/phi_fin.py` → `PhiFin` | Finance vocabulary → statistical primitives |
| Admission gate | `fin/checker.py` | admitted / degraded / rejected |
| Deterministic emitter | `fin/translator.py` | Blueprint → `Program` |
| Target language | `fin/algebra.py` | Expression AST typed on `Dim` × `Measure` |
| Machine-checked shell | `fin/verifier.py` | Nine gates (`DIM`, `MEASURE`, `HORIZON`, …) |
| Certificate | `fin/verifier.py` → `Certificate` | Verified vs assumed, stated separately |
| Regression surface | `Program.canonical_form()` | Deterministic, hashed, replayable |
| Training lowering | `fin/tensor.py` | Frozen schema; verified programs only |
| Coverage recovery | `fin/agent.py` | Proposes; never disposes |

Two components have no counterpart in the original, and both are informative.
`PSD` and `FEAS` exist because financial objects can be syntactically perfect and
numerically nonsense — a covariance matrix that isn't one, a constraint set that's
empty — whereas a well-typed theorem statement cannot be "numerically" wrong. And
`fin/agent.py` exists because financial vocabulary is *unbounded and idiosyncratic*
in a way a theorem library's namespace is not: Mathlib has 210,000 theorems over a
finite, stable set of type constructors, while every brokerage invents a new way to
write "bond."

The Lean/Rocq code is not part of this repository. It remains in git history at
commit `ab50153`.

---

## 2. The core claim, stated precisely

For a portfolio whose vocabulary is entirely covered by φ and whose conventions are fully stated, `fin/translator.py` emits a `Program` that is:

1. **dimensionally homogeneous** — no expression adds a rate to a variance, or divides an annual figure by a daily one (`DIM`);
2. **shape-consistent** — every parameter block agrees with n and with the asset ordering (`SHAPE`);
3. **numerically well-posed** — Σ is a genuine covariance matrix, and the certificate distinguishes positive-definite from PSD-but-singular (`PSD`);
4. **free of three specific degeneracies** — no inert constraints, no collapsed decision coordinates, no dimension loss versus the book (`FIN-VAC`, `FIN-BND`, `FIN-ARITY`);
5. **not detectably infeasible** under necessary budget/box/group conditions (`FEAS`);
6. **deterministic** — identical input yields byte-identical canonical form and content hash.

And that is the whole claim. It is deliberately narrow: everything outside it is stated as an assumption rather than smuggled in as an implication.

### What it is emphatically not

- **Not a claim that the program is well-posed as an investment problem.** Σ can be a flawless covariance matrix and a terrible forecast.
- **Not a claim about the optimum.** A program certificate says nothing about any allocation. `fin/solver.py` can solve a *verified* program and issue a separate, narrower claim: `SolveResult.solved` is true only when the program lowered in full and the point passed KKT verification — a statement about the program as written, never about the market.
- **Not a claim that the mandate was correctly understood.** That reduces to φ, which is hand-audited.

`Program.assumptions` is the honest marker for "this is a statement, and here is what it rests on."

---

## 3. The design decisions that carry the weight

### 3.1 Splitting overloaded words instead of resolving them

This is the single most important design decision, and it comes from the domain.

A symbol in a formal library means one thing. Finance's **"volatility"** does not. It may be the sample standard deviation of arithmetic returns or of log returns; annualized by √252 or √260 or not at all; computed with an *n* or *n−1* denominator; equally weighted or EWMA; realized or implied. Those are different numbers. A model trained on a corpus where "volatility" silently means five things has learned the average of five estimators and will present it with confidence.

So `PhiFin.STAT_MAP` deliberately contains entries like:

```python
"volatility":          UNKNOWN   # AMBIGUOUS: sample vs EWMA vs implied
"realized volatility": EXACT     # requires periodicity, return_convention
"risk":                UNKNOWN   # variance? vol? VaR? CVaR? drawdown? tracking error?
"var":                 UNKNOWN   # Value-at-Risk or variance — one acronym, two objects
```

A mandate reading "minimize risk" is **rejected**, not interpreted. `tests/test_fin_pipeline.py::test_ambiguous_mandate_is_refused_not_guessed` locks this in. This costs coverage deliberately.

### 3.2 Required conventions with no defaults

`from_returns_panel()` takes `convention` and `periodicity` as **required keyword arguments with no default**. A default would be a silent semantic assumption of exactly the kind §4 warns about.

The canonical instance is arithmetic vs log returns. Both produce a valid covariance matrix. Both pass `PSD`, `DIM`, `SHAPE`, and `FEAS`. Both yield a solvable minimum-variance program. They give different answers. `test_arithmetic_and_log_returns_give_different_covariance` demonstrates the divergence numerically rather than asserting it, so the gate is not theatre.

The same rule governs the second door into the trusted boundary. `from_risk_model()` accepts a Σ this system did **not** estimate — a vendor matrix, an options-desk implied covariance — and takes `convention`, `periodicity` and `measure` as required keyword arguments for a stronger version of the same reason: these are numbers nobody here computed, so a default would be a claim about data the pipeline never saw. `mu_periodicity` and `mu_measure` let the supplied expected returns differ from Σ's, because daily vendor risk against a monthly physical alpha is routine on a real desk, and `MEASURE` and `HORIZON` refuse the combination rather than converting it. Three consequences are deliberate and each is a refusal: a matrix that is not positive semidefinite is reported by `PSD`, never repaired; an asymmetric one is refused, never symmetrised; and `asset_order` must be stated *inside the payload* and match the book exactly, because binding vendor rows positionally is the silent misbind this boundary exists to stop. Origin on this path is always `SUPPLIED` and the payload cannot overwrite it — otherwise an input file could make the certificate claim this system estimated numbers it only received.

`fin/pipeline.py` exposes the door as `run(risk_model=...)` and `fin_translate.py translate --risk-model`, and refuses `returns` and `risk_model` together: with both present, which Σ reached the certificate would depend on a precedence rule nobody declared.

### 3.3 Dimensional analysis as the type system

`Dim` (SCALAR / RATE / VARIANCE / VOLATILITY / MONEY / RATE_PER_VARIANCE) is the type checker, and it earns its place immediately. Consider the textbook mean-variance objective:

```
maximize   μᵀw − (λ/2)·wᵀΣw
```

`Dot(mu, w)` has dimension RATE. `Quad(Sigma, w)` has dimension VARIANCE. `BinOp(SUB, RATE, VARIANCE)` returns `Dim.INVALID`. **The textbook objective does not type-check** — and it shouldn't, until λ is pinned down, because λ is precisely the quantity carrying units of RATE/VARIANCE that makes the subtraction meaningful.

Most implementations hardcode `lambda = 1.0`, quietly asserting a specific and usually unexamined risk preference. `fin/translator.py` instead requires λ explicitly; absent it, it emits **minimum-variance** and records the substitution in `assumptions`. A dimensional type system turns "we forgot to ask about risk tolerance" from an invisible default into a compile error. `test_rate_minus_variance_is_dimensionally_invalid` pins it.

### 3.4 The three anti-pattern screens, ported by analogy

| Parent | Here | The economic content |
|---|---|---|
| **EQ-VAC** vacuous self-equality `x = x` | **FIN-VAC** inert constraint | `sum(w) ≤ 10⁹` under a budget of 1 looks like risk control on a compliance report and constrains nothing |
| **EQ-BND** two binders under one name | **FIN-BND** duplicate instrument | Two lots of AAPL collapsing into one coordinate silently sums two books into one variable |
| **EQ-ARITY** type variable lost | **FIN-ARITY** positions dropped | A program over 40 of 50 holdings optimizes a sub-portfolio while claiming to describe the portfolio — strictly weaker, invisible once the blueprint is out of scope |

Each is a way to produce something that looks right and says less than it claims. That is what the original's screens catch too.

### 3.5 A three-way admission verdict

The parent's checker is binary. This one returns ADMITTED / **DEGRADED** / REJECTED, because financial data degrades gracefully in a way theorem statements do not. A portfolio with holdings but no return history genuinely supports exposure, budget, and concentration constraints — just not variance objectives.

Rather than reject it, `AdmissionChecker` admits it to a restricted target and records exactly which objectives became unavailable and why. The restriction is then **visible on the certificate** rather than inferred from a missing field. `degraded_admission` is feature index 39 in the tensor schema, so a downstream model can condition on it.

### 3.6 Feasibility: a necessary-condition check, labelled as such

`FEAS` checks budget-vs-box, partition group caps/floors against the budget, direct floor/cap contradictions, and disjoint child floors beneath a parent cap. When overlapping child floors under a cap cannot be proved by those bounded checks, it refuses certification rather than treating "no heuristic found" as feasibility. It is **not** a full LP solve — a simplex implementation in stdlib would be a large trusted component of its own, which would undercut the point.

So the gate reports: *"no contradiction detected among budget, box, and group conditions (necessary conditions only — not a full feasibility proof)."* Passing means "no contradiction found," not "feasible."

It still catches the mandates that actually break. Demo case C: three positions, each capped at 20%, budget 100%. 3 × 20% = 60% < 100%. The program is dimensionally sound, structurally valid, and unsatisfiable. Nothing about its syntax reveals that. Only the gate does — and the exporter then refuses to emit it as training data.

### 3.7 The agent proposes; the kernel disposes

The deterministic kernel refuses a lot of real input, correctly. `fin/agent.py` closes the coverage gap without dissolving the guarantee, under one rule enforced in code:

- An agent produces a **`Proposal`** — a subject, a proposed primitive, a confidence, and a list of **evidence strings an auditor can check**.
- Proposals are `AUTO_ACCEPTED` only above a deliberately high bar (0.92), `NEEDS_CONFIRMATION` otherwise, or `REJECTED`.
- **`LLMProposer` can never auto-accept.** Its confidence is hard-capped at 0.90, below the threshold, in the adapter — not in the prompt, not by trusting the model.
- Accepted proposals are written to the **blueprint**, never to `PhiFin`. `test_agent_never_mutates_the_phi_table` enforces this.
- Every application leaves an `FH-AGENT` hazard recording the proposer, confidence, and full evidence chain.

The asymmetry between lexical and model proposals is deliberate. Lexical evidence — *"contains 'nts', 'sr secured': fixed-income naming morphology"*, *"price 98.75 lies in the 90–115 band typical of bonds quoted as a percentage of par"* — is checkable by inspection. A model's self-reported confidence is not calibrated against a specific desk's vocabulary, and the failure it produces is a well-formed, gate-passing, wrongly-classified position: invisible downstream, systematic, and exactly the failure mode §4 is about.

**The gates never consult the agent.** A verified certificate means what it meant before. The agent changes *coverage*, not *assurance*, and the certificate distinguishes agent-assisted mappings from table-native ones so the two are never confused.

**And the agent is off the critical path.** `pipeline.run` defaults to `use_agent=False`; the CLI requires an explicit `--agent`. Batch and corpus runs therefore see only native φ mappings. More fundamentally: **agent proposals do not affect admission at all until the mapping is signed off into φ.** The admission checker derives vocabulary coverage from `PhiFin` directly, so a book whose asset classes lack φ entries stays REJECTED whether or not the agent classified them — what the agent produces is an evidence-backed triage queue (`applied` on the blueprint for audit, `pending` for sign-off), and human sign-off into φ is the only path to admission.

### 3.8 The tensor schema is frozen and hashed

The reason to build any of this is to train models on portfolio structure, and that only works if feature index *k* means the same thing in every record, forever. So `fin/tensor.py`:

- declares the schema **once**, positionally, with a version string;
- **appends, never inserts**;
- **hashes** the schema into every record, so records encoded under different schemas cannot be silently mixed;
- **refuses to export unverified programs** — an unverified program is a diagnostic, not training data, and exporting it teaches a model to reproduce the defect. (`require_verified=False` exists for deliberately-labelled negative sets.)
- **binds the certificate to the data it verified** — export checks `cert.program_hash == prog.content_hash()` (and the blueprint hash when available), and those hashes cover the bound numbers: Σ, μ, asset order, every parameter block. A program mutated after verification, or a certificate borrowed from a different program, is refused unconditionally — even for negative sets.

Silent schema drift is to a training corpus what a wrong φ entry is to a translation: invisible, systematic, fatal.

---

## 4. Trusted Computing Base

Following README §1.5. Drawing this line explicitly is what lets the strong parts stay strong.

### TRUSTED — hand-audited, not machine-checked

1. **φ entry semantic correctness** (`fin/phi_fin.py`). The shell checks a mapping *exists* and is `EXACT`. It does not check that `"realized volatility"` denotes the estimator the desk actually used. One wrong `EXACT` entry yields programs that are dimensionally sound, feasible, gate-passing, and false — across every portfolio using that term.
2. **Extractor fidelity** (`fin/extractors.py`). Everything downstream is consistent *with the blueprint*. A dropped position or mis-parsed currency propagates silently; there is no round trip to the source document.
3. **Statistical adequacy.** Σ and μ are sample moments, or — on the supplied path (§3.2) — numbers a vendor computed by a method outside this system's evidence entirely, recorded as `SUPPLIED` with the caller's provenance label. `PSD` checks Σ is a valid covariance matrix, not a good forecast. Stationarity is assumed and is routinely false in the tails — which is when it matters.
4. **Solver behaviour.** A program certificate says nothing about optimality or realizability. The solver's own claim (`SolveResult.solved`) is checked against the KKT conditions independently of the search, requires the program to have lowered in full, and refuses unverified programs by default — but the KKT check itself is trusted numerics.

### MACHINE-CHECKED SHELL — re-run per portfolio

`DIM` · `MEASURE` · `HORIZON` · `SHAPE` · `PSD` · `FIN-VAC` · `FIN-BND` · `FIN-ARITY` · `FEAS` — see §2.

### Worked example of why the boundary matters

A desk reports "volatility" as an EWMA estimate with λ = 0.94, but the φ entry maps the bare word to `VOL_SAMPLE` (equally-weighted sample). The resulting Σ is symmetric, positive definite, correctly shaped, dimensionally consistent, and produces a feasible minimum-variance program that passes **every gate**. It is also systematically wrong about recent risk — understating it after a calm period, overstating it after a shock — in precisely the regime where the allocation matters most.

No gate can catch this. It is caught by auditing the φ entry, which is why `"volatility"` is marked `UNKNOWN` and the qualified forms carry `requires=("periodicity", "return_convention")`. The design response to an unfixable class of error is to **refuse the ambiguous input**, not to guess well.

---

## 5. Running it

```bash
python3 fin_translate.py demo        # three worked cases: verified / escalated / gate-failed
python3 fin_translate.py audit       # φ-table audit: ambiguous and PARTIAL entries
python3 fin_translate.py schema      # the frozen 40-feature tensor schema
python3 -m pytest tests/test_fin_pipeline.py -q    # 70 tests

python3 fin_translate.py translate holdings.csv \
    --mandate "Long only and fully invested. Keep Technology under 30%. Minimize portfolio variance." \
    --returns returns.json --convention arithmetic --periodicity daily \
    --json --out result.json

# A covariance this system did not estimate. --measure has no default; asset_order
# lives inside vendor.json and must match the book. Mutually exclusive with --returns.
python3 fin_translate.py translate holdings.csv \
    --mandate "Long only and fully invested. Mean variance." \
    --risk-model vendor.json --convention arithmetic --periodicity daily --measure P \
    --mu-periodicity monthly --risk-aversion 2.5      # fails HORIZON, by design
```

### The three demo cases

**A — clean input.** Six positions, stated conventions, well-posed mandate. ADMITTED, all nine gates pass, 40-feature tensor exported.

```
min_w  wᵀΣw
s.t.   w ≥ 0                    (long_only)
       1ᵀw = 1                  (budget)
       g_technologyᵀw ≤ 0.4     (technology_cap)
       g_governmentᵀw ≥ 0.1     (government_floor)
```

**B — messy vocabulary, ambiguous mandate.** `"Sr Secured Nts"` and `"Precious Metals Trust"` have no φ entry; `"minimize risk"` is refused. The agent proposes BOND at 0.54 (with morphological and price-band evidence) and FUND at 0.20 — both below the auto-accept bar, both escalated for sign-off. REJECTED, with a precise, actionable list of what a human must resolve.

**C — contradictory mandate.** 3 positions × 20% cap vs a 100% budget. Six gates pass; `FEAS` fails with *"budget 1 unreachable: 3 assets capped at 0.2 each sum to at most 0.6."* No tensor emitted.

---

## 6. Limitations

Bounding what this does and does not establish, in the spirit of README §6.5.

- **The certificate claims a statement, not a solution.** The program certificate is about the *statement* of the allocation problem. Solving is a separate act with its own separate claim: `fin/solver.py` refuses unverified programs, and reports `solved` only for a full lowering that passed independent KKT verification.
- **Trusted base is hand-audited.** Faithfulness rests on φ and the extractor. See §4.
- **`FEAS` is a necessary-condition check**, not a feasibility proof. Nonlinear constraints (L1 turnover) are recorded structurally and not expanded.
- **`condition_number_log` is a proxy** — log₁₀(max diag / min positive diag), exact for diagonal matrices, monotone in the quantity that matters. A true condition number needs an eigendecomposition, which stdlib does not provide.
- **Coverage is over a deliberately restricted core.** Nine asset primitives, ~20 statistical primitives, ~15 intent rules. Multi-leg derivatives, look-through on funds, securities lending, and cross-currency hedging are rejected by construction rather than approximated.
- **Agent coverage is bounded by evidence quality.** The lexical proposer works on naming morphology. It will not classify an internal instrument code, and it correctly declines rather than guessing.
- **Single-period, single-currency-base.** Multi-period and multi-currency programs are out of scope for the current release.

---

## 7. Where this goes next

In rough order of value:

1. **Populate φ from a real vocabulary.** The tables here are a working skeleton. The audit report (`fin_translate.py audit`) is the artifact to review with a desk — that conversation *is* the trusted-base audit, and it is the highest-leverage hour anyone can spend on this system.
2. **Corpus generation at scale.** The point of the tensor export is volume: run thousands of portfolio/mandate pairs, keep only verified programs, and you have a training set where every record is a *provably well-formed* allocation problem — which is a materially different asset from scraped data.
3. **Additional solver backends.** `Program.to_dict()` is solver-agnostic and `fin/solver.py` handles convex QPs; emitting CVXPY or OSQP for the nonlinear cases (Sharpe, L1 turnover) is a mechanical lowering.
4. **Confirmation UI for agent escalations.** Case B's pending proposals are the natural human-in-the-loop surface, and confirmed proposals are exactly the queue of candidate φ entries.

---

## 8. Files

| Path | Lines | Role |
|---|---|---|
| `fin/ir.py` | ~330 | `PortfolioBlueprint`, conventions, fingerprint, content hash |
| `fin/phi_fin.py` | ~400 | φ: finance vocabulary → statistical primitives; hazard rules |
| `fin/extractors.py` | ~420 | CSV / JSON / returns panel / mandate text → IR (**trusted**) |
| `fin/checker.py` | ~180 | Three-way admission gate |
| `fin/algebra.py` | ~400 | Expression AST with `Dim`, `Program`, LaTeX + dict rendering |
| `fin/translator.py` | ~330 | Deterministic blueprint → `Program` |
| `fin/verifier.py` | ~380 | Nine gates (`DIM`…`FEAS`, incl. `MEASURE` and `HORIZON`), `Certificate`, stdlib Cholesky |
| `fin/tensor.py` | ~330 | Frozen 40-feature schema, dense blocks, export refusal |
| `fin/agent.py` | ~420 | `Proposal` / `Proposer` / `LexicalProposer` / `LLMProposer` / loop |
| `fin/pipeline.py` | ~180 | End-to-end orchestration |
| `fin/demo.py` | ~180 | Three worked cases |
| `fin_translate.py` | ~140 | CLI: `demo`, `translate`, `audit`, `schema` |
| `tests/test_fin_pipeline.py` | ~600 | 70 tests, weighted toward rejection paths |

Stdlib only, matching the original project's zero-dependency policy. Python ≥ 3.11.

---

## 9. Factor structure and forward-looking families

Added after the initial build, when both families were left deliberately empty
rather than faked. Formulas were verified against published sources before
implementation; the sources are listed at the end of this section.

### 9.1 Why these two needed a linear algebra layer

`fin/linalg.py` implements a cyclic Jacobi eigensolver and a multivariate OLS
routine, stdlib only. Both are genuinely trusted components, so they are tested
against matrices with analytically known spectra rather than against themselves:

| Case | Known answer | Verified |
|---|---|---|
| `[[2,1],[1,2]]` | eigenvalues 3, 1; eigenvectors `(1,±1)/√2` | to 1e-12 |
| `[[a,b],[b,a]]` | eigenvalues `a+b`, `a-b` | 4 parameterizations |
| any 2×2 symmetric | `(tr ± √(tr²-4det))/2` | to 1e-12 |
| rank-one `vv'` | one non-zero eigenvalue `= ‖v‖²` | to 1e-10 |
| any symmetric | `Σλ = tr`, `Πλ = det`, `A = VΛV'`, `Av = λv` | to 1e-9 |
| noiseless OLS | exact coefficient recovery, `X'e = 0` | to 1e-10 |

The Jacobi rotation angle is `θ = ½·atan2(2a_pq, a_qq - a_pp)`, which follows from
setting the (p,q) entry of `JᵀAJ` to zero. Convergence is quadratic.

This also upgrades `condition_number` from the diagonal-ratio proxy used in
`fin/tensor.py` to the true spectral `λ_max/λ_min` — which matters because a
minimum-variance optimizer loads onto the *smallest* eigenvalue, the direction the
sample estimates worst.

### 9.2 Factor structure (`fin/factors.py`)

The decomposition, standard in commercial risk models:

```
Σ = B Ω Bᵀ + Δ
```

`B` is n×k loadings, `Ω` the k×k factor covariance, `Δ` diagonal specific
variances. This replaces `n(n+1)/2` free parameters with `nk + k(k+1)/2 + n`, which
is the whole reason factor models exist — the sample covariance for 100 assets has
5,050 parameters and 250 days of data cannot estimate them.

For a portfolio `w`: exposures `b_p = Bᵀw`, systematic variance `b_pᵀΩb_p`,
specific variance `wᵀΔw`. **The systematic/specific split is what makes
factor-neutral mandates expressible** — "beta-neutral" is `b_p[market] = 0`, a
linear constraint on `w` that drops straight into the optimization algebra.

Two identities anchor the tests, and each catches errors a single-estimator test
would miss because both sides would have to be wrong identically:

- `wᵀ(BΩBᵀ + Δ)w` equals the systematic-plus-specific decomposition (1e-14)
- per-factor Euler contributions sum exactly to systematic variance (1e-15)
- a one-factor loading equals the CAPM beta `cov(r,m)/var(m)` (1e-9)

PCA additionally gives Meucci's **effective number of bets** — the entropy of
principal-component risk shares. Its diagnostic value is the gap from `EFF_N`:
eight near-perfectly-correlated names give an effective holdings count of 8.0 and
an effective bet count below 1.5. Many holdings, one bet.

### 9.3 Forward-looking (`fin/implied.py`)

Categorically different from everything else in the library: these extract the
market's risk-neutral view from option prices rather than estimating a property of
a realized sample. Three consequences, and they are why `implied volatility`
stays AMBIGUOUS in the vocabulary:

1. **Model-dependent.** Implied vol is not a measurement; it is the number you must
   put into Black-Scholes to recover the observed price.
2. **Not a single number.** It varies by strike (smile) and expiry (term structure).
3. **Risk-neutral, not real-world.** It exceeds subsequent realized volatility on
   average — the variance risk premium — so it is a biased forecast, not a noisy one.

Nothing here composes with the historical covariance matrix; the objects live in
different probability measures.

Implied vol inversion is Newton-Raphson on vega with a bisection fallback, since
Newton fails where vega collapses (deep ITM/OTM, near expiry). Initial guess is
Brenner-Subrahmanyam, `σ ≈ √(2π/T)·C/S`.

Verified against Hull's textbook case (S=42, K=40, r=10%, σ=20%, T=0.5 → call 4.76,
put 0.81), the closed-form ATM zero-rate identity `C = S(2N(σ/2)−1)`, exact
put-call parity to 1e-10 across four parameter sets, Greeks against numerical
derivatives, and round-trip inversion across six parameter sets and five
volatilities.

Breeden-Litzenberger, `f(K) = e^{rT}·∂²C/∂K²`, is checked by a genuine round trip
through two independent pieces of mathematics: generate call prices from
Black-Scholes at a known σ, extract the density by second difference, and confirm
it matches the lognormal density Black-Scholes assumes (1e-4 across the body).
The density integrates to 1 (1%), its mean equals the forward (1%), and its tail
probability matches `N(-d₂)` (1%).

### 9.4 A bug the tests found, and what it changed

Testing deep-OTM inversion surfaced a real defect. A 100/250 call with five days to
expiry prices to **exactly 0.0** in double precision. The original code hit its
"price equals intrinsic" branch and returned `σ = 0.0, converged = True`.

That is a fabricated number. The correct statement is that the quote is consistent
with *every* volatility in an interval — below some `σ_max` the time value is
smaller than double precision can represent. The fix bisects for `σ_max` and
returns `NaN` with the interval exposed as `sigma_upper_bound`, plus an `identified`
property so callers can branch on it.

Investigating further showed the naive answer was wrong in a second case too: a
deep in-the-money call priced at intrinsic is *also* unidentified, over `[0, 0.057]`.
A price at intrinsic **never** identifies volatility as a point. The interval width
is the diagnostic — 0.52 for the far-OTM case versus 0.057 for the deep-ITM one.

This is the same discipline as refusing ambiguous vocabulary, applied to numerics:
returning 0.0 would have put a confident, wrong volatility into a risk system with
nothing to flag it.

### 9.5 Sources consulted

- Jacobi eigenvalue algorithm — rotation angle and quadratic convergence:
  [HMC lecture notes](https://pages.hmc.edu/ruye/MachineLearning/lectures/ch1/node2.html),
  [Trefethen & Bau Lecture 30](https://www.cs.cmu.edu/afs/cs/academic/class/15859n-f16/Handouts/TrefethenBau/EigenAlgorithms-30.pdf)
- Fama-French specification and residual/specific risk:
  [Corporate Finance Institute](https://corporatefinanceinstitute.com/resources/valuation/fama-french-three-factor-model/),
  [Bogleheads](https://www.bogleheads.org/wiki/Fama_and_French_three-factor_model)
- `Σ = BΩBᵀ + D` factor covariance decomposition:
  [MOSEK Portfolio Optimization Cookbook §5](https://docs.mosek.com/portfolio-cookbook/factormodels.html),
  [Zivot, factor model risk analysis](https://faculty.washington.edu/ezivot/research/factormodelrisklecture_handout.pdf)
- Implied volatility inversion, Newton/vega limitations and hybrid bisection:
  [Interactive Brokers Quant](https://www.interactivebrokers.com/campus/ibkr-quant-news/implied-volatility-formulation-computation-and-robust-numerical-methods/),
  [review of implied volatility calculation, ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0377042717300602)
- Brenner-Subrahmanyam ATM approximation:
  [SpotGamma](https://support.spotgamma.com/hc/en-us/articles/15246449280787-Brenner-and-Subrahmanyam-Approximation)
- Breeden-Litzenberger risk-neutral density and butterfly approximation:
  [Quant Finance with Python](https://sungchullee.github.io/financial_math_book_writing/ch12/model_free_results/breeden_litzenberger_formula/),
  [Bocconi Students Investment Club](https://bsic.it/risk-neutral-density-estimation-from-option-prices/)


---

## 10. Measure as the second axis of the type system

Added to close the gap named at the end of §9: implied volatility resolved to
nothing, because it "does not compose" with the historical covariance matrix.

### 10.1 The reframe

That refusal conflated three independent problems:

| Problem | Why it blocks |
|---|---|
| **A. Not a single number** | a scalar is an unnamed projection of a strike × expiry surface |
| **B. Different measure** | Q and P answer different questions |
| **C. Does not fill a Σ** | you get variances, not correlations; swapping diagonals may not even be PSD |

Once implied volatility is typed *fully* — as `(measure, horizon, strike-coordinate)`
rather than as a bare number — it composes with anything sharing those coordinates.
The refusal was never fundamental. **The type was underspecified.**

This section implements the fix for **B**. A and C remain open (see §10.5).

### 10.2 What was built

`Measure ∈ {PHYSICAL, RISK_NEUTRAL, NEUTRAL, MIXED, INVALID}`, orthogonal to `Dim`,
carried by every expression node and propagated by `combine_measures`:

- **NEUTRAL is the identity** — weights, counts and indicator vectors inherit the
  other operand's measure, which is what makes `wᵀΣw` a physical variance when Σ is
  physical.
- **Same measure is preserved**; P and Q together are **INVALID**.
- **MIXED** is the result of a *deliberate* crossing — the variance risk premium
  `σ²_Q − σ²_P` is defined as a difference across measures, so it can be neither P
  nor Q. It stays MIXED under further arithmetic rather than degrading to INVALID:
  legitimate to report, illegitimate to optimize against, and the gate enforces
  exactly that asymmetry.

`fin/verifier.py::_gate_measure` rejects mixed objectives, mixed constraints,
cross-measure comparisons, and MIXED-as-program-input — naming the offending
parameters (`Sigma:P, Sigma_Q:Q`) rather than reporting an abstract conflict.

### 10.3 Why this gate earns its place

`tests/test_fin_measure.py::test_dimensionally_valid_but_measure_invalid` is the
argument. Adding a historical variance to an implied variance gives an expression
that is:

- dimensionally impeccable — both terms are `VARIANCE`, so **DIM passes**
- shape-consistent — **SHAPE passes**
- built from two symmetric positive-definite matrices — **PSD passes**
- perfectly feasible — **FEAS passes**

Every gate that existed before this one reports success. It is still a silent
mixture of two distributions, and an optimizer built on it systematically
over-hedges, because implied volatility exceeds realized volatility by the variance
risk premium — typically 2 to 4 volatility points on equity indices, essentially
always.

Nothing else in the pipeline can see that error. This is the same argument as
`FEAS` catching a mandate that is syntactically valid and unsatisfiable: a whole
error class that is invisible to every other check.

### 10.4 Estimator tagging

All 78 estimators now carry a measure: 65 PHYSICAL, 6 RISK_NEUTRAL, 6 NEUTRAL,
1 MIXED, 0 INVALID.

`Estimator.composes_with(other)` exposes the check *before* an expression is built
rather than after. `VOL_SAMPLE.composes_with(IMPLIED_VOL)` is `False`;
`HHI.composes_with(anything)` is `True`, because concentration describes the
portfolio's shape rather than the distribution of its returns.

Two tagging decisions worth noting:

- **`PC_PARITY_GAP` is NEUTRAL.** Put-call parity is a static-arbitrage identity
  that holds under every measure — which is what "model-free" actually means.
- **`VRP` is MIXED, not Q.** It is the one estimator defined *as* a measure
  crossing.

Measure is part of `Program.canonical_form()`, so a P-program and an otherwise
identical Q-program hash differently. Without that, the two would be
indistinguishable in the regression baseline and in any training corpus keyed on
the hash.

### 10.5 What this does not do

The gate **prevents** misuse of implied information; it does not **enable** its
use. Deliberately — those are separate builds, and the preventive one is worth
having on its own.

Still open, in rough order of value:

1. **`VolSurface` as a first-class IR object** (problem A). Strike × expiry grid
   with *named* projections — `atm(T)`, `at_delta(-0.25, T)`, `vix_style(T)`. Then
   `implied volatility` stays ambiguous while `ATM 30-day implied volatility`
   resolves EXACTly, the same way `realized volatility` requires a periodicity.

2. **Implied correlation → a genuine Σ_Q** (problem C). Invert the one-factor
   dispersion identity from index and constituent implied vols:

   ```
   ρ_imp = (σ²_index − Σᵢ wᵢ²σᵢ²) / ((Σᵢ wᵢσᵢ)² − Σᵢ wᵢ²σᵢ²)
   ```

   giving `Σ_Q[i][j] = σᵢσⱼρ_imp` off-diagonal. Every entry is Q, so it composes
   with itself and passes the MEASURE gate — a complete forward-looking risk model
   with no mixing. PSD whenever `ρ ≥ −1/(n−1)`, which is checkable.

3. **Explicit Q→P conversion via the VRP.** `σ²_P = σ²_Q − VRP̂`, with the result
   tagged P and the conversion recorded in `assumptions`. This is the legitimate
   bridge, and also the weakest link: a VRP estimated over a calm period is badly
   wrong in a crisis, precisely when it is being relied on. It should report an
   interval rather than a point, following the discipline arrived at for
   unidentified implied volatility in §9.4.

No amount of this machinery makes implied volatility an unbiased risk forecast.
The variance risk premium is structural — option sellers are paid for bearing crash
risk. What the type system does is make the bias **explicit and typed** rather than
silent.
