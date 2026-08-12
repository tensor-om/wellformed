# Wellformed — Status and Gap Analysis

*Last measured: 1,110 tests passing, 91% line coverage across `fin/`, `mypy --strict` clean, 106/106 replay cases matching baseline, research_validation 20/20, admission study 131 cases (see `benchmarks/admission_study_report.json` for live verdict/outcome counts).*

---

## 1. The goal, restated

**Convert portfolio composition and the statistical language used to describe it
into formal mathematics that can train AI models.**

Three verbs, and they are not equally hard:

1. **Convert** — take holdings, a return history, and a free-text mandate; emit a
   formal optimization program plus a full statistical profile.
2. **Formalize** — every number carries its definition, its units, its measure,
   its scaling law, its assumptions, and the conditions under which it silently
   fails.
3. **Train** — emit a fixed-schema tensor, and emit it *only* for programs that
   passed verification, so a corpus contains no examples of the defects the
   system exists to catch.

The organizing principle throughout: **refuse rather than guess.** Ambiguous
vocabulary, unstated conventions, and unidentified numerics are rejected, not
approximated. Coverage is traded for assurance deliberately.

---

## 2. What exists

| Module | Lines | Cover | Role |
|---|---:|---:|---|
| `fin/ir.py` | 493 | 88% | `PortfolioBlueprint` — the explicit IR |
| `fin/extractors.py` | 1,065 | 89% | CSV / JSON / returns / supplied risk model / mandate → IR (**trusted**) |
| `fin/phi_fin.py` | 1,257 | 98% | φ: finance vocabulary → primitives |
| `fin/checker.py` | 189 | **100%** | Three-way admission gate |
| `fin/algebra.py` | 780 | **99%** | Expression AST, `Dim` × `Measure` × `Horizon` |
| `fin/translator.py` | 514 | 95% | Blueprint → `Program`, deterministic |
| `fin/verifier.py` | 734 | 94% | Nine gates + certificate |
| `fin/stats.py` | 2,345 | 93% | 79 estimators with formal definitions |
| `fin/profile.py` | 383 | 93% | Portfolio → every applicable estimator |
| `fin/factors.py` | 421 | 91% | `Σ = BΩBᵀ + Δ`, PCA, effective bets |
| `fin/implied.py` | 548 | 89% | Black-Scholes, implied vol, RND, MFIV |
| `fin/linalg.py` | 331 | 96% | Jacobi eigensolver, OLS (**trusted**) |
| `fin/tensor.py` | 402 | 97% | Frozen 40-feature schema |
| `fin/agent.py` | 506 | 82% | Proposal layer outside the kernel |
| `fin/pipeline.py` | 234 | 91% | End-to-end orchestration (`run`, supplied risk model) |
| `fin/solver.py` | 558 | 85% | QP solve + **KKT verification** |
| `benchmarks/fin_replay.py` | 514 | — | Regression baseline, 106 cases |
| `fin/audit.py` | 609 | 96% | φ-table audit tooling |

**The estimator library:** 79 estimators, 207 surface forms, 14 ambiguous words
that resolve to nothing, 60 with documented failure modes. All computable, all
stdlib.

**The type system:** three orthogonal axes. `Dim` (SCALAR / RATE / VARIANCE /
VOLATILITY / MONEY / RATE_PER_VARIANCE), `Measure` (P / Q / NEUTRAL / MIXED),
and `Horizon` (estimation frequency).

**The gates:** `DIM`, `MEASURE`, `HORIZON`, `SHAPE`, `PSD`, `FIN-VAC`, `FIN-BND`,
`FIN-ARITY`, `FEAS`.

---

## 3. What is actually verified, and how

The distinction that matters is between tests that check a function against
*itself* and tests that check it against something independent.

**Against closed-form answers:**

- Jacobi eigensolver vs analytic spectra — `[[2,1],[1,2]]` → 3, 1; `[[a,b],[b,a]]`
  → `a±b`; rank-one → `‖v‖²`; trace, determinant, `A = VΛV'`, `Av = λv`
- OLS vs exact coefficient recovery and `X'e = 0`
- Black-Scholes vs Hull's textbook case, and vs the ATM identity `C = S(2N(σ/2)−1)`
- Gaussian CVaR vs `φ(z)/(1−c)`
- Hill estimator vs exact Pareto(3) data
- Normal quantiles vs known values (1.959964 at 97.5%)

**Against cross-estimator identities** — the ones that catch correlated errors,
because both sides would have to be wrong identically:

- `Σ RCᵢ = σ_p` (Euler's theorem)
- `wᵀ(BΩBᵀ + Δ)w` = systematic + specific (1e-14)
- `LPM₂ = semivariance·(n−1)/n`
- PC risk contributions sum to `wᵀΣw` with no cross terms
- Information ratio = Sharpe of active returns
- One-factor loading = CAPM beta

**Against round trips through independent mathematics:**

- Breeden-Litzenberger: BS prices → second difference → lognormal density (1e-4)
- Implied vol: price at known σ → invert → recover σ (six parameter sets)
- RND tail probability vs `N(−d₂)`

**Against structural properties:**

- Put-call parity to 1e-10 across four parameter sets
- CVaR ≥ VaR always; CVaR subadditive
- Max drawdown is path-dependent while mean/variance/skew/VaR are not
- Diversification ratio ≥ 1 for long-only

---

## 4. Bugs the tests found

Worth listing, because each was invisible to inspection and each changed the code.

**1. Ambiguity scanner missed single words.** The n-gram scan only examined long
substrings, so "minimize risk" passed. Fixed with longest-first n-gram windows, so
`log return` resolves before the bare `return` inside it trips.

**2. Five estimators scaled with time but did not require `periodicity`.** `IQR`,
`TURNOVER_L1`, `MRC`, `RISK_CONTRIB`, `SHRINK_LW` — their scaling laws were
unenforceable. Found by a consistency test over the registry, not by inspection.

**3. Implied volatility fabricated a zero.** A 100/250 call with five days to
expiry prices to *exactly* 0.0 in double precision; the code returned
`σ = 0.0, converged = True`. The honest answer is an *interval* — every σ below
some σ_max is observationally equivalent. Now returns `NaN` with
`sigma_upper_bound` exposed. Investigating further showed a deep-ITM call at
intrinsic is also unidentified, over [0, 0.057]. **A price at intrinsic never
identifies volatility as a point.**

**4. Mean-variance with explicit λ could never verify.** Typing λ as `SCALAR` made
the objective `RATE − VARIANCE`, dimensionally invalid. λ carries units of
RATE/VARIANCE — it is the exchange rate between return and risk, not a free knob.
Added `Dim.RATE_PER_VARIANCE` with the rule `RATE_PER_VARIANCE × VARIANCE → RATE`.
Found by coverage analysis: it was the only untested objective branch.

**5. Invariant quantities showed a fake "annualized" column** identical to the raw
value, implying a conversion that never happened.

---

## 5. Gaps, ordered by value

### Tier 1 — needed before this is usable by anyone else

**1.1 φ is a skeleton.** 35 asset terms and 31 statistical terms is enough to
demonstrate the mechanism and nowhere near enough for a real book. The audit
report (`fin_translate.py audit`) is the artifact to review with a desk; that
conversation *is* the trusted-base audit and is now the single highest-leverage
hour available. **This is the only remaining Tier 1 item.**

~~1.2 No solver.~~ **Done.** `fin/solver.py` lowers a `Program` to
`min ½wᵀQw + cᵀw s.t. Aw = b, Gw ≤ h` and solves it by projected gradient. The
important part is `verify_solution`: the returned point is checked against the KKT
conditions independently of the search. Because Q is PSD (established by the PSD
gate — which is why `solve()` refuses unverified programs by default) and the
constraints are linear, the problem is convex and KKT is *sufficient* — so a
verified point is a **global** optimum, not merely stationary. Verified against
the closed form `w = Σ⁻¹1 / (1ᵀΣ⁻¹1)` on four covariance matrices.
`SolveResult.solved` is strict: it is true only when the *whole* program lowered
(nothing dropped as unsupported) **and** KKT passed. A relaxation's optimum is
reported with `solved=False`, the candidate weights, and the dropped elements
listed — it answers a different question than the mandate asked.

~~1.3 No replay harness.~~ **Done.** `benchmarks/fin_replay.py`, 106 deterministic
cases: 49 admitted, 44 degraded, 13 rejected, 75 verified, 4 failing FEAS. The
baseline locks the verdict, blueprint hash, program hash, per-gate vector and
tensor schema hash, and a diff localizes a regression to extraction / admission /
translation / verification rather than reporting "something changed".

### Tier 2 — real capability gaps

**2.1 `VolSurface` is not built.** `implied volatility` still resolves to nothing.
Strike × expiry grid with named projections (`atm(T)`, `at_delta(-0.25, T)`,
`vix_style(T)`) would make `ATM 30-day implied volatility` resolve EXACTly.

**2.2 No Σ_Q.** Implied correlation inverted from the dispersion identity gives a
complete forward-looking covariance where every entry is Q, so it passes the
MEASURE gate cleanly. This is the actual unlock for a forward-looking risk model.

**2.3 `FEAS` is necessary-condition only.** Not a feasibility proof. Nonlinear
constraints (L1 turnover) are recorded structurally and never expanded.

**2.4 Single-period, single-currency-base.** No multi-period programs, no
cross-currency hedging, no securities lending.

**2.5 Derivatives are rejected, not modelled.** Market value is not a linear
exposure; delta adjustment is flagged as a hazard and not implemented.

### Tier 3 — quality and honesty

**3.1 Most estimators are `[STANDARD]`, not `[VERIFIED]`.** See
[REFERENCES.md](REFERENCES.md) §5. Four specific audit targets are named there,
including Hull's option values, which are used as a test fixture from recall.

**3.2 `demo.py` has no tests** (0% coverage). It is a printed walkthrough, so the
risk is low, but it is the first thing a new reader runs.

~~3.3 `mypy --strict`.~~ **Done and clean on 18 files.** It found two real
defects, not just annotation nits: `ols()` returned an untyped `dict[str, object]`
that callers were casting past with `# type: ignore` (now `OLSResult`), and
`pipeline.py` bound `c` to a `Constraint` and then rebound it to a `Certificate`
in the same scope.

**3.4 No property-based tests.** The parent uses Hypothesis
(`test_normalizer_properties.py`). Estimators are natural candidates —
scale-invariance, permutation-invariance, monotonicity in a parameter.

**3.5 Agent coverage is bounded by lexical evidence.** It will not classify an
internal instrument code, and correctly declines rather than guessing.

---

## 6. The honest summary

**What works:** the conversion layer. Portfolio plus mandate plus history goes in;
a dimensionally sound, measure-consistent, gate-verified optimization program and
a fully-annotated statistical profile come out. The refusal discipline holds
throughout — ambiguous vocabulary, missing conventions and unidentified numerics
are rejected with specific reasons.

**What is missing:** φ is too thin for a real book. The solver end is now closed —
`fin/solver.py` solves verified programs and checks the answer against the KKT
conditions independently of the search, with `solved` true only when the whole
program lowered and KKT passed. The remaining gap is coverage, and it is known,
mechanical rather than conceptual, and does not undermine the part that is built.

**What should worry a reader:** the trusted base is hand-audited by construction
(§4 of DESIGN_FINANCE.md), and most estimator formulas were written from recall
rather than from a checked source (§5 of REFERENCES.md). The tests are strong
evidence — a closed-form check beats a citation — but a formula and a test written
from the same misremembering will agree and both be wrong. The cross-estimator
identities are the defense, and they do not cover everything.


---

## 7. Addendum — what the last pass changed

Four defects, each found by a different mechanism. Worth recording because the
mechanisms are the transferable part.

**Found by coverage analysis — mean-variance with explicit λ could never verify.**
It was the only untested objective branch. Typing λ as `SCALAR` makes the objective
`RATE − VARIANCE`, which is ill-formed and permanently fails the DIM gate. λ carries
units of RATE/VARIANCE — it is the exchange rate between return and risk, not a free
knob. Added `Dim.RATE_PER_VARIANCE` with the rule `RATE_PER_VARIANCE × VARIANCE →
RATE`, so the type system now expresses what the docstring already claimed.

**Found by `mypy --strict` — an untyped return value hiding behind `type: ignore`.**
`ols()` returned `dict[str, object]`; callers cast their way out of it, which meant
the type checker could not verify that `coefficients` was a list of floats rather
than the residual variance. Now `OLSResult`.

**Found by deliberately injecting a regression — the replay corpus had a blind
spot.** After building the harness I broke the translator on purpose, making it
silently default λ to 1.0 (asserting an unexamined risk preference, precisely the
defect the fallback exists to prevent). **Replay passed clean.** The corpus had no
mean-variance case *without* an explicit λ, so the fallback path was never
exercised. Added the case; the harness now reports:

```
[mean_variance_lambda_none]
    TRANSLATION changed: program 9fbc83c159f88925 -> b5e98034217d0a5d
    OBJECTIVE changed: minimum_variance_fallback -> mean_variance_utility
```

A baseline never tested against a real regression is decoration. Testing it is
cheap and it is the only way to know the corpus covers the decision surface.

**Found by testing against a closed form — the solver stopped too early.** The
stopping criterion was change in the *objective*, which is flat near a quadratic
optimum: a weight error of 1e-5 moves the objective by about 1e-10. Portfolio
variances are around 1e-5 in daily units, so the objective looked converged to ten
significant figures while the weights were visibly wrong. Criterion is now movement
in `w`.

### On the solver's trust position

The solver is deliberately unsophisticated — projected gradient with alternating
projection onto the constraint set. That is a choice, not a limitation accepted
reluctantly. A solver is a large trusted component, and adding a fast opaque one
would have undone much of what the rest of the project is for: the certificate
would say "verified" about the program, and then an unaudited black box would
return numbers with no statement about their quality.

So the emphasis is inverted. The solver produces a candidate; `verify_solution`
checks it against KKT independently. A point that fails is reported as unverified
rather than returned as an optimum — the same discipline as refusing to export an
unverified program.

One honesty note carried in the code: **complementary slackness is satisfied by
construction, not verified.** Multipliers are recovered only over the active set,
so inactive constraints have multiplier exactly zero and the condition vanishes
identically. That is a weaker position than the other three conditions, and it is
flagged in the source so it is not mistaken for a check.

---

## 8. The φ audit — how to actually do it

φ is the trusted base. The pipeline checks a mapping **exists** and is `EXACT`; it
cannot check that it **denotes** what it claims. Only someone who runs a book can.

`fin/audit.py` turns "go review the table" into four executable steps.

### Step 1 — Harvest their vocabulary before the meeting

```bash
python3 fin_translate.py audit --portfolios /path/to/their/holdings --harvest
```

This is the step that matters most, and it goes **first**. Reviewing terms in the
abstract is far less useful than reviewing the terms that actually appear in their
book. On a sample desk directory:

```
scanned 2 file(s), 10 positions
phi covers 61.7% of market value

UNMAPPED VOCABULARY, by market value at stake:
  US Treasury Note              14.2%    1 pos  ['IEF']
                                guess: BOND (conf 0.54, needs confirmation)
  Precious Metals Trust          8.8%    1 pos  ['GLDM']
                                guess: FUND (conf 0.20, needs confirmation)
  Level 3 Private Placement      4.7%    1 pos  ['PRIVATE_CO_1']
```

Two things to notice. **`US Treasury Note` is unmapped even though `treasury` is in
the table** — exact-match lookup misses it, which is a real coverage gap that only
real data reveals. And the ranking is by **market value, not frequency**: a term on
one large position outranks fifty tiny ones, and frequency ranking inverts that.

### Step 2 — Rank the existing entries by what rides on them

```bash
python3 fin_translate.py audit --portfolios ./their_books --rank --high-only
```

`EXACT` entries carrying real book value are HIGH priority: the pipeline applies
them with no further checking, so a wrong one is silent and systematic. `PARTIAL`
entries are never HIGH — they are already flagged on every certificate, so they are
visible.

`--blast` additionally *measures* dependence by disabling each entry and counting
how many replay cases change verdict. Slow, and a measurement rather than a guess.

### Step 3 — Generate the review document

```bash
python3 fin_translate.py audit --portfolios ./their_books --questionnaire audit.md
```

Specific answerable questions, not a dump of a data structure. Section order is
deliberate:

1. **Their unmapped vocabulary** — the part with money attached, answerable
   immediately, with the agent's guess and its evidence attached so the reviewer
   confirms or corrects rather than starting cold.
2. **The 14 ambiguous words** — these need a *desk convention*, not a mapping.
   The question is never "what should the system assume"; it assumes nothing.
3. **Existing EXACT entries** — last on purpose. An hour confirming that "common
   stock" means EQUITY is an hour not spent on what is blocking their book.
4. **The eight conventions** that have no defaults — return convention,
   periodicity, rf and its periodicity, trading days, EWMA λ, VaR confidence and
   horizon, turnover convention, covariance denominator.

### Step 4 — Record the sign-off

```bash
python3 fin_translate.py audit --signoff-status
```

```
EXACT entries      : 41
signed off         : 0
unsigned           : 41
fraction confirmed : 0.0%
```

**That last number is the one that belongs next to any reliability claim about this
system.** "1,175 tests pass" says nothing about whether a φ entry means what it
says. Currently *none* of the trusted base has been confirmed by anyone who runs a
book, and the tooling reports that plainly rather than letting a green test suite
imply otherwise.

The distinction the report insists on: **tests verify formulas, sign-off verifies
vocabulary.** Neither substitutes for the other.

### What the meeting actually needs

- 60 minutes, with someone who allocates capital — not a data engineer.
- Their real holdings exports, ahead of time, so Step 1 is already done.
- The printed questionnaire.
- A decision on each of the eight conventions. These are desk-level and answered
  once.

Realistically Section 1 takes most of the hour and is worth it: those are the terms
currently *blocking* their book, each with a market-value figure attached that makes
the priority self-evident.

---

## 9. Addendum — closing the global-state leak

The `try/finally` in `blast_radius` did restore the table, and the test passed. But
that is "we remembered to clean up," not "leaking is impossible." Phi is the trusted
base; a leaked mutation means every later result in the process was computed against
a different table than the one that was audited — and it would look completely
normal. Three changes make it structural rather than diligent.

### 9.1 A fingerprint over the whole table

`PhiFin.fingerprint()` hashes every entry's primitive, **confidence, and requires**.
Confidence is in there deliberately: an entry silently downgraded from `EXACT` to
`PARTIAL` is exactly as damaging as one remapped to a different primitive, because
it changes what the pipeline will admit.

### 9.2 One sanctioned way to mutate

`phi_override(disable_assets=..., disable_stats=...)` is now the only path. It:

- **snapshots the whole table**, so a restore cannot be partial — an entry *added*
  inside the block is removed on exit, which a per-key undo would leak;
- **refuses to nest**, as a hard error. Two overlapping overrides would restore in
  the wrong order and leave the table subtly wrong — worse than failing, because it
  would still look plausible;
- **verifies the fingerprint on exit** and raises if it moved, so a failed
  restoration is loud at the point of failure rather than discovered three tests
  later.

`blast_radius` now goes through it instead of its own `try/finally`.

### 9.3 A session-wide guard that makes leaks impossible to introduce quietly

`tests/conftest.py` gained an **autouse** fixture checking the phi fingerprint *and*
the estimator-registry fingerprint after **every test in the suite**. No opt-in — a
guard you have to remember to apply is a guard that will be forgotten exactly where
it matters.

The registry is included because `fin/stats.py` rewrites every entry at import to
attach measures and rebuilds the surface index against the replaced objects. A test
that mutated an `Estimator` in place would leave lookups pointing at stale objects,
silently returning untagged estimators and **defeating the MEASURE gate**.

Verified by writing a deliberately-leaking test and confirming it fails:

```
AssertionError: This test mutated the estimator registry and did not restore it
(4cd4bf55ce21bc4a -> 8e84fda9f7c0ba55). Lookups would point at stale objects and
silently return untagged estimators, defeating the MEASURE gate.
```

Both leaks were caught, in the test that caused them.

### 9.4 The replay baseline now pins the table too

`run_all()` brackets the corpus with `assert_phi_intact`, and the baseline records
`phi_fingerprint`. If the table changes, replay reports it **first and separately**:

```
PHI TABLE CHANGED: ac97926eba693a93 -> 3f2a91c40b8e77d1. This is the trusted base;
every case difference below follows from it. If the change was a deliberate audit
outcome, re-bless. If not, revert it.
```

Reporting it above the per-case diffs is the point — a φ change explains every
downstream difference, so listing it alongside them would bury the cause under its
own symptoms. And once the audit in §8 starts producing real changes, this is what
distinguishes "a reviewer confirmed a mapping" from "someone edited the trusted base
and nobody noticed."

---

## 10. Debugging pass

A deliberate hunt before adding features. Seven checks; three found real defects.

| Check | Result |
|---|---|
| Full suite / mypy / replay | clean |
| Module-level mutable state | phi + registry guarded (§9); nothing else mutable |
| Silent failure patterns | **1 found** — bare `except Exception` in `rank_entries` |
| Dead code | **1 found** — `_STRUCTURAL` defined, never used |
| Determinism (in-process, cross-process, `PYTHONHASHSEED`) | byte-identical |
| Numerical accuracy vs numpy/scipy | **1 found** — moment standardization |
| Fuzzing (6,000 adversarial inputs) | **1 found** — NUL bytes crashed the parser |

### 10.1 The moment bug — and why the existing tests missed it

`skewness` and `kurtosis` standardized by the **Bessel-corrected (n−1)** standard
deviation. Higher standardized moments are defined on **population** central
moments: `g1 = m3 / m2^(3/2)`, not `m3 / s³`.

Magnitude at n=100: kurtosis off by ~14%, Jarque-Bera by ~29%. It propagated into
`VAR_CF` (Cornish-Fisher expands in S and K), `COSKEW`, and `COKURT`.

**The whole suite passed anyway**, for two compounding reasons:

1. The Gaussian tolerance was `< 0.05`, and the bias at n=100 was ~0.06. **A
   tolerance looser than the error it is meant to detect is not a test.** Tightened
   to 0.01 and 0.005.
2. My earlier numpy cross-check "passed" because I computed the reference *using my
   own wrong convention*. That is exactly the failure REFERENCES.md §5 warned about
   — a formula and a test built from the same misremembering agree with each other
   and are both wrong.

Only an oracle from a different codebase caught it. `tests/test_fin_oracle.py`
now runs **125 cross-checks against numpy and scipy** across four distributions and
three sample sizes, at 1e-9 relative tolerance. numpy/scipy are dev-only oracles;
the tests `importorskip` so `fin/` stays stdlib-only at runtime.

Also fixed: `kurtosis` gained an `adjusted=` option (scipy's `bias=False`), and
`jarque_bera` now uses raw `g1`/`g2` — the definition the chi-squared asymptotics
are derived for.

**Bonus:** the oracle confirmed Hull's 4.7594 / 0.8086, which were `[STANDARD]`
(recalled) and named as an audit target. They can be promoted out of that list.

### 10.2 The NUL-byte crash

Fuzzing threw 4,000 adversarial CSV/mandate pairs at the pipeline: **674 crashed**,
all one cause — a NUL byte made `csv.DictReader` raise `csv.Error`, which escaped
uncaught. NULs are common in exports that passed through legacy padding systems.

The extractor's stated posture is *fail loudly and record hazards*. A raw parser
error is neither: it carries no diagnosis and is indistinguishable from a bug in
this code. Now NULs are stripped with a **non-blocking** `FH-NULBYTE` hazard (the
positions are real; the damage is recorded rather than silently cleaned), and any
other `csv.Error` becomes a blocking `FH-CSVPARSE`.

Re-fuzzed at 6,000 iterations: **zero crashes**. A bounded 400-iteration fuzz is
now a permanent test.

### 10.3 Smaller fixes

- `rank_entries` had `except Exception: continue`, which would swallow a genuine
  extractor bug and report the ranking as if the file had no positions. Narrowed to
  `(OSError, UnicodeDecodeError, ValueError)`.
- `_STRUCTURAL` removed; `k_raw` removed; f-string with no placeholders fixed.
- All unused imports removed — `pyflakes` is now clean across `fin/`.

### 10.4 State after the pass

```
1,317 tests, 3 skipped        91% coverage
mypy --strict                 clean, 19 files
pyflakes                      clean
replay                        106/106
determinism                   stable across PYTHONHASHSEED
fuzz                          0 crashes / 6,000 iterations
oracle                        125 checks vs numpy + scipy
```

**What this changes about the confidence claim.** Before this pass, the honest
statement was "tests pass, but formulas were written from recall and pinned by
tests from the same author." That gap is now closed for every estimator numpy or
scipy can express. It remains open for the ones they cannot — `MODE` (KDE),
`HILL_ALPHA`, `MFIV`, `RND`, the drawdown family — which are still pinned only by
closed-form and structural tests. Those are the next audit targets.

---

## 11. Closing the oracle gap

§10.4 named the remaining exposure: estimators no external library implements were
still pinned only by my own tests — the evidence class that failed on moments.
Closed now, by three substitutes for a missing oracle.

### 11.1 What was added

**`tests/test_fin_closed_form.py` (49 tests)** — derived population values and
independent algorithms:

| Estimator | Independent check |
|---|---|
| `LPM₂`, `DOWNSIDE_DEV`, `SORTINO` | Gaussian closed form `((τ−μ)²+σ²)Φ(d) + (τ−μ)σφ(d)`, derived not recalled |
| `OMEGA` | ratio of Gaussian call/put expectations |
| `MAX_DD`, `ULCER`, `PAIN` | O(n²) rescan-the-prefix algorithm vs the O(n) running-peak one |
| `VOL_EWMA` | recursion vs the fully expanded weighted sum `λⁿσ₀² + (1−λ)Σλⁿ⁻¹⁻ⁱrᵢ²` |
| `HILL_ALPHA` | exact Pareto inverse-CDF, α known by construction |
| `RND` | moments vs exact lognormal: mean = forward, var = `F²(e^{σ²T}−1)` |
| `MFIV` | convergence to σ² as the strike strip densifies (0.23% → 0.01% → <0.01%) |
| `VAR_CF` | degenerates to the Gaussian quantile when S = K = 0 |
| `NW_VAR` | explicit Bartlett-weighted sum |
| `SHRINK_LW` | exact convex combination, entry by entry |

The derivation is itself checked: `LPM₂(μ, σ, τ=μ)` must equal `σ²/2`.

**`tests/test_fin_properties.py` (38 property tests, Hypothesis)** — a verification
mode not used before. Instead of asserting what an estimator returns on an input I
chose, these assert what must hold for **every** input and let the search find
counterexamples: scale equivariance, shift invariance, sign behaviour, permutation
invariance, `CVaR ≥ VaR`, `pain ≤ ulcer ≤ maxdd`, `excess kurtosis ≥ −2`,
`1 ≤ N_eff ≤ n`, `H ≤ ln n`.

A property is much harder to state wrongly than a value, because it follows from
the definition rather than from a remembered formula.

### 11.2 What it found — a false test, not a false implementation

No estimator was wrong. But Hypothesis refuted one of my **tests**, and then a
second attempt at the same test, before the actual mathematics became clear.

`test_max_drawdown_is_path_dependent` asserted `MDD(r) != MDD(reversed(r))`.
**That premise is false.** Writing

```
MDD = 1 − min_j ( V_j / max_{i≤j} V_i )
    = 1 − min over CONTIGUOUS WINDOWS of  ∏_{k∈window} (1 + r_k)
```

makes it clear: reversal permutes the set of contiguous windows onto itself, and a
product does not care about order within a window. So drawdown **cannot** change
under reversal. Verified at 3.3e-16 over 20,000 random series.

The test passed anyway — on 1.1e-16 of floating-point noise from a different
multiplication order. It would have kept passing if `max_drawdown` had been
replaced by something genuinely order-independent, which is precisely the
regression it existed to prevent.

Fixed by using a real permutation (`[0.5,−0.4,0.3,−0.5]` → `[−0.4,0.5,−0.5,0.3]`,
which moves the drawdown from 0.61 to 0.55), and the reversal invariance is now
pinned as a positive property in its own right — it is a genuine theorem and a
non-obvious one. The `max_drawdown` docstring states it.

All 24 permutations of that series yield only four distinct drawdowns
(0.50, 0.55, 0.61, 0.70), and reversal always lands on the same one as the
original. That is why a reversal-based test looked reasonable and proved nothing.

### 11.3 State

```
934 tests passing             mypy --strict clean, 21 files
pyflakes clean                replay 106/106
125 oracle checks             49 closed-form checks
38 property tests             0 crashes / 6,000 fuzz iterations
```

### 11.4 What is still unverified

Honest remainder, now genuinely small:

- **`MODE`** matches scipy's `gaussian_kde` on a shared grid — independent
  implementations, but the same bandwidth and grid, so it verifies the KDE
  evaluation rather than the mode-selection convention.
- **`MFIV`** is verified only by convergence to the Black-Scholes special case. A
  formula with a wrong coefficient that happens to vanish under constant volatility
  would survive. No independent implementation exists to compare against.
- **`GARCH_VAR`** takes parameters rather than fitting them, so there is nothing to
  verify beyond the recursion — which is checked.
- **`TAIL_DEP`** is checked at the boundaries (identical series → 1, opposite → 0)
  but not against a copula with a known intermediate coefficient.

None of these is load-bearing for the pipeline's guarantee: no gate consults them.
They are reporting-layer estimators, and their limits are stated where they live.

---

## 12. Addendum — the 0.2.0 integrity pass

A review pass asked one question of every claim: *can a certificate say VERIFIED
about numbers that were never checked?* Four paths said yes. All are now closed,
each with a regression test that reproduces the original defect
(`tests/test_fin_integrity.py`, `tests/test_fin_fidelity.py`,
`tests/test_fin_solver_honesty.py`).

**Non-finite numbers passed every gate.** `NaN < x` is `False`, so a NaN
covariance passed symmetry, negative-variance, and Cholesky checks — "no
violation found" was a false accept. Now: `_to_float` refuses `nan`/`inf` at the
boundary, return panels with non-finite values are a blocking hazard
(`FH-NONFINITE`), and the SHAPE and PSD gates fail closed on any non-finite
bound value.

**Hashes did not bind the numbers.** `PortfolioBlueprint.content_hash()` recorded
only `has_risk`; `Program.content_hash()` covered the AST but not `param_values`
or `asset_order`. Two books differing only in Σ hashed identically, so a
certificate was transferable between them. Both hashes now include the numeric
content (12 significant digits — float noise below that hashes identically).
This was a deliberate baseline break; the replay corpus was re-blessed after
reading the diff, and 106/106 match.

**Export trusted a flag, not an identity.** `tensor.export` checked
`cert.verified` but never that the certificate was issued for *this* program. A
program mutated after verification exported as verified training data. Export now
requires `cert.program_hash == prog.content_hash()` (and the blueprint hash when
available) unconditionally — even for `require_verified=False` negative sets.

**Same count is not same map.** Admission compared the risk model's asset *count*
to the book's, not the order. Holdings `(A, B)` with risk rows `(B, A)` attached
each asset to the other's variance and verified clean. The checker now requires
exact order equality and rejects otherwise.

Alongside these, mandate fidelity was tightened (unparsed mandate fragments are a
blocking `FH-UNPARSED` hazard; a group constraint matching no position is a
`TranslationError` instead of a disclosed omission; non-positive prices refuse
conversion instead of fabricating a 0.0 return), and the solver's `solved` flag
became a strict claim: full lowering *and* KKT passed, with unverified programs
refused by default.

With that wall in place, the training-corpus goal has its first concrete artifact:
`fin/corpus.py` + `fin_translate.py corpus` build a JSONL corpus over
`pipeline.run(..., use_agent=False)` — the agent is not offered as an option —
split into `verified` / `failed_gate` / `rejected`, every record carrying the
inputs, the LaTeX rendering, the certificate, the tensor, and the binding hashes,
with a manifest locking the tensor schema hash and φ fingerprint. On the replay
cases: 76 verified, 4 failed_gate, 26 rejected.
