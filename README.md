# Wellformed

**Turn a portfolio and a plain-English mandate into formal mathematics — with a
machine-checked certificate over nine structural gates that the mathematics is
well-formed.**

Holdings, a return history, and a sentence like *"long only, fully invested, keep
technology under 25%, minimize portfolio variance"* go in. What comes out is a
formal optimization program, a gate-verified program (and optionally a
KKT-checked allocation), and a statistical profile where every number carries its
own definition, units, assumptions, and failure modes.

```bash
python3 fin_translate.py translate holdings.csv \
    --mandate "Long only and fully invested. Keep Technology under 25%. Minimize portfolio variance." \
    --returns returns.json --convention arithmetic --periodicity daily --solve
```

```
min_w   wᵀΣw
s.t.    w ≥ 0                     (long_only)
        1ᵀw = 1                   (budget)
        g_technologyᵀw ≤ 0.25     (technology_cap)

certificate : VERIFIED
  [pass] DIM        all expressions dimensionally homogeneous
  [pass] MEASURE    all expressions live under a single measure (params: {'mu': 'P', 'Sigma': 'P'})
  [pass] HORIZON    all expressions share one estimation frequency (params: {'mu': 'daily', 'Sigma': 'daily'})
  [pass] SHAPE      all parameter shapes agree
  [pass] PSD        Sigma is positive definite (4x4, Cholesky succeeded)
  [pass] FIN-VAC    no vacuous constraints
  [pass] FIN-BND    4 distinct instruments over 4 coordinates
  [pass] FIN-ARITY  all 4 positions represented
  [pass] FEAS       no contradiction detected

KKT verified : True
    AAPL  0.106718   MSFT  0.143282   JNJ  0.378090   IEF  0.371910
```

---

## The one idea

**Refuse rather than guess.**

Finance vocabulary is ambiguous in ways that quietly corrupt everything downstream.
"Volatility" might be a sample standard deviation of arithmetic returns, or of log
returns, annualized by √252 or √260, equally weighted or EWMA, realized or implied.
Those are different numbers. A model trained on a corpus where one word silently
means five things has learned the average of five estimators and will report it
with confidence.

So this system **rejects** what it cannot resolve exactly:

```bash
$ python3 fin_translate.py stats "risk"
query    : 'risk'
resolves : AMBIGUOUS: variance, volatility, VaR, CVaR, drawdown, semivariance,
           or tracking error? Six different objective functions.
```

A mandate reading *"minimize risk"* is refused, not interpreted. `from_returns_panel()`
takes `convention` and `periodicity` as **required arguments with no defaults**,
because a default would be a silent semantic assumption. Fourteen words resolve to
nothing at all until qualified.

That costs coverage. It is the point.

---

## What is in the box

| Piece | What it does |
|---|---|
| `fin/extractors.py` | CSV / JSON / returns panel / **supplied risk model** / mandate text → typed IR. **Trusted boundary** |
| `fin/ir.py` | `PortfolioBlueprint` — every implicit thing made explicit |
| `fin/phi_fin.py` | φ: finance vocabulary → statistical primitives, with confidence |
| `fin/checker.py` | Three-way admission gate: admitted / degraded / rejected |
| `fin/algebra.py` | Expression AST typed on three axes: `Dim` × `Measure` × `Horizon` |
| `fin/translator.py` | Blueprint → `Program`. Deterministic, no search, no sampling |
| `fin/verifier.py` | Nine gates + an audit certificate |
| `fin/solver.py` | QP solve, with **KKT verification** of the answer |
| `fin/stats.py` | 79 estimators, each with formula, units, scaling law, failure modes |
| `fin/profile.py` | Portfolio → every applicable estimator, fully annotated |
| `fin/factors.py` | `Σ = BΩBᵀ + Δ`, PCA, effective number of bets |
| `fin/implied.py` | Black-Scholes, implied vol, risk-neutral density, model-free variance |
| `fin/linalg.py` | Jacobi eigensolver, OLS. **Trusted**, stdlib |
| `fin/tensor.py` | Frozen 40-feature schema for model training |
| `fin/agent.py` | Proposal layer — sits strictly *outside* the deterministic kernel |
| `fin/audit.py` | Tooling for the φ-table trusted-base review |

**Stdlib only at runtime.** numpy, scipy and hypothesis are dev-only oracles used
by the test suite; they skip cleanly when absent.

---

## Three type systems, not one

`Dim` catches *"you added a rate to a variance."* `Measure` catches *"you added a
real-world expectation to a risk-neutral one."* `Horizon` catches *"you added a
daily volatility to a monthly one."* All three are category errors that produce a
well-formed, plausible, wrong number.

The textbook mean-variance objective

```
maximize   μᵀw − (λ/2)·wᵀΣw
```

**does not type-check** with λ as a dimensionless scalar — `RATE − VARIANCE` is
ill-formed. λ carries units of RATE/VARIANCE: it is the exchange rate between
return and risk, not a free knob. Most implementations hardcode `lambda = 1.0` and
quietly assert a risk preference nobody chose. Here it is a compile error.

The `MEASURE` gate catches something no other check can see. Adding a historical
variance to an implied variance is dimensionally impeccable, correctly shaped,
positive definite and perfectly feasible — `DIM`, `SHAPE`, `PSD` and `FEAS` all
pass. It is still a silent mixture of two distributions, and the optimizer built on
it systematically over-hedges by the variance risk premium.

The `HORIZON` gate closes the blind spot that even `MEASURE` cannot see. A
daily-estimated volatility and a monthly-estimated one are *both* `VOLATILITY` and
*both* `PHYSICAL`, so they add without complaint — and differ by a factor of √21.
Horizon mismatch causes more real desk errors than P/Q mixing does, and it is the
root cause of the ×12-versus-×√12 family of bugs. `Scaling` (in `fin/stats.py`) says
how to *convert* between frequencies; `Horizon` records which frequency a number is
actually at, so a conversion that never happened cannot be assumed.

---

## Commands

```bash
python3 fin_translate.py demo                 # three worked cases: verified / escalated / rejected
python3 fin_translate.py stats                # the estimator library
python3 fin_translate.py stats "sharpe"       # one term: formula, units, assumptions, failure modes
python3 fin_translate.py profile h.csv --returns r.json --convention arithmetic --periodicity daily
python3 fin_translate.py translate h.csv --mandate "..." --solve
python3 fin_translate.py translate h.csv --risk-model examples/meridian_vendor.json \
    --convention arithmetic --periodicity daily --measure P          # a Σ we did not estimate
python3 fin_translate.py audit --portfolios ./books --harvest        # φ coverage on real files
python3 fin_translate.py audit --portfolios ./books --questionnaire audit.md
python3 fin_translate.py schema               # the frozen tensor schema
python3 fin_translate.py corpus --out corpus/ # JSONL training corpus (verified / failed_gate / rejected)

python3 -m pytest tests/ -q                   # 1,110 tests
python3 -m mypy fin fin_translate.py          # strict, clean
python3 benchmarks/fin_replay.py replay       # 106-case regression baseline
python3 benchmarks/research_validation.py     # 20-case capability/refusal study
python3 benchmarks/admission_study.py         # 131-case decision surface → report
```

The CI gate is pytest, mypy, replay, and an installed-CLI smoke test (`ci.sh`):
all must pass before a change lands.
The replay baseline is re-blessed only as a deliberate act with the diff read.

---

## How it is verified

| | |
|---|---|
| Tests | 1,110 |
| Types | `mypy --strict` clean, 21 files |
| Lint | `pyflakes` clean |
| Regression | 106/106 replay cases matching a locked baseline |
| Oracles | cross-checked against numpy and scipy |
| Closed forms | checked against derived population values and independent algorithms |
| Properties | 42 Hypothesis property tests |
| Fuzzing | 0 crashes across randomized adversarial inputs |
| Determinism | byte-identical across runs and `PYTHONHASHSEED` |
| Scaling laws | each annualization law checked empirically by aggregating a simulated series |
| Type lattice | every `Dim` x `Dim` x operator combination asserted to resolve, never crash |

The distinction that matters: a test can check a function against *itself*, or
against *something independent*. Only the second kind catches a formula that was
written and tested from the same misunderstanding — which is a failure that
actually happened here and is documented in [STATUS.md](STATUS.md) §10.

The representative capability/refusal study and its real-world deployment
boundaries are specified in [RESEARCH_VALIDATION.md](RESEARCH_VALIDATION.md).

---

## What this does not claim

- **Not a claim the program is well-posed as an investment problem.** Σ can be a
  flawless covariance matrix and a terrible forecast.
- **Not a claim the mandate was correctly understood.** That reduces to the φ-table,
  which is hand-audited. The repository currently records **0 of 45** `EXACT`
  entries in `phi_signoff.json` (the store is absent); that is zero *recorded*
  practitioner confirmations in-repo, not a claim about reviewers elsewhere.
  `fin_translate.py audit --signoff-status` reports that figure plainly.
  `EXACT` is reserved for mappings that are 100% right; everything else is `PARTIAL`
  and names *what* it falls short of — `WRAPPER`, `SUPERSET`, `MISSING_ATTRIBUTE`,
  `NONLINEAR`, `AMBIGUOUS_PRIMITIVE`, `HYBRID`, `CONVENTION_REQUIRED`. So `"treasury"`
  resolves, but flags that it may mean a Treasury security *or* treasury stock.
  `fin_translate.py audit` prints those grouped by reason.
- **Not a claim of good allocation.** A KKT-verified solution is a global optimum
  *of the program as written*, which is a mathematical statement, not a financial one.

The trusted base is small, named, and stated in [DESIGN_FINANCE.md](DESIGN_FINANCE.md) §4.

---

## Status

Under active development. The kernel is complete and self-consistent: extraction →
admission → translation → nine gates → certificate → solve → tensor export runs
end to end, deterministically, on stdlib only.

What is settled versus what is open divides along one line — whether a property is
machine-checkable at all.

**Machine-checked, and green.** Dimensional, measure and horizon homogeneity; shape
and PSD structure; KKT optimality of every returned allocation; determinism under
`PYTHONHASHSEED`; 106/106 replay against a locked baseline; estimator formulas
against closed forms and numpy/scipy oracles; each annualization law against an
empirical aggregation of a simulated series.

**Exercised on real data, not only fixtures.** A live SEC 13F (Berkshire Q1-2026,
accession `0001193125-26-226661`) parses to 90 positions reconciling to the filing's
own `tableValueTotal` to the dollar; the Fama-French research factors parse from the
Ken French library across 1,199 monthly observations, 1926-07 to 2026-05.

**Measured, not asserted: the decision surface.** `benchmarks/admission_study.py`
runs **131** deterministic cases — the 20 research-validation cases, the 106 replay
corpus cases, and five paths through the deliberately messy
`examples/meridian_book.csv` (with/without price history and vendor risk models) —
through the public pipeline and counts what happens. Counts drift with the corpus;
the checked-in report is the source of truth:
[`benchmarks/admission_study_report.md`](benchmarks/admission_study_report.md),
with the full per-case JSON beside it. The same artifact carries the repository-
recorded φ sign-off figure from the sign-off store: **0 of 45** `EXACT` entries
(`phi_signoff.json` absent). An admission rate is a description, not an accuracy —
a pipeline that admitted everything would report 100% — so the refusal codes are
the substance.

**Not machine-checkable, and therefore open.** The φ-table asserts that a word
denotes a primitive. Nothing in the pipeline can verify that assertion — it is the
trusted base. In-repo recorded sign-offs are **0/45**;
`audit --signoff-status` reports that figure rather than burying it. The same
applies to the context guards in `PhiFin.SENSES`: they are stated, named, and
covered by the table fingerprint, which makes them *auditable*, not *validated*.

Known limitations, stated as problems rather than caveats:

| Open | Detail |
|---|---|
| φ vocabulary sign-off | 0/45 recorded in-repo. The only path is practitioner review; no test substitutes for it |
| Context senses | Four surfaces (`treasury`, `note`, `cl a`, `cl b`). The mechanism generalises; the coverage does not yet |
| `HORIZON` | Records the estimation frequency and refuses mismatches; it does not yet *convert* between them |
| `FEAS` | Necessary conditions only — it detects contradictions, it does not prove feasibility |
| Derivatives | Refused rather than modelled: market value is not a linear exposure without a delta adjustment |

Prior defects and how each was found are logged in [STATUS.md](STATUS.md); the
convention is that a bug is recorded with the mechanism that caught it, since a
defect found by a guard is evidence about the guard.

---

## What a certificate binds, and how failures are reported

Hashes cover the *numbers*, not just the structure: `PortfolioBlueprint.content_hash()`
includes the risk model's asset order, covariance, and expected returns;
`Program.content_hash()` includes the asset order and every bound parameter block.
Tensor export refuses any certificate whose `program_hash` (or blueprint hash) does
not match the object in hand — a program mutated after verification cannot be
exported, even as a negative example. `solve()` refuses unverified programs by
default, and `SolveResult.solved` is true only when the whole program lowered and
the point passed KKT.

Every refusal carries a machine-readable code. Blocking hazard codes from
extraction and admission:

| Code | Meaning |
|---|---|
| `FH-NOSYM` / `FH-NOVAL` / `FH-NOCOL` / `FH-EMPTY` / `FH-CSVPARSE` | Row or file unusable |
| `FH-UNMAPPED` | Asset-class vocabulary with no φ entry |
| `FH-FXBASE` | Foreign currency without an FX rate to base |
| `FH-AMBIG` | Mandate rests on an ambiguous term ("risk", "volatility") |
| `FH-UNPARSED` | Mandate residue has policy vocabulary with no intent rule; refusing to drop it |
| `FH-GRAMMAR` | Non-connective function-word residue (copulas/modals/framing); non-blocking. Pure `and`/`the`/`a` is dropped silently |
| `FH-RETCONV` / `FH-PERIOD` | Return convention / periodicity unstated |
| `FH-JSONPARSE` | Supplied `--risk-model` file is not valid JSON |
| `FH-MEASURE` | Covariance (or μ) measure not PHYSICAL or RISK_NEUTRAL |
| `FH-ORDER` | Supplied risk-model `asset_order` missing, malformed, or mismatched |
| `FH-ASYMM` | Covariance not symmetric (refused, never repaired) |
| `FH-NOHIST` / `FH-RAGGED` / `FH-EMPTYHIST` | Return history missing, unequal, or empty |
| `FH-NONFINITE` / `FH-BADPRICE` | NaN/Inf returns, or prices that cannot yield returns |

Non-blocking codes (`FH-RECON`, `FH-PARTIAL`, `FH-DERIV`, `FH-NULBYTE`, `FH-SMALLN`,
`FH-AGENT`, `FH-SUPPLIED`, `FH-NOBS`) are recorded on the certificate for audit.
Verification gates are
`DIM`, `MEASURE`, `HORIZON`, `SHAPE`, `PSD`, `FIN-VAC`, `FIN-BND`, `FIN-ARITY`, `FEAS`.

---

## Documentation

| File | Contents |
|---|---|
| [DESIGN_FINANCE.md](DESIGN_FINANCE.md) | Architecture, design decisions, trusted computing base |
| [STATUS.md](STATUS.md) | Current state, gap analysis, every bug found and how |
| [REFERENCES.md](REFERENCES.md) | Sources, tagged by whether they were verified or recalled |
| [RESEARCH_VALIDATION.md](RESEARCH_VALIDATION.md) | 20-case capability/refusal study protocol |
| [benchmarks/admission_study_report.md](benchmarks/admission_study_report.md) | 131-case admission decision surface |
| [examples/README.md](examples/README.md) | Committed fixtures and synthetic vs real data |

---

## License

MIT — see [LICENSE](LICENSE).

**Author:** Om Patel
