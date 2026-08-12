# Research validation: capability, refusal, and deployment boundaries

`Wellformed` is a financial-language-to-mathematics pipeline. Its central
research claim is deliberately narrower than “an AI can manage a portfolio”:
given a supported, explicit portfolio and mandate, it can produce a typed,
hash-bound optimization program and certify structural properties. When the
input is not safely representable, it should refuse with an auditable reason.

This document specifies how to test that claim. It does not establish
investment performance, suitability, regulatory compliance, or economic
validity of a strategy.

## Reproducible capability study

Run the representative study:

```sh
python3 benchmarks/research_validation.py
```

The study is deterministic, uses synthetic returns only, and asserts the
required outcome for every case. It covers:

- supported long-only minimum-variance, mean-variance with explicit risk
  aversion, and market-neutral optimization;
- unsafe data boundaries: missing FX and derivative positions;
- vocabulary and mandate fidelity: unknown instruments, ambiguous `risk`,
  unsupported exclusion policy, and instruction-like policy text;
- statistical adequacy: covariance estimation with fewer observations than
  assets;
- constraint feasibility: impossible individual caps and overlapping group
  floors beneath a parent cap; and
- supplied risk models: a vendor covariance this system did not estimate, which
  verifies when every convention is declared, fails `HORIZON` when a daily Σ is
  paired with a monthly alpha, fails `MEASURE` when a risk-neutral Σ is paired
  with a physical one, and is refused outright when `asset_order` is omitted or
  does not match the book. These are the only cases in which `HORIZON` and
  `MEASURE` are reachable from an input file rather than a hand-built program.

The baseline outcome is 4 verified, 4 failed-gate, and 9 rejected cases. A
passing result means each case received its expected result; it does **not**
mean the verified portfolios will outperform, are executable, or are suitable
for any investor.

The test is also part of the normal regression suite:

```sh
python3 -m pytest tests/test_fin_research_validation.py -q
```

## Admission study

The capability study asserts a required outcome per case. It does not say how the
pipeline behaves across everything it has been pointed at, which is the first
question a reviewer asks:

```sh
python3 benchmarks/admission_study.py
```

This runs the research cases, the 106-case replay corpus, and the example book
through `fin.pipeline.run` and counts admissions, degradations, refusals, and the
hazard and gate codes behind them, writing `benchmarks/admission_study_report.json`
and `benchmarks/admission_study_report.md`. It is deterministic and timestamp-free,
so re-running rewrites both artifacts byte-identically and any change in the diff is
a change in behaviour. The report also carries the real φ sign-off fraction read
from the sign-off store; it is never defaulted or estimated. An admission rate
describes the decision surface and is **not** an accuracy: a pipeline that admitted
everything would report 100%.

## Research questions and evidence

### 1. Semantic fidelity

For each supported phrase, compare the source mandate against the generated
program and certificate. A valid experiment mutates one clause at a time
(budget, long-only status, objective, group cap) and confirms that the
corresponding AST node or refusal changes. Unsupported text must result in
`FH-UNPARSED`, not omission.

Measure:

- clause coverage: supported clauses represented / supported clauses supplied;
- silent-drop rate: material clauses absent from both program and refusal;
- false-accept rate: intentionally ambiguous or unsupported inputs that
  produce a verified result.

The target silent-drop and false-accept rates for the curated negative suite
are zero. They need continuous adversarial expansion, not a one-time claim.

### 2. Numerical and certification integrity

Use property-based tests and mutation testing around covariance, constraints,
non-finite values, program hashes, and tensor export. A mutation is useful
only when at least one regression test fails. In particular, mutate a numeric
input after issuance, alter program assumptions/metadata, make covariance
indefinite, and make budgets or caps contradictory.

Measure:

- mutation-kill rate for integrity controls;
- certificate/hash mismatch detection rate;
- percentage of verified programs satisfying independently recomputed
  constraint residuals;
- determinism across repeated runs and input-row permutations.

### 3. Corpus quality for model training

The corpus must preserve refusals as labels, rather than filtering for only
verified examples. Split train, validation, and held-out evaluation by
template family and vocabulary, not merely by random row, to avoid near-duplicate
leakage. Keep raw source, Phi fingerprint, schema hash, blueprint hash, program
hash, outcome, and refusal reason with every record.

Evaluate a downstream model on held-out paraphrases and corrupted inputs:

- exact semantic-program match for supported inputs;
- calibrated abstention/refusal on unsupported inputs;
- no acceptance-rate optimization that trades away refusal correctness;
- invariance to row order, harmless formatting, and equivalent wording.

Do not use model-generated mappings to label its own training or evaluation
data. The corpus exporter deliberately uses the deterministic kernel with the
proposal agent disabled.

## Real-world implications

Appropriate near-term use is a controlled research, operations, or
documentation tool: translate a well-governed holdings file and a mandate
written in the covered vocabulary into an auditable mathematical artifact.
The certificate supports reproducibility and review of what was expressed; it
does not validate market assumptions, data timeliness, liquidity, transaction
costs, tax impact, legal restrictions, or investment suitability.

Production deployment needs controls outside this repository:

1. A data owner verifies prices, FX, corporate actions, security identifiers,
   and as-of timestamps before ingestion.
2. A qualified investment/risk owner approves the mandate, return convention,
   risk model, objective, constraints, and any regularization.
3. A human reviews all refusals, partial mappings, and non-blocking hazards;
   only explicitly supported terms are eligible for automation.
4. Execution remains separated from this pipeline. An OMS/risk system must
   apply pre-trade limits, liquidity and turnover checks, compliance rules,
   approvals, and post-trade reconciliation.
5. Version the Phi table, code, corpus schema, input data, certificate, and
   experiment configuration. Re-run the study and full CI after any change.

The system should not be presented as autonomous portfolio management or as a
substitute for financial, legal, compliance, or fiduciary judgment.
