# Admission study

`python3 benchmarks/admission_study.py` -- 131 deterministic cases through `fin.pipeline.run`.
No timestamps, no RNG, no network: re-running rewrites this file byte-identically.

An admission rate describes the decision surface; it is not an accuracy. A
pipeline that admitted everything would report 100% here and be worthless, so
the refusal codes below are the substance.

## Admission verdicts

| Verdict | Cases | Share |
|---|---:|---:|
| admitted | 61 | 46.6% |
| degraded | 47 | 35.9% |
| rejected | 23 | 17.6% |

## Certificate outcomes

| Outcome | Cases | Share |
|---|---:|---:|
| verified | 74 | 56.5% |
| failed_gate | 10 | 7.6% |
| no_program | 24 | 18.3% |
| refused_admission | 23 | 17.6% |

## By population

| Population | Cases | Admitted | Degraded | Rejected | Verified |
|---|---:|---:|---:|---:|---:|
| `example_book` | 5 | 4 | 1 | 0 | 3 |
| `replay_corpus` | 106 | 49 | 44 | 13 | 67 |
| `research_validation` | 20 | 8 | 2 | 10 | 4 |

## Top blocking hazard codes

Refusals at the trusted boundary: the input never reached a program.

| Code | Cases |
|---|---:|
| `FH-AMBIG` | 9 |
| `FH-PERIOD` | 3 |
| `FH-ORDER` | 2 |
| `FH-RETCONV` | 2 |
| `FH-SMALLN` | 2 |
| `FH-UNMAPPED` | 2 |
| `FH-UNPARSED` | 2 |
| `FH-DERIV` | 1 |

## Top failed gate codes

Programs that were admitted, emitted, and then refused certification.

| Code | Cases |
|---|---:|
| `FEAS` | 6 |
| `HORIZON` | 2 |
| `MEASURE` | 1 |
| `PSD` | 1 |

## Practitioner sign-off on the trusted base

- store `phi_signoff.json` present: **false**
- EXACT phi entries: **45**
- signed off by a practitioner: **0** (**0.0%**)
- reviewers: none

Sign-off covers phi VOCABULARY -- whether a word on a desk denotes the primitive it is mapped to. No test in this repository can establish it, and this study does not attempt to: the figure is whatever the sign-off store holds.

This figure is read from the sign-off store by `fin.audit.coverage_report()`
and reproduced by `fin_translate.py audit --signoff-status`. Nothing in this
study can raise it; only a practitioner reading the table can.
