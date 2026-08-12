"""
Agent policy -- the agent is off the critical path, and admission does not
listen to it.

Two facts, both load-bearing for the "verified math only" claim:

  1. `pipeline.run` does not invoke the agent unless asked. Batch and corpus
     paths see only the deterministic kernel, so no training record can carry a
     model-influenced mapping by default.
  2. Agent proposals -- even AUTO_ACCEPTED lexical ones -- do not move a book
     from REJECTED to admitted. The checker derives vocabulary coverage from
     PhiFin directly; the only path to admission is a human signing the mapping
     into the table. The agent's output is a triage queue, not a verdict.
"""

from __future__ import annotations

import inspect

from fin.agent import ResolutionAgent
from fin.checker import Verdict, check
from fin.extractors import from_holdings_csv
from fin.phi_fin import PhiFin
from fin.pipeline import run

UNMAPPED_CSV = """symbol,quantity,price,asset_class
X1,250,98.75,Sr Secured Nts
X2,100,52.40,Precious Metals Trust
"""

CLEAN_CSV = """symbol,quantity,price,asset_class,sector
AAPL,100,190.00,common stock,Technology
IEF,200,95.00,treasury,Government
"""


def test_pipeline_default_is_agent_off():
    sig = inspect.signature(run)
    assert sig.parameters["use_agent"].default is False


def test_default_run_produces_no_agent_report():
    result = run(holdings_csv=CLEAN_CSV, mandate="Long only.")
    assert result.agent_report is None


def test_opting_in_produces_a_report_but_never_mutates_phi():
    before = PhiFin.fingerprint()
    result = run(holdings_csv=UNMAPPED_CSV, use_agent=True)
    assert result.agent_report is not None
    assert PhiFin.fingerprint() == before


def test_agent_proposals_do_not_flip_admission():
    """The documented contract: proposals are a triage queue for phi sign-off,
    not a verdict. A book with unmapped vocabulary stays REJECTED even after
    the agent runs and applies what it can."""
    bp = from_holdings_csv(UNMAPPED_CSV)
    assert check(bp).verdict == Verdict.REJECTED
    bp2, report = ResolutionAgent().resolve(bp)
    assert check(bp2).verdict == Verdict.REJECTED
    assert report.final_verdict == "rejected"


def test_agent_report_surfaces_the_triage_queue():
    _, report = ResolutionAgent().resolve(from_holdings_csv(UNMAPPED_CSV))
    assert report.proposals  # something was proposed for the unmapped terms
    for p in report.proposals:
        assert p.evidence, "a proposal without evidence is not reviewable"
