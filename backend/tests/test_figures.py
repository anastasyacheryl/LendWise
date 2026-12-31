"""Tests for the figure check: written cases, and the explanations Gemini wrote in the saved agent runs."""
import json
from types import SimpleNamespace

import pytest

from app.agent.figures import check_basis, check_figures, without_borrowed_citations
from app.config import PROJECT_ROOT
from app.schemas import AgentResponse, LoanApplication

EVALUATION = PROJECT_ROOT / "backend" / "evaluation"
SCENARIOS = {s["id"]: s for s in json.loads((EVALUATION / "agent_scenarios.json").read_text(encoding="utf-8"))}


def saved_answers():
    for name in ("agent_results_run1.json", "agent_results.json"):
        for scenario, result in json.loads((EVALUATION / name).read_text(encoding="utf-8")).items():
            if "response" in result:
                yield pytest.param(scenario, result["response"], id=f"{name}-{scenario}")


def state_of(scenario: str, response: dict) -> dict:
    body = AgentResponse.model_validate(response)
    application = SCENARIOS[scenario]["application"]
    return {"application": LoanApplication(**application) if application else None, "decision": body.decision,
            "prediction": body.prediction.model_dump() if body.prediction else None, "affordability": body.affordability,
            "what_ifs": body.what_ifs, "trace": body.trace}


@pytest.fixture(scope="module")
def state():
    """The borderline case: PD 20.74%, DSR 38.02%, instalment RM 697.04, residual income RM 2,602.96, 48 months."""
    saved = json.loads((EVALUATION / "agent_results.json").read_text(encoding="utf-8"))["borderline"]["response"]
    return state_of("borderline", saved)


@pytest.mark.parametrize("scenario, response", list(saved_answers()))
def test_real_explanations(scenario, response):
    state = state_of(scenario, response)
    assert check_basis(response["answer"], state["decision"]) == []
    warnings = check_figures(response["answer"], state)
    if "exceeds RM 100,000 threshold" in response["answer"]:    # the wrong sentence of run 1
        assert len(warnings) == 1 and "RM 20,000.00 (exceeds RM 100,000" in warnings[0]
    else:
        assert warnings == []


@pytest.mark.parametrize("text", [
    "PD 20.7%, 20.74% or 21%. DSR 38.02% or 38%. The instalment is RM 697.04, about RM 697, and RM 2,602.96 is left.",
    "The tenure of 48 months (4 years) is under the maximum of 10 years, or 120 months.",
    "Total repayments are RM 1,597.04 a month.",
    "The PD of 20.7% is above the approval limit of 18% and below 36%.",
    "The PD of 20.7% is not below 18%.",
    "RM 20,000 does not exceed the RM 100,000 threshold.",
    "The loan is RM 20,000, and the module is only needed above RM 100,000.",
    "A PD of 18% leads to review and above 36% leads to rejection.",
    "Tempoh pinjaman ialah 48 bulan, had maksimum 10 tahun. Nisbah khidmat hutang 38%.",
])
def test_correct_text_has_no_warning(state, text):
    assert check_figures(text, state) == []


@pytest.mark.parametrize("text, expected", [
    ("The DSR is 43%.", "43%"),
    ("The PD is 20.8%.", "20.8%"),
    ("The instalment is RM 750.", "RM 750"),
    ("The tenure is 36 months.", "36 months"),
    ("RM 20,000 is above the RM 100,000 threshold.", "RM 20,000 is above the RM 100,000"),
    ("The PD of 20.7%, which is below the approval limit of 18%.", "20.7%, which is below the approval limit of 18%"),
    ("RM 20,000 does not exceed RM 4,200.", "RM 20,000 does not exceed RM 4,200"),
])
def test_wrong_text_has_a_warning(state, text, expected):
    warnings = check_figures(text, state)
    assert len(warnings) == 1 and expected in warnings[0]


@pytest.mark.parametrize("text, wrong", [
    # Written by Gemini in run 5
    ("The loan amount is RM 20,000.00, which is below the threshold for the financial education module under paragraph 10.17 "
     "(both are prototype assumptions).", "Financial education module"),
    ("The maximum tenure of 10 years is an assumption.", "Maximum tenure"),
    ("The maximum tenure is a BNM requirement, not an assumption.", None),
    ("The debt service ratio limit of 60% is a prototype assumption.", None),
    ("The 60% debt service ratio is an assumption, and the maximum tenure is 10 years.", None),
    ("The 60% limit is an assumption. The maximum tenure is 10 years.", None),
])
def test_a_bnm_rule_called_an_assumption_gives_a_warning(state, text, wrong):
    warnings = check_basis(text, state["decision"])
    assert (len(warnings) == 1 and wrong in warnings[0]) if wrong else warnings == []


CITE = "[BNM Personal Financing (2025), p. 3]"


@pytest.mark.parametrize("text, expected", [
    # Written by Gemini in run 7
    (f"The debt service ratio is 77.9%, which exceeds the prototype assumption limit of at most 60% {CITE}. The income "
     f"verification is currently unverified, which is a prototype assumption requiring a manual check {CITE}.\n\nPlease check it.",
     "The debt service ratio is 77.9%, which exceeds the prototype assumption limit of at most 60%. The income "
     "verification is currently unverified, which is a prototype assumption requiring a manual check.\n\nPlease check it."),
    (f"The maximum tenure is 10 years {CITE}. The 60% debt service ratio is an assumption.", None),
    (f"The debt service ratio is an assumption, and the maximum tenure is 10 years {CITE}.", None),
    (f"Banks must assess affordability {CITE}.", None),
])
def test_a_bnm_citation_is_not_attached_to_an_assumed_limit(state, text, expected):
    assert without_borrowed_citations(text, state["decision"]) == (expected or text)


def test_no_tool_results_and_no_figures():
    assert check_figures("The documents do not cover this question.", {}) == []
    assert len(check_figures("At most 10 years.", {"trace": [SimpleNamespace(ok=False, name="retrieve_policy", output={})]})) == 1
