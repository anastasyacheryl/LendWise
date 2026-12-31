"""Tests for storage and the history endpoints, on the lendwise_test database. Gemini is a fake."""
import json
from dataclasses import replace

import pytest

from app.agent.config import AgentSettings
from app.agent.decision import calculate_affordability, decide
from app.config import PROJECT_ROOT, get_settings
from app.main import app, get_policy_assistant, get_storage
from app.rag.answer import PolicyAssistant
from app.rag.gemini import GeminiRateLimitError
from app.risk_model import RiskModel
from app.schemas import LoanApplication, OccupationArea
from app.storage import Storage
from tests.test_agent import (
    ANALYSE, ANSWER, EXPLANATION, LOW, RECORD, FakeLLM, api, call, make_agent, post_agent, pytestmark, turn,  # noqa: F401
)
from tests.test_rag import SETTINGS, FakeRetriever, _draft, _hit
from tests.test_rag import FakeLLM as FakeAnswerLLM

COLLECTIONS = ("requests", "predictions", "assessments", "chats")
BODY = {"message": "Assess this.", "application": LOW}
UNKNOWN = "0" * 32


def counts(storage):
    return tuple(storage.database[name].count_documents({}) for name in COLLECTIONS)


@pytest.fixture
def make_stored_agent(make_agent, storage):
    """An agent that writes to the test database and to the report folder the API reads."""
    return lambda *turns: _with_api_reports(make_agent(*turns, store=storage))


def _with_api_reports(agent):
    agent.toolbox.settings = AgentSettings()
    return agent


def test_tests_cannot_reach_gemini_or_the_real_database(storage):
    assert SETTINGS.gemini_api_key == ""
    assert storage.database.name == "lendwise_test"


# ---- What is stored --------------------------------------------------------------------------
def test_assessment_is_stored_and_can_be_opened_again(api, make_stored_agent, post_agent, storage):
    what_if = turn(call("what_if_scenario", loan_amount_rm=10000))
    created = post_agent(make_stored_agent(ANALYSE, what_if, RECORD, ANSWER), BODY).json()
    assert counts(storage) == (1, 2, 1, 0)
    request = storage.database.requests.find_one()
    assert (request["_id"], request["status"]) == (created["assessment_id"], "completed")
    assert [p["kind"] for p in storage.database.predictions.find()] == ["submitted", "what_if"]

    listed = api.get("/assessments").json()
    assert [(a["assessment_id"], a["outcome"]) for a in listed] == [(created["assessment_id"], "approve")]
    detail = api.get(f"/assessments/{created['assessment_id']}").json()
    for field in ("answer", "decision", "prediction", "what_ifs", "trace", "warnings"):
        assert detail[field] == created[field], field
    assert detail["saved_by_agent"] and detail["report_available"]


def test_assessment_is_kept_when_the_agent_does_not_save_it(api, make_stored_agent, post_agent, storage):
    created = post_agent(make_stored_agent(ANALYSE, ANSWER, ANSWER), BODY).json()
    detail = api.get(f"/assessments/{created['assessment_id']}").json()
    assert not detail["saved_by_agent"] and not detail["report_available"]
    assert EXPLANATION in detail["answer"]


def test_failed_request_is_stored_without_an_assessment(make_stored_agent, post_agent, storage):
    post_agent(make_stored_agent(GeminiRateLimitError("limit reached")), BODY)
    assert counts(storage) == (1, 0, 0, 0)
    request = storage.database.requests.find_one()
    assert (request["status"], request["error"]) == ("failed", "limit reached")


def test_assessment_from_before_phase_5_opens_without_a_trace(api, make_stored_agent, post_agent, storage):
    created = post_agent(make_stored_agent(ANALYSE, RECORD, ANSWER), BODY).json()
    storage.database.assessments.update_one({}, {"$unset": dict.fromkeys(
        ("answer", "trace", "warnings", "llm_calls", "saved_by_agent"), "")})
    detail = api.get(f"/assessments/{created['assessment_id']}").json()
    assert (detail["answer"], detail["trace"]) == (None, None)
    assert detail["explanation"] == EXPLANATION


def test_policy_question_is_stored(api, storage):
    app.dependency_overrides[get_policy_assistant] = lambda: PolicyAssistant(
        SETTINGS, FakeRetriever([_hit()]), FakeAnswerLLM(_draft()))
    try:
        answer = api.post("/ask", json={"question": "Maximum tenure?"}).json()
    finally:
        app.dependency_overrides.clear()
    assert answer["warnings"] == [] and counts(storage) == (0, 0, 0, 1)
    assert "text" not in storage.database.chats.find_one()["retrieved"][0]
    chats = api.get("/chats").json()
    assert (chats[0]["question"], chats[0]["answer"]) == ("Maximum tenure?", answer["answer"])


def test_database_failure_keeps_the_result_but_not_the_history(api, make_agent, post_agent):
    broken = Storage(replace(AgentSettings(), mongodb_uri="mongodb://127.0.0.1:1", mongodb_timeout_ms=50))
    app.dependency_overrides[get_storage] = lambda: broken
    response = post_agent(make_agent(ANALYSE, RECORD, ANSWER), BODY)
    assert response.status_code == 200
    assert "will not appear in History" in response.json()["warnings"][-1]
    for path in ("/assessments", f"/assessments/{UNKNOWN}", "/chats"):
        history = api.get(path)
        assert (history.status_code, history.json()["detail"]["code"]) == (503, "storage")


# ---- PDF download ----------------------------------------------------------------------------
def test_report_download(api, make_stored_agent, post_agent, storage):
    created = post_agent(make_stored_agent(ANALYSE, RECORD, ANSWER), BODY).json()
    response = api.get(f"/assessments/{created['assessment_id']}/report")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


@pytest.mark.parametrize("bad_id", [
    "secret", "..%2Fsecret", "..%5Csecret", "%2e%2e%2f%2e%2e%2f.env", "C:%5Csecret", UNKNOWN.replace("0", "A"),
    UNKNOWN + ".pdf", UNKNOWN + "%0A", UNKNOWN[:-1],
])
def test_report_only_accepts_assessment_ids(api, bad_id):
    # A PDF next to the reports that must never be served
    (AgentSettings().report_dir / "secret.pdf").write_bytes(b"%PDF secret")
    response = api.get(f"/assessments/{bad_id}/report")
    assert response.status_code in (404, 422)
    assert b"%PDF" not in response.content


def test_unknown_assessment_is_not_found(api, storage):
    assert api.get(f"/assessments/{UNKNOWN}").status_code == 404
    assert api.get(f"/assessments/{UNKNOWN}/report").json()["detail"]["code"] == "not_found"


# ---- "Load example" in the frontend ----------------------------------------------------------
def test_form_examples_match_the_scenarios_and_their_outcomes():
    """Uses the real model. The scenarios were recorded before the form was simplified, also without occupation."""
    removed_options = {"TrialPeriod": "UpTo1Year"}
    model = RiskModel(get_settings())
    scenarios = {s["id"]: s for s in json.loads(
        (PROJECT_ROOT / "backend" / "evaluation" / "agent_scenarios.json").read_text(encoding="utf-8"))}
    examples = json.loads((PROJECT_ROOT / "frontend" / "src" / "examples.json").read_text(encoding="utf-8"))
    assert [e["id"] for e in examples] == ["low_risk", "borderline", "high_risk"]
    for example in examples:
        scenario = scenarios[example["id"]]
        expected = {k: removed_options.get(v, v) for k, v in scenario["application"].items()
                    if k not in ("signed_at", "occupation_area")}
        assert (example["application"], example["message"]) == (expected, scenario["message"])
        application = LoanApplication(**expected)
        outcome = decide(application, model.predict(application), calculate_affordability(application)).outcome
        assert outcome == scenario["expected"]["outcome"], example["id"]
        for area in OccupationArea:
            with_area = model.predict(application.model_copy(update={"occupation_area": area}))
            assert with_area == model.predict(application), (example["id"], area)
