"""Tests for the RAG evaluation script. Offline: the assistant and the judge are fakes."""
import json
from types import SimpleNamespace

import pytest

from app.rag.config import POLICY_DOCUMENTS, RagSettings
from app.rag.documents import load_chunks
from app.rag.gemini import GeminiError
from app.schemas import AskResponse, PolicyClaim, PolicySource, RetrievedPassage
from evaluation import evaluate_rag as script

DOCUMENT = "BNM Personal Financing (2025)"
ITEM = {"id": 1, "question": "Which date?", "expected": [{"document": DOCUMENT, "page": 9}, {"document": DOCUMENT, "page": 5}],
        "facts": [{"type": "fact", "text": "Prohibited"}, {"type": "date", "text": "1 January 2027"}]}


def assistant(stated, covered=True):
    def passage(page):
        return RetrievedPassage(document=DOCUMENT, section="x", page_start=page, page_end=page, similarity=0.8, text="t")

    claims = [PolicyClaim(text="Prohibited.", sources=[PolicySource(document=DOCUMENT, page=9, section="x", printed_page=8)])]
    response = AskResponse(question="Which date?", covered=covered, answer="a", claims=claims if covered else [],
                           retrieved=[passage(9), passage(5)])    # page 5 comes after the top k
    verdict = script.Verdict(claims=[script.ClaimVerdict(claim=1, supported=True, reason="")], correct=True, correct_reason="",
                             facts=[script.FactVerdict(fact=n, stated=n in stated, reason="") for n in (1, 2)])
    return SimpleNamespace(ask=lambda question: response, settings=SimpleNamespace(top_k=1),
                           llm=SimpleNamespace(generate=lambda *args, **kwargs: verdict))


def evaluate(fake):
    return script.evaluate(ITEM, fake, fake.ask(ITEM["question"]))


def test_an_answer_is_correct_only_with_every_fact():
    complete, incomplete = (evaluate(assistant(stated)) for stated in ({1, 2}, {1}))
    assert complete["correct"] and complete["missing_facts"] == ""
    assert not incomplete["correct"] and incomplete["missing_facts"] == "date: 1 January 2027"
    refused = evaluate(assistant(set(), covered=False))
    summary = script.summarise([complete, incomplete, refused])
    assert (summary["stated_facts"], summary["correct_answerable"]) == ("3/6", "1/3")


def test_added_effective_dates_do_not_count_as_retrieved():
    assert evaluate(assistant({1, 2}))["page_recall"] == 0.5


def busy(times, then, message="Generation request failed (ServerError 503)."):
    left = [times]

    def request(*args, **kwargs):
        if left[0]:
            left[0] -= 1
            raise GeminiError(message)
        return then
    return request


def test_a_busy_gemini_is_asked_again_but_a_limit_or_a_refused_key_is_not(monkeypatch):
    waits = []
    monkeypatch.setattr(script.time, "sleep", waits.append)
    assert script.with_retries(busy(1, "ok")) == "ok"
    assert waits == [60]
    with pytest.raises(GeminiError):
        script.with_retries(busy(9, "ok"))
    waits.clear()
    for message in ("Gemini refused the API key.", "The Gemini request limit was reached (429)."):
        with pytest.raises(GeminiError):
            script.with_retries(busy(1, "ok", message))
    assert waits == []


@pytest.fixture
def run_dev(tmp_path, monkeypatch):
    """Runs the script on five questions. The judge raises the errors in the list first."""
    items = [{**ITEM, "id": n, "question": f"Question {n}?"} for n in range(1, 6)]
    (tmp_path / "rag_questions.json").write_text(json.dumps(items))
    monkeypatch.setattr(script, "FOLDER", tmp_path)
    monkeypatch.setattr(script, "RETRY_SECONDS", ())
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    monkeypatch.setattr("sys.argv", ["evaluate_rag", "dev"])
    fake, asked, judged, failures = assistant({1, 2}), [], [], []
    response, verdict = fake.ask(None), fake.llm.generate()

    def ask(question):
        asked.append(question)
        return response

    def generate(prompt, *args, **kwargs):
        judged.append(prompt.split("\n")[0].removeprefix("Question: "))
        if failures:
            raise GeminiError(failures.pop(0))
        return verdict

    fake.ask, fake.llm.generate, fake.settings = ask, generate, RagSettings()
    monkeypatch.setattr(script, "build_policy_assistant", lambda: fake)
    return SimpleNamespace(folder=tmp_path, asked=asked, judged=judged, failures=failures)


BUSY = "Generation request failed (ServerError 503)."


def test_a_busy_judge_only_leaves_its_own_question(run_dev):
    run_dev.failures[:] = [BUSY]
    with pytest.raises(SystemExit, match="4 of 5"):
        script.main()
    assert len(run_dev.asked) == 5 and not (run_dev.folder / "rag_summary_dev.json").exists()
    run_dev.judged.clear()
    script.main()
    assert len(run_dev.asked) == 5 and run_dev.judged == ["Question 1?"]
    assert json.loads((run_dev.folder / "rag_summary_dev.json").read_text())["questions"] == 5


@pytest.mark.parametrize("failures, requests", [([BUSY] * 5, 2), (["The Gemini request limit was reached (429)."], 1)])
def test_a_judge_that_stays_busy_or_a_limit_stops_the_run(run_dev, failures, requests):
    run_dev.failures[:] = failures
    with pytest.raises(SystemExit, match="0 of 5"):
        script.main()
    assert len(run_dev.judged) == requests


def test_a_finished_holdout_run_is_not_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "FOLDER", tmp_path)
    monkeypatch.setattr("sys.argv", ["evaluate_rag", "holdout"])
    (tmp_path / "rag_summary_holdout.json").write_text("{}")
    with pytest.raises(SystemExit, match="already evaluated"):
        script.main()


def test_holdout_questions_are_new_and_point_to_indexed_pages():
    dev, holdout = (json.loads((script.FOLDER / name).read_text(encoding="utf-8")) for name in script.QUESTIONS.values())
    assert len(holdout) == 10 and sum(not q["expected"] for q in holdout) == 2
    assert not {q["question"] for q in dev} & {q["question"] for q in holdout}
    settings = RagSettings()
    chunks = load_chunks(settings.policy_dir, POLICY_DOCUMENTS, settings.chunk_chars, settings.overlap_chars)
    pages = {(c.document, page) for c in chunks for page in range(c.page_start, c.page_end + 1)}
    assert {(e["document"], e["page"]) for q in holdout for e in q["expected"]} <= pages
