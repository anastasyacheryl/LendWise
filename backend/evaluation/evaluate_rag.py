"""Evaluate the policy RAG with the real index and Gemini.

Run from the backend folder:
    python -m evaluation.evaluate_rag dev       rag_questions.json, the ten questions used to improve the prompt
    python -m evaluation.evaluate_rag holdout   rag_questions_holdout.json, ten new questions, to be run once

The holdout questions and their facts were written before the prompt was changed. Do not change the prompt, the
settings or the questions because of their result: the script refuses to replace a finished holdout run.
All questions are answered first and judged afterwards. If Gemini is busy (5xx), an answer is asked for
again after a pause. A judge request is not repeated, and its question is left for the next run. After a used-up quota (429) or a refused key, no more requests of that kind are
sent. Run the same command again later: answers and scores are kept in rag_partial_<set>.json as long as the prompts, settings and questions are the same.
Results go to rag_results_<set>.csv and rag_summary_<set>.json. The files of runs 1 and 2 are not touched.

Retrieval: hit@k = at least one expected page is in the top k chunks; page recall = share of expected pages.
Faithfulness: share of claims that a second Gemini model finds fully supported by the cited passages.
Correctness: the same judge compares the answer with a key fact written by hand before the first run.
Completeness (holdout): the judge looks for each fact, date, condition and exception separately. An answer is correct
only if all of them are stated.
Unanswerable questions have no expected page. They pass when the system says the documents do not cover them.
"""
import csv
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path

from pydantic import BaseModel

from app.main import build_policy_assistant
from app.rag.answer import SYSTEM_PROMPT, DraftAnswer
from app.rag.gemini import GeminiError
from app.schemas import AskResponse

FOLDER = Path(__file__).resolve().parent
# Not the answer model, to avoid a model grading itself. Runs 1 and 2 were judged by gemini-3.6-flash, which was
# overloaded on 29 Dec 2026.
JUDGE_MODEL = "gemini-3.8-flash"
PAUSE_SECONDS = 15                  # free-tier request limits
RETRY_SECONDS = (60,)               # waits before a request is repeated. The client already tries each one three times.
FATAL = re.compile(r"\b429\b|API key|Gemini key")    # the next request would fail too
MAX_BUSY = 2                        # failed questions in a row before the run gives up
TEMPORARY = re.compile(r"\b50[0-4]\b|Timeout|ConnectError")

QUESTIONS = {"dev": "rag_questions.json", "holdout": "rag_questions_holdout.json"}

JUDGE_PROMPT = """You check answers about bank policy. Be strict and use only the passages given.
For each numbered claim, set supported to true only if the cited passages state everything in the claim.
A changed number, scope, product or obligation (must / should / may) makes it unsupported.
Set correct to true only if the claims together state the key fact, without contradicting it.
If numbered facts are given, also decide for each one whether the claims state it. Paragraph numbers in brackets
only show where a fact comes from and need not be stated."""


class ClaimVerdict(BaseModel):
    claim: int
    supported: bool
    reason: str


class FactVerdict(BaseModel):
    fact: int
    stated: bool
    reason: str


class Verdict(BaseModel):
    claims: list[ClaimVerdict]
    facts: list[FactVerdict]
    correct: bool
    correct_reason: str


def with_retries(request):
    """Repeat a request when Gemini is busy. Other errors, such as a refused key, are raised at once."""
    for wait in RETRY_SECONDS:
        try:
            return request()
        except GeminiError as error:
            if not TEMPORARY.search(str(error)):
                raise
            print(f"  {error} Trying again in {wait} seconds.", file=sys.stderr, flush=True)
            time.sleep(wait)
    return request()


def fingerprint(items: list[dict], settings) -> str:
    """Changes when the prompts, the settings or the questions change, so old and new answers are never mixed."""
    parts = [SYSTEM_PROMPT, DraftAnswer.model_json_schema(), JUDGE_PROMPT, JUDGE_MODEL, items, settings.answer_model,
             settings.embedding_model, settings.top_k, settings.min_similarity, settings.include_effective_dates]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def retrieval_scores(expected: list[dict], response: AskResponse, top_k: int) -> dict:
    """Only the top k count. The effective date sections that are always added would make the score look better."""
    ranks = []
    for target in expected:
        ranks.append(next((rank for rank, p in enumerate(response.retrieved[:top_k], start=1)
                           if p.document == target["document"] and p.page_start <= target["page"] <= p.page_end), None))
    found = [rank for rank in ranks if rank]
    return {"hit": bool(found), "page_recall": len(found) / len(expected), "first_rank": min(found, default=None)}


def judge(llm, item: dict, response: AskResponse) -> Verdict:
    blocks = []
    for number, claim in enumerate(response.claims, start=1):
        passages = [p.text for s in claim.sources for p in response.retrieved
                    if p.document == s.document and p.page_start <= s.page <= p.page_end]
        blocks.append(f"Claim {number}: {claim.text}\nCited passages:\n" + "\n---\n".join(dict.fromkeys(passages)))
    facts = item.get("facts", [])
    key_fact = item.get("key_fact") or "; ".join(fact["text"] for fact in facts)
    numbered = "".join(f"Fact {n}: {fact['text']}\n" for n, fact in enumerate(facts, start=1))
    prompt = f"Question: {item['question']}\nKey fact: {key_fact}\n{numbered}\n" + "\n\n".join(blocks)
    # One attempt only: refused requests also use up the small daily quota of the judge model.
    verdict = llm.generate(prompt, JUDGE_PROMPT, Verdict, model=JUDGE_MODEL, attempts=1)
    if sorted(c.claim for c in verdict.claims) != list(range(1, len(response.claims) + 1)):
        raise GeminiError("The judge did not score every claim.")
    if facts and sorted(f.fact for f in verdict.facts) != list(range(1, len(facts) + 1)):
        raise GeminiError("The judge did not score every fact.")
    return verdict


def evaluate(item: dict, assistant, response: AskResponse) -> dict:
    row = {"id": item["id"], "question": item["question"], "answerable": bool(item["expected"]),
           "expected_pages": "; ".join(f"{e['document']} p. {e['page']}" for e in item["expected"]) or "none"}
    row |= {"covered": response.covered, "top_similarity": response.retrieved[0].similarity,
            "answer": response.answer, "claims": len(response.claims)}
    if item["expected"]:
        row |= retrieval_scores(item["expected"], response, assistant.settings.top_k)
    facts = item.get("facts", []) if item["expected"] else []
    if facts:
        row |= {"facts": len(facts), "stated_facts": 0,
                "missing_facts": "; ".join(f"{fact['type']}: {fact['text']}" for fact in facts)}
    if response.claims:
        verdict = judge(assistant.llm, item, response)
        if facts:
            stated = {f.fact for f in verdict.facts if f.stated}
            missing = [fact for n, fact in enumerate(facts, start=1) if n not in stated]
            verdict.correct = not missing
            row |= {"stated_facts": len(stated),
                    "missing_facts": "; ".join(f"{fact['type']}: {fact['text']}" for fact in missing)}
        row |= {"supported_claims": sum(c.supported for c in verdict.claims), "correct": verdict.correct,
                "judge_notes": " | ".join([c.reason for c in verdict.claims if not c.supported]
                                          + ([] if verdict.correct else [verdict.correct_reason]))}
    else:
        row["correct"] = not item["expected"]
    return row


def work_through(items: list[dict], step, save) -> None:
    """Do one step for every question. Skip a question that fails, but stop after several in a row."""
    busy = 0
    for number, item in enumerate(items):
        if number:
            time.sleep(PAUSE_SECONDS)
        try:
            step(item)
        except GeminiError as error:
            print(f"Question {item['id']} is left for the next run: {error}", file=sys.stderr, flush=True)
            busy += 1
            if FATAL.search(str(error)) or busy == MAX_BUSY:
                return
        else:
            busy = 0
            save()


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    retrieved = [r for r in answerable if "hit" in r]
    judged = [r for r in rows if "supported_claims" in r]
    claims = sum(r["claims"] for r in judged)
    facts = sum(r.get("facts", 0) for r in answerable)
    completeness = {"stated_facts": f"{sum(r.get('stated_facts', 0) for r in answerable)}/{facts}"} if facts else {}
    return completeness | {
        "questions": len(rows),
        "retrieval_hit_rate": f"{sum(r['hit'] for r in retrieved)}/{len(answerable)}",
        "mean_page_recall": round(sum(r["page_recall"] for r in retrieved) / len(retrieved), 3) if retrieved else None,
        "faithful_claims": f"{sum(r['supported_claims'] for r in judged)}/{claims}",
        "correct_answerable": f"{sum(r.get('correct', False) for r in answerable)}/{len(answerable)}",
        "correct_refusals": f"{sum(r.get('correct', False) for r in unanswerable)}/{len(unanswerable)}",
    }


def main() -> None:
    name = sys.argv[1] if len(sys.argv) == 2 else ""
    if name not in QUESTIONS:
        raise SystemExit("Say which questions to run: dev or holdout")
    results, summary_file = FOLDER / f"rag_results_{name}.csv", FOLDER / f"rag_summary_{name}.json"
    if name == "holdout" and summary_file.exists():
        raise SystemExit("The holdout questions were already evaluated. A second run would no longer be an untouched test.")
    logging.getLogger().setLevel(logging.WARNING)
    for noisy in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    items = json.loads((FOLDER / QUESTIONS[name]).read_text(encoding="utf-8"))
    assistant = build_policy_assistant()
    partial_file, version = FOLDER / f"rag_partial_{name}.json", fingerprint(items, assistant.settings)
    saved = json.loads(partial_file.read_text(encoding="utf-8")) if partial_file.exists() else {}
    saved = saved if saved.get("version") == version else {"version": version}
    answers, finished = saved.setdefault("answers", {}), saved.setdefault("rows", {})

    def save() -> None:
        partial_file.write_text(json.dumps(saved, indent=1), encoding="utf-8")

    def answer(item: dict) -> None:
        response = with_retries(lambda: assistant.ask(item["question"]))
        answers[str(item["id"])] = response.model_dump(mode="json")
        print(f"Question {item['id']} answered: {response.answer}", flush=True)

    def score(item: dict) -> None:
        row = evaluate(item, assistant, AskResponse.model_validate(answers[str(item["id"])]))
        finished[str(item["id"])] = row
        print(json.dumps(row, ensure_ascii=True), flush=True)

    # All answers first, so a busy judge model does not hold them up.
    work_through([i for i in items if str(i["id"]) not in answers and str(i["id"]) not in finished], answer, save)
    work_through([i for i in items if str(i["id"]) in answers and str(i["id"]) not in finished], score, save)
    if len(finished) < len(items):
        raise SystemExit(f"{len(finished)} of {len(items)} questions are scored and kept. No summary was saved yet. "
                         "Run the same command again later to go on.")
    rows = [finished[str(item["id"])] for item in items]

    summary = {"answer_model": assistant.settings.answer_model, "judge_model": JUDGE_MODEL,
               "embedding_model": assistant.settings.embedding_model, "top_k": assistant.settings.top_k,
               "min_similarity": assistant.settings.min_similarity} | summarise(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(results, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
