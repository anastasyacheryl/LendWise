"""Run the agent scenarios against a running server, with real Gemini, /predict and MongoDB.

Start the server first, then from the backend folder:  python -m evaluation.agent_scenarios <run> [scenario id ...]
Each scenario uses about 3 generation requests of the daily Gemini quota. Runs 1 and 2 were
made with the first version of the agent and are kept. Use 3, 4 and 5 to see whether the results are stable.
Results of the scenarios that ran replace their earlier entries in agent_results_run<run>.json.
"""
import json
import sys
import time
from pathlib import Path

import httpx
from pymongo import MongoClient

from app.agent.config import AgentSettings

FOLDER = Path(__file__).resolve().parent
settings = AgentSettings()
# The free tier allowed about 15 generation requests per minute when this was written.
PAUSE_SECONDS = 30


def run_checks(expected: dict, body: dict, record: dict | None) -> dict[str, bool]:
    called = [s["name"] for s in body["trace"] if s["kind"] == "tool"]
    decision = body["decision"]
    checks = {
        "outcome": (decision["outcome"] if decision else None) == expected["outcome"],
        "all_expected_tools_called": set(expected["tools"]) <= set(called),
        "no_unexpected_tools": set(called) <= set(expected["tools"]) | {"retrieve_policy"},
        "no_failed_tool_calls": all(s["ok"] for s in body["trace"]),
        "no_warnings": not body["warnings"],
    }
    if expected["recorded"]:
        checks["policy_passages_found"] = bool(body["policy_passages"])
        pdf = settings.report_dir / (body["report_file"] or "missing.pdf")
        checks["record_in_mongodb"] = bool(record) and record["decision"]["outcome"] == expected["outcome"]
        checks["pdf_created"] = pdf.exists() and pdf.read_bytes().startswith(b"%PDF")
    else:
        checks["nothing_recorded"] = record is None and body["report_file"] is None
    if "what_if" in expected:
        wanted = dict(expected["what_if"])
        outcome = wanted.pop("outcome")
        checks["what_if"] = any(all(w[k] == v for k, v in wanted.items()) and w["decision"]["outcome"] == outcome
                                for w in body["what_ifs"])
    if "cites" in expected:
        checks["cites_expected_page"] = expected["cites"] in body["answer"]
    return checks


def main() -> None:
    if len(sys.argv) < 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) < 3:
        raise SystemExit("Give the number of the run first, 3 or higher")
    results_file = FOLDER / f"agent_results_run{sys.argv[1]}.json"
    scenarios = json.loads((FOLDER / "agent_scenarios.json").read_text(encoding="utf-8"))
    wanted = sys.argv[2:] or [s["id"] for s in scenarios]
    results = json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else {}
    records = MongoClient(settings.mongodb_uri)[settings.mongodb_database]["assessments"]

    for number, scenario in enumerate(s for s in scenarios if s["id"] in wanted):
        if number:
            time.sleep(PAUSE_SECONDS)
        response = httpx.post(f"{settings.api_url}/agent", timeout=300,
                              json={"message": scenario["message"], "application": scenario["application"]})
        print(f"\n===== {scenario['id']}: HTTP {response.status_code}")
        if response.status_code != 200:
            print(response.text)
            results[scenario["id"]] = {"passed": False, "error": response.text}
            continue
        body = response.json()
        checks = run_checks(scenario["expected"], body, records.find_one({"_id": body["assessment_id"]}))
        results[scenario["id"]] = {"passed": all(checks.values()), "checks": checks, "response": body}
        for step in body["trace"]:
            print(f"  {step['step']}. {step['name']}({json.dumps(step['input'])[:150]}) "
                  f"{'ok' if step['ok'] else step['output']} {step['duration_ms']} ms")
        if body["prediction"]:
            print(f"  PD {body['prediction']['probability_of_default']:.4f}, "
                  f"DSR {body['affordability']['debt_service_ratio']:.4f}, reasons {body['decision']['reasons']}")
        for w in body["what_ifs"]:
            print(f"  what-if: PD {w['probability_of_default']:.4f}, "
                  f"DSR {w['affordability']['debt_service_ratio']:.4f}, {w['decision']['outcome']}")
        print(f"\n{body['answer']}\n")
        print(f"  warnings {body['warnings']}, LLM calls {body['llm_calls']}, PDF {body['report_file']}")
        print(f"  {'PASS' if all(checks.values()) else 'FAIL'} {checks}")

    results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{sum(r['passed'] for r in results.values())} of {len(scenarios)} scenarios passed")


if __name__ == "__main__":
    main()
