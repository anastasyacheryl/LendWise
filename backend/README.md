# LendWise backend (FastAPI)

For instructions on running the full app with Docker, see the [project README](../README.md). This guide covers local development.

## Run locally
Run these commands from the `backend/` folder:

```bash
pip install -r requirements-dev.txt
python -m app.rag.build_index    # once, and after changing the PDFs or chunking (about 3 minutes)
uvicorn app.main:app --reload
```

`/ask` and the policy index require `GEMINI_API_KEY`. Set it in your environment or in `<project>/.env`. `/predict` works without the key. `/agent` also requires MongoDB; from the project folder, start it with `docker compose -f docker-compose.yml -f docker-compose.build.yml up -d mongodb`.

For interactive API documentation, open http://localhost:8000/docs.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and model status |
| GET | `/model-info` | Model version, training years, calibration, thresholds, FX rate |
| POST | `/predict` | Calibrated 12-month PD, risk band (approve / review / reject) and top 5 SHAP factors |
| POST | `/ask` | Answer a policy question from the BNM documents, with a `[document, page]` citation on every claim |
| POST | `/agent` | Assess an application or answer a question with the agent. Returns the outcome, the explanation and the trace |
| GET | `/assessments` | Saved assessments, newest first |
| GET | `/assessments/{id}` | One assessment with its trace |
| GET | `/assessments/{id}/report` | PDF report. The ID must be 32 hex characters, so only report files can be served |
| GET | `/chats` | Earlier policy questions, newest first |

Example request: `examples/sample_request.json`.

Endpoint errors include `detail.code` and `detail.message`. Possible status and error codes are: 429 `gemini_rate_limit`, 502 `agent_failed` or `policy_failed`, 503 `not_ready` or `storage`, 404 `not_found`. If Gemini fails after the rules determine an outcome, `/agent` still returns that result with a warning.

## What is stored in MongoDB
| Collection | One document per | Content |
|---|---|---|
| `requests` | `POST /agent` | Message, application, status (`running`, `completed`, `failed`), error |
| `predictions` | Prediction made by the agent | Request ID, submitted or what-if, loan terms, PD, band, factors, model file |
| `assessments` | Assessed application | Record saved by the agent, plus the final answer, trace and warnings |
| `chats` | `POST /ask` | Question, answer, claims with sources |

Direct calls to `/predict` are not stored. If MongoDB is unavailable, `/agent` and `/ask` still return answers, along with a warning.

## How a prediction is made
1. Because the model was trained on euro amounts, RM values are converted to EUR using a fixed rate (`MYR_PER_EUR`). The default is 4.51, based on the ECB reference rate on 3 Dec 2026. Ratios (loan / income, instalment / income) do not depend on the currency.
2. Unless provided, the monthly instalment is calculated using the annuity formula. `/agent` rejects (422) a supplied instalment that is more than 5% below the calculated amount, since that could hide an unaffordable loan.
3. Money values and ratios are capped with `models/clip_bounds.json`, in the same order as section 2a of the notebook. Capped inputs are reported in `warnings`.
4. The saved preprocessor, LightGBM model, and Platt calibrator produce the PD.
5. SHAP contributions are rescaled to the final PD's log-odds, so the base value plus all contributions equals the reported PD exactly.

`ApplicationSignedHour` and `ApplicationSignedWeekday` are fixed for every prediction, including what-if scenarios (`MODEL_SIGNED_HOUR`, `MODEL_SIGNED_WEEKDAY`). The defaults, hour 10 and weekday 3, are the most common values in the 2018-2023 training loans (22,987 and 45,732 of 256,841). They are the same for everyone, so they are left out of the shown factors. `signed_at` is the real time, used for the record and for rules with a start date.

`occupation_area` is optional and is not collected by the form. It is marked "not provided" for every loan from 2018 to 2023, so the model does not use it and the PD stays the same regardless of its value. If the field is absent, no value is added to the record.

The form does not collect the bureau fields `DebtToIncome` and `FreeCash`. They are left missing and filled using the pipeline's median imputation.

The time is fixed because the borderline example produced PDs between 19% and 28% with the actual application time, depending on the hour and weekday. On the 2022-2023 test loans, the evaluation model with a fixed time scores ROC-AUC 0.6487 instead of 0.6494 and Brier 0.1155 instead of 0.1153 (`notebooks/fixed_time_comparison.py`, `models/fixed_time_comparison.csv`).

`app/labels.py` holds the plain labels for category values, used in results, explanations and PDFs. The API and the model keep the original values. `frontend/src/labels.json` is the same table, and a test compares them.

## How a policy question is answered
1. `app/rag/documents.py` extracts three BNM PDFs (`POLICY_DOCUMENTS` in `app/rag/config.py`), removes headers and contents pages, and packs whole paragraphs into chunks of up to 2,000 characters (about 500 tokens) with up to 300 characters of overlap. 33 pages of sample disclosure forms are skipped because their text layer has missing letters.
2. The chunks are embedded with `gemini-embedding-2` (768 dimensions) and stored in Chroma, in `storage/chroma`.
3. A question retrieves the 5 closest chunks. If the best cosine similarity is below 0.62, the answer is "not covered" and the LLM is not called. The "Effective date" section of each document that was found is always added, so an answer can say when a rule starts.
4. Gemini first lists the parts of the question and the dates, conditions and exceptions that limit the answer, and then returns separate claims, each naming its excerpt and page. Claims whose citation does not match a retrieved page are dropped.

Citations use the PDF file page number. `printed_page` stores the page number printed on the page, which is one lower.

To retrieve chunks from Python without calling the LLM, use `build_policy_assistant().retriever.retrieve("question")` from `app/main.py`.

## RAG evaluation
```bash
python -m evaluation.evaluate_rag dev        # the ten questions below, used for development
python -m evaluation.evaluate_rag holdout    # ten new questions, to be run once
```
The holdout questions (`rag_questions_holdout.json`) and the facts, dates, conditions, and exceptions required for a complete answer were written on 29 Dec 2026, before the prompt changed. Do not use the holdout results to make further adjustments. The script will not overwrite a completed holdout run.

The script uses `gemini-3.8-flash` to judge results. Runs 1 and 2 used `gemini-3.6-flash` as the judge.

### Run 3 (30 Dec 2026, current prompt)
| Measure | Development questions | New questions (holdout) |
|---|---|---|
| Retrieval hit@5 | 8/8 | 8/8 |
| Claims supported by the cited passages | 23/23 | 17/18 |
| Correct and complete answers | 8/8 | 7/8 |
| Correct "not covered" replies | 2/2 | 2/2 |

- The Gemini judge was overloaded (503 and 504), so an AI assistant (Claude) compared the saved answers with the BNM text and the key facts. Compare these scores with runs 1 and 2 with care.
- The prompt was changed after the errors in the development questions had been seen, so the holdout column is the fairer result.
- Question 11 is incomplete: it gives the rule and its date, but not that the rule is only for personal, domestic or household purposes (paragraph 10.3), and not the exceptions (paragraph 10.5).
- The answers are in `evaluation/rag_partial_dev.json` and `rag_partial_holdout.json`. They hold no judge scores, except for development question 1.

### Runs 1 and 2 (earlier prompt)

The set contains ten questions. Expected pages and key facts were recorded before the first run: eight questions are answerable from the documents, and two are not. `gemini-3.5-flash-lite` answers and `gemini-3.6-flash` judges.

| Measure | Run 1 | Run 2 |
|---|---|---|
| Retrieval hit@5 | 8/8 | 8/8 |
| Claims supported by the cited passages | 12/12 | 14/14 |
| Answers that state the key fact | 6/8 | 6/8 |
| Correct "not covered" replies | 2/2 | 2/2 |

- After run 1, two changes were made: definitions are no longer split between chunks (question 8), and the prompt asks for every part of the question. Run 2 is therefore not an untouched test of the system.
- Still failing in run 2: question 2 omits that the flat-rate ban starts on 1 January 2027, although that page was retrieved; question 3 omits the acceptance and affordability conditions.
- The hit rate counts pages, so it does not show whether the chunk holds the full answer. In run 1, question 8 was a hit with half of the definition missing.
- Faithfulness covers only the claims that were made, not what was left out. The set is small and the judge is also an LLM.

Files: `evaluation/rag_results.csv`, `rag_summary.json`, and the same with `_run1`. Fully judged runs are saved as `rag_results_dev.csv` and `rag_results_holdout.csv`, with a `rag_summary_` file each.

## How the agent works
`app/agent/graph.py` is a LangGraph graph: `llm -> run_tools -> apply_rules -> llm ... -> end`. Gemini selects which tools to use:

| Tool | What it does |
|---|---|
| `predict_risk` | Calls `POST /predict` over HTTP (`LENDWISE_API_URL`) |
| `retrieve_policy` | Searches the policy index, with the same similarity cutoff as `/ask` |
| `loan_calculator` | Instalment, residual income, debt service ratio, income against the minimum wage |
| `what_if_scenario` | Repeats prediction, calculation and rules with changed loan terms |
| `save_assessment` | Writes the assessment to MongoDB (`assessments`) |
| `generate_pdf_report` | Creates `storage/reports/<assessment id>.pdf` |

The LLM does not determine the outcome. Once prediction and calculator results are available, `app/agent/decision.py` applies these rules. The most severe result takes precedence:

| Rule | If not met | Basis |
|---|---|---|
| PD below 18% (review from 18%, reject from 36%) | review / reject | Model thresholds, from an assumed 5:1 cost ratio |
| Residual income above RM 0 | reject | Assumption |
| Debt service ratio at most 60% | review | **Assumption.** The BNM Responsible Financing document is not in the knowledge base |
| Income at least RM 1,700 | review | Minimum Wages Order 2024; using it as a review trigger is an assumption |
| Income verified | review | Assumption |
| Tenure at most 120 months | reject | BNM Personal Financing (2025), paragraph 10.1 |
| Education module above RM 100,000 | review | BNM Personal Financing (2025), paragraph 10.17, for applications from 1 January 2027 |

- `/agent` writes the "Recommendation" line from the rule result. The LLM text follows it.
- The LLM gets the basis of each rule as "Assumption" or "BNM". Category values and internal field names that still appear in its text are replaced with plain words.
- If the LLM has not found any policy passages when the rules run, the code does the search itself and adds the passages to the last tool response. The trace shows `"started_by": "code"`. If the search fails, the outcome stays the same and the response has a warning.
- `app/agent/figures.py` compares the percentages, RM amounts, months and years in the explanation with the tool results, and checks comparisons such as "RM 20,000 exceeds RM 100,000". A mismatch gives a warning in the response and a note in the PDF. The text is not changed. A correct figure with the wrong name is not found. A sentence that calls a BNM rule an assumption gives a warning too. BNM citations in a sentence that is only about an assumed limit are removed, because they would make the limit look like a BNM rule.
- Every page reference in the answer and the saved explanation is checked, also when it is written differently, such as "BNM Personal Financing (2025) (page 8)". Valid ones are rewritten as `[document, p. N]`. A page without a document belongs to the document named last. References to an unknown document, or to a page that was neither retrieved nor used by a rule, are replaced with "[citation not verified]", and the answer gets a warning. This checks the page, not whether the page supports the sentence. `/ask` does not need this step, because Gemini returns its citations there as data.
- If the LLM wants to finish an assessment without a record or PDF, it is reminded once. If they are still missing, the response has a warning.
- A request typically uses 2 to 4 generation calls, with a maximum of 8. At the time these runs were made, the free tier allowed about 15 calls per minute.

## Agent scenarios
With the server and MongoDB running, start a scenario run with: `python -m evaluation.agent_scenarios 3`. The number is the run, 3 or higher, so several runs can be compared. Results are saved as `agent_results_run3.json`.

### Runs 3 to 7 (29 Dec 2026)
| Scenario | Expected outcome | Run 3 | Run 4 | Run 5 | Run 6 | Run 7 |
|---|---|---|---|---|---|---|
| Low risk | approve | pass | pass | pass | pass | pass |
| High risk | reject | pass | fail: wrong figure | pass | pass | pass |
| Borderline | review | pass | pass | pass | pass | pass |
| Low PD but unaffordable | review | pass | pass | pass | pass | pass |
| What-if | review, scenario approve | pass | pass | pass | pass | pass |
| Policy question | none | pass | pass | pass | pass | pass |

- Twenty-nine of the 30 scenario runs passed. In run 4, the outcome was correct, but the explanation gave RM 1,357.78 instead of RM 1,356.78. The figure check caught the mismatch and issued a warning.
- The code that removes BNM citations next to assumed limits was added after run 7. It was tested on 39 saved answers, not in a new run.

### Runs 1 and 2
Before the policy search was guaranteed by code and the figures were checked:

| Scenario | Expected outcome | Run 1 | Run 2 |
|---|---|---|---|
| Low risk | approve | pass | pass |
| High risk | reject | fail: no record or PDF | pass |
| Borderline | review | pass | pass |
| Low PD but unaffordable | review | not run (429) | pass |
| What-if | review, scenario approve | not run (429) | pass |
| Policy question | none | not run (429) | pass |

- After run 1 the reminder, a next-step hint, a prompt line and pauses between scenarios were added, so run 2 is not an untouched test. Each scenario passed once in run 2; the LLM can behave differently next time.
- The checks cover outcome, tools, record, PDF and citation page. They do not check the wording. In run 1 the borderline explanation wrongly said that RM 20,000 exceeds RM 100,000.
- The high-risk case needs a 45% interest rate to reach the reject band. The same applicant at 18% gets PD 14% (approve band), and only the affordability and verification rules send it to review.

- `low_risk` was run again on 26 Dec 2026 after the PDF time was changed from UTC to `APP_TIMEZONE`, and passed. `agent_results.json` holds that run for `low_risk` and run 2 for the other five.

These runs took place before the application time was fixed and the form was simplified, so their PDs differ from current results. The high-risk form example now uses "Less than 1 year" instead of a trial period.

Files: `evaluation/agent_scenarios.json`, `agent_results.json` (run 2, with full traces), `agent_results_run1.json` and `agent_results_run3.json` to `agent_results_run7.json`.

## Configuration (environment variables)
| Variable | Default |
|---|---|
| `LENDWISE_MODEL_DIR` | `<project>/models` |
| `LENDWISE_MODEL_FILE` | `lendwise_model_production.joblib` |
| `MYR_PER_EUR` | `4.51` |
| `FX_SOURCE` | `ECB euro reference rate, 3 Dec 2026: 1 EUR = 4.51 MYR` |
| `APP_TIMEZONE` | `Asia/Kuala_Lumpur` (for records and reports, not for the PD) |
| `MODEL_SIGNED_HOUR` | `10` |
| `MODEL_SIGNED_WEEKDAY` | `3` (1 = Monday is assumed) |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` |
| `GEMINI_API_KEY` | none (required for `/ask`) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` (rebuild the index after a change) |
| `POLICY_DIR` | `<project>/docs/policies` |
| `RAG_INDEX_DIR` | `backend/storage/chroma` |
| `RAG_MIN_SIMILARITY` | `0.62` |
| `LENDWISE_API_URL` | `http://127.0.0.1:8000` (where the agent finds `/predict`; change it if the port differs) |
| `MONGODB_URI` | `mongodb://localhost:27017` |
| `MONGODB_DATABASE` | `lendwise` |
| `REPORT_DIR` | `backend/storage/reports` |

## Tests
```bash
python -m pytest -v
```
The consistency test builds API requests from real training rows and checks that the API produces the same 34 features and PD as the training pipeline. The RAG tests use the real PDFs but replace Gemini with fakes, so no API key is needed. The agent tests use the real `/predict` endpoint. `tests/conftest.py` clears the Gemini key and switches to the `lendwise_test` database, which is deleted after the tests finish. The history tests need the MongoDB container and are skipped without it.
