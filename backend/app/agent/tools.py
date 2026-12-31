"""The six agent tools. Each takes the current state and returns its output and the state changes."""
import logging
import re
from datetime import datetime, timezone
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import httpx
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..config import get_settings
from ..labels import plain_text
from ..rag.answer import SupportsRetrieval
from ..rag.config import RagSettings
from ..rag.gemini import GeminiError
from ..schemas import Decision, LoanApplication, PolicyReference, WhatIfResult
from ..storage import StorageError
from .citations import check_citations
from .config import AgentSettings
from .decision import calculate_affordability, decide
from .figures import check_basis, check_figures, without_borrowed_citations
from .report import write_report

logger = logging.getLogger("lendwise.agent")


class ToolError(RuntimeError):
    """Reported to the LLM and shown in the trace. State changes made before the failure are kept."""

    def __init__(self, message: str, updates: dict | None = None):
        super().__init__(message)
        self.updates = updates or {}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(Args):
    pass


class PolicyArgs(Args):
    question: str = Field(min_length=3, max_length=1000, description="One specific policy question in English")


class WhatIfArgs(Args):
    loan_amount_rm: float | None = Field(None, description="New loan amount in RM")
    loan_duration_months: int | None = Field(None, description="New tenure in months")
    interest_rate_percent: float | None = Field(None, description="New annual interest rate in percent")


class SaveArgs(Args):
    explanation: str = Field(
        min_length=20, max_length=3000,
        description="Plain-text explanation of the outcome for the record and the PDF: main reasons, figures, citations")


def without_outcome_line(text: str, decision: Decision | None) -> str:
    """Drop a first line that only repeats the outcome, such as "approve" or "Outcome: review". The app and the PDF
    show the outcome above the text. A line with another outcome, or with more words, is kept."""
    if decision is None:
        return text
    line = rf"\s*(?:(?:outcome|recommendation|rule decision|decision)\s*:\s*)?{decision.outcome}\s*\.?[ \t]*\n+(?=\s*\S)"
    return re.sub(rf"^(?:{line})+", "", text, flags=re.IGNORECASE)


class HttpClient(Protocol):
    def post(self, url: str, *, json: Any) -> httpx.Response: ...


class Store(Protocol):
    def save(self, record: dict) -> None: ...
    def save_prediction(self, request_id: str, kind: str, application: LoanApplication, prediction: dict) -> None: ...
    def set_report(self, assessment_id: str, report_file: str) -> None: ...


def _application(state: dict) -> LoanApplication:
    if state.get("application") is None:
        raise ToolError("No loan application was submitted with this request.")
    return state["application"]


def _require_decision(state: dict) -> None:
    if state.get("decision") is None:
        raise ToolError("There is no decision yet. Call predict_risk and loan_calculator first and wait for the result.")


class Toolbox:
    def __init__(self, settings: AgentSettings, rag_settings: RagSettings, http: HttpClient,
                 retriever: SupportsRetrieval, store: Store):
        self.settings = settings
        self.rag_settings = rag_settings
        self.http = http
        self.retriever = retriever
        self.store = store
        self._tools = {
            "predict_risk": (self.predict_risk, NoArgs,
                             "Predict the 12-month default probability of the submitted application, with its main factors."),
            "retrieve_policy": (self.retrieve_policy, PolicyArgs,
                                "Search the BNM policy documents (personal financing, fair treatment, product transparency)."),
            "loan_calculator": (self.loan_calculator, NoArgs,
                                "Calculate instalment, residual income, debt service ratio and income against the "
                                "minimum wage for the submitted application."),
            "what_if_scenario": (self.what_if_scenario, WhatIfArgs,
                                 "Recalculate risk, affordability and outcome with changed loan terms. Terms left out "
                                 "stay as submitted. The submitted application itself does not change."),
            "save_assessment": (self.save_assessment, SaveArgs,
                                "Save the assessment to the database. Needs a decision."),
            "generate_pdf_report": (self.generate_pdf_report, NoArgs,
                                    "Create the PDF report. Uses the explanation given to save_assessment, so call that first."),
        }

    def declarations(self) -> list[types.FunctionDeclaration]:
        return [types.FunctionDeclaration(name=name, description=description,
                                          parameters_json_schema=args.model_json_schema())
                for name, (_, args, description) in self._tools.items()]

    def run(self, name: str, args: dict, state: dict) -> tuple[dict, dict, bool]:
        """Return (output for the LLM, state changes, success)."""
        try:
            if name not in self._tools:
                raise ToolError(f"Unknown tool: {name}")
            function, schema, _ = self._tools[name]
            output, updates = function(state, schema.model_validate(args))
            return output, updates, True
        except ToolError as error:
            return {"error": str(error)}, error.updates, False
        except ValidationError as error:
            return {"error": _validation_message(error)}, {}, False
        except Exception as error:
            logger.exception("Tool %s failed", name)
            return {"error": f"{name} failed ({type(error).__name__})."}, {}, False

    def _predict(self, state: dict, application: LoanApplication, kind: str) -> dict:
        try:
            response = self.http.post("/predict", json=application.model_dump(mode="json"))
        except httpx.HTTPError as error:
            raise ToolError(f"The prediction API could not be reached ({type(error).__name__}).") from error
        if response.status_code != 200:
            raise ToolError(f"The prediction API returned status {response.status_code}.")
        prediction = response.json()
        try:
            self.store.save_prediction(state["assessment_id"], kind, application, prediction)
        except StorageError as error:
            # The assessment can go on. POST /agent warns the user when MongoDB is down.
            logger.warning("%s", error)
        return prediction

    def predict_risk(self, state: dict, args: NoArgs) -> tuple[dict, dict]:
        prediction = self._predict(state, _application(state), "submitted")
        return prediction, {"prediction": prediction}

    def loan_calculator(self, state: dict, args: NoArgs) -> tuple[dict, dict]:
        affordability = calculate_affordability(_application(state))
        return affordability.model_dump(), {"affordability": affordability}

    def retrieve_policy(self, state: dict, args: PolicyArgs) -> tuple[dict, dict]:
        try:
            hits = self.retriever.retrieve(args.question)
        except GeminiError as error:
            raise ToolError(f"Policy search is not available: {error}") from error
        if not hits or hits[0].similarity < self.rag_settings.min_similarity:
            return {"covered": False, "message": "The policy documents do not cover this question."}, {}
        found = [PolicyReference(document=h.chunk.document, section=h.chunk.section, page_start=h.chunk.page_start,
                                 page_end=h.chunk.page_end, similarity=h.similarity) for h in hits]
        known = state.get("passages", [])
        output = {"covered": True, "passages": [
            {**ref.model_dump(), "text": h.chunk.text} for ref, h in zip(found, hits)]}
        seen = {(p.document, p.section, p.page_start, p.page_end) for p in known}
        new = [p for p in found if (p.document, p.section, p.page_start, p.page_end) not in seen]
        return output, {"passages": known + new}

    def what_if_scenario(self, state: dict, args: WhatIfArgs) -> tuple[dict, dict]:
        application = _application(state)
        changes = args.model_dump(exclude_none=True)
        if not changes:
            raise ToolError("Give at least one changed loan term.")
        # A supplied instalment belongs to the original terms, so it is calculated again.
        scenario = LoanApplication.model_validate(
            {**application.model_dump(), **changes, "monthly_payment_rm": None})
        prediction = self._predict(state, scenario, "what_if")
        affordability = calculate_affordability(scenario)
        result = WhatIfResult(
            loan_amount_rm=scenario.loan_amount_rm, loan_duration_months=scenario.loan_duration_months,
            interest_rate_percent=scenario.interest_rate_percent,
            probability_of_default=prediction["probability_of_default"], affordability=affordability,
            decision=decide(scenario, prediction, affordability))
        return result.model_dump(), {"what_ifs": state.get("what_ifs", []) + [result]}

    def save_assessment(self, state: dict, args: SaveArgs) -> tuple[dict, dict]:
        application = _application(state)
        _require_decision(state)
        explanation, _ = check_citations(plain_text(args.explanation), state)
        explanation = without_borrowed_citations(without_outcome_line(explanation, state["decision"]), state["decision"])
        updates = {"explanation": explanation, "text_warnings": check_figures(explanation, state) + check_basis(explanation, state["decision"])}
        record = {
            "_id": state["assessment_id"],
            "created_at": datetime.now(timezone.utc),
            "message": state["message"],
            "application": application.model_dump(mode="json"),
            "prediction": state["prediction"],
            "affordability": state["affordability"].model_dump(),
            "decision": state["decision"].model_dump(),
            "policy_passages": [p.model_dump() for p in state.get("passages", [])],
            "what_ifs": [w.model_dump() for w in state.get("what_ifs", [])],
            "explanation": explanation,
            "report_file": state.get("report_file"),
        }
        try:
            self.store.save(record)
        except StorageError as error:
            raise ToolError(str(error), updates) from error
        return {"saved": True, "assessment_id": state["assessment_id"]}, {**updates, "saved": True}

    def generate_pdf_report(self, state: dict, args: NoArgs) -> tuple[dict, dict]:
        application = _application(state)
        _require_decision(state)
        if not state.get("explanation"):
            raise ToolError("Call save_assessment with an explanation first.")
        report_file = f"{state['assessment_id']}.pdf"
        write_report(
            self.settings.report_dir / report_file, assessment_id=state["assessment_id"],
            created_at=datetime.now(ZoneInfo(get_settings().timezone)), application=application, prediction=state["prediction"],
            affordability=state["affordability"], decision=state["decision"], explanation=state["explanation"],
            notes=state.get("text_warnings", []),
            passages=state.get("passages", []), what_ifs=state.get("what_ifs", []))
        updates = {"report_file": report_file}
        if state.get("saved"):
            try:
                self.store.set_report(state["assessment_id"], report_file)
            except StorageError as error:
                raise ToolError(f"The PDF was created, but: {error}", updates) from error
        return {"report_file": report_file}, updates


def _validation_message(error: ValidationError) -> str:
    return "Invalid input. " + "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors())
