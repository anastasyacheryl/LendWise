"""LendWise FastAPI application.

Run from the backend folder:
    uvicorn app.main:app --reload
Interactive docs: http://localhost:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .agent.config import AgentSettings
from .agent.graph import LoanAgent
from .agent.tools import Toolbox
from .config import get_settings
from .rag.answer import PolicyAssistant
from .rag.config import RagSettings
from .rag.gemini import GeminiClient, GeminiError, GeminiRateLimitError
from .rag.retriever import IndexNotReadyError, Retriever
from .risk_model import RiskModel
from .schemas import (
    AgentRequest, AgentResponse, AskRequest, AskResponse, AssessmentDetail, AssessmentSummary, ChatRecord,
    LoanApplication, ModelInfo, PredictionResponse,
)
from .storage import Storage, StorageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("lendwise")
settings = get_settings()

Limit = Annotated[int, Query(ge=1, le=200)]
# Assessment IDs are uuid4 hex strings. Anything else, such as a path, is refused before a file is looked up.
AssessmentId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up; fail fast if artefacts are missing or inconsistent.
    app.state.risk_model = RiskModel(settings)
    yield


app = FastAPI(
    title="LendWise API",
    description="Explainable loan default risk assessment for Malaysian loan officers.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "risk_model")}


@app.get("/model-info", response_model=ModelInfo, tags=["prediction"])
def model_info(request: Request):
    return request.app.state.risk_model.info


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(application: LoanApplication, request: Request):
    """Calibrated 12-month probability of default, risk band and the top SHAP factors."""
    try:
        return request.app.state.risk_model.predict(application)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. See server logs.")


def api_error(status: int, code: str, message: str) -> HTTPException:
    """Errors the frontend tells apart by code: gemini_rate_limit, agent_failed, policy_failed, not_ready, storage."""
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@lru_cache
def get_storage() -> Storage:
    return Storage(AgentSettings())


@lru_cache
def build_policy_assistant() -> PolicyAssistant:
    """Created on first use, so /predict also works without a Gemini key or a policy index."""
    rag_settings = RagSettings()
    gemini = GeminiClient(rag_settings)
    return PolicyAssistant(rag_settings, Retriever(rag_settings, gemini), gemini)


def get_policy_assistant() -> PolicyAssistant:
    try:
        return build_policy_assistant()
    except (IndexNotReadyError, GeminiError) as error:
        raise api_error(503, "not_ready", str(error))


@app.post("/ask", response_model=AskResponse, tags=["policy"])
def ask(body: AskRequest, assistant: PolicyAssistant = Depends(get_policy_assistant),
        storage: Storage = Depends(get_storage)):
    """Answer from the BNM policy documents. Every claim has a [document, page] citation."""
    try:
        response = assistant.ask(body.question)
    except GeminiRateLimitError as error:
        raise api_error(429, "gemini_rate_limit", str(error))
    except GeminiError as error:
        logger.exception("Policy question failed")
        raise api_error(502, "policy_failed", f"The question could not be answered. {error}")
    try:
        storage.save_chat(response)
    except StorageError as error:
        response.warnings.append(str(error))
    return response


@app.get("/chats", response_model=list[ChatRecord], tags=["policy"])
def list_chats(limit: Limit = 50, storage: Storage = Depends(get_storage)):
    """Earlier policy questions, newest first."""
    try:
        return storage.list_chats(limit)
    except StorageError as error:
        raise api_error(503, "storage", str(error))


@lru_cache
def build_agent() -> LoanAgent:
    agent_settings = AgentSettings()
    assistant = build_policy_assistant()
    http = httpx.Client(base_url=agent_settings.api_url, timeout=agent_settings.api_timeout_seconds)
    toolbox = Toolbox(agent_settings, assistant.settings, http, assistant.retriever, get_storage())
    return LoanAgent(agent_settings, assistant.llm, toolbox, settings.timezone)


def get_agent() -> LoanAgent:
    try:
        return build_agent()
    except (IndexNotReadyError, GeminiError) as error:
        raise api_error(503, "not_ready", str(error))


def _agent_failure(result: AgentResponse, application: LoanApplication | None) -> str | None:
    """Why a finished run is not usable, or None."""
    if application and result.decision is None:
        failed = [step.output.get("error") for step in result.trace if not step.ok]
        if failed:
            return f"No recommendation was made. {failed[0]}"
    return None if result.answer else "The agent returned no answer."


# A plain def runs in a worker thread, so the event loop stays free to serve the agent's own call to /predict.
@app.post("/agent", response_model=AgentResponse, tags=["agent"])
def run_agent(body: AgentRequest, agent: LoanAgent = Depends(get_agent), storage: Storage = Depends(get_storage)):
    """Assess an application or answer a question. Python rules decide the outcome and the LLM explains it."""
    request_id = uuid4().hex
    storage_problem = None
    try:
        storage.start_request(request_id, body.message, body.application)
    except StorageError as error:
        storage_problem = str(error)

    def finish(error: str | None = None) -> None:
        if storage_problem is None:
            try:
                storage.finish_request(request_id, error)
            except StorageError as storage_error:
                logger.warning("%s", storage_error)

    try:
        result = agent.run(body.message, body.application, request_id)
    except GeminiRateLimitError as error:
        finish(str(error))
        raise api_error(429, "gemini_rate_limit", str(error))
    except Exception as error:
        logger.exception("Agent request failed")
        reason = str(error) if isinstance(error, GeminiError) else "See the server log."
        finish(f"{type(error).__name__}: {error}")
        raise api_error(502, "agent_failed", f"The agent could not finish the assessment. {reason}")

    failure = _agent_failure(result, body.application)
    if failure:
        finish(failure)
        raise api_error(502, "agent_failed", f"The agent could not finish the assessment. {failure}")
    if body.application and storage_problem is None:
        try:
            storage.complete_assessment(body.message, body.application, result)
        except StorageError as error:
            storage_problem = str(error)
    if storage_problem:
        result.warnings.append(f"{storage_problem} This result will not appear in History.")
    finish()
    return result


# ---- History -----------------------------------------------------------------------------------
def _report_path(assessment_id: str):
    return AgentSettings().report_dir / f"{assessment_id}.pdf"


@app.get("/assessments", response_model=list[AssessmentSummary], tags=["history"])
def list_assessments(limit: Limit = 50, storage: Storage = Depends(get_storage)):
    """Saved assessments, newest first."""
    try:
        records = storage.list_assessments(limit)
    except StorageError as error:
        raise api_error(503, "storage", str(error))
    return [AssessmentSummary(
        assessment_id=r["_id"], created_at=r["created_at"], loan_amount_rm=r["application"]["loan_amount_rm"],
        loan_duration_months=r["application"]["loan_duration_months"],
        probability_of_default=(r.get("prediction") or {}).get("probability_of_default"),
        outcome=(r.get("decision") or {}).get("outcome")) for r in records]


@app.get("/assessments/{assessment_id}", response_model=AssessmentDetail, tags=["history"])
def get_assessment(assessment_id: AssessmentId, storage: Storage = Depends(get_storage)):
    try:
        record = storage.get_assessment(assessment_id)
    except StorageError as error:
        raise api_error(503, "storage", str(error))
    if record is None:
        raise api_error(404, "not_found", "This assessment does not exist.")
    return AssessmentDetail.model_validate(
        {**record, "assessment_id": assessment_id, "report_available": _report_path(assessment_id).is_file()})


@app.get("/assessments/{assessment_id}/report", response_class=FileResponse, tags=["history"])
def download_report(assessment_id: AssessmentId):
    path = _report_path(assessment_id)
    if not path.is_file():
        raise api_error(404, "not_found", "There is no PDF report for this assessment.")
    return FileResponse(path, media_type="application/pdf", filename=f"lendwise-{assessment_id[:8]}.pdf")
