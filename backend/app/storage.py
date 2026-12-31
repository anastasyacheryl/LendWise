"""MongoDB storage: requests, predictions, assessments and chats."""
from datetime import datetime, timezone
from functools import cached_property

from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from .agent.config import AgentSettings
from .schemas import AgentResponse, AskResponse, LoanApplication

NEWEST_FIRST = [("created_at", DESCENDING)]


class StorageError(RuntimeError):
    """MongoDB could not be reached or refused the operation."""


class Storage:
    def __init__(self, settings: AgentSettings):
        self.settings = settings

    @cached_property
    def database(self):
        client = MongoClient(self.settings.mongodb_uri, tz_aware=True,
                             serverSelectionTimeoutMS=self.settings.mongodb_timeout_ms)
        return client[self.settings.mongodb_database]

    def _run(self, failure: str, operation):
        try:
            return operation()
        except PyMongoError as error:
            raise StorageError(f"{failure} ({type(error).__name__}).") from error

    def start_request(self, request_id: str, message: str, application: LoanApplication | None) -> None:
        """Written before the agent starts, so failed requests are kept too."""
        self._run("The request was not saved", lambda: self.database.requests.insert_one({
            "_id": request_id, "created_at": datetime.now(timezone.utc), "message": message,
            "application": application.model_dump(mode="json") if application else None,
            "status": "running", "error": None,
        }))

    def finish_request(self, request_id: str, error: str | None = None) -> None:
        self._run("The request status was not saved", lambda: self.database.requests.update_one(
            {"_id": request_id},
            {"$set": {"status": "failed" if error else "completed", "error": error,
                      "finished_at": datetime.now(timezone.utc)}}))

    def save_prediction(self, request_id: str, kind: str, application: LoanApplication, prediction: dict) -> None:
        self._run("The prediction was not saved", lambda: self.database.predictions.insert_one({
            "request_id": request_id, "created_at": datetime.now(timezone.utc), "kind": kind,
            "loan_amount_rm": application.loan_amount_rm, "loan_duration_months": application.loan_duration_months,
            "interest_rate_percent": application.interest_rate_percent,
            "probability_of_default": prediction["probability_of_default"], "risk_band": prediction["risk_band"],
            "top_factors": prediction["top_factors"], "model_file": prediction["model"]["model_file"],
        }))

    def save(self, record: dict) -> None:
        """Used by the agent's save_assessment tool."""
        self._run("The assessment was not saved", lambda: self.database.assessments.replace_one(
            {"_id": record["_id"]}, record, upsert=True))

    def set_report(self, assessment_id: str, report_file: str) -> None:
        self._run("The report name was not saved", lambda: self.database.assessments.update_one(
            {"_id": assessment_id}, {"$set": {"report_file": report_file}}))

    def complete_assessment(self, message: str, application: LoanApplication, response: AgentResponse) -> None:
        """Add the final answer and trace. Creates the record if the agent did not save one."""
        fields = response.model_dump(mode="json", exclude={"assessment_id", "saved"})
        self._run("The assessment was not saved", lambda: self.database.assessments.update_one(
            {"_id": response.assessment_id},
            {"$set": {**fields, "saved_by_agent": response.saved},
             "$setOnInsert": {"created_at": datetime.now(timezone.utc), "message": message,
                              "application": application.model_dump(mode="json"), "explanation": ""}},
            upsert=True))

    def list_assessments(self, limit: int) -> list[dict]:
        return self._run("History could not be read", lambda: list(self.database.assessments.find(
            {}, {"trace": 0, "policy_passages": 0}).sort(NEWEST_FIRST).limit(limit)))

    def get_assessment(self, assessment_id: str) -> dict | None:
        return self._run("The assessment could not be read",
                         lambda: self.database.assessments.find_one({"_id": assessment_id}))

    def save_chat(self, response: AskResponse) -> None:
        record = response.model_dump(mode="json", exclude={"warnings": True, "retrieved": {"__all__": {"text"}}})
        self._run("The question was not saved", lambda: self.database.chats.insert_one(
            {**record, "created_at": datetime.now(timezone.utc)}))

    def list_chats(self, limit: int) -> list[dict]:
        return self._run("Earlier questions could not be read", lambda: list(
            self.database.chats.find().sort(NEWEST_FIRST).limit(limit)))
