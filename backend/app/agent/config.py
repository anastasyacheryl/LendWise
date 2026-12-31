"""Agent settings and the limits used by the decision rules, each with its source.

A limit marked is_assumption was chosen for this prototype and is not a regulatory figure. The BNM Responsible
Financing policy document (BNM/RH/PD 028-95), which covers debt service ratios, is not in the knowledge base.
"""
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..config import BACKEND_DIR


@dataclass(frozen=True)
class Limit:
    value: float
    source: str
    is_assumption: bool


MAX_TENURE_MONTHS = Limit(
    120, "Paragraph 10.1 [BNM Personal Financing (2025), p. 8]", is_assumption=False)
EDUCATION_MODULE_ABOVE_RM = Limit(
    100_000, "Paragraph 10.17 [BNM Personal Financing (2025), p. 10], in effect from 1 January 2027 (paragraph 5.1)",
    is_assumption=False)
EDUCATION_MODULE_EFFECTIVE = date(2027, 1, 1)
MAX_DEBT_SERVICE_RATIO = Limit(
    0.60, "Assumption: prototype limit, not taken from a BNM document", is_assumption=True)
MIN_RESIDUAL_INCOME_RM = Limit(
    0, "Assumption: repayments must not use up the whole income", is_assumption=True)
MINIMUM_WAGE_RM = Limit(
    1_700, "Minimum Wages Order 2024 sets RM 1,700; sending lower incomes to review is an assumption",
    is_assumption=True)
INCOME_VERIFICATION_SOURCE = "Assumption: unverified income needs a manual check"
RISK_BAND_SOURCE = "LendWise model thresholds, based on an assumed 5:1 cost ratio"


@dataclass(frozen=True)
class AgentSettings:
    # predict_risk calls the model API over HTTP.
    api_url: str = field(default_factory=lambda: os.getenv("LENDWISE_API_URL", "http://127.0.0.1:8000"))
    api_timeout_seconds: float = 30
    mongodb_uri: str = field(
        default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017"), repr=False)
    mongodb_database: str = field(default_factory=lambda: os.getenv("MONGODB_DATABASE", "lendwise"))
    mongodb_timeout_ms: int = 5_000
    report_dir: Path = field(
        default_factory=lambda: Path(os.getenv("REPORT_DIR", BACKEND_DIR / "storage" / "reports")))
    # Every LLM call uses the daily quota. The last allowed call must answer without tools.
    max_llm_calls: int = 8
