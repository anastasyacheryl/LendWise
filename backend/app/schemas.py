"""Request and response models for the prediction API.

All money fields are in Malaysian ringgit (RM) and monthly where stated.
Category options follow the Bondora data dictionary, so they map 1:1 to the training codes.
"""
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .finance import annuity_payment


class VerificationType(str, Enum):
    income_unverified = "income_unverified"
    income_unverified_phone_checked = "income_unverified_phone_checked"
    income_verified = "income_verified"
    income_and_expenses_verified = "income_and_expenses_verified"


class Education(str, Enum):
    primary = "primary"
    basic = "basic"
    vocational = "vocational"
    secondary = "secondary"
    higher = "higher"


class OccupationArea(str, Enum):
    other = "other"
    mining = "mining"
    processing = "processing"
    energy = "energy"
    utilities = "utilities"
    construction = "construction"
    retail_and_wholesale = "retail_and_wholesale"
    transport_and_warehousing = "transport_and_warehousing"
    hospitality_and_catering = "hospitality_and_catering"
    info_and_telecom = "info_and_telecom"
    finance_and_insurance = "finance_and_insurance"
    real_estate = "real_estate"
    research = "research"
    administrative = "administrative"
    civil_service_and_military = "civil_service_and_military"
    education = "education"
    healthcare_and_social_help = "healthcare_and_social_help"
    art_and_entertainment = "art_and_entertainment"
    agriculture_forestry_fishing = "agriculture_forestry_fishing"


class HomeOwnership(str, Enum):
    homeless = "homeless"
    owner = "owner"
    living_with_parents = "living_with_parents"
    tenant_furnished = "tenant_furnished"
    tenant_unfurnished = "tenant_unfurnished"
    council_house = "council_house"
    joint_tenant = "joint_tenant"
    joint_ownership = "joint_ownership"
    mortgage = "mortgage"
    owner_with_encumbrance = "owner_with_encumbrance"
    other = "other"


class EmploymentDuration(str, Enum):
    trial_period = "TrialPeriod"
    up_to_1_year = "UpTo1Year"
    up_to_2_years = "UpTo2Years"
    up_to_3_years = "UpTo3Years"
    up_to_4_years = "UpTo4Years"
    up_to_5_years = "UpTo5Years"
    more_than_5_years = "MoreThan5Years"
    retiree = "Retiree"
    other = "Other"


class LoanApplication(BaseModel):
    # Loan terms
    loan_amount_rm: float = Field(gt=0, le=1_000_000, description="Requested loan amount (RM)")
    loan_duration_months: int = Field(ge=1, le=120, description="Tenure in months (BNM cap: 10 years)")
    interest_rate_percent: float = Field(gt=0, le=100, description="Annual interest rate offered (%)")
    monthly_payment_rm: float | None = Field(
        None, ge=0, description="Monthly instalment (RM). Computed with the annuity formula if omitted")

    # Monthly income (RM)
    income_salary_rm: float = Field(ge=0, description="Salary from the principal employer")
    income_pension_rm: float = Field(0, ge=0)
    income_family_allowance_rm: float = Field(0, ge=0)
    income_social_welfare_rm: float = Field(0, ge=0)
    income_leave_pay_rm: float = Field(0, ge=0)
    income_child_support_rm: float = Field(0, ge=0)
    income_other_rm: float = Field(0, ge=0)

    # Existing obligations
    monthly_liabilities_rm: float = Field(0, ge=0, description="Total monthly repayments on existing debts")
    existing_liabilities_count: int = Field(0, ge=0, le=100, description="Number of existing debts")
    refinance_liabilities_count: int = Field(0, ge=0, le=100, description="Number of debts this loan refinances")

    # History with this lender
    previous_loans_count: int = Field(0, ge=0, le=100)
    previous_loans_amount_rm: float = Field(0, ge=0)
    previous_repayments_rm: float = Field(0, ge=0)
    previous_early_repayments_count: int = Field(0, ge=0, le=100)
    new_credit_customer: bool | None = Field(
        None, description="No prior credit history with the lender. Defaults to previous_loans_count == 0")

    # Profile
    verification_type: VerificationType
    education: Education
    occupation_area: OccupationArea | None = Field(
        None, description="Optional and not in the form: the model does not use it, because no 2018-2023 loan has it")
    home_ownership: HomeOwnership
    employment_duration: EmploymentDuration

    signed_at: datetime | None = Field(
        None, description="Application timestamp for the record and for rules with a start date. It does not change the PD")

    @model_validator(mode="after")
    def check_income(self):
        if self.total_income_rm <= 0:
            raise ValueError("Total monthly income must be greater than 0")
        return self

    @property
    def total_income_rm(self) -> float:
        return (self.income_salary_rm + self.income_pension_rm + self.income_family_allowance_rm
                + self.income_social_welfare_rm + self.income_leave_pay_rm
                + self.income_child_support_rm + self.income_other_rm)

    model_config = ConfigDict(json_schema_extra={"example": {
        "loan_amount_rm": 15000,
        "loan_duration_months": 36,
        "interest_rate_percent": 18.5,
        "income_salary_rm": 4500,
        "monthly_liabilities_rm": 600,
        "existing_liabilities_count": 2,
        "previous_loans_count": 1,
        "previous_loans_amount_rm": 5000,
        "previous_repayments_rm": 5200,
        "verification_type": "income_verified",
        "education": "higher",
        "home_ownership": "tenant_unfurnished",
        "employment_duration": "UpTo5Years",
    }})


class RiskFactor(BaseModel):
    feature: str
    label: str
    value: str
    contribution: float = Field(description="Effect on the log-odds of PD (positive raises risk)")
    effect: str


class DerivedValues(BaseModel):
    monthly_payment_rm: float
    total_income_rm: float
    loan_to_income: float | None = Field(description="Loan amount in months of income")
    installment_to_income: float | None = Field(description="Share of monthly income spent on the instalment")
    liabilities_to_income: float | None = Field(description="Existing monthly liabilities / monthly income")


class ModelInfo(BaseModel):
    model_file: str
    train_years: list[int]
    calibration: str
    calibration_year_default_rate: float
    thresholds: dict[str, float]
    margin_of_conservatism: float
    fx_rate_myr_per_eur: float
    fx_source: str
    features: int


class PredictionResponse(BaseModel):
    probability_of_default: float = Field(description="Calibrated 12-month default probability (0-1)")
    risk_band: str = Field(description="approve | review | reject, from the cost-based thresholds")
    base_probability: float = Field(description="PD of an average applicant, the starting point of the explanation")
    top_factors: list[RiskFactor]
    derived: DerivedValues
    warnings: list[str]
    model: ModelInfo


# ---- Policy questions (RAG) ------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["What is the maximum tenure for personal financing?"])


class PolicySource(BaseModel):
    document: str
    page: int = Field(description="Page of the PDF file, starting at 1")
    printed_page: int = Field(description="Page number printed in the document header")
    section: str


class PolicyClaim(BaseModel):
    text: str
    sources: list[PolicySource]


class RetrievedPassage(BaseModel):
    document: str
    section: str
    page_start: int
    page_end: int
    similarity: float
    text: str


class AskResponse(BaseModel):
    question: str
    covered: bool = Field(description="False when the documents do not answer the question")
    answer: str = Field(description="Every claim ends with its [document, page] citation")
    claims: list[PolicyClaim]
    retrieved: list[RetrievedPassage]
    warnings: list[str] = []


# ---- Agent -----------------------------------------------------------------------------------
Outcome = Literal["approve", "review", "reject"]
# A supplied instalment may be this much below the annuity instalment, to allow for rounding.
INSTALMENT_TOLERANCE = 0.05


class AgentRequest(BaseModel):
    message: str = Field(min_length=3, max_length=2000, examples=["Assess this application and explain the result."])
    application: LoanApplication | None = Field(None, description="Leave out for a policy question")

    @field_validator("application")
    @classmethod
    def check_instalment(cls, application: LoanApplication | None) -> LoanApplication | None:
        """A too low instalment would hide an unaffordable loan. Checked here and not in LoanApplication,
        because /predict must also accept the instalments found in the training data."""
        if application is None or application.monthly_payment_rm is None:
            return application
        expected = annuity_payment(application.loan_amount_rm, application.interest_rate_percent,
                                   application.loan_duration_months)
        if application.monthly_payment_rm < expected * (1 - INSTALMENT_TOLERANCE):
            raise PydanticCustomError(
                "instalment_too_low",
                "The monthly instalment is too low for this loan. The calculated instalment is RM {expected}. "
                "Correct it, or leave the field empty to use the calculated value.",
                {"expected": f"{expected:,.2f}"})
        return application


class Affordability(BaseModel):
    monthly_instalment_rm: float
    instalment_source: str
    total_repayment_rm: float
    total_interest_rm: float
    total_income_rm: float
    existing_repayments_rm: float
    residual_income_rm: float = Field(description="Income left after all debt repayments, before living costs")
    debt_service_ratio: float = Field(description="(Existing repayments + new instalment) / income")
    minimum_wage_rm: float
    income_to_minimum_wage: float


class RuleCheck(BaseModel):
    rule: str
    result: Outcome
    value: str
    limit: str
    source: str
    is_assumption: bool = Field(description="True when the limit is a prototype assumption, not a regulatory figure")


class Decision(BaseModel):
    outcome: Outcome = Field(description="Most severe result of all rules, computed in Python")
    reasons: list[str]
    checks: list[RuleCheck]


class WhatIfResult(BaseModel):
    loan_amount_rm: float
    loan_duration_months: int
    interest_rate_percent: float
    probability_of_default: float
    affordability: Affordability
    decision: Decision


class PolicyReference(BaseModel):
    document: str
    section: str
    page_start: int
    page_end: int
    similarity: float


class TraceStep(BaseModel):
    step: int
    kind: Literal["tool", "rules"]
    name: str
    input: dict[str, Any]
    output: dict[str, Any]
    ok: bool
    duration_ms: int


class AgentResponse(BaseModel):
    assessment_id: str
    answer: str = Field(description="Outcome from the rules, followed by the LLM's explanation")
    decision: Decision | None
    prediction: PredictionResponse | None
    affordability: Affordability | None
    what_ifs: list[WhatIfResult]
    policy_passages: list[PolicyReference]
    saved: bool
    report_file: str | None
    trace: list[TraceStep] = Field(description="Tool calls and the rule decision, in order")
    warnings: list[str]
    llm_calls: int


# ---- History ---------------------------------------------------------------------------------
class AssessmentSummary(BaseModel):
    assessment_id: str
    created_at: datetime
    loan_amount_rm: float
    loan_duration_months: int
    probability_of_default: float | None
    outcome: Outcome | None


class AssessmentDetail(BaseModel):
    assessment_id: str
    created_at: datetime
    message: str
    application: LoanApplication
    decision: Decision | None = None
    prediction: PredictionResponse | None = None
    affordability: Affordability | None = None
    what_ifs: list[WhatIfResult] = []
    policy_passages: list[PolicyReference] = []
    explanation: str = Field("", description="Text the agent saved in the record and the PDF")
    answer: str | None = Field(None, description="Final answer. Missing in older records")
    trace: list[TraceStep] | None = Field(None, description="Missing in older records")
    warnings: list[str] = []
    saved_by_agent: bool = True
    report_available: bool


class ChatRecord(BaseModel):
    created_at: datetime
    question: str
    covered: bool
    answer: str
    claims: list[PolicyClaim]
