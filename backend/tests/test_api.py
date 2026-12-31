"""Tests for the prediction API.

Run from the backend folder:  python -m pytest -v
They use the real artefacts in models/ (and data/ for the consistency test) and are
skipped if those files are missing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, get_settings
from app.main import app
from app.risk_model import (
    EDUCATION_CODES,
    FIXED_FEATURES,
    HOME_OWNERSHIP_CODES,
    OCCUPATION_CODES,
    VERIFICATION_CODES,
    RiskModel,
    annuity_payment,
)
from app.schemas import EmploymentDuration, LoanApplication

SETTINGS = get_settings()
DATA_PATH = PROJECT_ROOT / "data" / "stage_after_task12.pkl"
SAMPLE_REQUEST = Path(__file__).resolve().parents[1] / "examples" / "sample_request.json"

pytestmark = pytest.mark.skipif(not SETTINGS.model_path.exists(), reason="model artefact not found")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def risk_model():
    return RiskModel(SETTINGS)


@pytest.fixture
def sample_request():
    return json.loads(SAMPLE_REQUEST.read_text())


# ---- API behaviour ---------------------------------------------------------------------------
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["features"] == 34
    assert 0 < info["thresholds"]["approve_below"] < info["thresholds"]["reject_at_or_above"] < 1


def test_predict_valid_request(client, sample_request):
    response = client.post("/predict", json=sample_request)
    assert response.status_code == 200
    body = response.json()

    pd_value = body["probability_of_default"]
    thresholds = body["model"]["thresholds"]
    assert 0 < pd_value < 1
    expected_band = ("approve" if pd_value < thresholds["approve_below"]
                     else "review" if pd_value < thresholds["reject_at_or_above"] else "reject")
    assert body["risk_band"] == expected_band
    assert len(body["top_factors"]) == 5
    assert body["derived"]["monthly_payment_rm"] > 0


def test_higher_interest_does_not_lower_risk_on_average(client, sample_request):
    """Sanity check on a known strong driver (SHAP: higher interest -> more risk)."""
    low = client.post("/predict", json={**sample_request, "interest_rate_percent": 12}).json()
    high = client.post("/predict", json={**sample_request, "interest_rate_percent": 45}).json()
    assert high["probability_of_default"] >= low["probability_of_default"]


@pytest.mark.parametrize("change", [
    {"loan_amount_rm": -1000},
    {"loan_duration_months": 0},
    {"income_salary_rm": 0, "income_other_rm": 0},
    {"education": "phd"},
])
def test_invalid_requests_are_rejected(client, sample_request, change):
    response = client.post("/predict", json={**sample_request, **change})
    assert response.status_code == 422


def test_extreme_values_are_capped_with_warning(client, sample_request):
    body = client.post("/predict", json={**sample_request, "income_salary_rm": 900_000}).json()
    assert any("capped" in w for w in body["warnings"])


def test_pd_does_not_depend_on_the_time_of_application(client, sample_request):
    # Monday morning, Sunday night and no timestamp
    responses = [client.post("/predict", json={**sample_request, "signed_at": signed_at}).json()
                 for signed_at in ("2026-12-21T10:30:00", "2026-12-27T01:00:00", None)]
    assert responses[0] == responses[1] == responses[2]
    assert not {f["feature"] for f in responses[0]["top_factors"]} & set(FIXED_FEATURES)
    assert len(responses[0]["top_factors"]) == 5


# ---- Building blocks -------------------------------------------------------------------------
def test_annuity_payment():
    # RM 10,000 at 12% a year over 12 months -> RM 888.49 per month
    assert annuity_payment(10_000, 12, 12) == pytest.approx(888.49, abs=0.01)
    assert annuity_payment(1_200, 0, 12) == pytest.approx(100)


def test_shap_contributions_reconstruct_pd(risk_model, sample_request):
    features, _, _ = risk_model.build_features(LoanApplication(**sample_request))
    X = risk_model.preprocessor.transform(features)
    pd_model = risk_model.final_pd(X)[0]
    logit_sum = risk_model.base_logodds + risk_model.contributions(X).iloc[0].sum()
    assert 1 / (1 + np.exp(-logit_sum)) == pytest.approx(pd_model, abs=1e-6)


# ---- API pipeline == training pipeline -------------------------------------------------------
def _reverse(mapping):
    return {code: option for option, code in mapping.items()}


def _application_from_row(row, rate):
    """Rebuild an API request (RM) from a cleaned training row (EUR)."""
    return LoanApplication(
        loan_amount_rm=row["Amount"] * rate,
        loan_duration_months=int(row["LoanDuration"]),
        interest_rate_percent=float(row["Interest"]),
        monthly_payment_rm=row["MonthlyPayment"] * rate,
        income_salary_rm=row["IncomeFromPrincipalEmployer"] * rate,
        income_pension_rm=row["IncomeFromPension"] * rate,
        income_family_allowance_rm=row["IncomeFromFamilyAllowance"] * rate,
        income_social_welfare_rm=row["IncomeFromSocialWelfare"] * rate,
        income_leave_pay_rm=row["IncomeFromLeavePay"] * rate,
        income_child_support_rm=row["IncomeFromChildSupport"] * rate,
        income_other_rm=row["IncomeOther"] * rate,
        monthly_liabilities_rm=row["LiabilitiesTotal"] * rate,
        existing_liabilities_count=int(row["ExistingLiabilities"]),
        refinance_liabilities_count=int(row["RefinanceLiabilities"]),
        previous_loans_count=int(row["NoOfPreviousLoansBeforeLoan"]),
        previous_loans_amount_rm=row["AmountOfPreviousLoansBeforeLoan"] * rate,
        previous_repayments_rm=row["PreviousRepaymentsBeforeLoan"] * rate,
        previous_early_repayments_count=int(row["PreviousEarlyRepaymentsCountBeforeLoan"]),
        new_credit_customer=bool(row["NewCreditCustomer"]),
        verification_type=_reverse(VERIFICATION_CODES)[row["VerificationType"]],
        education=_reverse(EDUCATION_CODES)[row["Education"]],
        occupation_area=_reverse(OCCUPATION_CODES)[row["OccupationArea"]],
        home_ownership=_reverse(HOME_OWNERSHIP_CODES)[row["HomeOwnershipType"]],
        employment_duration=EmploymentDuration(row["EmploymentDurationCurrentEmployer"]),
    )


@pytest.mark.skipif(not DATA_PATH.exists(), reason="training data not found")
def test_api_features_and_pd_match_training_pipeline(risk_model):
    df = pd.read_pickle(DATA_PATH)
    income_parts = ["IncomeFromPrincipalEmployer", "IncomeFromPension", "IncomeFromFamilyAllowance",
                    "IncomeFromSocialWelfare", "IncomeFromLeavePay", "IncomeFromChildSupport", "IncomeOther"]
    # Rows the form can express exactly: one amount, an instalment, income = sum of its parts,
    # and category codes that exist in the form.
    eligible = df[
        np.isclose(df["Amount"], df["AppliedAmount"])
        & df["MonthlyPayment"].notna()
        & (df["Interest"] <= 100)
        & np.isclose(df[income_parts].sum(axis=1), df["IncomeTotal"])
        & (df["IncomeTotal"] > 0)
        & df["VerificationType"].isin(VERIFICATION_CODES.values())
        & df["Education"].isin(EDUCATION_CODES.values())
        & df["OccupationArea"].isin(OCCUPATION_CODES.values())
        & df["HomeOwnershipType"].isin(HOME_OWNERSHIP_CODES.values())
        & df["EmploymentDurationCurrentEmployer"].isin([e.value for e in EmploymentDuration])
    ]
    assert len(eligible) >= 100, "Not enough comparable rows"
    sample = eligible.sample(n=min(300, len(eligible)), random_state=0)

    features = risk_model.features
    categorical = set(risk_model.categorical)
    for _, row in sample.iterrows():
        api_row, _, _ = risk_model.build_features(_application_from_row(row, risk_model.rate))
        expected = row[features].to_frame().T
        expected[["DebtToIncome", "FreeCash"]] = np.nan   # the form does not collect these
        expected[FIXED_FEATURES] = [SETTINGS.signed_hour, SETTINGS.signed_weekday]   # the same for every application

        for f in features:
            a, e = api_row[f].iloc[0], expected[f].iloc[0]
            if f in categorical:
                assert str(a) == str(e), f
            elif pd.isna(e):
                assert pd.isna(a), f
            else:
                assert np.isclose(float(a), float(e), rtol=1e-7, atol=1e-7), (f, a, e)

        expected = expected.astype({f: float for f in features if f not in categorical})
        pd_api = risk_model.final_pd(risk_model.preprocessor.transform(api_row))[0]
        pd_train = risk_model.final_pd(risk_model.preprocessor.transform(expected))[0]
        assert pd_api == pytest.approx(pd_train, abs=1e-9)
