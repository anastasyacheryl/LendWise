"""LendWise risk model: loan application (RM) -> calibrated PD, risk band and SHAP reasons.

The feature pipeline mirrors section 2a of the notebook step by step, so the API sees exactly what
the model saw in training:
  1. RM -> EUR at a fixed rate (the model was trained on euro amounts)
  2. cap the 16 money columns with models/clip_bounds.json
  3. build the ratios from the capped values, then cap the ratios
  4. categories as Bondora code strings, binaries as 0/1
  5. saved preprocessor -> LightGBM -> Platt calibrator (+ margin of conservatism, 0 if unused)
"""
from __future__ import annotations

import json
import logging
import warnings as py_warnings

import joblib
import numpy as np
import pandas as pd
import shap

from .config import Settings
from .finance import annuity_payment
from .labels import LABELS
from .schemas import (
    Education,
    EmploymentDuration,
    HomeOwnership,
    LoanApplication,
    OccupationArea,
    VerificationType,
)

logger = logging.getLogger(__name__)
# Harmless notice from SHAP about its LightGBM output format (handled in contributions()).
py_warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

TOP_N_FACTORS = 5
# The same for every application, so they do not explain a difference between applicants.
FIXED_FEATURES = ["ApplicationSignedHour", "ApplicationSignedWeekday"]

# ---- Bondora code mappings (Bondora public dataset legend) ---------------------------------
VERIFICATION_CODES = {
    VerificationType.income_unverified: "1",
    VerificationType.income_unverified_phone_checked: "2",
    VerificationType.income_verified: "3",
    VerificationType.income_and_expenses_verified: "4",
}
EDUCATION_CODES = {
    Education.primary: "1", Education.basic: "2", Education.vocational: "3",
    Education.secondary: "4", Education.higher: "5",
}
OCCUPATION_CODES = {area: str(code) for code, area in enumerate(OccupationArea, start=1)}
NO_OCCUPATION = "-1"   # Bondora's code for "not provided", as in every 2018-2023 training loan
HOME_OWNERSHIP_CODES = {home: str(code) for code, home in enumerate(HomeOwnership, start=0)}

CATEGORY_LABELS = {
    "VerificationType": {v: LABELS["verification_type"][k.value] for k, v in VERIFICATION_CODES.items()},
    "Education": {v: LABELS["education"][k.value] for k, v in EDUCATION_CODES.items()},
    "OccupationArea": {NO_OCCUPATION: "not provided",
                       **{v: LABELS["occupation_area"][k.value] for k, v in OCCUPATION_CODES.items()}},
    "HomeOwnershipType": {v: LABELS["home_ownership"][k.value] for k, v in HOME_OWNERSHIP_CODES.items()},
    "EmploymentDurationCurrentEmployer": {e.value: LABELS["employment_duration"][e.value] for e in EmploymentDuration},
}

# ---- Feature groups (same as section 2a of the notebook) ---------------------------------------------
MONEY_FEATURES = [
    "AppliedAmount", "Amount", "MonthlyPayment",
    "IncomeFromPrincipalEmployer", "IncomeFromPension", "IncomeFromFamilyAllowance",
    "IncomeFromSocialWelfare", "IncomeFromLeavePay", "IncomeFromChildSupport", "IncomeOther",
    "IncomeTotal", "LiabilitiesTotal", "FreeCash", "DebtToIncome",
    "AmountOfPreviousLoansBeforeLoan", "PreviousRepaymentsBeforeLoan",
]
NON_EURO_MONEY = {"DebtToIncome"}   # a percentage, capped but never converted
RATIO_FEATURES = ["loan_to_income", "installment_to_income", "liabilities_to_income"]

FEATURE_LABELS = {
    "ApplicationSignedHour": "Hour the application was signed",
    "ApplicationSignedWeekday": "Weekday the application was signed",
    "AppliedAmount": "Requested loan amount",
    "Amount": "Loan amount",
    "Interest": "Interest rate",
    "LoanDuration": "Loan tenure",
    "MonthlyPayment": "Monthly instalment",
    "IncomeFromPrincipalEmployer": "Salary income",
    "IncomeFromPension": "Pension income",
    "IncomeFromFamilyAllowance": "Family allowance",
    "IncomeFromSocialWelfare": "Social welfare income",
    "IncomeFromLeavePay": "Leave pay",
    "IncomeFromChildSupport": "Child support",
    "IncomeOther": "Other income",
    "IncomeTotal": "Total monthly income",
    "ExistingLiabilities": "Number of existing debts",
    "LiabilitiesTotal": "Monthly debt repayments",
    "RefinanceLiabilities": "Debts being refinanced",
    "DebtToIncome": "Debt-to-income (bureau)",
    "FreeCash": "Free cash after liabilities",
    "NoOfPreviousLoansBeforeLoan": "Previous loans with lender",
    "AmountOfPreviousLoansBeforeLoan": "Amount of previous loans",
    "PreviousRepaymentsBeforeLoan": "Amount repaid on previous loans",
    "PreviousEarlyRepaymentsCountBeforeLoan": "Previous early repayments",
    "loan_to_income": "Loan amount / monthly income",
    "installment_to_income": "Instalment / monthly income",
    "liabilities_to_income": "Monthly debts / monthly income",
    "VerificationType": "Income check",
    "Education": "Education",
    "OccupationArea": "Type of work",
    "HomeOwnershipType": "Living situation",
    "EmploymentDurationCurrentEmployer": "Time in current job",
    "NewCreditCustomer": "New customer (no history with lender)",
    "has_previous_loans": "Has previous loans with lender",
}
WEEKDAYS = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class RiskModel:
    def __init__(self, settings: Settings):
        artifact = joblib.load(settings.model_path)
        with open(settings.clip_bounds_path) as f:
            self.clip_bounds = json.load(f)

        self.settings = settings
        self.rate = settings.myr_per_eur
        self.preprocessor = artifact["preprocessor"]
        self.model = artifact["model"]
        self.calibrator = artifact["calibrator"]
        self.moc = float(artifact.get("moc_logit_shift", 0.0))
        self.features = list(artifact["features"])
        self.thresholds = artifact["thresholds"]
        self._check_artifact_consistency()

        # Bridge from SHAP (raw LightGBM log-odds) to the final PD log-odds:
        # logit(final PD) = slope * raw_logodds + intercept + MoC
        self.explainer = shap.TreeExplainer(self.model)
        self.platt_slope = float(self.calibrator.coef_[0, 0])
        self.platt_intercept = float(self.calibrator.intercept_[0])
        raw_base = float(np.ravel(self.explainer.expected_value)[-1])
        self.base_logodds = self.platt_slope * raw_base + self.platt_intercept + self.moc

        # Encoded column -> original feature (one-hot columns are summed back)
        self.categorical = next(cols for name, _, cols in self.preprocessor.transformers if name == "cat")
        encoded = list(self.preprocessor.get_feature_names_out())
        self.encoded_source = [self._source_feature(name) for name in encoded]
        onehot = self.preprocessor.named_transformers_["cat"].named_steps["onehot"]
        self.known_categories = {f: set(map(str, cats)) for f, cats in zip(self.categorical, onehot.categories_)}

        self.info = {
            "model_file": settings.model_file,
            "train_years": list(artifact["train_years"]),
            "calibration": artifact.get("calibration", ""),
            "calibration_year_default_rate": float(artifact.get("calibration_year_default_rate", float("nan"))),
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "margin_of_conservatism": self.moc,
            "fx_rate_myr_per_eur": self.rate,
            "fx_source": settings.fx_source,
            "features": len(self.features),
        }
        logger.info("Risk model loaded: %s (%d features)", settings.model_path, len(self.features))

    def _check_artifact_consistency(self):
        if list(self.preprocessor.feature_names_in_) != self.features:
            raise ValueError("Artifact features do not match the preprocessor input columns")
        missing = [c for c in MONEY_FEATURES + RATIO_FEATURES if c not in self.clip_bounds]
        if missing:
            raise ValueError(f"clip_bounds.json is missing: {missing}")

    def _source_feature(self, encoded: str) -> str:
        if encoded in self.features:
            return encoded
        for feature in self.categorical:
            if encoded.startswith(f"{feature}_"):
                return feature
        raise ValueError(f"Cannot map encoded column '{encoded}' to a feature")

    def build_features(self, app: LoanApplication) -> tuple[pd.DataFrame, list[str], dict]:
        warnings: list[str] = []
        eur = 1 / self.rate
        monthly_payment_rm = (app.monthly_payment_rm if app.monthly_payment_rm is not None
                              else annuity_payment(app.loan_amount_rm, app.interest_rate_percent,
                                                   app.loan_duration_months))

        row = {
            "ApplicationSignedHour": self.settings.signed_hour,
            "ApplicationSignedWeekday": self.settings.signed_weekday,
            "AppliedAmount": app.loan_amount_rm * eur,
            "Amount": app.loan_amount_rm * eur,
            "Interest": app.interest_rate_percent,
            "LoanDuration": app.loan_duration_months,
            "MonthlyPayment": monthly_payment_rm * eur,
            "IncomeFromPrincipalEmployer": app.income_salary_rm * eur,
            "IncomeFromPension": app.income_pension_rm * eur,
            "IncomeFromFamilyAllowance": app.income_family_allowance_rm * eur,
            "IncomeFromSocialWelfare": app.income_social_welfare_rm * eur,
            "IncomeFromLeavePay": app.income_leave_pay_rm * eur,
            "IncomeFromChildSupport": app.income_child_support_rm * eur,
            "IncomeOther": app.income_other_rm * eur,
            "IncomeTotal": app.total_income_rm * eur,
            "ExistingLiabilities": app.existing_liabilities_count,
            "LiabilitiesTotal": app.monthly_liabilities_rm * eur,
            "RefinanceLiabilities": app.refinance_liabilities_count,
            # Not collected by the LendWise form: left missing for the pipeline's median imputation.
            "DebtToIncome": np.nan,
            "FreeCash": np.nan,
            "NoOfPreviousLoansBeforeLoan": app.previous_loans_count,
            "AmountOfPreviousLoansBeforeLoan": app.previous_loans_amount_rm * eur,
            "PreviousRepaymentsBeforeLoan": app.previous_repayments_rm * eur,
            "PreviousEarlyRepaymentsCountBeforeLoan": app.previous_early_repayments_count,
            "VerificationType": VERIFICATION_CODES[app.verification_type],
            "Education": EDUCATION_CODES[app.education],
            "OccupationArea": OCCUPATION_CODES[app.occupation_area] if app.occupation_area else NO_OCCUPATION,
            "HomeOwnershipType": HOME_OWNERSHIP_CODES[app.home_ownership],
            "EmploymentDurationCurrentEmployer": app.employment_duration.value,
            "NewCreditCustomer": int(app.new_credit_customer if app.new_credit_customer is not None
                                     else app.previous_loans_count == 0),
        }

        # Step 2: cap money columns, as in section 2a of the notebook
        for col in MONEY_FEATURES:
            row[col] = self._clip(col, row[col], warnings)

        # Step 3: ratios from the capped values, then capped too
        income = row["IncomeTotal"] if row["IncomeTotal"] > 0 else np.nan
        row["loan_to_income"] = row["Amount"] / income
        row["installment_to_income"] = row["MonthlyPayment"] / income
        row["liabilities_to_income"] = row["LiabilitiesTotal"] / income
        for col in RATIO_FEATURES:
            row[col] = self._clip(col, row[col], warnings)
        row["has_previous_loans"] = int(row["NoOfPreviousLoansBeforeLoan"] > 0)

        for feature in self.categorical:
            if row[feature] not in self.known_categories[feature]:
                warnings.append(f"{FEATURE_LABELS[feature]} '{row[feature]}' was not seen in training "
                                "and is treated as unknown by the model.")

        derived = {
            "monthly_payment_rm": round(monthly_payment_rm, 2),
            "total_income_rm": round(app.total_income_rm, 2),
            "loan_to_income": _round_or_none(row["loan_to_income"]),
            "installment_to_income": _round_or_none(row["installment_to_income"]),
            "liabilities_to_income": _round_or_none(row["liabilities_to_income"]),
        }
        return pd.DataFrame([row])[self.features], warnings, derived

    def _clip(self, col: str, value: float, warnings: list[str]) -> float:
        if value is None or pd.isna(value):
            return np.nan
        low, high = self.clip_bounds[col]["low"], self.clip_bounds[col]["high"]
        clipped = float(min(max(value, low), high))
        if not np.isclose(clipped, value, rtol=1e-9, atol=1e-9):
            side = "above" if value > high else "below"
            warnings.append(f"{FEATURE_LABELS[col]} is {side} the training range and was capped "
                            f"at {self._format_value(col, clipped)} for the model.")
        return clipped

    def final_pd(self, X_encoded) -> np.ndarray:
        raw = self.model.predict_proba(X_encoded)[:, 1]
        calibrated = self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return _sigmoid(_logit(calibrated) + self.moc)

    def contributions(self, X_encoded) -> pd.DataFrame:
        """Per-feature contributions to logit(final PD); one-hot columns summed per feature."""
        values = self.explainer.shap_values(X_encoded)
        if isinstance(values, list):   # some SHAP versions return [class 0, class 1]
            values = values[1]
        scaled = pd.DataFrame(self.platt_slope * np.asarray(values), columns=self.encoded_source)
        return scaled.T.groupby(level=0).sum().T[self.features]

    def risk_band(self, pd_value: float) -> str:
        if pd_value < self.thresholds["approve_below"]:
            return "approve"
        return "review" if pd_value < self.thresholds["reject_at_or_above"] else "reject"

    def predict(self, app: LoanApplication) -> dict:
        features, warnings, derived = self.build_features(app)
        X = self.preprocessor.transform(features)
        pd_value = float(self.final_pd(X)[0])
        contrib = self.contributions(X).iloc[0]

        reconstructed = float(_sigmoid(self.base_logodds + contrib.sum()))
        if not np.isclose(reconstructed, pd_value, atol=1e-6):
            logger.error("SHAP reconstruction mismatch: %.6f vs %.6f", reconstructed, pd_value)

        shown = contrib.drop(FIXED_FEATURES)
        top = shown.reindex(shown.abs().sort_values(ascending=False).index).head(TOP_N_FACTORS)
        factors = [{
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "value": self._format_value(feature, features[feature].iloc[0]),
            "contribution": round(float(c), 4),
            "effect": "increases risk" if c > 0 else "decreases risk",
        } for feature, c in top.items()]

        return {
            "probability_of_default": round(pd_value, 4),
            "risk_band": self.risk_band(pd_value),
            "base_probability": round(float(_sigmoid(self.base_logodds)), 4),
            "top_factors": factors,
            "derived": derived,
            "warnings": warnings,
            "model": self.info,
        }

    def _format_value(self, feature: str, value) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "not provided"
        if feature in self.categorical:
            return CATEGORY_LABELS.get(feature, {}).get(str(value), str(value))
        if feature in MONEY_FEATURES and feature not in NON_EURO_MONEY:
            return f"RM {value * self.rate:,.0f}"
        if feature in RATIO_FEATURES or feature == "DebtToIncome":
            return f"{value:.2f}"
        if feature == "Interest":
            return f"{value:.2f}%"
        if feature == "LoanDuration":
            return f"{int(value)} months"
        if feature == "ApplicationSignedHour":
            return f"{int(value):02d}:00"
        if feature == "ApplicationSignedWeekday":
            return WEEKDAYS.get(int(value), str(value))
        if feature in ("NewCreditCustomer", "has_previous_loans"):
            return "yes" if int(value) == 1 else "no"
        return f"{value:g}"


def _round_or_none(value: float, digits: int = 4):
    return None if value is None or pd.isna(value) else round(float(value), digits)
