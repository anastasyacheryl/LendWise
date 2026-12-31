"""Affordability figures and the approve / review / reject rules. No LLM is involved here."""
from ..finance import annuity_payment
from ..schemas import Affordability, Decision, LoanApplication, RuleCheck, VerificationType
from . import config as limits

SEVERITY = {"approve": 0, "review": 1, "reject": 2}
UNVERIFIED = {VerificationType.income_unverified, VerificationType.income_unverified_phone_checked}


def calculate_affordability(application: LoanApplication) -> Affordability:
    """Uses the amounts as entered. The model's own ratios are capped, so they can be lower."""
    supplied = application.monthly_payment_rm is not None
    instalment = application.monthly_payment_rm if supplied else annuity_payment(
        application.loan_amount_rm, application.interest_rate_percent, application.loan_duration_months)
    income = application.total_income_rm
    repayments = application.monthly_liabilities_rm + instalment
    total = instalment * application.loan_duration_months
    return Affordability(
        monthly_instalment_rm=round(instalment, 2),
        instalment_source="supplied in the application" if supplied else "annuity formula",
        total_repayment_rm=round(total, 2),
        total_interest_rm=round(total - application.loan_amount_rm, 2),
        total_income_rm=round(income, 2),
        existing_repayments_rm=round(application.monthly_liabilities_rm, 2),
        residual_income_rm=round(income - repayments, 2),
        debt_service_ratio=round(repayments / income, 4),
        minimum_wage_rm=limits.MINIMUM_WAGE_RM.value,
        income_to_minimum_wage=round(income / limits.MINIMUM_WAGE_RM.value, 2),
    )


def decide(application: LoanApplication, prediction: dict, affordability: Affordability) -> Decision:
    """Run every rule. The outcome is the most severe result."""
    thresholds = prediction["model"]["thresholds"]
    pd_value = prediction["probability_of_default"]
    a = affordability

    def check(rule: str, failed: bool, if_failed: str, value: str, limit: str, source: str,
              is_assumption: bool) -> RuleCheck:
        return RuleCheck(rule=rule, result=if_failed if failed else "approve", value=value, limit=limit,
                         source=source, is_assumption=is_assumption)

    dsr, residual, wage = limits.MAX_DEBT_SERVICE_RATIO, limits.MIN_RESIDUAL_INCOME_RM, limits.MINIMUM_WAGE_RM
    tenure, module = limits.MAX_TENURE_MONTHS, limits.EDUCATION_MODULE_ABOVE_RM
    module_in_effect = (application.signed_at is None
                        or application.signed_at.date() >= limits.EDUCATION_MODULE_EFFECTIVE)
    checks = [
        RuleCheck(rule="Default risk band", result=prediction["risk_band"], value=f"PD {pd_value:.1%}",
                  limit=f"approve below {thresholds['approve_below']:.0%}, "
                        f"reject from {thresholds['reject_at_or_above']:.0%}",
                  source=limits.RISK_BAND_SOURCE, is_assumption=True),
        check("Residual income", a.residual_income_rm <= residual.value, "reject",
              f"RM {a.residual_income_rm:,.2f}", f"above RM {residual.value:,.0f}",
              residual.source, residual.is_assumption),
        check("Debt service ratio", a.debt_service_ratio > dsr.value, "review",
              f"{a.debt_service_ratio:.1%}", f"at most {dsr.value:.0%}", dsr.source, dsr.is_assumption),
        check("Income against minimum wage", a.total_income_rm < wage.value, "review",
              f"RM {a.total_income_rm:,.2f}", f"at least RM {wage.value:,.0f}", wage.source, wage.is_assumption),
        check("Income verification", application.verification_type in UNVERIFIED, "review",
              application.verification_type.value, "income verified", limits.INCOME_VERIFICATION_SOURCE, True),
        check("Maximum tenure", application.loan_duration_months > tenure.value, "reject",
              f"{application.loan_duration_months} months", f"at most {tenure.value} months",
              tenure.source, tenure.is_assumption),
        check("Financial education module", application.loan_amount_rm > module.value and module_in_effect, "review",
              f"RM {application.loan_amount_rm:,.2f}",
              f"completed module needed above RM {module.value:,.0f} from 1 Jan 2027", module.source, module.is_assumption),
    ]
    outcome = max((c.result for c in checks), key=SEVERITY.__getitem__)
    return Decision(outcome=outcome, checks=checks,
                    reasons=[f"{c.rule}: {c.value} (limit: {c.limit})" for c in checks if c.result != "approve"])
