"""Plain labels for the category values of a loan application.

The API and the model keep their original values. Labels are only for people: results, explanations and PDF reports.
Every accepted value has a label, also the ones the form no longer offers, because saved records still use them.
frontend/src/labels.json holds the same table, and a test compares the two.
"""
import re

LABELS: dict[str, dict[str, str]] = {
    "verification_type": {
        "income_unverified": "Not checked",
        "income_unverified_phone_checked": "Checked by phone only",
        "income_verified": "Income confirmed",
        "income_and_expenses_verified": "Income and expenses confirmed",
    },
    "education": {
        "primary": "Primary school",
        "basic": "Lower secondary (up to Form 3)",
        "secondary": "Secondary school (SPM / STPM)",
        "vocational": "Vocational or skills certificate",
        "higher": "College or university",
    },
    "occupation_area": {
        "administrative": "Office or administration",
        "civil_service_and_military": "Government or military",
        "education": "Education",
        "healthcare_and_social_help": "Healthcare or social work",
        "retail_and_wholesale": "Shop or sales",
        "hospitality_and_catering": "Hotel, restaurant or catering",
        "info_and_telecom": "IT or telecom",
        "finance_and_insurance": "Banking, finance or insurance",
        "construction": "Construction",
        "processing": "Factory or manufacturing",
        "transport_and_warehousing": "Transport or delivery",
        "other": "Other",
        # No longer in the form
        "mining": "Mining",
        "energy": "Energy",
        "utilities": "Utilities",
        "real_estate": "Real estate",
        "research": "Research",
        "art_and_entertainment": "Art and entertainment",
        "agriculture_forestry_fishing": "Agriculture, forestry or fishing",
    },
    "home_ownership": {
        "owner": "Owns home, no home loan",
        "mortgage": "Owns home, with home loan",
        "tenant_furnished": "Renting",
        "living_with_parents": "Living with parents",
        "other": "Other",
        # No longer in the form
        "tenant_unfurnished": "Renting, unfurnished",
        "homeless": "Homeless",
        "council_house": "Council house",
        "joint_tenant": "Joint tenant",
        "joint_ownership": "Joint ownership",
        "owner_with_encumbrance": "Owner with encumbrance",
    },
    "employment_duration": {
        "UpTo1Year": "Less than 1 year",
        "UpTo2Years": "1 to 3 years",
        "UpTo5Years": "3 to 5 years",
        "MoreThan5Years": "More than 5 years",
        "Retiree": "Retired",
        "Other": "Other",
        # No longer in the form
        "TrialPeriod": "Trial period",
        "UpTo3Years": "2 to 3 years",
        "UpTo4Years": "3 to 4 years",
    },
}

# Values such as income_unverified or UpTo1Year. Plain words like "secondary" are left alone in running text.
_CODES = {value: label for labels in LABELS.values() for value, label in labels.items()
          if "_" in value or re.search(r"[a-z][A-Z0-9]", value)}
_CODE = re.compile(r"\b(" + "|".join(sorted(_CODES, key=len, reverse=True)) + r")\b")

# "is_assumption true", "is_assumption: false", "is_assumption = True" or the name alone
_IS_ASSUMPTION = re.compile(r"[`'\"]?\bis_assumption\b[`'\"]?(?:(?:\s*[:=]\s*|\s+(?:is\s+|set to\s+)?)[`'\"]?(true|false)\b[`'\"]?)?", re.IGNORECASE)
_FIELD_NAME = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


def with_labels(application: dict) -> dict:
    """The application with labels instead of category values."""
    return {field: LABELS[field].get(value, value) if field in LABELS else value
            for field, value in application.items()}


def for_llm(output):
    """A tool output with the basis of each rule in words, so the LLM has no field name to repeat."""
    if isinstance(output, dict):
        return {("basis" if key == "is_assumption" else key):
                (basis(value) if key == "is_assumption" else for_llm(value)) for key, value in output.items()}
    return [for_llm(item) for item in output] if isinstance(output, list) else output


def basis(is_assumption: bool) -> str:
    return "Assumption" if is_assumption else "BNM"


def plain_text(text: str) -> str:
    """Replace category values with their labels, and internal field names with words."""
    text = _CODE.sub(lambda match: _CODES[match[1]], text)
    text = _IS_ASSUMPTION.sub(lambda match: basis((match[1] or "true").lower() == "true"), text)
    return _FIELD_NAME.sub(lambda match: match[0].replace("_", " "), text)
