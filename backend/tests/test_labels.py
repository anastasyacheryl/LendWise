"""The labels must cover every value the API accepts and match the ones in the frontend."""
import json
import re

import pytest

from app.config import PROJECT_ROOT
from app.labels import LABELS, plain_text
from app.schemas import Education, EmploymentDuration, HomeOwnership, OccupationArea, VerificationType

FRONTEND = PROJECT_ROOT / "frontend" / "src"
ENUMS = {"verification_type": VerificationType, "education": Education, "occupation_area": OccupationArea,
         "home_ownership": HomeOwnership, "employment_duration": EmploymentDuration}


def test_every_accepted_value_has_a_label():
    assert {field: set(labels) for field, labels in LABELS.items()} == {
        field: {option.value for option in enum} for field, enum in ENUMS.items()}


def test_frontend_has_the_same_labels():
    assert json.loads((FRONTEND / "labels.json").read_text(encoding="utf-8")) == LABELS


def test_the_form_only_offers_accepted_values():
    source = (FRONTEND / "fields.js").read_text(encoding="utf-8")
    offered = re.findall(r"choice\('(\w+)', '[^']+', \[(.*?)\]\)", source, re.DOTALL)
    assert {field for field, _ in offered} == set(ENUMS) - {"occupation_area"}
    for field, options in offered:
        values = re.findall(r"'(\w+)'", options)
        assert values and set(values) <= set(LABELS[field]), field


@pytest.mark.parametrize("text, expected", [
    ("The limit is 60% (is_assumption: true).", "The limit is 60% (Assumption)."),
    ("Tenure, is_assumption false, is met.", "Tenure, BNM, is met."),
    ("Its `is_assumption` is `True`.", "Its Assumption."),
    ("This is_assumption rule is met.", "This Assumption rule is met."),
    ("The rule_decision is review.", "The rule decision is review."),
    ("Income verification: income_unverified", "Income verification: Not checked"),
    ("PD 11.5% [BNM Personal Financing (2025), p. 8]", "PD 11.5% [BNM Personal Financing (2025), p. 8]"),
])
def test_internal_names_become_plain_words(text, expected):
    assert plain_text(text) == expected
