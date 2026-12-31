"""Tests for the citation check. The LLM was given pages 8-9 of one document and page 11 of another, and a rule cites page 10."""
from types import SimpleNamespace

import pytest

from app.agent.citations import UNVERIFIED, check_citations

PERSONAL = "BNM Personal Financing (2025)"
FAIR = "BNM Fair Treatment of Financial Consumers (2024)"
STATE = {
    "passages": [SimpleNamespace(document=PERSONAL, page_start=8, page_end=9),
                 SimpleNamespace(document=FAIR, page_start=11, page_end=11)],
    "decision": SimpleNamespace(checks=[
        SimpleNamespace(source=f"Paragraph 10.17 [{PERSONAL}, p. 10], in effect from 1 January 2027 (paragraph 5.1)"),
        SimpleNamespace(source="prototype limit, not taken from a BNM document")]),
}
VARIANTS = [
    "[{doc}, p. {page}]", "[{doc}, page {page}]", "[{doc} p.{page}]", "{doc} [p. {page}]", "{doc} (p. {page})",
    "{doc} (page {page})", "{doc}, p. {page}", "{doc}, page {page}", "{doc} page {page}", "{doc} on page {page}",
    "({doc}, p. {page})", "({doc}) p. {page}", "{doc} policy document (p. {page})", "page {page} of {doc}",
    "page {page} of the {doc}", "(p. {page}, {doc})", "{doc} (Page {page})", "{doc}, pg. {page}", "{doc} [{page_word} {page}]",
]


def write(variant: str, page, doc: str = PERSONAL) -> str:
    return f"The limit is 10 years under paragraph 10.1 {variant.format(doc=doc, page=page, page_word='halaman')}."


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_with_a_correct_page_becomes_standard(variant):
    text, failed = check_citations(write(variant, 8), STATE)
    assert failed == 0
    assert f"[{PERSONAL}, p. 8]." in text and text.count("p. 8") == 1 and "page 8" not in text.lower()


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_with_a_wrong_page_fails(variant):
    text, failed = check_citations(write(variant, 14), STATE)
    assert failed == 1 and UNVERIFIED in text and "14" not in text


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("document", [
    "BNM Responsible Financing", "BNM Personal Financing (2019)", "BNM Personal Financing Guidelines (2025)",
    "Minimum Wages Order 2024", "BNM Product Transparency and Disclosure (2024)", FAIR])
def test_wrong_document_fails(variant, document):
    # Page 8 is right for another document. The known one is named first, so it must not be used instead.
    text, failed = check_citations(f"See {PERSONAL}. " + write(variant, 8, document), STATE)
    assert failed == 1 and UNVERIFIED in text


@pytest.mark.parametrize("name", ["BNM Personal Financing", "Personal Financing (2025)", "BNM Personal Financing 2025",
                                  "Bank Negara Malaysia Personal Financing (2025)", "bnm personal financing (2025)"])
def test_short_document_names_are_completed(name):
    assert check_citations(f"At most 10 years, {name} (p. 8).", STATE) == (f"At most 10 years, [{PERSONAL}, p. 8].", 0)


@pytest.mark.parametrize("text, expected, failed", [
    (f"[{PERSONAL}, pp. 8-9]", f"[{PERSONAL}, pp. 8-9]", 0),
    (f"{PERSONAL} [pp. 8–9]", f"[{PERSONAL}, pp. 8-9]", 0),
    (f"{PERSONAL} (pages 8 to 10)", f"[{PERSONAL}, pp. 8-10]", 0),
    (f"{PERSONAL} (p. 8-9)", f"[{PERSONAL}, pp. 8-9]", 0),
    (f"{PERSONAL} (pp. 8 and 10)", f"[{PERSONAL}, p. 8][{PERSONAL}, p. 10]", 0),
    (f"[{PERSONAL}, p. 8, 10]", f"[{PERSONAL}, p. 8][{PERSONAL}, p. 10]", 0),
    (f"{PERSONAL} (pp. 9-12)", UNVERIFIED, 1),
    (f"{PERSONAL} (pp. 8 and 14)", UNVERIFIED, 1),
    (f"[{PERSONAL}, p. 8, 14]", UNVERIFIED, 1),
    (f"{PERSONAL} (pp. 9-8)", UNVERIFIED, 1),
])
def test_page_ranges_and_lists(text, expected, failed):
    assert check_citations(text, STATE) == (expected, failed)


def test_page_alone_uses_the_document_named_last():
    text = f"Paragraph 10.1 of {PERSONAL} [p. 8].\n- Paragraph 10.17 [p. 10] does not apply. See {FAIR} (p. 11) and page 8."
    assert check_citations(text, STATE) == (
        f"Paragraph 10.1 of [{PERSONAL}, p. 8].\n- Paragraph 10.17 [{PERSONAL}, p. 10] does not apply. "
        f"See [{FAIR}, p. 11] and {UNVERIFIED}.", 1)


@pytest.mark.parametrize("text", ["At most 10 years (p. 8).", "A personal financing product, see page 8.", "BNM says so on p. 8."])
def test_page_without_a_document_fails(text):
    result, failed = check_citations(text, STATE)
    assert failed == 1 and UNVERIFIED in result


def test_paragraph_between_document_and_page():
    text = "The limit is 10 years [{}, paragraph 10.1, p. {}]."
    assert check_citations(text.format(PERSONAL, 8), STATE) == (text.format(PERSONAL, 8).replace("p. 8", f"[{PERSONAL}, p. 8]"), 0)
    assert check_citations(text.format(PERSONAL, 14), STATE)[1] == 1
    assert check_citations(text.format("BNM Responsible Financing", 8), STATE)[1] == 1


def test_several_citations_in_one_bracket():
    text = f"Rules [{PERSONAL}, p. 8; {FAIR}, p. 11] and [{PERSONAL}, p. 8; {FAIR}, p. 8]."
    assert check_citations(text, STATE) == (
        f"Rules [{PERSONAL}, p. 8]; [{FAIR}, p. 11] and [{PERSONAL}, p. 8]; {UNVERIFIED}.", 1)


def test_nothing_is_allowed_without_passages_or_rules():
    assert check_citations(f"{PERSONAL} (p. 8)", {}) == (UNVERIFIED, 1)


@pytest.mark.parametrize("text", [
    "",
    "Outcome: approve. The loan officer decides.",
    f"Paragraph 10.17 of {PERSONAL} applies above RM 100,000 from 1 January 2027 (paragraph 5.1).",
    "PD 11.54% is below 18%. DSR 23.5%, at most 60%. Rate 9% p.a. over 36 months, RM 477.00 a month.",
    "Paragraphs 10.1 and 10.17, para. 8, S 10.1, section 10 and step 8 of 9. A 3-page form and 12 pages.",
    "p. 10.17 is a paragraph number, and PD 8 or RM 8 is not a page.",
])
def test_text_without_page_references_is_unchanged(text):
    assert check_citations(text, STATE) == (text, 0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_checking_twice_changes_nothing(variant):
    once, _ = check_citations(write(variant, 8), STATE)
    assert check_citations(once, STATE) == (once, 0)
