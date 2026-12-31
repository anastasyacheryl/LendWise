"""Checks the figures and the rule labels in the LLM's explanation against the tool results.

Two problems are looked for: a figure that no tool returned, and a comparison that is false, such as
"RM 20,000 exceeds RM 100,000". Only percentages, RM amounts, months and years are checked. A figure that is
correct but attached to the wrong name is not found. A sentence that calls a BNM rule an assumption is found if it is
about that rule only. So this supports the officer's reading and do not replace it.
"""
import re
from typing import NamedTuple

from .citations import CITED

_N = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_FIGURE = re.compile(
    rf"(?:\bRM\s?(?P<rm>{_N})|(?<![\d.,])(?P<n>{_N})(?:\s?(?P<percent>%|per\s?cent\b|peratus\b|persen\b)"
    r"|[\s-]?(?P<months>months?|bulan)\b|[\s-]?(?P<years>years?|tahun)\b))", re.IGNORECASE)

# "PD 20.7% is above 18%": only the plain form is judged, so that text such as "RM 20,000, and the module is
# needed above RM 100,000" is left alone.
_MORE = r"exceeds?|exceeding|(?:is\s+)?(?:above|over|higher than|more than|greater than)"
_LESS = r"(?:is\s+)?(?:below|under|lower than|less than)"
_COMPARISON = re.compile(
    rf"[\s,(]*(?:which\s+|that\s+)?(?:is\s+|are\s+|was\s+)?(?P<not>(?:does\s+|do\s+)?not\s+)?"
    rf"(?:well\s+|still\s+|far\s+|slightly\s+|clearly\s+)?(?:(?P<more>{_MORE})|(?P<less>{_LESS}))"
    r"\s+(?:the\s+)?(?:(?!and\b|or\b|but\b)[\w-]+\s+){0,5}", re.IGNORECASE)

_CHECKED_TOOLS = ("predict_risk", "loan_calculator", "what_if_scenario", "retrieve_policy", "decision_rules")
PREDICTION_WINDOW_MONTHS = 12    # the model predicts default "within 12 months"
_SKIPPED_KEYS = {"contribution", "similarity", "base_probability", "model", "page_start", "page_end"}


class Figure(NamedTuple):
    unit: str
    value: float
    decimals: int
    text: str
    start: int
    end: int


def find_figures(text: str) -> list[Figure]:
    figures = []
    for match in _FIGURE.finditer(text):
        number = match["rm"] or match["n"]
        unit = "rm" if match["rm"] else next(u for u in ("percent", "months", "years") if match[u])
        decimals = len(number.partition(".")[2])
        figures.append(Figure(unit, float(number.replace(",", "")), decimals, match[0], match.start(), match.end()))
    return figures


def _add(known: dict[str, set[float]], unit: str, value: float) -> None:
    known[unit].add(value)
    if unit == "months":
        known["years"].add(value / 12)
    elif unit == "years":
        known["months"].add(value * 12)


def _collect(data, known: dict[str, set[float]], key: str = "") -> None:
    if key in _SKIPPED_KEYS:
        return
    if isinstance(data, dict):
        for name, value in data.items():
            _collect(value, known, name)
    elif isinstance(data, (list, tuple)):
        for value in data:
            _collect(value, known, key)
    elif isinstance(data, str):
        for figure in find_figures(data):
            _add(known, figure.unit, figure.value)
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        if key.endswith("_rm"):
            _add(known, "rm", data)
        elif key.endswith("_months"):
            _add(known, "months", data)
        elif key.endswith("_percent"):
            _add(known, "percent", data)
        elif 0 <= data <= 10:    # a share such as 0.3802 can be written as 38.02%
            _add(known, "percent", data * 100)


def _known_figures(state: dict) -> dict[str, set[float]]:
    known: dict[str, set[float]] = {"percent": set(), "rm": set(), "months": set(), "years": set()}
    if application := state.get("application"):
        _collect(application.model_dump(mode="json"), known)
    if prediction := state.get("prediction"):
        _collect(prediction, known)
        _add(known, "months", PREDICTION_WINDOW_MONTHS)
        _collect({f"{name}_percent": value * 100 for name, value in prediction["model"]["thresholds"].items()}, known)
    if a := state.get("affordability"):
        _collect(a.model_dump(), known)
        known["rm"].add(a.existing_repayments_rm + a.monthly_instalment_rm)
    if decision := state.get("decision"):
        _collect(decision.model_dump(), known)
    _collect([what_if.model_dump() for what_if in state.get("what_ifs", [])], known)
    _collect([step.output for step in state.get("trace", []) if step.ok and step.name in _CHECKED_TOOLS], known)
    return known


def _matches(figure: Figure, known: set[float]) -> bool:
    """Equal after rounding to the decimals that were written. Half a unit allows for rounding up or down."""
    return any(abs(value - figure.value) <= 0.5 * 10 ** -figure.decimals + 1e-9 for value in known)


def _false_comparisons(text: str, figures: list[Figure]) -> list[str]:
    found = []
    for first, second in zip(figures, figures[1:]):
        match = _COMPARISON.fullmatch(text, first.end, second.start)
        if first.unit != second.unit or not match:
            continue
        holds = first.value > second.value if match["more"] else first.value < second.value
        if holds == bool(match["not"]):
            found.append(" ".join(text[first.start:second.end].split()))
    return found


def check_figures(text: str, state: dict) -> list[str]:
    """Warnings about figures in the text, or an empty list."""
    figures = find_figures(text)
    known = _known_figures(state)
    unknown = list(dict.fromkeys(f.text for f in figures if not _matches(f, known[f.unit])))
    warnings = []
    if unknown:
        warnings.append(f"Check these figures in the explanation, they are not in the tool results: {', '.join(unknown)}.")
    if false := _false_comparisons(text, figures):
        warnings.append("Check this comparison in the explanation, the figures do not support it: " + "; ".join(false) + ".")
    return warnings


# Words that show which rule a sentence is about. The names are those of the rules in decision.py.
_RULE_WORDS = {
    "Default risk band": r"default|risk band|\bPD\b", "Residual income": r"residual|income left",
    "Debt service ratio": r"debt service|\bDSR\b", "Income against minimum wage": r"minimum wage",
    "Income verification": r"verif", "Maximum tenure": r"tenure", "Financial education module": r"education module",
}
_CALLED_ASSUMPTION = re.compile(r"^(?!.*\bnot (?:an? )?(?:prototype )?assumptions?).*\bassumptions?\b", re.IGNORECASE)

_SENTENCE_END = re.compile(r"(\n+|;|(?<=[.!?])\s+(?=[A-Z]))")


def _rules_named(sentence: str, decision) -> dict[str, bool]:
    """The rules a sentence is about, and whether each limit is an assumption."""
    basis = {check.rule: check.is_assumption for check in decision.checks} if decision else {}
    return {rule: basis[rule] for rule, words in _RULE_WORDS.items()
            if rule in basis and re.search(words, sentence, re.IGNORECASE)}


def without_borrowed_citations(text: str, decision) -> str:
    """Remove BNM citations from sentences that are only about assumed limits, such as "exceeds the prototype
    assumption limit of 60% [BNM ..., p. 3]". The citation would make the limit look like a BNM rule."""
    parts = _SENTENCE_END.split(text)
    for index, sentence in enumerate(parts):
        rules = _rules_named(sentence, decision)
        if rules and all(rules.values()) and _CALLED_ASSUMPTION.search(sentence):
            parts[index] = re.sub(rf"\s*{CITED}", "", sentence)
    return "".join(parts)


def check_basis(text: str, decision) -> list[str]:
    """Warn when a sentence calls a BNM rule an assumption. Sentences that also name an assumed rule are left alone."""
    wrong = []
    for sentence in _SENTENCE_END.split(text):
        rules = _rules_named(sentence, decision)
        if rules and not any(rules.values()) and _CALLED_ASSUMPTION.search(sentence):
            wrong += rules
    return [f"Check the explanation: it calls a BNM rule an assumption ({', '.join(dict.fromkeys(wrong))})."] if wrong else []
