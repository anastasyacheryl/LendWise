"""Checks that page references written by the LLM point to a page it was given, and puts them in one format.

The LLM is asked for "[document, p. N]" but also writes "document [p. N]", "(p. N)", "page N" and similar. Every
page reference is therefore looked up. One that has no known document, or a page that was not given, is replaced.
"""
import re
from typing import NamedTuple

from ..rag.config import POLICY_DOCUMENTS

UNVERIFIED = "[citation not verified]"
_STANDARD = re.compile(r"\[([^\[\]]+?), pp?\. ?(\d+)(?:-(\d+))?\]")

# A page number, not a decimal such as paragraph 10.17 and not a percentage.
_NUMBER = r"\d+(?!\d|\.\d|\s?%)"
_RANGE = rf"{_NUMBER}(?:\s*(?:[-–—]|to\b)\s*{_NUMBER})?"
_LIST = rf"{_RANGE}(?:\s*(?:,\s*and\b|,|&|and\b)\s*{_RANGE})*"
# The answer follows the officer's language, so Malay and Indonesian words for "page" count too.
_PLURAL = r"(?:pages|pp\.?|pgs\.?)"
_SINGULAR = r"(?:page|pg\.?|p\.?|halaman|hlm\.?|hal\.|muka surat|m\.s\.)"
# "p. 8, 10" is a list only when a bracket closes after it: in "page 8, 10 years" the 10 is not a page.
_PAGE_REF = re.compile(
    rf"\b(?:{_PLURAL}\s*({_LIST})|{_SINGULAR}\s*(?:({_LIST})(?=\s*[\])])|({_RANGE})))", re.IGNORECASE)
_PAGES = re.compile(r"(\d+)(?:\s*(?:[-–—]|to)\s*(\d+))?", re.IGNORECASE)

_YEAR = r"(?:\s*\(\d{4}\)|\s+\d{4}\b)"
_WORD = r"(?!(?:Paragraph|Para|Section|Pages?|Pp?|S|G|Halaman|Perenggan)\b)[A-Z][\w'-]*"
_NAME = rf"{_WORD}(?:\s+(?:(?:of|and|on|for|the)\s+)*{_WORD})*"
_BNM = r"\b(?:BNM|Bank Negara Malaysia)(?:'s)?"
_CORES = {re.sub(r"^BNM | \(\d{4}\)$", "", title): title for title in POLICY_DOCUMENTS.values()}
_KNOWN_NAME = re.compile(
    rf"(?:{_BNM}\s+)?\b(?:{'|'.join(map(re.escape, _CORES))})\b{_YEAR}?", re.IGNORECASE)
_OTHER_NAMES = [
    re.compile(rf"{_BNM}\s+{_NAME}{_YEAR}?"),
    re.compile(rf"\b{_WORD}\s+(?:(?:of|and|on|for|the)\s+)*{_NAME}{_YEAR}"),
    re.compile(rf"\b{_NAME}\s+(?:[Pp]olicy [Dd]ocument|[Gg]uidelines?|Act|Order)\b"),
]
_MONTH = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Mei|Jun|Jul|Aug|Ogos|Sep|Oct|Okt|Nov|Dec|Dis|Des)\w*\s+\d{4}$")
_PARAGRAPH = re.compile(r",?\s*(?:paragraphs?|para\.?|section|S|G)\s*[\d.]+$", re.IGNORECASE)
_BRACKETED_NAME = re.compile(rf"[\[(]\s*({_WORD}[^\[\]\n]*?)\s*,?\s*$")

# What may stand between a document name and its page: "name (p. 8)", "name, p. 8", "name policy document, page 8".
_GAP_BEFORE = re.compile(r"(?:\s+policy)?(?:\s+document)?\s*[\])]?\s*[,:;]?\s*[\[(]?\s*(?:(?:on|at|see)\s+)?", re.IGNORECASE)
_GAP_AFTER = re.compile(r"\s*(?:,|(?:of|in|from)(?:\s+the)?\b)\s*", re.IGNORECASE)
CITED = rf"(?:\[[^\[\]]+, pp?\. [\d-]+\]|{re.escape(UNVERIFIED)})"
_WRAPPED = re.compile(rf"[\[(]\s*({CITED}(?:\s*(?:[,;&]|and\b)?\s*{CITED})*)\s*[\])]")


class Mention(NamedTuple):
    start: int
    end: int
    document: str | None    # None: a document that is not in the knowledge base


def _document(name: str) -> str | None:
    """The full title for a name, also without "BNM" or the year. A wrong year is a different document."""
    core = re.sub(rf"^{_BNM}\s+", "", name.strip(), flags=re.IGNORECASE)
    year = re.search(rf"{_YEAR}$", core)
    core = " ".join(re.sub(rf"{_YEAR}$", "", core).split())
    core = re.sub(r"\s+(?:policy document|policy|document)$", "", core, flags=re.IGNORECASE)
    title = next((title for known, title in _CORES.items() if known.lower() == core.lower()), None)
    return title if title and (not year or year[0].strip(" ()\n") in title) else None


def _mentions(text: str, refs: list[re.Match]) -> list[Mention]:
    found: list[Mention] = []
    for match in _KNOWN_NAME.finditer(text):
        # "personal financing" in a sentence is the product. The document has capitals, "BNM" or a year.
        if any(core in match[0] for core in _CORES) or re.search(rf"^{_BNM}|\d{{4}}", match[0], re.IGNORECASE):
            found.append(Mention(match.start(), match.end(), _document(match[0])))
    for pattern in _OTHER_NAMES:
        for match in pattern.finditer(text):
            generic = re.fullmatch(rf"(?:{_BNM}\s+|The\s+)*(?:Policy(?: Document)?s?|Documents?)?", match[0], re.IGNORECASE)
            if not generic and not _MONTH.search(match[0]):
                found.append(Mention(match.start(), match.end(), _document(match[0])))
    for ref in refs:    # "[Any other name, p. 8]"
        if match := _BRACKETED_NAME.search(text, 0, ref.start()):
            name = _PARAGRAPH.sub("", match[1])
            if name.count("(") == name.count(")"):
                found.append(Mention(match.start(1), match.start(1) + len(name), _document(name)))

    # Where names overlap, a known one wins unless the other runs on past it ("BNM Personal Financing Guidelines").
    kept: list[Mention] = []
    for mention in sorted(found, key=lambda m: (-m.end, m.document is None, m.start)):
        if all(mention.end <= other.start for other in kept):
            kept.append(mention)
    return sorted(kept)


def _span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Include the bracket that closes or opens the span. None if it encloses more than the citation."""
    part = text[start:end]
    opened = len(re.findall(r"[\[(]", part)) - len(re.findall(r"[\])]", part))
    if opened > 0:
        closing = re.compile(r"\s*[\])]").match(text, end)
        return (start, closing.end()) if closing else None
    if opened < 0:
        opening = re.search(r"[\[(]\s*$", text[:start])
        return (opening.start(), end) if opening else None
    return start, end


def _locate(text: str, ref: re.Match, refs: list[re.Match], mentions: list[Mention]) -> tuple[int, int, str | None]:
    """The part of the text to replace, and the document the page belongs to."""
    before = [m for m in mentions if m.end <= ref.start()]
    if before and _GAP_BEFORE.fullmatch(text, before[-1].end, ref.start()):
        return *(_span(text, before[-1].start, ref.end()) or ref.span()), before[-1].document

    after = next((m for m in mentions if m.start >= ref.end()), None)
    if after and (gap := _GAP_AFTER.fullmatch(text, ref.end(), after.start)):
        # In "p. 8, name, p. 11" the name belongs to page 11.
        owns_next = any(r.start() >= after.end and _GAP_BEFORE.fullmatch(text, after.end, r.start()) for r in refs)
        if "," not in gap[0] or not owns_next:
            return ref.start(), after.end, after.document

    # A page on its own belongs to the document named last.
    return *ref.span(), before[-1].document if before else None


def _allowed_pages(state: dict) -> set[tuple[str, int]]:
    allowed = {(p.document, page) for p in state.get("passages", []) for page in range(p.page_start, p.page_end + 1)}
    decision = state.get("decision")
    for check in decision.checks if decision else []:
        for match in _STANDARD.finditer(check.source):
            allowed.update((match[1], page) for page in range(int(match[2]), int(match[3] or match[2]) + 1))
    return allowed


def check_citations(text: str, state: dict) -> tuple[str, int]:
    """Write every page reference as "[document, p. N]". Replace those to pages that were neither retrieved nor
    used by a rule, or that have no known document. Returns the text and the number replaced."""
    allowed = _allowed_pages(state)
    refs = list(_PAGE_REF.finditer(text))
    mentions = _mentions(text, refs)
    parts, position, count = [], 0, 0
    for ref in refs:
        start, end, document = _locate(text, ref, refs, mentions)
        ranges = [(int(m[1]), int(m[2] or m[1])) for m in _PAGES.finditer(ref[1] or ref[2] or ref[3])]
        valid = document and all(
            first <= last and all((document, page) in allowed for page in range(first, last + 1)) for first, last in ranges)
        if valid:
            cited = "".join(f"[{document}, p. {a}]" if a == b else f"[{document}, pp. {a}-{b}]" for a, b in ranges)
        else:
            cited, count = UNVERIFIED, count + 1
        parts += [text[position:max(start, position)], cited]
        position = max(end, position)
    return _WRAPPED.sub(r"\1", "".join(parts) + text[position:]), count
