"""Extract, clean and chunk the policy PDFs, keeping document, page and section."""
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

logger = logging.getLogger("lendwise.rag")

RUNNING_HEADER = re.compile(r"^.{0,60}?\b(\d{1,3}) of \d{1,3}$")
ISSUED_ON = re.compile(r"^Issued on: .{0,60}$")
# A numbered paragraph, or a definition such as: “vulnerable consumer” refers to ...
PARAGRAPH_START = re.compile(r"^(?:(?:[SG] )?\d{1,2}\.\d{1,2}(?:\.\d{1,2})? |“[^”]+”)")
MAIN_HEADING = re.compile(r"^(\d{1,2}) ([A-Z].*)$")
SCHEDULE_HEADING = re.compile(r"^(\d{1,2})\. ([A-Z].*)$")
APPENDIX = re.compile(r"^APPENDIX (?:\d+|[IVX]+)\b", re.IGNORECASE)
# Sample forms whose text layer has missing letters ("Kno Your Obligations"), so they cannot be quoted.
UNREADABLE_TEMPLATE = re.compile(r"^Appendix [IVX]+ - Product Disclosure Sheet \(")


@dataclass(frozen=True)
class Line:
    page: int            # position in the PDF file, starting at 1
    printed_page: int    # number printed in the page header (0 on the cover)
    section: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    section: str
    page_start: int
    page_end: int
    printed_page_start: int
    text: str            # contains a "[page N]" marker wherever a page starts


def _clean_page(raw: str) -> tuple[int, list[str]]:
    """Drop headers and contents-table rows; return the printed page number and the lines."""
    raw = raw.replace("\r", "").replace("\ufffe", "-").replace("\xa0", " ")
    printed_page = 0
    lines: list[str] = []
    for index, line in enumerate(raw.split("\n")):
        line = re.sub(r"\s+", " ", line).strip()
        header = RUNNING_HEADER.match(line) if index == 0 else None
        if header:
            printed_page = int(header.group(1))
        elif not line or ISSUED_ON.match(line) or "....." in line:
            continue
        elif lines and re.fullmatch(r"[.,;:]", line):
            lines[-1] += line    # punctuation pushed to its own line by a footnote number
        else:
            lines.append(line)
    return printed_page, lines


def extract_lines(path: Path) -> list[Line]:
    """Read one PDF. The cover and the table of contents are skipped (text before PART A)."""
    pdf = pdfium.PdfDocument(path)
    try:
        pages = [_clean_page(page.get_textpage().get_text_range()) for page in pdf]
        is_contents = ["....." in page.get_textpage().get_text_range() for page in pdf]
    finally:
        pdf.close()

    result: list[Line] = []
    section, mode, last_number, started = "", "main", 0, False
    for page_number, (printed_page, lines) in enumerate(pages, start=1):
        if is_contents[page_number - 1]:
            continue
        for text in lines:
            started = started or text.startswith("PART A")
            if not started:
                continue
            if text.startswith("PART "):
                continue
            if text.startswith("SCHEDULE "):
                mode, last_number, section = "schedule", 0, text
            elif APPENDIX.match(text):
                mode, section = "appendix", text
            elif mode != "appendix":
                pattern = MAIN_HEADING if mode == "main" else SCHEDULE_HEADING
                heading = pattern.match(text)
                # Headings are short and numbered in order, which separates them from footnotes and dates.
                is_title = heading and len(text) <= 90 and not text.endswith(".")
                if is_title and int(heading.group(1)) == last_number + 1:
                    last_number += 1
                    title = re.sub(r"(?<=[a-z])\d{1,2}$", "", heading.group(2))
                    section = f"{last_number} {title}"
            result.append(Line(page_number, printed_page, section, text))
    return result


def _to_chunk(document: str, index: int, lines: list[Line]) -> Chunk:
    parts: list[str] = []
    page = None
    for line in lines:
        if line.page != page:
            page = line.page
            parts.append(f"[page {page}]")
        parts.append(line.text)
    return Chunk(
        id=f"{document}#{index:03d}", document=document, section=lines[-1].section,
        page_start=lines[0].page, page_end=lines[-1].page,
        printed_page_start=lines[0].printed_page, text="\n".join(parts),
    )


def _size(lines: list[Line]) -> int:
    return sum(len(line.text) + 1 for line in lines)


def _overlap(lines: list[Line], limit: int) -> list[Line]:
    tail: list[Line] = []
    for line in reversed(lines):
        if _size(tail) + len(line.text) > limit:
            break
        tail.insert(0, line)
    return tail


def chunk_lines(document: str, lines: list[Line], chunk_chars: int, overlap_chars: int) -> list[Chunk]:
    """Pack whole paragraphs and definitions into chunks. Chunks never cross a section.

    Consecutive chunks of a section share up to `overlap_chars` of text.
    """
    blocks: list[list[Line]] = []
    for line in lines:
        new_section = not blocks or line.section != blocks[-1][-1].section
        too_long = bool(blocks) and _size(blocks[-1]) + len(line.text) > chunk_chars - overlap_chars
        if new_section or too_long or PARAGRAPH_START.match(line.text):
            blocks.append([])
        blocks[-1].append(line)

    chunks: list[Chunk] = []
    current: list[Line] = []
    for block in blocks:
        if current and current[-1].section != block[0].section:
            chunks.append(_to_chunk(document, len(chunks), current))
            current = []
        elif current and _size(current) + _size(block) > chunk_chars:
            chunks.append(_to_chunk(document, len(chunks), current))
            current = _overlap(current, overlap_chars)
        current = current + block
    if current:
        chunks.append(_to_chunk(document, len(chunks), current))
    return chunks


def load_chunks(policy_dir: Path, documents: dict[str, str], chunk_chars: int, overlap_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file_name, title in documents.items():
        lines = extract_lines(policy_dir / file_name)
        readable = [line for line in lines if not UNREADABLE_TEMPLATE.match(line.section)]
        skipped = {line.page for line in lines} - {line.page for line in readable}
        if skipped:
            logger.info("%s: skipped %d pages of unreadable sample forms: %s", title, len(skipped), sorted(skipped))
        chunks.extend(chunk_lines(title, readable, chunk_chars, overlap_chars))
    return chunks
