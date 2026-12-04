"""Current sections of a U.S. Code chapter, from the Law Revision Counsel's USLM XML.

Each section becomes one unit, tagged with its subchapter, so answers can cite "§ 206".
Subsections and paragraphs start new lines, so a long section splits between them;
deeper levels (subparagraphs, clauses) stay inline on their paragraph's line.

Spec: docs/specs/uscode.md
"""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator

from app.config import settings
from app.ingest.chunker import ChunkData, SourceDocument, split_article
from app.ingest.ecfr import title_case

NS = "{http://xml.house.gov/schemas/uslm/1.0}"
# Editorial material: amendment history, effective dates, and the enacting citation.
SKIP = {f"{NS}notes", f"{NS}sourceCredit"}
# Levels that start a new line; anything deeper is written inline.
LINE_LEVELS = {f"{NS}subsection", f"{NS}paragraph"}
# Structural containers a section may sit in, below the chapter.
CONTAINERS = {f"{NS}subchapter", f"{NS}part", f"{NS}subpart", f"{NS}division"}
LABELS = {f"{NS}num", f"{NS}heading"}
WHITESPACE = re.compile(r"\s+")  # \s covers no-break (U+00A0) and narrow no-break (U+202F)


def clean(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def raw_text(el: ET.Element) -> str:
    """Text of a block, with inline elements adding no space and SKIP elements left out."""
    parts = [el.text or ""]
    for child in el:
        if child.tag not in SKIP:
            text = raw_text(child)
            # Paragraphs inside a block are blocks of their own, not inline runs.
            parts.append(f" {text} " if child.tag == f"{NS}p" else text)
        parts.append(child.tail or "")
    return "".join(parts)


def join(parts: list[str]) -> str:
    return " ".join(p for p in (clean(p) for p in parts) if p)


def inline(el: ET.Element) -> str:
    """A level written on one line: number, heading, then each block, separated by a space."""
    return join([raw_text(child) if child.tag in LABELS else inline_block(child) for child in el])


def inline_block(el: ET.Element) -> str:
    if el.tag in SKIP:
        return ""
    if el.find(f"{NS}num") is not None:  # a deeper level, such as a subparagraph
        return inline(el)
    return raw_text(el)


def level_lines(el: ET.Element) -> list[str]:
    """Lines of a subsection or paragraph: its own line, then one per nested line level."""
    lines: list[str] = []
    current: list[str] = []
    broken = False  # whether a nested line level has started a new line yet
    for child in el:
        if child.tag in SKIP:
            continue
        if child.tag in LINE_LEVELS:
            lines.append(join(current))
            current = []
            lines.extend(level_lines(child))
            broken = True
        elif child.tag == f"{NS}continuation" and broken:
            lines.append(join(current))
            current = [raw_text(child)]
        elif child.tag in LABELS:
            current.append(raw_text(child))
        else:
            current.append(inline_block(child))
    lines.append(join(current))
    return [line for line in lines if line]


def section_content(section: ET.Element) -> str:
    number = section.find(f"{NS}num").get("value", "")
    heading = clean(raw_text(section.find(f"{NS}heading")))
    lines = [f"§ {number}. {heading}"]
    for child in section:
        if child.tag in SKIP or child.tag in LABELS:
            continue
        if child.tag in LINE_LEVELS:
            lines.extend(level_lines(child))
        else:
            # A section's chapeau, content or continuation starts its own line.
            lines.append(inline_block(child))
    return "\n".join(line for line in lines if line)


def subchapter_label(el: ET.Element) -> str:
    number = el.find(f"{NS}num").get("value", "")
    return f"Subchapter {number}. {title_case(clean(raw_text(el.find(f'{NS}heading'))))}"


def sections(el: ET.Element, label: str | None) -> Iterator[tuple[str | None, ET.Element]]:
    """Sections in document order, with the subchapter they sit in. Notes are not entered,
    so sections quoted in amendment notes are never mistaken for real ones."""
    for child in el:
        if child.tag == f"{NS}section":
            yield label, child
        elif child.tag in CONTAINERS:
            inner = subchapter_label(child) if child.tag == f"{NS}subchapter" else label
            yield from sections(child, inner)


def parse_chapter(xml: bytes, entry: dict, max_chars: int = settings.chunk_size) -> SourceDocument:
    root = ET.fromstring(xml)
    identifier = f"/us/usc/t29/ch{entry['chapter']}"
    chapter = next(
        (el for el in root.iter(f"{NS}chapter") if el.get("identifier") == identifier), None
    )
    if chapter is None:
        raise ValueError(f"no chapter {identifier} in the XML")

    heading = title_case(clean(raw_text(chapter.find(f"{NS}heading"))))
    chunks: list[ChunkData] = []
    for label, section in sections(chapter, None):
        if section.get("status"):  # repealed, transferred, omitted, ...
            continue
        article_no = f"§ {section.find(f'{NS}num').get('value', '')}"
        for piece in split_article(section_content(section), max_chars):
            chunks.append(ChunkData(len(chunks), label, article_no, piece))

    return SourceDocument(
        title=f"29 U.S.C. Chapter {entry['chapter']} ({heading})",
        category=entry["category"],
        source_url=entry["source_url"],
        modified_date=None,
        chunks=chunks,
    )
