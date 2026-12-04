"""Tests for the U.S. Code chapter parser.

Spec: docs/specs/uscode.md
"""

from pathlib import Path

import pytest

from app.ingest.uscode import parse_chapter

FIXTURE = Path(__file__).parent / "fixtures" / "uscode" / "usc29-excerpt.xml"

CH8 = {
    "chapter": "8",
    "category": "Wage and hour (FLSA)",
    "source_url": "https://example.test/ch8",
}
CH28 = {
    "chapter": "28",
    "category": "Family and medical leave (FMLA)",
    "source_url": "https://example.test/ch28",
}


@pytest.fixture(scope="module")
def xml() -> bytes:
    return FIXTURE.read_bytes()


def joined(doc) -> str:
    return "\n".join(chunk.content for chunk in doc.chunks)


def all_lines(doc) -> list[str]:
    return [line for chunk in doc.chunks for line in chunk.content.split("\n")]


def test_document_fields_for_chapter_8(xml):
    """AC-1: title, category, source URL, modified_date and status of chapter 8."""
    doc = parse_chapter(xml, CH8)
    assert doc.title == "29 U.S.C. Chapter 8 (Fair Labor Standards)"
    assert doc.category == "Wage and hour (FLSA)"
    assert doc.source_url == "https://example.test/ch8"
    assert doc.modified_date is None
    assert doc.status == "current"


def test_repealed_section_gives_no_chunk(xml):
    """AC-2: section 205 (repealed) is skipped; every chunk is § 206 with no chapter."""
    doc = parse_chapter(xml, CH8)
    assert doc.chunks
    assert all(chunk.article_no == "§ 206" for chunk in doc.chunks)
    assert all(chunk.chapter is None for chunk in doc.chunks)


def test_first_chunk_starts_with_section_heading(xml):
    """AC-3: the first chunk starts with '§ 206. Minimum wage', with a plain space."""
    doc = parse_chapter(xml, CH8)
    assert doc.chunks[0].content.startswith("§ 206. Minimum wage")


def test_section_text_kept_notes_and_source_credit_left_out(xml):
    """AC-3: the rates are in the text; the source credit and note headings are not."""
    text = joined(parse_chapter(xml, CH8))
    assert "$7.25 an hour" in text
    assert "$4.25 an hour" in text
    assert "June 25, 1938" not in text
    assert "Effective Date of 2007 Amendment" not in text


def test_subsection_line_has_number_and_heading(xml):
    """AC-4: a line starts with subsection (g)'s number and heading."""
    lines = all_lines(parse_chapter(xml, CH8))
    assert any(
        line.startswith("(g) Newly hired employees who are less than 20 years old")
        for line in lines
    )


def test_whitespace_is_normalized(xml):
    """AC-4: no double spaces, no-break spaces or narrow no-break spaces in any line."""
    lines = all_lines(parse_chapter(xml, CH8))
    assert lines
    for line in lines:
        assert "  " not in line
        assert " " not in line
        assert " " not in line


def test_long_section_is_split_within_max_chars(xml):
    """AC-5: with max_chars=1500 every chunk fits, there are several, indexes run 0, 1, 2, ..."""
    doc = parse_chapter(xml, CH8, max_chars=1500)
    assert len(doc.chunks) > 1
    assert all(len(chunk.content) <= 1500 for chunk in doc.chunks)
    assert [chunk.chunk_index for chunk in doc.chunks] == list(range(len(doc.chunks)))


def test_chapter_28_title(xml):
    """AC-6: chapter 28's title is title-cased from its heading."""
    doc = parse_chapter(xml, CH28)
    assert doc.title == "29 U.S.C. Chapter 28 (Family and Medical Leave)"


def test_chapter_28_sections_in_order_with_subchapter(xml):
    """AC-6: chunks are § 2611 then § 2612, all labelled with subchapter I."""
    doc = parse_chapter(xml, CH28)
    numbers = [chunk.article_no for chunk in doc.chunks]
    distinct = [n for i, n in enumerate(numbers) if i == 0 or numbers[i - 1] != n]
    assert distinct == ["§ 2611", "§ 2612"]
    assert all(
        chunk.chapter == "Subchapter I. General Requirements for Leave" for chunk in doc.chunks
    )


def test_chapter_28_text(xml):
    """AC-6: the joined contents hold the eligibility hours and the leave entitlement."""
    text = joined(parse_chapter(xml, CH28))
    assert "1,250 hours of service" in text
    assert "12 workweeks of leave" in text


def test_section_chapeau_and_paragraph_heading_lines(xml):
    """AC-8: § 2611's chapeau is its own line; '(1) Commerce The terms' is spaced, never glued."""
    doc = parse_chapter(xml, CH28)
    lines = all_lines(doc)
    assert "As used in this subchapter:" in lines
    assert any(line.startswith("(1) Commerce The terms") for line in lines)
    assert all("CommerceThe" not in chunk.content for chunk in doc.chunks)


def test_subsection_continuation_starts_its_own_line(xml):
    """AC-8: the continuation of § 206(f) starts its own line."""
    lines = all_lines(parse_chapter(xml, CH8))
    assert any(
        line.startswith(
            "shall be paid wages for such employment in such workweek at a rate not less than"
        )
        for line in lines
    )


def test_missing_chapter_raises_value_error(xml):
    """AC-7: a chapter the file does not have raises ValueError."""
    entry = {"chapter": "99", "category": "Other", "source_url": "https://example.test/ch99"}
    with pytest.raises(ValueError):
        parse_chapter(xml, entry)
