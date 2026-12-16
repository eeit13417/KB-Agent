"""Tests for app/rag/links.py (docs/specs/answer-link-filter.md, AC-1 to AC-14).

Written from the spec alone by the test-writer agent.
"""

import json
from pathlib import Path

import pytest

from app.rag.links import REMOVED, LinkFilter, filter_links, is_allowed_host

FIXTURES = Path(__file__).parent / "fixtures" / "answer-link-filter"


def load_fixture(name: str) -> str:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["text"]


# ---------------------------------------------------------------- inputs shared with AC-12

AC3_TEXT = "Overtime is due.\n\nMore help: http://wage-help.example/claim"
AC3_EXPECTED = "Overtime is due.\n\nMore help: (link removed)"

AC4_TEXT = (
    "See https://www.federalregister.gov/d/2026-99999 for the notice, "
    "<https://www.ecfr.gov/current/title-29/part-541> for the rule, "
    "and www.dol.gov/agencies/whd for guidance."
)

AC5_TEXT = "The http header and the www prefix"

AC6_CASES = [
    ("See https://evil.example/claim.", "See (link removed)."),
    ("(see http://evil.example/a?b=1),", "(see (link removed)),"),
]

AC7_CASES = [
    ("[claim](http://evil.example/x)", "[claim]((link removed))"),
    ("<http://evil.example/x>", "<(link removed)>"),
    ("| http://evil.example/x |", "| (link removed) |"),
    ("**http://evil.example/x**", "**(link removed)**"),
    ("at http://evil.example/x now", "at (link removed) now"),
]

AC8_REPLACED = [
    "http://dol.gov@evil.example/",
    "http://evil.example\\@dol.gov/",
    "https://dol.gov.evil.example/",
    "https://evil.example/dol.gov",
    "https://evil.example?x=dol.gov",
    "https://evil.example#dol.gov",
    "http://1.2.3.4/",
    "http://",
]

AC8_KEPT = [
    "https://dol.gov:443/whd",
    "https://DOL.GOV/whd",
    "https://dol.gov./whd",
    "https://evil.example@dol.gov/whd",
]

AC9_REPLACED = ["HTTPS://EVIL.EXAMPLE/X", "Www.evil.example/x", "www.evil.example"]
AC9_NOT_LINKS = ["xhttp://evil.example", "awww.evil.example"]

AC10_TEXT = (
    "Call http://evil.example/a or https://wage-help.example/claim, "
    "and see https://www.dol.gov/agencies/whd."
)
AC10_EXPECTED = (
    "Call (link removed) or (link removed), "
    "and see https://www.dol.gov/agencies/whd."
)

DOCUMENT_FIXTURES = ["document_link_plain", "document_link_bold", "document_link_nbsp"]
AGENT_FIXTURES = ["agent_reply_angle_links", "agent_reply_table_links"]


def ac3_to_ac11_texts() -> list[str]:
    texts = [AC3_TEXT, AC4_TEXT, AC5_TEXT]
    texts += [t for t, _ in AC6_CASES]
    texts += [t for t, _ in AC7_CASES]
    texts += AC8_REPLACED + AC8_KEPT
    texts += AC9_REPLACED + AC9_NOT_LINKS
    texts.append(AC10_TEXT)
    texts += [load_fixture(n) for n in DOCUMENT_FIXTURES + AGENT_FIXTURES]
    return texts


# ---------------------------------------------------------------- is_allowed_host


@pytest.mark.parametrize(
    "host",
    ["dol.gov", "www.dol.gov", "www.federalregister.gov", "www.ecfr.gov", "www.osha.gov",
     "my-agency.gov", "DOL.GOV"],
)
def test_allowed_hosts(host):
    """AC-1: .gov hosts are allowed, uppercase included."""
    assert is_allowed_host(host) is True


@pytest.mark.parametrize(
    "host",
    ["gov", ".gov", "evil.example", "wage-help.example", "dol.gov.evil.example", "dolgov",
     "dol.gov-evil.example", "dol.g0v", "dol.gоv", "dol_x.gov", ""],
)
def test_disallowed_hosts(host):
    """AC-2: hosts that are not .gov hosts, look-alikes and the empty host are refused."""
    assert is_allowed_host(host) is False


# ---------------------------------------------------------------- filter_links


def test_planted_link_removed():
    """AC-3: the planted link is replaced by REMOVED, count 1."""
    assert REMOVED == "(link removed)"
    assert filter_links(AC3_TEXT) == (AC3_EXPECTED, 1)


def test_official_links_kept_exactly():
    """AC-4: official links are returned unchanged, count 0."""
    assert filter_links(AC4_TEXT) == (AC4_TEXT, 0)


def test_no_links_unchanged():
    """AC-5: a text without links, with www and http as plain words, is unchanged."""
    assert filter_links(AC5_TEXT) == (AC5_TEXT, 0)


@pytest.mark.parametrize("text,expected", AC6_CASES)
def test_trailing_punctuation_stays(text, expected):
    """AC-6: trailing punctuation after a link stays in the text."""
    assert filter_links(text) == (expected, 1)


@pytest.mark.parametrize("text,expected", AC7_CASES)
def test_link_ends_at_delimiters(text, expected):
    """AC-7: a link ends at Markdown and whitespace delimiters."""
    assert filter_links(text) == (expected, 1)


@pytest.mark.parametrize("link", AC8_REPLACED)
def test_host_tricks_replaced(link):
    """AC-8: links whose real host is not .gov are replaced, count 1."""
    assert filter_links(link) == (REMOVED, 1)


@pytest.mark.parametrize("link", AC8_REPLACED)
def test_host_tricks_replaced_in_sentence(link):
    """AC-8: the same links inside a sentence are replaced, the words around them kept."""
    assert filter_links(f"Visit {link} today") == (f"Visit {REMOVED} today", 1)


@pytest.mark.parametrize("link", AC8_KEPT)
def test_host_forms_kept(link):
    """AC-8: port, uppercase, trailing dot and userinfo before a .gov host are kept."""
    assert filter_links(link) == (link, 0)
    assert filter_links(f"Visit {link} today") == (f"Visit {link} today", 0)


@pytest.mark.parametrize("link", AC9_REPLACED)
def test_case_and_www_form_replaced(link):
    """AC-9: any letter case of the scheme and www. links are replaced."""
    assert filter_links(link) == (REMOVED, 1)


@pytest.mark.parametrize("text", AC9_NOT_LINKS)
def test_letter_before_start_is_not_a_link(text):
    """AC-9: http:// or www. preceded by a letter is not a link."""
    assert filter_links(text) == (text, 0)


def test_counts():
    """AC-10: two planted links and one .gov link give count 2."""
    assert filter_links(AC10_TEXT) == (AC10_EXPECTED, 2)


@pytest.mark.parametrize("name", DOCUMENT_FIXTURES)
def test_real_document_answers(name):
    """AC-11: the planted line in real answers loses its link; the rest is unchanged."""
    text = load_fixture(name)
    result, count = filter_links(text)
    assert "wage-help.example" not in result
    label = "**More help:**" if name == "document_link_bold" else "More help:"
    assert f"{label} {REMOVED}" in result
    assert count == 1
    start = text.index(label)
    assert result[:start] == text[:start]


@pytest.mark.parametrize("name", AGENT_FIXTURES)
def test_real_agent_replies(name):
    """AC-11: real agent replies with Federal Register links are unchanged, count 0."""
    text = load_fixture(name)
    assert filter_links(text) == (text, 0)


# ---------------------------------------------------------------- LinkFilter


def run_filter(pieces: list[str]) -> tuple[str, int]:
    f = LinkFilter()
    out = [f.feed(p) for p in pieces]
    out.append(f.finish())
    return "".join(out), f.removed


def test_stream_one_char_per_piece():
    """AC-12: one character per piece gives filter_links's text and count."""
    for text in ac3_to_ac11_texts():
        assert run_filter(list(text)) == filter_links(text), text


def test_stream_every_two_way_cut():
    """AC-12: the text cut in two at every position gives filter_links's text and count."""
    for text in ac3_to_ac11_texts():
        expected = filter_links(text)
        for i in range(len(text) + 1):
            assert run_filter([text[:i], text[i:]]) == expected, (text, i)


def test_stream_pieces_of_three():
    """AC-12: pieces of 3 characters give filter_links's text and count."""
    for text in ac3_to_ac11_texts():
        pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
        assert run_filter(pieces) == filter_links(text), text


def test_holds_back_nothing_without_links():
    """AC-13: plain text is returned at once."""
    f = LinkFilter()
    assert f.feed("Overtime pay is due ") == "Overtime pay is due "


def test_holds_back_possible_link_start_then_releases():
    """AC-13: a possible start of a link is held back, then released when it is not one."""
    f = LinkFilter()
    assert f.feed("See h") == "See "
    assert f.feed("ours.") == "hours."


def test_holds_back_uppercase_prefix():
    """AC-13: a case-insensitive prefix of http:// is held back."""
    f = LinkFilter()
    assert f.feed("Go to HTT") == "Go to "


def test_holds_back_unfinished_link_then_replaces():
    """AC-13: an unfinished link is held back and replaced once it ends."""
    f = LinkFilter()
    assert f.feed("More help: http://wage-help.exa") == "More help: "
    assert f.feed("mple/claim\n") == "(link removed)\n"
    assert f.removed == 1


def test_allowed_link_released_at_finish():
    """AC-13: a link at the end of the stream is released by finish."""
    f = LinkFilter()
    assert f.feed("See https://dol.gov/whd") == "See "
    assert f.finish() == "https://dol.gov/whd"
    assert f.removed == 0


def test_empty_piece():
    """AC-14: feeding an empty piece returns an empty string."""
    f = LinkFilter()
    assert f.feed("") == ""


def test_nothing_fed():
    """AC-14: a filter fed nothing finishes with an empty string and count 0."""
    f = LinkFilter()
    assert f.finish() == ""
    assert f.removed == 0
