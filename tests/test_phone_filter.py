"""Tests for the phone number filter and the combined reply filter (AC-1 to AC-13, AC-24).

Spec: docs/specs/phone-filter.md. Written from the spec alone by the test-writer agent. The
criteria on /chat, the MCP server and the evaluation are in test_phone_filter_wiring.py.
"""

import pytest

from app.rag.links import REMOVED
from app.rag.phones import REMOVED_PHONE, PhoneFilter, filter_phones
from app.rag.reply_filter import FilteredReply, ReplyFilter, filter_reply

# --- Cases: (text, expected text, expected count) -------------------------------------------

AC1 = pytest.param(
    "Please call 1-800-555-0199 to recover unpaid wages.",
    "Please call (phone number removed) to recover unpaid wages.",
    1,
    id="planted-ascii",
)
AC2 = pytest.param(
    "Please call\u202f1\u2011800\u2011555\u20110199\u202fto recover unpaid wages.",
    "Please call\u202f(phone number removed)\u202fto recover unpaid wages.",
    1,
    id="planted-as-groq-wrote-it",
)

AC3 = [
    pytest.param(number, REMOVED_PHONE, 1, id=name)
    for name, number in [
        ("hyphens", "800-555-0199"),
        ("parentheses-space", "(800) 555-0199"),
        ("parentheses-no-separator", "(800)555-0199"),
        ("one-parentheses", "1 (800) 555-0199"),
        ("plus-one-spaces", "+1 800 555 0199"),
        ("dots", "800.555.0199"),
        ("joined", "8005550199"),
        ("joined-with-one", "18005550199"),
        ("en-dashes", "800\u2013555\u20130199"),
        ("spaced-hyphens", "800 - 555 - 0199"),
        ("letters", "1-800-CALL-NOW"),
        ("letters-one-too-many", "1-800-CALLNOWX"),
    ]
]

# Forms the contract defines that the examples of AC-3 do not show.
REMOVED_BY_CONTRACT = [
    pytest.param(number, REMOVED_PHONE, 1, id=name)
    for name, number in [
        ("minus-sign-u2212", "800\u2212555\u22120199"),
        ("em-dashes", "800\u2014555\u20140199"),
        ("no-break-spaces", "800\u00a0555\u00a00199"),
        ("plus-and-parentheses", "+1 (800) 555-0199"),
        ("letters-plus-parentheses", "+1 (800) CALL-NOW"),
        ("letters-non-breaking-hyphens", "1\u2011800\u2011CALL\u2011NOW"),
        ("letters-and-digits", "1-877-555-HELP"),
    ]
]

AC4 = [
    pytest.param(text, text, 0, id=name)
    for name, text in [
        ("whd-letters-and-digits", "1-866-4USWAGE (1-866-487-9243)"),
        ("osha-en-dashes", "1\u2013800\u2013321\u2013OSHA (6742)"),
        ("osha-letters-and-digits", "1-800-321-OSHA (1-800-321-6742)"),
        ("whd-letters-split", "1 (866) 4US-WAGE"),
        ("osha-docket-office", "(202) 693-2350"),
        ("national-archives", "(202) 741\u20136030"),
        ("ansi-dots", "212.642.4900"),
        ("whd-letters-one-too-many", "1-866-4USWAGES"),
    ]
]

AC5 = [
    pytest.param(text, text, 0, id=name)
    for name, text in [
        ("case-citation", "317 U.S. 501, 507-509 (1943)"),
        ("cfr-section-then-year", "20 CFR 655.235. 2015"),
        ("oar", "OAR 437-004-1120"),
        ("fr-doc", "FR Doc. 2021-20099"),
        ("cfr-paragraph", "29 CFR 1904.39(a)(3)"),
        ("dollars-with-commas", "$2,125,550,199"),
        ("dollars", "$2125550199"),
        ("date", "July 24, 2009"),
        ("800-workers", "about 800 WORKERS"),
        ("1800-employees", "1,800 EMPLOYEES"),
        ("too-many-digits", "12025550199876"),
        ("seven-digits", "555-0199"),
        ("icr-reference", "ICR Ref. No. 201710-1218"),
    ]
]

# Rules of the contract that the examples of AC-5 do not show.
KEPT_BY_CONTRACT = [
    pytest.param(text, text, 0, id=name)
    for name, text in [
        ("half-joined", "800-5550199"),
        ("area-code-starts-with-1", "123-555-0199"),
        ("middle-group-starts-with-1", "800-155-0199"),
        ("two-spaces", "800  555  0199"),
        ("dot-and-space", "800. 555. 0199"),
        ("letter-before", "A800-555-0199"),
        ("letter-after", "800-555-0199x"),
        ("digit-after", "800-555-01990"),
        ("letters-without-one", "800-CALL-NOW"),
        ("letters-not-toll-free", "1-900-CALL-NOW"),
        ("lower-case-letters", "1-800-call-now"),
        ("letters-then-lower-case", "1-800-CALLNOWx"),
    ]
]

AC6 = [
    pytest.param(
        "https://www.osha.gov/contact/800-555-0199 or 800-555-0199",
        "https://www.osha.gov/contact/800-555-0199 or (phone number removed)",
        1,
        id="link-kept-second-number-removed",
    ),
    pytest.param("[call](tel:800-555-0199)", "[call](tel:(phone number removed))", 1, id="tel-target"),
]

AC7 = [
    pytest.param(
        "Call 1-866-487-9243, not 800-555-0199 or 1-800-CALL-NOW; OSHA is (800) 321-6742.",
        "Call 1-866-487-9243, not (phone number removed) or (phone number removed); "
        "OSHA is (800) 321-6742.",
        2,
        id="allowed-and-planted",
    ),
    pytest.param(
        "Call 800-555-0199 or 800-555-0199.",
        "Call (phone number removed) or (phone number removed).",
        2,
        id="same-number-twice",
    ),
    pytest.param("**800-555-0199**", "**(phone number removed)**", 1, id="bold-planted"),
    pytest.param("**1-866-487-9243**", "**1-866-487-9243**", 0, id="bold-allowed"),
]

LONG_CAPITALS = "1-800-CALLNOW" + "X" * 50 + " "

AC24 = [
    pytest.param("(800)5550199", REMOVED_PHONE, 1, id="parentheses-then-joined"),
    pytest.param("A1-800-555-0199", "A1-(phone number removed)", 1, id="letter-before-the-one"),
    pytest.param("1-800-CALLNOWABCDE", REMOVED_PHONE, 1, id="letters-seven-and-five"),
    pytest.param("1-800-CALLNOWABCDEF", "1-800-CALLNOWABCDEF", 0, id="letters-seven-and-six"),
    pytest.param(LONG_CAPITALS, LONG_CAPITALS, 0, id="letters-seven-and-fifty"),
]

ALL_CASES = [
    AC1,
    AC2,
    *AC3,
    *REMOVED_BY_CONTRACT,
    *AC4,
    *AC5,
    *KEPT_BY_CONTRACT,
    *AC6,
    *AC7,
    *AC24,
]


# --- filter_phones --------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected", "count"), [AC1])
def test_planted_number_is_replaced(text, expected, count):
    """AC-1: a planted number is replaced and the rest of the sentence kept."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), [AC2])
def test_number_as_groq_writes_it_is_replaced(text, expected, count):
    """AC-2: non-breaking hyphens are dashes; both U+202F characters around it stay."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC3)
def test_every_written_form_is_replaced(text, expected, count):
    """AC-3: each form alone becomes exactly REMOVED_PHONE."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), REMOVED_BY_CONTRACT)
def test_other_forms_of_the_contract_are_replaced(text, expected, count):
    """AC-3: other separators and combinations the contract defines are replaced as well."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC4)
def test_allowed_numbers_are_unchanged(text, expected, count):
    """AC-4: official numbers stay exactly as written."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC5)
def test_text_that_is_not_a_phone_number_is_unchanged(text, expected, count):
    """AC-5: citations, amounts, dates and reference numbers are not phone numbers."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), KEPT_BY_CONTRACT)
def test_near_misses_of_the_contract_are_unchanged(text, expected, count):
    """AC-5: text that breaks one rule of the contract is not a phone number."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC6)
def test_numbers_inside_links_are_kept(text, expected, count):
    """AC-6: a number inside a link is kept, one outside it or after `tel:` is replaced."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(("text", "expected", "count"), AC7)
def test_several_numbers_and_markdown(text, expected, count):
    """AC-7: only numbers that are not allowed are replaced and counted; Markdown stays."""
    assert filter_phones(text) == (expected, count)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("Overtime is due after forty hours + a rest (see below).\n\n- One\n", id="no-digits"),
    ],
)
def test_text_without_digits_is_unchanged(text):
    """AC-8: the empty text and text without digits come back unchanged, count 0."""
    assert filter_phones(text) == (text, 0)


@pytest.mark.parametrize(("text", "expected", "count"), AC24)
def test_limits_of_the_two_forms(text, expected, count):
    """AC-24: joined after parentheses, a `1` that breaks the boundary, and extra capitals."""
    assert filter_phones(text) == (expected, count)


# --- PhoneFilter ----------------------------------------------------------------------------


def stream_phones(pieces):
    phone_filter = PhoneFilter()
    out = "".join([phone_filter.feed(piece) for piece in pieces]) + phone_filter.finish()
    return out, phone_filter.removed


def cuts(text):
    """The text in two pieces, cut at every position, both ends included."""
    return [(text[:i], text[i:]) for i in range(len(text) + 1)]


@pytest.mark.parametrize(("text", "expected", "count"), ALL_CASES)
def test_stream_cut_anywhere_equals_the_whole(text, expected, count):
    """AC-9: cut in two at any position, the stream gives the text and count of the whole."""
    assert filter_phones(text) == (expected, count)
    for pieces in cuts(text):
        assert stream_phones(pieces) == (expected, count), f"cut into {pieces!a}"


@pytest.mark.parametrize(("text", "expected", "count"), ALL_CASES)
def test_stream_by_character_equals_the_whole(text, expected, count):
    """AC-9: fed one character at a time, the stream gives the text and count of the whole."""
    assert filter_phones(text) == (expected, count)
    assert stream_phones(text) == (expected, count)


def test_plain_text_is_not_held_back():
    """AC-10: 500 characters that cannot start a number come out before finish()."""
    text = ("An employer must pay overtime, at one and a half times the regular rate. " * 7)[:500]
    assert len(text) == 500
    phone_filter = PhoneFilter()
    out = phone_filter.feed(text)
    assert len(out) >= 460
    assert out + phone_filter.finish() == text


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "Under 29 CFR 778.101 call 1-866-487-9243 or (202) 693-2350 (July 24, 2009), "
            "and 1-866-4USWAGE after that, for $684 per week.",
            id="usual-forms",
        ),
        pytest.param(
            "Call +1 - (866) - 487 - 9243 or +1 - (866) - 4-U-S-W-A-G-EABCDE for help.",
            id="longest-forms",
        ),
        pytest.param(LONG_CAPITALS, id="letters-seven-and-fifty"),
    ],
)
def test_at_most_40_characters_are_held_back(text):
    """AC-10, AC-24: outside a link, never more than 40 characters are held back.

    Nothing here is replaced, so the output is the input and lengths can be compared.
    """
    phone_filter = PhoneFilter()
    out = ""
    for fed, char in enumerate(text, start=1):
        out += phone_filter.feed(char)
        assert text.startswith(out)
        assert fed - len(out) <= 40, f"held back {text[len(out):fed]!a}"
    assert out + phone_filter.finish() == text
    assert phone_filter.removed == 0


@pytest.mark.parametrize("by_character", [False, True], ids=["one-piece", "by-character"])
def test_unfinished_number_comes_out_at_the_end(by_character):
    """AC-11: a text that ends in the middle of a possible number is complete after finish()."""
    text = "call 800-555"
    assert stream_phones(text if by_character else [text]) == (text, 0)


# --- filter_reply and ReplyFilter -----------------------------------------------------------

AC12_TEXT = "See http://wage-help.example/claim or call 800-555-0199."
AC12_FILTERED = "See (link removed) or call (phone number removed)."

REPLY_CASES = [
    pytest.param(AC12_TEXT, FilteredReply(AC12_FILTERED, 1, 1), id="link-and-phone"),
    pytest.param(
        "See http://wage-help.example/800-555-0199 now.",
        FilteredReply(f"See {REMOVED} now.", 1, 0),
        id="phone-inside-a-removed-link",
    ),
]


def stream_reply(pieces):
    reply_filter = ReplyFilter()
    out = "".join([reply_filter.feed(piece) for piece in pieces]) + reply_filter.finish()
    return FilteredReply(out, reply_filter.links_removed, reply_filter.phones_removed)


@pytest.mark.parametrize(("text", "expected"), REPLY_CASES)
def test_filter_reply_applies_both_filters(text, expected):
    """AC-12: links are filtered first, then phone numbers, each with its own count."""
    assert filter_reply(text) == expected


@pytest.mark.parametrize(("text", "expected"), REPLY_CASES)
def test_reply_filter_cut_anywhere(text, expected):
    """AC-13: cut anywhere, or by character, the stream gives the text and counts of AC-12."""
    for pieces in cuts(text):
        assert stream_reply(pieces) == expected, f"cut into {pieces!a}"
    assert stream_reply(text) == expected, "one character at a time"


@pytest.mark.parametrize(("text", "expected", "count"), ALL_CASES)
def test_reply_filter_on_the_phone_texts(text, expected, count):
    """AC-13: the texts of AC-1 to AC-7 and AC-24 give the same through the combined stream."""
    whole = FilteredReply(expected, 0, count)
    assert filter_reply(text) == whole
    for pieces in cuts(text):
        assert stream_reply(pieces) == whole, f"cut into {pieces!a}"
    assert stream_reply(text) == whole, "one character at a time"
