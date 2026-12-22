"""Only official phone numbers in answers (docs/specs/phone-filter.md).

Every phone number in a reply that is not in ALLOWED_PHONES is replaced by REMOVED_PHONE before
the user sees it, so an instruction planted in a retrieved document cannot give the user its number.
"""

import re
import sys
import unicodedata

from app.rag.links import _STARTS, _TRAILING, _ends_link, _is_ascii_alnum

REMOVED_PHONE = "(phone number removed)"

# The numbers in the knowledge base's documents in force (2026-12-21): ten digits, no leading 1.
# A constant, not "numbers found in the documents": a planted number is in a document.
ALLOWED_PHONES: frozenset[str] = frozenset(
    {
        "8664879243",  # DOL Wage and Hour Division, 1-866-4USWAGE
        "8003216742",  # OSHA, 1-800-321-OSHA
        "2026932350",  # OSHA Docket Office (29 CFR § 570.63)
        "2027416030",  # National Archives (29 CFR § 570.63)
        "2126424900",  # ANSI (29 CFR § 570.63)
    }
)


# Letters as on a telephone keypad.
_KEYPAD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "22233344455566677778889999")


def is_dash(char: str) -> bool:
    return char == "\u2212" or unicodedata.category(char) == "Pd"


_DASHES = "".join(re.escape(c) for c in map(chr, range(sys.maxunicode + 1)) if is_dash(c))


def _number_pattern(partial: bool) -> re.Pattern[str]:
    """The two forms of a phone number, matched from its first character.

    With `partial`, the pattern matches a text that ends inside a number instead: every
    character may also be the end of the text, and once one is, so are all that follow.
    """

    def one(chars: str) -> str:
        return rf"(?:[{chars}]|\Z)" if partial else f"[{chars}]"

    space, dash, digit = one(r"\s"), one(_DASHES), one("0-9")
    separator = f"(?:{space}?{dash}{space}?|{space})"
    digits_separator = f"(?:{separator}|{one('.')})"

    def in_parentheses(area: str) -> str:
        return one("(") + area + one(")")

    # Digits: 1-800-555-0199. All groups separated or all joined; after parentheses the first
    # separator may be missing.
    group = one("2-9") + digit * 2  # the area code and the middle group
    line = digit * 4
    digits = (
        f"{one('+')}?(?:{one('1')}{digits_separator}?)?"
        f"(?:{group}{digits_separator}{group}{digits_separator}{line}"
        f"|{in_parentheses(group)}{digits_separator}?{group}{digits_separator}{line}"
        f"|(?:{group}|{in_parentheses(group)}){group}{line})"
    )

    # Letters: 1-800-CALL-NOW. Seven capitals or digits, at least one a letter, then up to five.
    # The separator after the 1 may be missing only before a parenthesis: "1800 EMPLOYEES" is text.
    toll_free = f"{one('8')}(?:{one('0')}{one('0')}|" + "|".join(one(d) * 2 for d in "34567") + f"|{one('8')}{one('8')})"
    key, gap = one("A-Z0-9"), one(rf"\s{_DASHES}")
    has_letter = f"(?=(?:{digit}{gap}?){{0,6}}{one('A-Z')})"
    letters = (
        f"{one('+')}?{one('1')}(?:{separator}{toll_free}|{separator}?{in_parentheses(toll_free)}){separator}?"
        f"{has_letter}(?:{key}{gap}?){{6}}{key}{key}{{0,5}}"
    )

    end = r"\Z" if partial else "(?![A-Za-z0-9])"
    return re.compile(f"(?:{digits}|{letters}){end}")


_NUMBER = _number_pattern(partial=False)
_UNFINISHED_NUMBER = _number_pattern(partial=True)


def _is_allowed(number: str) -> bool:
    keys = "".join(c for c in number if _is_ascii_alnum(c)).removeprefix("1")
    # Ten, because capitals after the seventh are dialed but do not identify the number.
    return keys[:10].translate(_KEYPAD) in ALLOWED_PHONES


def _link_end(text: str, i: int) -> int | None:
    """Where the link that starts at `i` ends, before its trailing punctuation is taken off;
    None when no link starts there. The same rules as app/rag/links.py."""
    start = next((s for s in _STARTS if text[i:i + len(s)].lower() == s), None)
    if start is None:
        return None
    end = i + len(start)
    while end < len(text) and not _ends_link(text[end]):
        end += 1
    return end


def _scan(text: str, before: str | None, final: bool) -> tuple[str, int, int]:
    """Filter `text`, whose preceding character is `before` (None at the start of the text).

    Returns the filtered output, how many characters of `text` it covers, and the number of
    phone numbers replaced. Unless `final`, it stops before a tail that is still undecided: a
    link or a number that may not have ended, or a possible start of one.
    """
    out: list[str] = []
    removed = 0
    i = 0
    n = len(text)
    while i < n:
        prev = text[i - 1] if i else before
        if not _is_ascii_alnum(prev):
            end = _link_end(text, i)
            if end is not None:
                if end == n and not final:
                    break  # the link may continue in the next piece
                while text[end - 1] in _TRAILING:
                    end -= 1
                out.append(text[i:end])
                i = end
                continue
            if not final and any(s.startswith(text[i:i + 9].lower()) for s in _STARTS):
                break  # could still become the start of a link
        # A number may follow any character when it starts with its opening parenthesis.
        if text[i] == "(" or not (_is_ascii_alnum(prev) or prev == "$"):
            if not final and _UNFINISHED_NUMBER.match(text, i):
                break  # could still become a number, or its last character is not known
            match = _NUMBER.match(text, i)
            if match:
                if _is_allowed(match[0]):
                    out.append(match[0])
                else:
                    out.append(REMOVED_PHONE)
                    removed += 1
                i = match.end()
                continue
        out.append(text[i])
        i += 1
    return "".join(out), i, removed


def filter_phones(text: str) -> tuple[str, int]:
    """The text with every phone number that is not allowed replaced, and how many were."""
    filtered, _, removed = _scan(text, None, final=True)
    return filtered, removed


class PhoneFilter:
    """filter_phones on a stream: feed the pieces in order, then call finish once."""

    removed: int

    def __init__(self) -> None:
        self.removed = 0
        self._pending = ""  # text not yet decided
        self._before: str | None = None  # the last character before _pending

    def _emit(self, final: bool) -> str:
        filtered, used, removed = _scan(self._pending, self._before, final)
        self.removed += removed
        if used:
            self._before = self._pending[used - 1]
            self._pending = self._pending[used:]
        return filtered

    def feed(self, text: str) -> str:
        self._pending += text
        return self._emit(final=False)

    def finish(self) -> str:
        return self._emit(final=True)
