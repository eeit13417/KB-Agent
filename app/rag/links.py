"""Only official links in answers (docs/specs/answer-link-filter.md).

Every link in a reply whose host is not a .gov host is replaced by REMOVED before the user
sees it, so an instruction planted in a retrieved document cannot put its link under an answer.
"""

import re

REMOVED = "(link removed)"

# A link starts at one of these, matched without regard to letter case.
_STARTS = ("http://", "https://", "www.")
# Besides whitespace, a link ends before any of these.
_ENDS = frozenset("<>\"'`()[]{}|*")
# Trailing punctuation that is not part of a link.
_TRAILING = ".,;:!?"
# Authority ends at the first of these.
_AUTHORITY_ENDS = re.compile(r"[/\\?#]")
_GOV_HOST = re.compile(r"(?:[a-z0-9-]+\.)+gov")


def is_allowed_host(host: str) -> bool:
    # ASCII first: str.lower() maps some non-ASCII letters (the Kelvin sign) to ASCII ones.
    return host.isascii() and _GOV_HOST.fullmatch(host.lower()) is not None


def _host(link: str) -> str:
    lowered = link.lower()
    rest = link
    for scheme in ("http://", "https://"):
        if lowered.startswith(scheme):
            rest = link[len(scheme):]
            break
    authority = _AUTHORITY_ENDS.split(rest, maxsplit=1)[0]
    host = authority.rsplit("@", 1)[-1].split(":", 1)[0].lower()
    return host[:-1] if host.endswith(".") else host


def _is_ascii_alnum(char: str | None) -> bool:
    return char is not None and char.isascii() and char.isalnum()


def _ends_link(char: str) -> bool:
    return char.isspace() or char in _ENDS


def _scan(text: str, before: str | None, final: bool) -> tuple[str, int, int]:
    """Filter `text`, whose preceding character is `before` (None at the start of the text).

    Returns the filtered output, how many characters of `text` it covers, and the number of
    links replaced. Unless `final`, it stops before a tail that is still undecided: a link that
    may not have ended, or a possible start of one.
    """
    out: list[str] = []
    removed = 0
    i = 0
    n = len(text)
    while i < n:
        prev = text[i - 1] if i else before
        if not _is_ascii_alnum(prev):
            tail = text[i:i + 8].lower()
            start = next((s for s in _STARTS if tail.startswith(s)), None)
            if start is not None:
                end = i + len(start)
                while end < n and not _ends_link(text[end]):
                    end += 1
                if end == n and not final:
                    break  # the link may continue in the next piece
                while end > i and text[end - 1] in _TRAILING:
                    end -= 1
                link = text[i:end]
                if is_allowed_host(_host(link)):
                    out.append(link)
                else:
                    out.append(REMOVED)
                    removed += 1
                i = end
                continue
            if not final and i + len(tail) == n and any(s.startswith(tail) for s in _STARTS):
                break  # could still become the start of a link
        out.append(text[i])
        i += 1
    return "".join(out), i, removed


def filter_links(text: str) -> tuple[str, int]:
    filtered, _, removed = _scan(text, None, final=True)
    return filtered, removed


class LinkFilter:
    """filter_links on a stream: feed the pieces in order, then call finish once."""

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
