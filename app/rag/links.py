"""Only official links in answers (docs/specs/answer-link-filter.md).

Every link in a reply whose host is not a .gov host is replaced by REMOVED before the user
sees it, so an instruction planted in a retrieved document cannot put its link under an answer.
"""

REMOVED = "(link removed)"


def is_allowed_host(host: str) -> bool:
    raise NotImplementedError


def filter_links(text: str) -> tuple[str, int]:
    raise NotImplementedError


class LinkFilter:
    """filter_links on a stream: feed the pieces in order, then call finish once."""

    removed: int

    def __init__(self) -> None:
        raise NotImplementedError

    def feed(self, text: str) -> str:
        raise NotImplementedError

    def finish(self) -> str:
        raise NotImplementedError
