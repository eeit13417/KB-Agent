"""Both filters every reply passes, links first, then phone numbers (docs/specs/phone-filter.md)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FilteredReply:
    text: str
    links_removed: int
    phones_removed: int


def filter_reply(text: str) -> FilteredReply:
    raise NotImplementedError


class ReplyFilter:
    """filter_reply on a stream: feed the pieces in order, then call finish once."""

    def __init__(self) -> None:
        pass

    @property
    def links_removed(self) -> int:
        raise NotImplementedError

    @property
    def phones_removed(self) -> int:
        raise NotImplementedError

    def feed(self, text: str) -> str:
        raise NotImplementedError

    def finish(self) -> str:
        raise NotImplementedError
