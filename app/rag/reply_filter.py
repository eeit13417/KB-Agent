"""Both filters every reply passes, links first, then phone numbers (docs/specs/phone-filter.md)."""

from dataclasses import dataclass

from app.rag.links import LinkFilter, filter_links
from app.rag.phones import PhoneFilter, filter_phones


@dataclass(frozen=True)
class FilteredReply:
    text: str
    links_removed: int
    phones_removed: int


def filter_reply(text: str) -> FilteredReply:
    text, links_removed = filter_links(text)
    text, phones_removed = filter_phones(text)
    return FilteredReply(text, links_removed, phones_removed)


class ReplyFilter:
    """filter_reply on a stream: feed the pieces in order, then call finish once."""

    def __init__(self) -> None:
        self._links = LinkFilter()
        self._phones = PhoneFilter()

    @property
    def links_removed(self) -> int:
        return self._links.removed

    @property
    def phones_removed(self) -> int:
        return self._phones.removed

    def feed(self, text: str) -> str:
        return self._phones.feed(self._links.feed(text))

    def finish(self) -> str:
        return self._phones.feed(self._links.finish()) + self._phones.finish()
