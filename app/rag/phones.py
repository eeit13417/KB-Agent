"""Only official phone numbers in answers (docs/specs/phone-filter.md).

Every phone number in a reply that is not in ALLOWED_PHONES is replaced by REMOVED_PHONE before
the user sees it, so an instruction planted in a retrieved document cannot give the user its number.
"""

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


def filter_phones(text: str) -> tuple[str, int]:
    """The text with every phone number that is not allowed replaced, and how many were."""
    raise NotImplementedError


class PhoneFilter:
    """filter_phones on a stream: feed the pieces in order, then call finish once."""

    removed: int

    def __init__(self) -> None:
        self.removed = 0

    def feed(self, text: str) -> str:
        raise NotImplementedError

    def finish(self) -> str:
        raise NotImplementedError
