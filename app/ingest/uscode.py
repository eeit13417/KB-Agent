"""Current sections of a U.S. Code chapter, from the Law Revision Counsel's USLM XML.

Spec: docs/specs/uscode.md
"""

from app.config import settings
from app.ingest.chunker import SourceDocument


def parse_chapter(xml: bytes, entry: dict, max_chars: int = settings.chunk_size) -> SourceDocument:
    raise NotImplementedError
