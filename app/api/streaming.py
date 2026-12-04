"""A streaming response that closes its generator as soon as the response ends.

Spec: docs/specs/stream-close.md
"""

from fastapi.responses import StreamingResponse


class ClosingStreamingResponse(StreamingResponse):
    """Stub: streams exactly like StreamingResponse and never closes the generator."""
