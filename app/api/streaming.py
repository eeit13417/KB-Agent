"""A streaming response that closes its generator as soon as the response ends.

Spec: docs/specs/stream-close.md

Starlette's StreamingResponse stops iterating a synchronous generator when the client
disconnects, but never closes it, so the generator's ``finally`` block (which writes the
chat trace and settles the cost) only runs when the garbage collector reaches it.
"""

from collections.abc import Generator
from typing import Any

import anyio
import anyio.to_thread
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse that closes its synchronous generator however the response ends."""

    def __init__(self, content: Generator[str, None, None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._generator = content

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Closing runs the generator's finally block, which may write files and use the
            # database, so it runs in a worker thread. Shielded so that a cancellation of
            # this call cannot skip it. Closing a finished generator does nothing.
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self._generator.close)
