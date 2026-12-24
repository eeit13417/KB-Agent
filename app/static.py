"""Static files for the built frontend."""

from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class FrontendStaticFiles(StaticFiles):
    """Serves the built frontend, telling browsers to revalidate HTML on every visit.

    index.html names the current JS and CSS bundles, so a browser that keeps a stale copy
    keeps running the old frontend after a deploy. `no-cache` still lets it store the page,
    but it must ask the server first; an unchanged page costs a 304. The bundles under
    assets/ have content hashes in their names and keep the default caching.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response
