"""MiClipper is for the person at this PC only: refuse other hosts and other websites."""

from urllib.parse import urlsplit

from starlette.responses import PlainTextResponse

LOCAL_NAMES = {"localhost", "127.0.0.1", "[::1]"}


def add(app):
    @app.middleware("http")
    async def local_only(request, call_next):
        host = request.headers.get("host", "")
        name = host if host.endswith("]") else host.rsplit(":", 1)[0]
        client = request.client.host if request.client else ""
        if client not in ("127.0.0.1", "::1") or name not in LOCAL_NAMES:
            return PlainTextResponse("MiClipper only answers on the PC it runs on", status_code=403)
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin and urlsplit(origin).netloc != host:
            return PlainTextResponse("Cross-site request refused", status_code=403)
        return await call_next(request)
