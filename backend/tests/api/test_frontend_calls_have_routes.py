"""Every API path the frontend calls has a route (ISS-0566).

The frontend's API modules (``services/*.js*`` and the screens' ``api.js``) are scanned for request paths; each must
match a route of the app, segment by segment, where a ``${...}`` part of the frontend path or a ``{...}`` part of the
route matches any segment. A call to a removed or misspelled route fails here instead of answering 404 on a screen.
"""

import re
from pathlib import Path

from backend.main import app

FRONTEND = Path(__file__).resolve().parents[3] / "frontend" / "src"
PREFIX = "/api/v1"
# A request helper called with a literal path: request(`/x/${id}`), get('/x'), fetchJson("/x?y=1")
CALL = re.compile(r"""\b(?:request|get|post|put|patch|delete|fetch\w*)\s*\(\s*[`'"](/[^`'"?#]*)""", re.IGNORECASE)
ANY = "*"


def _segments(path: str) -> list[str]:
    path = re.sub(r"\$\{[^}]*\}", ANY, path).removeprefix(PREFIX).strip("/")
    return [ANY if s.startswith("{") or ANY in s else s for s in path.split("/")]


def _matches(call: list[str], route: list[str]) -> bool:
    return len(call) == len(route) and all(a == b or ANY in (a, b) for a, b in zip(call, route, strict=True))


def _api_modules() -> list[Path]:
    return sorted(
        f
        for f in FRONTEND.rglob("*.js*")
        if ".test." not in f.name and (f.parent.name == "services" or f.name.lower() == "api.js")
    )


def test_every_frontend_call_has_a_route() -> None:
    routes = [_segments(p) for p in app.openapi()["paths"] if p.startswith(PREFIX)]
    modules = _api_modules()
    assert len(modules) > 10  # the scan found the API modules
    missing = sorted(
        f"{f.relative_to(FRONTEND)}: {m.group(1)}"
        for f in modules
        for m in CALL.finditer(f.read_text(encoding="utf-8"))
        if not any(_matches(_segments(m.group(1)), r) for r in routes)
    )
    assert not missing, "frontend calls without a backend route:\n" + "\n".join(missing)
