"""The metrics and traffic-split module copied into every model server image as ``server_metrics.py``.

A model server (``SERVER_PY`` and ``GRAPH_SERVER_PY`` in ``serving.py``) calls ``server_metrics.install(app)``. That adds:

- counters since the process started: prediction requests, errors (status 500 and above), a latency histogram with
  fixed bounds (``LATENCY_BUCKETS_MS``) and predicted-class counts (graph classifiers call ``METRICS.count_classes``);
  a server adds sections with ``METRICS.add_section`` (graph servers: input statistics, ``runtime/input_stats.py``);
- ``GET /metrics`` returning them as cumulative totals with an ``instance`` id, so the platform's collector
  (``core/features/monitoring/collector.py``) can take differences and notice a restart;
- the rollout traffic split: ``PUT /_routing {"candidate_url", "percent"}`` (header ``X-Routing-Token`` must equal the
  container's ``ROUTING_TOKEN``) makes this server forward that share of prediction requests to the candidate model's
  container. Forwarded requests are counted by the candidate; this server counts how many it forwarded and how many
  forwards could not reach the candidate (``forward_errors``; such a request is then answered locally, so clients keep
  being served, and the collector books it as a candidate error).

The platform keeps no state in the container: a restarted server forgets its counters (the collector notices the new
``instance``) and its routing (the rollout controller pushes it again on its next tick).
"""

from __future__ import annotations

LATENCY_BUCKETS_MS: tuple[float, ...] = (5, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000)
PREDICTION_ROUTES: tuple[str, ...] = ("/predict", "/generate", "/fill-mask")
METRICS_PATH = "/metrics"
ROUTING_PATH = "/_routing"
ROUTING_TOKEN_HEADER = "X-Routing-Token"
SERVER_ERROR_STATUS = 500

_TEMPLATE = r'''
"""Request metrics and the rollout traffic split of a Modelwright model server (written by the platform)."""
import bisect, hmac, os, threading, time, urllib.error, urllib.request, uuid

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

BUCKETS_MS = __BUCKETS__
PREDICTION_ROUTES = __ROUTES__
SERVER_ERROR = __SERVER_ERROR__
FORWARD_TIMEOUT = float(os.environ.get("FORWARD_TIMEOUT_SECONDS", "60"))
ROUTING_TOKEN = os.environ.get("ROUTING_TOKEN", "")
FORWARD_HEADERS = ("content-type", "x-api-key", "authorization")


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.instance = uuid.uuid4().hex
        self.started_at = time.time()
        self.requests = 0
        self.errors = 0
        self.hist = [0] * (len(BUCKETS_MS) + 1)
        self.classes = {}
        self.forwarded = 0
        self.forward_errors = 0
        self.sections = []  # callables adding to the snapshot, e.g. the server's input statistics

    def add_section(self, snapshot):
        self.sections.append(snapshot)

    def observe(self, ms, status):
        with self.lock:
            self.requests += 1
            self.errors += status >= SERVER_ERROR
            self.hist[bisect.bisect_left(BUCKETS_MS, ms)] += 1

    def count_classes(self, labels):
        with self.lock:
            for label in labels:
                self.classes[str(label)] = self.classes.get(str(label), 0) + 1

    def forward_done(self, failed):
        with self.lock:
            self.forwarded += 1
            self.forward_errors += bool(failed)

    def snapshot(self):
        with self.lock:
            out = {"instance": self.instance, "started_at": self.started_at, "requests": self.requests,
                   "errors": self.errors, "latency_buckets_ms": list(BUCKETS_MS), "latency_hist": list(self.hist),
                   "class_counts": dict(self.classes), "forwarded": self.forwarded,
                   "forward_errors": self.forward_errors}
        for section in self.sections:
            out.update(section())
        return out


class Routing:
    """Smooth split: of every 100 prediction requests, exactly ``percent`` go to the candidate, spread evenly."""

    def __init__(self):
        self.lock = threading.Lock()
        self.candidate_url = None
        self.percent = 0
        self.seen = 0

    def set(self, url, percent):
        with self.lock:
            if (url, percent) != (self.candidate_url, self.percent):  # the platform re-sends the split every minute
                self.candidate_url, self.percent, self.seen = url, percent, 0

    def pick(self):
        with self.lock:
            if not self.candidate_url or self.percent <= 0:
                return None
            n = self.seen
            self.seen += 1
            return self.candidate_url if (n + 1) * self.percent // 100 > n * self.percent // 100 else None

    def state(self):
        with self.lock:
            return {"candidate_url": self.candidate_url, "percent": self.percent}


METRICS = Metrics()
ROUTING = Routing()


def _forward(url, body, headers):
    request = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=FORWARD_TIMEOUT) as r:
            return r.status, r.read(), r.headers.get("content-type")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("content-type")


def _routing_allowed(request):
    if not ROUTING_TOKEN:
        return JSONResponse({"detail": "Traffic routing is off: the container has no ROUTING_TOKEN"}, status_code=404)
    given = request.headers.get("x-routing-token", "")
    if not hmac.compare_digest(given.encode(), ROUTING_TOKEN.encode()):
        return JSONResponse({"detail": "Missing or wrong routing token"}, status_code=403)
    return None


def install(app):
    @app.middleware("http")
    async def measure(request: Request, call_next):
        path = request.url.path
        if request.method != "POST" or path not in PREDICTION_ROUTES:
            return await call_next(request)
        target = ROUTING.pick()
        if target:
            body = await request.body()
            headers = {k: v for k, v in request.headers.items() if k.lower() in FORWARD_HEADERS}
            try:
                status, content, ctype = await run_in_threadpool(_forward, target + path, body, headers)
                METRICS.forward_done(False)  # the candidate counted the request, errors included
                return Response(content, status_code=status, media_type=ctype)
            except OSError:
                METRICS.forward_done(True)  # the candidate is unreachable: serve this request here
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            METRICS.observe((time.perf_counter() - started) * 1000, SERVER_ERROR)
            raise
        METRICS.observe((time.perf_counter() - started) * 1000, response.status_code)
        return response

    @app.get("__METRICS_PATH__")
    def metrics():
        return METRICS.snapshot()

    @app.get("__ROUTING_PATH__")
    def get_routing(request: Request):
        return _routing_allowed(request) or ROUTING.state()

    @app.put("__ROUTING_PATH__")
    async def set_routing(request: Request):
        refused = _routing_allowed(request)
        if refused:
            return refused
        data = await request.json()
        url, percent = data.get("candidate_url"), data.get("percent", 0)
        if not isinstance(percent, int) or not 0 <= percent <= 100:
            return JSONResponse({"detail": "percent must be an integer from 0 to 100"}, status_code=422)
        if url is not None and not (isinstance(url, str) and url.startswith(("http://", "https://"))):
            return JSONResponse({"detail": "candidate_url must be an http(s) URL or null"}, status_code=422)
        ROUTING.set(url.rstrip("/") if url else None, percent)
        return ROUTING.state()
'''


def server_metrics_source() -> str:
    """The ``server_metrics.py`` file of a model server image, with this module's constants filled in."""
    return (
        _TEMPLATE.replace("__BUCKETS__", repr(LATENCY_BUCKETS_MS))
        .replace("__ROUTES__", repr(PREDICTION_ROUTES))
        .replace("__SERVER_ERROR__", str(SERVER_ERROR_STATUS))
        .replace("__METRICS_PATH__", METRICS_PATH)
        .replace("__ROUTING_PATH__", ROUTING_PATH)
        .lstrip()
    )
