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

Serving policy (D26 §5): ``install`` also enforces, before any route but ``/health`` (``Policy``): the body size limit
(413), API keys (401; the platform sends the SHA-256 of each user's key, the container never holds one, plus the legacy
``API_KEY`` environment variable as the key "deployment"), a token bucket per key or client address (429 with
``Retry-After``; ``require_key`` makes a server without keys refuse everything, so a restart that lost the keys
pushed since deploy fails closed), ``max_concurrent`` requests at once with ``queue_limit`` waiting (503 when full) and
``request_timeout_s`` (504), and CORS. The policy is read from ``POLICY_JSON`` at start and replaced while running by
``PUT /_policy`` (the routing token, like ``/_routing``), so keys and limits change without a restart. Refusals are
counted in ``/metrics`` (``rejected``), and every key's requests and last use (``keys``).

Stored inputs (D26 §5.4): with ``store_inputs`` on, ``store_inputs_sample_rate`` of the prediction requests are kept
(body cut at ``INPUT_BODY_LIMIT`` bytes, with the key id, route and status) in a bounded in-memory buffer that the
platform's collector empties with ``GET /_inputs`` (the routing token). Nothing is written in the container.

The platform keeps no state in the container: a restarted server forgets its counters (the collector notices the new
``instance``) and its routing (the rollout controller pushes it again on its next tick).
"""

from __future__ import annotations

LATENCY_BUCKETS_MS: tuple[float, ...] = (5, 10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000)
PREDICTION_ROUTES: tuple[str, ...] = ("/predict", "/generate", "/fill-mask", "/v1/completions", "/v1/chat/completions")
METRICS_PATH = "/metrics"
ROUTING_PATH = "/_routing"
POLICY_PATH = "/_policy"
INPUTS_PATH = "/_inputs"
ROUTING_TOKEN_HEADER = "X-Routing-Token"
SERVER_ERROR_STATUS = 500

_TEMPLATE = r'''
"""Request metrics and the rollout traffic split of a Modelwright model server (written by the platform)."""
import asyncio, bisect, collections, hashlib, hmac, json, os, random, threading, time, urllib.error, urllib.request, uuid

from fastapi import Request
from fastapi.exceptions import RequestValidationError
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


INPUT_BUFFER = 200  # sampled requests kept until the collector takes them
INPUT_BODY_LIMIT = 65536
DEFAULT_POLICY = {"store_inputs": False, "store_inputs_sample_rate": 0.1, "keys": [], "require_key": False, "rate_limit_per_minute": 0, "rate_limit_burst": 20, "max_concurrent": 0,
                  "queue_limit": 32, "request_timeout_s": 60, "max_body_mb": 10, "cors_origins": []}
EXEMPT_KEYS = ("/health", "/_routing", "/_policy", "/_inputs")  # /_routing and /_policy check the routing token themselves
EXEMPT_LIMITS = ("/health", "/metrics", "/_routing", "/_policy", "/_inputs")
NOW = time.monotonic  # replaced in tests


class Policy:
    """Keys, limits and CORS of this server; replaced as a whole, so a reader sees one consistent policy."""

    def __init__(self):
        self.lock = threading.Lock()
        self.data = dict(DEFAULT_POLICY)
        self.buckets = {}
        self.used = {}  # key id -> {"requests": n, "last_used_at": epoch seconds}
        self.rejected = {}
        self.limit = None  # asyncio.Condition, made on first use in the running loop
        self.running = 0
        self.waiting = 0
        legacy = os.environ.get("API_KEY", "")
        self.legacy = [{"id": "deployment", "hash": hashlib.sha256(legacy.encode()).hexdigest()}] if legacy else []
        initial = os.environ.get("POLICY_JSON", "")
        self.set(json.loads(initial) if initial else {})

    def set(self, data):
        merged = {**DEFAULT_POLICY, **{k: v for k, v in data.items() if k in DEFAULT_POLICY}}
        with self.lock:
            self.data = merged
            self.buckets = {}

    def state(self):
        with self.lock:
            keys = [{"id": k["id"], "prefix": k.get("prefix", "")} for k in self.keys()]
            return {**{k: v for k, v in self.data.items() if k != "keys"}, "keys": keys}

    def keys(self):
        return list(self.data["keys"]) + self.legacy

    def reject(self, status):
        with self.lock:
            self.rejected[str(status)] = self.rejected.get(str(status), 0) + 1

    def find_key(self, given):
        digest = hashlib.sha256(given.encode()).hexdigest()
        now = time.time()
        found = None
        for key in self.keys():  # compare against every hash: the time does not say which one matched
            if hmac.compare_digest(digest.encode(), str(key["hash"]).encode()) and not (
                key.get("expires_at") and key["expires_at"] <= now
            ):
                found = key
        if found:
            with self.lock:
                entry = self.used.setdefault(found["id"], {"requests": 0, "last_used_at": None})
                entry["requests"] += 1
                entry["last_used_at"] = now
        return found

    def take(self, who, per_minute):
        """One token from ``who``'s bucket (refilled ``per_minute`` a minute, up to the burst); the seconds to wait when empty."""
        burst = max(1, int(self.data["rate_limit_burst"]))
        with self.lock:
            now = NOW()
            tokens, at = self.buckets.get(who, (float(burst), now))
            tokens = min(float(burst), tokens + (now - at) * per_minute / 60.0)
            if tokens < 1:
                self.buckets[who] = (tokens, now)
                return max(1, int((1 - tokens) * 60.0 / per_minute + 0.999))
            self.buckets[who] = (tokens - 1, now)
            return 0

    def snapshot(self):
        with self.lock:
            return {"rejected": dict(self.rejected), "keys": {k: dict(v) for k, v in self.used.items()},
                    "in_flight": self.running, "queued": self.waiting}


class Inputs:
    """Sampled request bodies waiting for the collector; the oldest are dropped when it falls behind."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items = collections.deque(maxlen=INPUT_BUFFER)
        self.dropped = 0

    def add(self, item):
        with self.lock:
            self.dropped += len(self.items) == self.items.maxlen
            self.items.append(item)

    def take(self):
        with self.lock:
            items, self.items = list(self.items), collections.deque(maxlen=INPUT_BUFFER)
            return {"items": items, "dropped": self.dropped}


METRICS = Metrics()
ROUTING = Routing()
INPUTS = Inputs()
POLICY = Policy()
METRICS.add_section(POLICY.snapshot)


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


def _given_key(request):
    return request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")


def _cors(request, response):
    allowed = POLICY.data["cors_origins"]
    origin = request.headers.get("origin")
    if allowed and origin and ("*" in allowed or origin in allowed):
        response.headers["access-control-allow-origin"] = "*" if "*" in allowed else origin
        response.headers["vary"] = "Origin"
        response.headers["access-control-allow-headers"] = "content-type, x-api-key, authorization"
        response.headers["access-control-allow-methods"] = "GET, POST, OPTIONS"
    return response


def _refuse(request, status, detail, headers=None):
    POLICY.reject(status)
    return _cors(request, JSONResponse({"detail": detail}, status_code=status, headers=headers))


async def _enter(limit, queue_limit):
    if POLICY.limit is None:
        POLICY.limit = asyncio.Condition()
    async with POLICY.limit:
        if POLICY.running >= limit:
            if POLICY.waiting >= queue_limit:
                return False
            POLICY.waiting += 1
            try:
                await POLICY.limit.wait_for(lambda: POLICY.running < limit)
            finally:
                POLICY.waiting -= 1
        POLICY.running += 1
        return True


async def _leave():
    async with POLICY.limit:
        POLICY.running -= 1
        POLICY.limit.notify()


async def _guarded(request, call_next):
    """The policy before a route: body size, key, rate, concurrency and timeout (see the module docstring)."""
    policy, path = POLICY.data, request.url.path
    if request.method == "OPTIONS" and policy["cors_origins"] and request.headers.get("origin"):
        return _cors(request, Response(status_code=204))
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > policy["max_body_mb"] * 1024 * 1024:
        return _refuse(request, 413, f"The request body is over the limit of {policy['max_body_mb']} MB")
    who, key = request.client.host if request.client else "unknown", None
    if path not in EXEMPT_KEYS and (policy["require_key"] or POLICY.keys()):
        key = POLICY.find_key(_given_key(request))
        if key is None:
            return _refuse(request, 401, "Missing or wrong API key")
        who = key["id"]
    if path in EXEMPT_LIMITS:
        return _cors(request, await call_next(request))
    per_minute = (key or {}).get("rate_limit_per_minute") or policy["rate_limit_per_minute"]
    if per_minute:
        wait = POLICY.take(who, per_minute)
        if wait:
            return _refuse(request, 429, "Too many requests", {"Retry-After": str(wait)})
    sampled = (
        policy["store_inputs"] and request.method == "POST" and path in PREDICTION_ROUTES
        and random.random() < policy["store_inputs_sample_rate"]
    )
    body = (await request.body())[:INPUT_BODY_LIMIT] if sampled else b""
    limit, entered = policy["max_concurrent"], False
    try:
        if limit:
            if not await _enter(limit, policy["queue_limit"]):
                return _refuse(request, 503, "The server is busy: the request queue is full", {"Retry-After": "1"})
            entered = True
        task = asyncio.ensure_future(call_next(request))
        done, _ = await asyncio.wait({task}, timeout=policy["request_timeout_s"])
        if not done:
            task.cancel()  # the answer does not wait for the work to stop
            return _refuse(request, 504, f"The request took longer than {policy['request_timeout_s']} s")
        response = task.result()
        if sampled:
            INPUTS.add({"at": time.time(), "route": path, "key": (key or {}).get("id"), "status": response.status_code,
                        "body": body.decode("utf-8", "replace")})
        return _cors(request, response)
    finally:
        if entered:
            await _leave()


def install(app):
    @app.exception_handler(RequestValidationError)  # FastAPI's own echoes the body: a 500 when it is not UTF-8 text
    async def invalid(request: Request, exc: RequestValidationError):
        problems = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": problems}, status_code=422)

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

    @app.middleware("http")  # added last, so it runs first: nothing is forwarded or counted before the policy allows it
    async def policy(request: Request, call_next):
        return await _guarded(request, call_next)

    @app.get("__METRICS_PATH__")
    def metrics():
        return METRICS.snapshot()

    @app.get("__POLICY_PATH__")
    def get_policy(request: Request):
        return _routing_allowed(request) or POLICY.state()

    @app.put("__POLICY_PATH__")
    async def set_policy(request: Request):
        refused = _routing_allowed(request)
        if refused:
            return refused
        data = await request.json()
        if not isinstance(data, dict) or not isinstance(data.get("keys", []), list):
            return JSONResponse({"detail": "The policy must be an object with a list of keys"}, status_code=422)
        POLICY.set(data)
        return POLICY.state()

    @app.get("__INPUTS_PATH__")
    def take_inputs(request: Request):
        return _routing_allowed(request) or INPUTS.take()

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
        .replace("__POLICY_PATH__", POLICY_PATH)
        .replace("__INPUTS_PATH__", INPUTS_PATH)
        .lstrip()
    )
