"""Custom components of a project (the ComponentLibrary screen, d21): drafts, tests and registration.

A custom component is source text: the body of ``__init__``, a ``def forward``, typed parameters, ports with symbolic
shapes and a declarative shape rule. The API process only parses it (``ast``) and evaluates the shape rule with the
safe expression evaluator; it never executes it. "Run Test" runs one forward pass of ``custom_runner.py`` at the
isolation tier ``CUSTOM_CODE_ISOLATION`` names: a resource-limited child process (T0) or a hardened container
(T1, ``custom_sandbox.py``), and only when ``check_execution`` allows it (ISS-0122, d17 §4.4).

Records live in ``<MODEL_STORAGE_PATH>/components/<id>.json`` with their ``project_id``.

Shape rule: one ``<output> = <expression>`` per line (or separated by ``;``). ``out`` names the only output. The
expression is an input port (same shape) or a list of dimensions over the symbols bound from the input ports' declared
shapes (``[B, C, H, W]``), the parameters and the input ports themselves, e.g. ``y = [B, C, H // 2, W // 2]``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.engines.model_studio.components import CATEGORIES, COMPONENTS
from backend.core.engines.model_studio.config import MODEL_STUDIO, ModelStudioConfig
from backend.core.engines.model_studio.custom_sandbox import CustomTestRequest, parse_reply, run_in_container
from backend.core.engines.model_studio.expressions import ExpressionError, evaluate
from backend.core.engines.model_studio.mgir import RESERVED_IDS

logger = logging.getLogger(__name__)

ID_PATTERN = re.compile(r"^cc_[0-9a-f]{12}$")
CLASS_NAME = re.compile(r"^[A-Z][A-Za-z0-9]{0,63}$")
PORT_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,31}$")
SHAPE_TEXT = re.compile(r"^\[(.*)\]$")
CUSTOM_PREFIX = "custom."
OUT_ALIAS = "out"
RUNNER = Path(__file__).with_name("custom_runner.py")
MB = 1024 * 1024
BATCH_SYMBOL = "B"
PROCESS = "process"  # CUSTOM_CODE_ISOLATION tiers: T0
CONTAINER = "container"  # T1
HEADER = "import math\n\nimport torch\nimport torch.nn.functional as F\nfrom torch import nn\n\n\n"


class CustomComponentError(ValueError):
    """The component is not valid; the message says what to change."""


class CustomComponentNotFoundError(LookupError):
    pass


class CustomComponentConflictError(RuntimeError):
    """The action does not fit the component's state (register without a passing test)."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---- validation ------------------------------------------------------------------------------------------------


def port_dims(shape: str, where: str) -> list[str]:
    """The dimensions of a port's declared shape: sizes and symbol names."""
    match = SHAPE_TEXT.match(shape.strip())
    if not match:
        raise CustomComponentError(f"{where}: write the shape as a list, e.g. [B, C, H, W]")
    dims = [d.strip() for d in match.group(1).split(",") if d.strip()]
    for d in dims:
        if not (d.isdigit() or d.isidentifier()):
            raise CustomComponentError(f"{where}: '{d}' is neither a size nor a symbol name")
    return dims


def _check_identifier(name: str, kind: str) -> None:
    if not PORT_NAME.match(name) or name in RESERVED_IDS or name == "self":
        raise CustomComponentError(f"{kind} '{name}' must be a lower-case identifier that is not a reserved name")


def source_of(component: dict[str, Any]) -> str:
    """The module the test process runs: imports plus the class built from the parts."""
    args = ["self"]
    for p in component["params"]:
        default = p.get("default")
        args.append(p["name"] if default is None else f"{p['name']}={default!r}")
    init = textwrap.indent(textwrap.dedent(component["init_source"]).strip() or "pass", " " * 8)
    forward = textwrap.indent(textwrap.dedent(component["forward_source"]).strip(), " " * 4)
    return (
        f"{HEADER}class {component['name']}(nn.Module):\n"
        f"    def __init__({', '.join(args)}):\n"
        f"        super().__init__()\n{init}\n\n{forward}\n"
    )


def validate(component: dict[str, Any], taken_names: set[str], config: ModelStudioConfig = MODEL_STUDIO) -> None:
    """Check names, ports, parameters, the sources (parsed, never run) and the shape rule's form."""
    name = component["name"]
    if not CLASS_NAME.match(name):
        raise CustomComponentError("Name must be a class name: a capital letter, then letters and digits")
    builtin = {c.id.rsplit(".", 1)[-1] for c in COMPONENTS.values()}
    if name in builtin or name in taken_names:
        raise CustomComponentError(f"A component named '{name}' already exists; choose another name")
    if component["category"] not in {c["id"] for c in CATEGORIES}:
        raise CustomComponentError(f"Unknown category '{component['category']}'; choose a catalog category")
    ports = component["ports"]
    inputs = [p for p in ports if p["direction"] == "in"]
    outputs = [p for p in ports if p["direction"] == "out"]
    if not inputs or not outputs:
        raise CustomComponentError("Declare at least one input and one output port")
    names = [p["name"] for p in ports] + [p["name"] for p in component["params"]]
    for p in ports:
        _check_identifier(p["name"], "Port")
        port_dims(p["shape"], f"Port '{p['name']}'")
    for p in component["params"]:
        _check_identifier(p["name"], "Parameter")
    if len(set(names)) != len(names):
        raise CustomComponentError("Port and parameter names must be unique")
    for label, text in (("__init__", component["init_source"]), ("forward", component["forward_source"])):
        if len(text) > config.max_custom_source_chars:
            raise CustomComponentError(f"The {label} source is longer than {config.max_custom_source_chars} characters")
    forward = textwrap.dedent(component["forward_source"]).strip()
    try:
        tree = ast.parse(forward)
    except SyntaxError as exc:
        raise CustomComponentError(f"forward: {exc.msg} (line {exc.lineno})") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "forward":
        raise CustomComponentError("forward must be one 'def forward(self, ...)' function")
    arguments = [a.arg for a in tree.body[0].args.args]
    if arguments != ["self", *(p["name"] for p in inputs)]:
        raise CustomComponentError(
            f"forward's arguments must be self and the input ports in order: "
            f"def forward(self, {', '.join(p['name'] for p in inputs)})"
        )
    try:
        ast.parse(source_of(component))
    except SyntaxError as exc:
        raise CustomComponentError(f"__init__: {exc.msg}") from exc
    parse_rule(component["shape_rule"], [p["name"] for p in outputs])


# ---- shape rule ------------------------------------------------------------------------------------------------


def parse_rule(rule: str, outputs: list[str]) -> dict[str, str]:
    """``{output port: expression}``; every output needs exactly one line."""
    lines = [part.strip() for part in re.split(r"[;\n]", rule) if part.strip()]
    found: dict[str, str] = {}
    for line in lines:
        target, sep, expression = line.partition("=")
        target, expression = target.strip(), expression.strip()
        if not sep or not expression:
            raise CustomComponentError(f"Shape rule '{line}': write '<output> = <shape>', e.g. 'out = x'")
        if target == OUT_ALIAS and len(outputs) == 1:
            target = outputs[0]
        if target not in outputs:
            raise CustomComponentError(f"Shape rule names '{target}', which is not an output port")
        found[target] = expression
    missing = [o for o in outputs if o not in found]
    if missing:
        raise CustomComponentError(f"The shape rule gives no shape for {', '.join(missing)}")
    return found


def expected_shapes(
    component: dict[str, Any], shapes: dict[str, list[int]], params: dict[str, Any]
) -> dict[str, list[int]]:
    """Evaluate the shape rule at concrete input shapes (symbols bound from the ports' declared shapes)."""
    names: dict[str, Any] = dict(params)
    for port in (p for p in component["ports"] if p["direction"] == "in"):
        concrete = shapes[port["name"]]
        dims = port_dims(port["shape"], f"Port '{port['name']}'")
        if len(dims) != len(concrete):
            raise CustomComponentError(
                f"Input '{port['name']}' has rank {len(concrete)}; its port declares {len(dims)}"
            )
        for symbol, size in zip(dims, concrete, strict=True):
            if symbol.isdigit():
                if int(symbol) != size:
                    raise CustomComponentError(f"Input '{port['name']}' needs size {symbol} where it has {size}")
            elif names.setdefault(symbol, size) != size:
                raise CustomComponentError(f"Symbol {symbol} is {names[symbol]} in one port and {size} in another")
        names[port["name"]] = concrete
    outputs = [p["name"] for p in component["ports"] if p["direction"] == "out"]
    result = {}
    for port, expression in parse_rule(component["shape_rule"], outputs).items():
        try:
            value = evaluate(expression, names)
        except ExpressionError as exc:
            raise CustomComponentError(f"Shape rule for '{port}': {exc}") from exc
        if not isinstance(value, list) or not all(isinstance(d, int) and not isinstance(d, bool) for d in value):
            raise CustomComponentError(f"Shape rule for '{port}' must give a list of whole sizes, got {value!r}")
        result[port] = value
    return result


def default_shapes(component: dict[str, Any], config: ModelStudioConfig = MODEL_STUDIO) -> dict[str, list[int]]:
    """Test shapes from the ports' declared shapes: B and other symbols at the configured test sizes."""
    shapes = {}
    for port in (p for p in component["ports"] if p["direction"] == "in"):
        shapes[port["name"]] = [
            int(d)
            if d.isdigit()
            else (config.custom_test_batch if d == BATCH_SYMBOL else config.custom_test_default_dim)
            for d in port_dims(port["shape"], f"Port '{port['name']}'")
        ]
    return shapes


# ---- store -----------------------------------------------------------------------------------------------------


def source_hash(component: dict[str, Any]) -> str:
    content = {k: component[k] for k in ("ports", "params", "init_source", "forward_source", "shape_rule")}
    return "sha256:" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


EDITABLE = ("name", "category", "ports", "params", "init_source", "forward_source", "shape_rule")
PUBLIC = (*EDITABLE, "id", "status", "ref", "source_hash", "last_test", "created_at", "updated_at")


def public(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record.get(k) for k in PUBLIC}


class CustomComponentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def _file(self, component_id: str) -> Path:
        if not ID_PATTERN.match(component_id):
            raise CustomComponentNotFoundError(f"Custom component '{component_id}' not found")
        return self.root / f"{component_id}.json"

    def _all(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        records = []
        for file in sorted(self.root.glob("cc_*.json")):
            try:
                records.append(json.loads(file.read_text()))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable custom component %s: %s", file.name, exc)
        return records

    def _save(self, record: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        file = self._file(record["id"])
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(file)

    def list(self, project_id: str) -> list[dict[str, Any]]:
        records = [r for r in self._all() if r["project_id"] == project_id]
        return sorted(records, key=lambda r: r["updated_at"], reverse=True)

    def get(self, component_id: str, project_id: str) -> dict[str, Any]:
        file = self._file(component_id)
        record: dict[str, Any] | None = json.loads(file.read_text()) if file.exists() else None
        if record is None or record["project_id"] != project_id:
            raise CustomComponentNotFoundError(f"Custom component '{component_id}' not found")
        return record

    def _taken(self, project_id: str, except_id: str | None) -> set[str]:
        return {r["name"] for r in self.list(project_id) if r["id"] != except_id}

    def create(self, fields: dict[str, Any], project_id: str) -> dict[str, Any]:
        with self._lock:
            validate(fields, self._taken(project_id, None))
            now = _now()
            record = {
                **{k: fields[k] for k in EDITABLE},
                "id": f"cc_{uuid.uuid4().hex[:12]}",
                "project_id": project_id,
                "status": "draft",
                "ref": None,
                "version": 0,
                "source_hash": source_hash(fields),
                "last_test": None,
                "created_at": now,
                "updated_at": now,
            }
            self._save(record)
        return record

    def update(self, component_id: str, fields: dict[str, Any], project_id: str) -> dict[str, Any]:
        """Replace the editable fields; a registered component becomes a draft of its next version."""
        with self._lock:
            record = self.get(component_id, project_id)
            validate(fields, self._taken(project_id, component_id))
            digest = source_hash(fields)
            record.update({k: fields[k] for k in EDITABLE})
            if digest != record["source_hash"]:
                record.update({"source_hash": digest, "last_test": None, "status": "draft", "ref": None})
            record["updated_at"] = _now()
            self._save(record)
        return record

    def delete(self, component_id: str, project_id: str) -> None:
        with self._lock:
            self.get(component_id, project_id)
            self._file(component_id).unlink()

    def record_test(self, component_id: str, project_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            record = self.get(component_id, project_id)
            if record["source_hash"] != result["source_hash"]:
                return  # edited while the test ran: the result is for an older source
            record["last_test"] = result
            self._save(record)

    def register(self, component_id: str, project_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.get(component_id, project_id)
            test = record.get("last_test") or {}
            if not (test.get("ok") and test.get("matches_rule") and test.get("source_hash") == record["source_hash"]):
                raise CustomComponentConflictError("Run a passing test of the current source before registering")
            if record["status"] != "registered":
                record["version"] = int(record.get("version") or 0) + 1
                record["status"] = "registered"
                record["ref"] = f"{CUSTOM_PREFIX}{record['name']}@{record['version']}"
                record["updated_at"] = _now()
                self._save(record)
        return record


# ---- the test --------------------------------------------------------------------------------------------------


class CustomCodeDisabledError(PermissionError):
    """This server does not run custom code (CUSTOM_CODE_EXECUTION, CUSTOM_CODE_ISOLATION)."""


def check_execution(mode: str, isolation: str, auth_on: bool) -> None:
    """Tier rules (d17 §4.4): ``off`` refuses; with authentication on, only the container tier may run user code."""
    if mode == "off":
        raise CustomCodeDisabledError(
            "This server does not run custom code: CUSTOM_CODE_EXECUTION is 'off'. An operator can set it to 'auto'."
        )
    if auth_on and isolation != CONTAINER:
        raise CustomCodeDisabledError(
            f"This server does not run custom code: CUSTOM_CODE_EXECUTION is '{mode}', authentication is on and "
            f"CUSTOM_CODE_ISOLATION is '{isolation}'. With authentication on, custom code runs only in a hardened "
            "container: an operator can set CUSTOM_CODE_ISOLATION=container and CUSTOM_CODE_IMAGE (d17, ISS-0122)."
        )


def run_test(
    record: dict[str, Any],
    input_shapes: dict[str, list[int]] | None,
    params: dict[str, Any] | None,
    config: ModelStudioConfig = MODEL_STUDIO,
    isolation: str = PROCESS,
) -> dict[str, Any]:
    """One forward pass at the given isolation tier; the result compares the output shapes with the shape rule.

    Raises ``CustomCodeSandboxError`` when the container tier cannot run (no Docker, no image, runner unreachable)."""
    started = time.perf_counter()
    values = {p["name"]: p.get("default") for p in record["params"]}
    values.update(params or {})
    shapes = input_shapes or default_shapes(record, config)
    result: dict[str, Any] = {
        "ok": False,
        "source_hash": record["source_hash"],
        "input_shapes": shapes,
        "output_shapes": {},
        "expected_shapes": {},
        "parameters": 0,
        "matches_rule": False,
        "error": None,
        "seconds": 0.0,
        "tested_at": _now(),
    }
    inputs = [p["name"] for p in record["ports"] if p["direction"] == "in"]
    try:
        if sorted(shapes) != sorted(inputs):
            raise CustomComponentError(f"Give a shape for each input port: {', '.join(inputs)}")
        if any(math.prod(s) > config.custom_test_max_elements or min(s, default=1) < 1 for s in shapes.values()):
            raise CustomComponentError(f"Test inputs are limited to {config.custom_test_max_elements:,} elements")
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise CustomComponentError(f"Give a value for {', '.join(missing)} (no default)")
        result["expected_shapes"] = expected_shapes(record, shapes, values)
    except CustomComponentError as exc:
        result["error"] = str(exc)
        result["seconds"] = round(time.perf_counter() - started, 3)
        return result
    request = CustomTestRequest(
        source=source_of(record),
        class_name=record["name"],
        params=values,
        input_shapes={name: shapes[name] for name in inputs},
        output_ports=[p["name"] for p in record["ports"] if p["direction"] == "out"],
        cpu_seconds=config.custom_test_cpu_seconds,
        memory_bytes=config.custom_test_memory_mb * MB,
    )
    reply = run_request(request, isolation, config)
    result.update(
        ok=bool(reply.get("ok")),
        output_shapes=reply.get("output_shapes") or {},
        parameters=int(reply.get("parameters") or 0),
        error=reply.get("error"),
    )
    result["matches_rule"] = result["ok"] and result["output_shapes"] == result["expected_shapes"]
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


def run_request(request: CustomTestRequest, isolation: str, config: ModelStudioConfig = MODEL_STUDIO) -> dict[str, Any]:
    """Run one forward pass of ``request`` at the isolation tier; the runner's reply ``{ok, output_shapes, ...}``."""
    if isolation == CONTAINER:
        return run_in_container(request, config.custom_test_timeout_seconds, config)
    return _run_child(request.model_dump(), config.custom_test_timeout_seconds)


def _run_child(request: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    """Start the runner with no inherited environment (no secrets, no PYTHONPATH) in a throw-away folder."""
    with tempfile.TemporaryDirectory(prefix="mw-custom-") as scratch:
        env = {"PATH": os.defpath, "HOME": scratch, "TMPDIR": scratch, "OMP_NUM_THREADS": "1"}
        try:
            done = subprocess.run(  # an argv list, no shell; the code reaches the child on stdin
                [sys.executable, "-I", str(RUNNER)],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=scratch,
                env=env,
                check=False,
                start_new_session=True,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"The test took longer than {timeout_seconds} s and was stopped"}
    tail = done.stderr.strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
    return parse_reply(done.stdout, tail[0])
