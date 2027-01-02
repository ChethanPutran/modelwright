"""
Build and run the Docker image of a stored model; the HTTP server it contains is described in `images.py`.
Neutral: nothing here knows the modality.

Container routes, by format:

    GET  /health      {"status": "ok"}
    GET  /info        model details (architecture, parameters, optimization)
    POST /generate    {"prompt", "max_new_tokens", "temperature", "top_p"} (causal models)
    POST /fill-mask   {"text"} with the tokenizer's mask token (masked models)
    POST /predict     {"inputs": [rows]} or {"images": [base64]} (models trained from a Model Studio graph)

The image pins the same torch/transformers versions as this backend, so models
saved here (including int8 state dicts) load identically inside it.
The dependency layer comes first in the Dockerfile, so Docker caches it and
later deployments only copy the model.
"""

from __future__ import annotations

import http.client
import json
import logging
import shutil
import socket
import time
import urllib.request
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from backend.core.engines.ml.modalities.audio import mel
from backend.core.engines.ml.runtime import (
    estimator_runtime,
    graph_runtime,
    input_stats,
    language_runtime,
    pipeline_runtime,
    prompt_runtime,
    served_estimator,
    served_graph,
    served_pipeline,
    served_text,
    served_vlm,
    serving_app,
    vlm_runtime,
)
from backend.core.engines.ml.runtime.manifest import describe, record
from backend.core.engines.ml.serving.images import (
    ESTIMATOR_DOCKERFILE,
    GRAPH_DOCKERFILE,
    PIPELINE_DOCKERFILE,
    SERVER_PY,
    TEXT_DOCKERFILE,
    VLM_DOCKERFILE,
)
from backend.core.engines.ml.serving.metrics import server_metrics_source
from backend.core.engines.ml.serving.pipeline_context import PipelineContextError, write_code
from backend.core.engines.ml.serving.runtimes import ServingRuntime, UnknownRuntimeError, serving_runtime

logger = logging.getLogger(__name__)

LABEL = "modelwright.deployment"
ROLE_LABEL = f"{LABEL}.role"  # "candidate" on a rollout's candidate containers
START_LABEL = f"{LABEL}.start_seconds"  # how long the server may take to load its model, when over the usual time
VERSION_LABEL = f"{LABEL}.version"  # registry version a candidate container serves
# Containers and images made before the rename to Modelwright: still listed, read and removed, never created.
LEGACY_LABEL = "llm-platform.deployment"
IMAGE_PREFIX = "modelwright/model-"
LEGACY_IMAGE_PREFIX = "llm-platform/model-"
# The stack (DEPLOY_STACK) that made a container, image or rollout network, so stacks sharing one Docker daemon (prod
# and dev on a server) each see and manage only their own model containers (ISS-0488).
STACK_LABEL = "modelwright.stack"
CONTAINER_PORT = 8000
AUDIO_MEL_FILE = "audio_mel.py"  # modalities/audio/mel.py, beside the server of a model trained on audio clips
BUILD_LOG_INTERVAL_SECONDS = 5  # report a build log line at least this often
# Where the image gets PyTorch: the CPU-only wheels, or (GPU) the default ones, which carry the CUDA libraries; the
# driver comes from the host through the NVIDIA container runtime.
TORCH_INDEX = {False: " --index-url https://download.pytorch.org/whl/cpu", True: ""}
RESTART_TIMEOUT_SECONDS = 10  # how long a container may take to stop before Docker kills it


PROMPT_FILE = "prompt_runtime.py"
NOT_SERVED = shutil.ignore_patterns("checkpoints", "lora_adapter", "*.part")  # of a model folder


class DeploymentError(RuntimeError):
    pass


def stack_labels() -> dict[str, str]:
    """The stack label for a new container, image or network: none when DEPLOY_STACK is empty, as before the setting."""
    from backend.core.platform.config import settings

    return {STACK_LABEL: settings.DEPLOY_STACK} if settings.DEPLOY_STACK else {}


def stack_containers(client: Any, deployment_id: str | None = None, all: bool = True) -> list[Any]:
    """This stack's model containers, of one deployment or all. A container belongs to the stack whose DEPLOY_STACK
    equals its stack label; containers without one (made before the setting) belong to the stack that leaves it
    empty."""
    from backend.core.platform.config import settings

    found: dict[str, Any] = {}
    for key in (LABEL, LEGACY_LABEL):
        label = f"{key}={deployment_id}" if deployment_id else key
        for c in client.containers.list(all=all, filters={"label": label}):
            found.setdefault(c.name, c)  # names are unique on a daemon; a container may carry both labels
    return [c for c in found.values() if (c.labels or {}).get(STACK_LABEL, "") == settings.DEPLOY_STACK]


def container_label(container: Any, label: str) -> str | None:
    """A deployment label of a container (``LABEL`` or one derived from it), read under the legacy prefix too."""
    labels = container.labels or {}
    return labels.get(label) or labels.get(LEGACY_LABEL + label.removeprefix(LABEL))


def _client() -> Any:
    """A connected Docker client (docker SDK objects are untyped)."""
    try:
        import docker

        client = docker.from_env()
        client.ping()
        return client
    except Exception as exc:
        raise DeploymentError(
            f"Docker is not reachable: {exc}. Start Docker and make sure this user can use it."
        ) from exc


def _published_port(container: Any) -> int:
    """The host port Docker assigned to a started container's server port."""
    container.reload()
    bindings = (container.attrs.get("NetworkSettings", {}).get("Ports") or {}).get(f"{CONTAINER_PORT}/tcp") or []
    if not bindings:
        raise DeploymentError(f"Docker did not publish a port for {container.name}")
    return int(bindings[0]["HostPort"])


def _free_port(preferred: int | None = None, host: str = "127.0.0.1") -> int:
    if preferred:
        with socket.socket() as s:
            try:
                s.bind((host, preferred))
                return preferred
            except OSError as exc:
                raise DeploymentError(f"Port {preferred} is already in use") from exc
    with socket.socket() as s:
        s.bind((host, 0))
        return cast(int, s.getsockname()[1])


def _versions() -> dict[str, str]:
    from importlib import metadata

    import torch
    import transformers

    try:  # the vision-language image needs the torchvision that matches this torch
        vision = metadata.version("torchvision").split("+")[0]
    except metadata.PackageNotFoundError:
        vision = ""
    return {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__, "torchvision": vision}


# The LightGBM wheel links the OpenMP runtime of the system, which the slim Python image does not have.
LIGHTGBM_SYSTEM_PACKAGES = (
    "RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*\n"
)


def _estimator_versions(spec: dict[str, Any]) -> dict[str, str]:
    """Package versions of the estimator image: the training host's numpy, scikit-learn and skops, plus the boosting
    library when the model uses one."""
    from importlib import metadata

    out = {name: metadata.version(pkg) for name, pkg in (("numpy", "numpy"), ("sklearn", "scikit-learn"), ("skops", "skops"))}
    final = str(spec.get("final_estimator", ""))
    out["system_packages"] = LIGHTGBM_SYSTEM_PACKAGES if ".LGBM" in final else ""
    boosting = "xgboost" if ".XGB" in final else "lightgbm" if ".LGBM" in final else ""
    try:
        out["extra_packages"] = f" {boosting}=={metadata.version(boosting)}" if boosting else ""
    except metadata.PackageNotFoundError as exc:
        raise DeploymentError(
            f"Serving this model needs the package {boosting}: install or enable the Boosting plugin on the Plugins screen"
        ) from exc
    return out


def find_runtime(name: str) -> ServingRuntime | None:
    """The plugin runtime a deployment names (None: the built-in servers), or DeploymentError."""
    try:
        return serving_runtime(name)
    except UnknownRuntimeError as exc:
        raise DeploymentError(str(exc)) from exc


def write_server(context_dir: Path, served: ModuleType) -> None:
    """``server.py``, the app every model server is, and ``served.py``, the routes of the model's format."""
    (context_dir / "server.py").write_text(SERVER_PY, encoding="utf-8")
    shutil.copy(str(served.__file__), context_dir / "served.py")
    shutil.copy(serving_app.__file__, context_dir / "serving_app.py")


def _runtime_context(src: Path, context_dir: Path, runtime: ServingRuntime) -> Path:
    """The build context of a plugin's runtime: the model, its server and Dockerfile, and the policy layer."""
    reason = runtime.check(src)
    if reason:
        raise DeploymentError(f"{runtime.label} cannot serve this model: {reason}")
    if context_dir.exists():
        shutil.rmtree(context_dir)
    context_dir.mkdir(parents=True)
    shutil.copytree(src, context_dir / "model", ignore=NOT_SERVED)
    (context_dir / "server.py").write_text(runtime.server.lstrip(), encoding="utf-8")
    (context_dir / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    (context_dir / "Dockerfile").write_text(runtime.dockerfile.format(port=CONTAINER_PORT), encoding="utf-8")
    (context_dir / ".dockerignore").write_text("**/__pycache__\n", encoding="utf-8")
    _world_readable(context_dir)
    return context_dir


def _pipeline_context(src: Path, context_dir: Path, gpu: bool) -> Path:
    """The build context of a model assembled from components: its server, runtime and component modules."""
    if context_dir.exists():
        shutil.rmtree(context_dir)
    context_dir.mkdir(parents=True)
    shutil.copytree(src, context_dir / "model", ignore=NOT_SERVED)
    try:
        extra = write_code(src, context_dir)
    except PipelineContextError as exc:
        raise DeploymentError(str(exc)) from exc
    write_server(context_dir, served_pipeline)
    (context_dir / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    (context_dir / "Dockerfile").write_text(
        PIPELINE_DOCKERFILE.format(
            port=CONTAINER_PORT, extra_packages=extra, torch_index=TORCH_INDEX[gpu], torch=_versions()["torch"]
        ),
        encoding="utf-8",
    )
    (context_dir / ".dockerignore").write_text("**/__pycache__\n", encoding="utf-8")
    _world_readable(context_dir)
    return context_dir


def build_context(model_path: str, context_dir: Path, gpu: bool = False, runtime: str = "") -> Path:
    """The Docker build context of a model server; ``gpu`` builds the image with the CUDA PyTorch wheels, ``runtime``
    names a plugin's server (``runtimes.py``)."""
    src = Path(model_path)
    if not src.is_dir():
        raise DeploymentError(f"Model directory not found: {model_path}")
    plugin_runtime = find_runtime(runtime)
    if plugin_runtime is not None:
        return _runtime_context(src, context_dir, plugin_runtime)
    manifest = describe(src)
    if manifest.kind == "assembled":
        return _pipeline_context(src, context_dir, gpu)
    served: ModuleType
    graph = manifest.is_graph
    if not graph and not manifest.soft_prompt and not any((src / f).exists() for f in ("config.json", "optimization.json")):
        raise DeploymentError(f"{model_path} is not a saved model (no config.json or spec.json)")
    if context_dir.exists():
        shutil.rmtree(context_dir)
    context_dir.mkdir(parents=True)
    shutil.copytree(src, context_dir / "model", ignore=NOT_SERVED)
    record(context_dir / "model")  # a model saved before manifests names its components too (D31 §3)
    if graph:
        shutil.copy(graph_runtime.__file__, context_dir / "graph_runtime.py")
        shutil.copy(input_stats.__file__, context_dir / "input_stats.py")
        spec = graph_runtime.read_json(src / graph_runtime.SPEC_FILE)
        if spec.get("audio") or hears(spec):  # raw WAV clips on /predict, or in a record
            shutil.copy(mel.__file__, context_dir / AUDIO_MEL_FILE)
        served, dockerfile = served_graph, GRAPH_DOCKERFILE
        if manifest.kind == "estimator":  # scikit-learn model: no torch in the image
            shutil.copy(estimator_runtime.__file__, context_dir / "estimator_runtime.py")
            served, dockerfile = served_estimator, ESTIMATOR_DOCKERFILE
    elif manifest.kind == "vision_language":  # captioning model: /caption beside the shared /predict
        if not _versions()["torchvision"]:
            raise DeploymentError("Serving a vision-language model needs torchvision on this host (uv sync --extra cpu)")
        shutil.copy(vlm_runtime.__file__, context_dir / "vlm_runtime.py")
        served, dockerfile = served_vlm, VLM_DOCKERFILE
    else:
        served, dockerfile = served_text, TEXT_DOCKERFILE
        shutil.copy(language_runtime.__file__, context_dir / "language_runtime.py")
    if gpu:
        check_gpu_servable(src, served)
    write_server(context_dir, served)
    (context_dir / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    extra = ""
    if graph and graph_runtime.read_json(src / graph_runtime.OPTIMIZATION_FILE).get("format") == "onnx":
        try:
            import onnxruntime
        except ImportError as exc:
            raise DeploymentError(
                "This model was exported to ONNX; serving it needs the ONNX plugin (install it on the Plugins screen)"
            ) from exc

        extra = f" onnxruntime=={onnxruntime.__version__}"
    if graph and (src / graph_runtime.TOKENIZER_DIR).is_dir():  # a text model encodes with its saved tokenizer
        import tokenizers

        extra = f"{extra} tokenizers=={tokenizers.__version__}"
    if graph:  # library modules of an imported graph (D2): the image installs the host's version of each library
        extra += library_packages((src / graph_runtime.MODEL_FILE).read_text(encoding="utf-8"))
    extra_files = ""
    if manifest.soft_prompt:
        shutil.copy(prompt_runtime.__file__, context_dir / PROMPT_FILE)
        extra_files = f" {PROMPT_FILE}"
    if (context_dir / AUDIO_MEL_FILE).is_file():
        import scipy

        extra, extra_files = f"{extra} scipy=={scipy.__version__}", f" {AUDIO_MEL_FILE}"
    versions = _versions()
    if graph and estimator_runtime.is_estimator_model(src):
        versions.update(_estimator_versions(graph_runtime.read_json(src / graph_runtime.SPEC_FILE)))
        extra = versions.pop("extra_packages", "")
    (context_dir / "Dockerfile").write_text(
        dockerfile.format(
            port=CONTAINER_PORT,
            extra_packages=extra,
            extra_files=extra_files,
            torch_index=TORCH_INDEX[gpu],
            **versions,
        ),
        encoding="utf-8",
    )
    (context_dir / ".dockerignore").write_text("**/__pycache__\n", encoding="utf-8")
    _world_readable(context_dir)
    return context_dir


def _world_readable(root: Path) -> None:
    """COPY keeps file modes; the server runs as a non-root user, so it must be able to read (not write) the model."""
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        path.chmod(0o755 if path.is_dir() else 0o644)


def network_name(deployment_id: str) -> str:
    """The Docker network a deployment's replicas share with its rollout candidates (when DEPLOY_NETWORK is empty)."""
    return f"llm-model-net-{deployment_id.replace('-', '')[:12]}"


def image_tag(deployment_id: str) -> str:
    return f"{IMAGE_PREFIX}{deployment_id.replace('-', '')[:12]}:latest"


def build_image(
    model_path: str,
    deployment_id: str,
    context_root: Path,
    report: Callable[[float | None, str], None],
    should_stop: Callable[[], bool] = lambda: False,
    tag: str | None = None,
    customize: Callable[[Path], None] | None = None,
    gpu: bool = False,
    runtime: str = "",
) -> tuple[str, Any, Path]:
    """Build the model server image with the local Docker daemon; returns (tag, image, build context).
    ``deployment_id`` names the build context folder; ``tag`` defaults to ``image_tag(deployment_id)``.
    ``customize`` may change the build context before the build (a cloud target's serving contract)."""
    client = _client()
    tag = tag or image_tag(deployment_id)
    report(5, "Preparing Docker build context")
    ctx = build_context(model_path, context_root / deployment_id, gpu, runtime)
    if customize is not None:
        customize(ctx)

    report(10, f"Building image {tag} (the first build downloads the server's packages; later builds reuse the cached layer)")
    log_tail: list[str] = []
    last = time.time()
    labels = {LABEL: deployment_id, **stack_labels()}
    for chunk in client.api.build(path=str(ctx), tag=tag, rm=True, decode=True, labels=labels):
        if should_stop():
            raise DeploymentError("Deployment stopped by the user during the image build")
        if "error" in chunk:
            raise DeploymentError(f"Image build failed: {chunk['error'].strip()}\n" + "".join(log_tail[-15:]))
        line = (chunk.get("stream") or chunk.get("status") or "").rstrip()
        if line:
            log_tail.append(line + "\n")
            if line.startswith("Step") or time.time() - last > BUILD_LOG_INTERVAL_SECONDS:
                last = time.time()
                report(None, f"build: {line[:160]}")
    image = client.images.get(tag)
    return tag, image, ctx


def push_image(
    image: Any,
    local_tag: str,
    registry: str,
    report: Callable[[float | None, str], None],
    auth_config: dict[str, str] | None = None,
) -> str:
    """Tag the image for ``registry`` and push it; returns the remote reference. ``auth_config`` (username and
    password) logs in for this push only; without it Docker uses its stored login (``docker login``)."""
    repository = f"{registry.rstrip('/')}/{local_tag.split('/', 1)[-1].split(':', 1)[0]}"
    image.tag(repository, tag="latest")
    report(70, f"Pushing {repository}:latest")
    for chunk in _client().images.push(
        repository, tag="latest", stream=True, decode=True, **({"auth_config": auth_config} if auth_config else {})
    ):
        if "error" in chunk:
            raise DeploymentError(f"Push to {registry} failed: {chunk['error']}")
    return f"{repository}:latest"


def deploy_model(
    model_path: str,
    deployment_id: str,
    context_root: Path,
    replicas: int = 1,
    host_port: int | None = None,
    memory_limit: str = "2g",
    cpus: float = 2.0,
    report: Callable[[float | None, str], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    health_timeout: float = 180.0,
    bind_address: str = "127.0.0.1",
    api_key: str = "",
    network: str | None = None,
    routing_token: str = "",
    policy: dict[str, Any] | None = None,
    gpu: bool = False,
    gpu_count: int = 1,
    gpu_device_ids: str = "",
    runtime: str = "",
    runtime_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the model image and run it. Ports bind to ``bind_address`` (loopback unless asked otherwise);
    with ``api_key`` every route but /health needs ``X-API-Key`` or a bearer token. ``routing_token`` lets the platform
    set the rollout traffic split on these containers (``serving_metrics``).

    ``network`` (default ``DEPLOY_NETWORK``) is for a deployer that runs in a container, like the Compose deploy
    runner: the model containers join that Docker network and are health-checked there by name, and Docker picks
    each host port unless ``host_port`` is given. Endpoints are still reported as ``http://localhost:<host port>``."""
    import docker.errors

    from backend.core.platform.config import settings

    network = settings.DEPLOY_NETWORK if network is None else network
    report = report or (lambda p, m: None)
    client = _client()
    short = deployment_id.replace("-", "")[:12]
    if gpu:
        check_gpu_runtime(client)
    plugin_runtime = find_runtime(runtime)
    start_seconds = plugin_runtime.start_seconds if plugin_runtime else 0
    health_timeout = max(health_timeout, start_seconds)
    tag, image, ctx = build_image(
        model_path, deployment_id, context_root, report, should_stop, gpu=gpu, runtime=runtime
    )

    containers = []
    ports = []
    for i in range(max(1, replicas)):
        if should_stop():
            break
        wanted = host_port + i if host_port else None
        # In a container the deployer cannot probe the host's ports: Docker assigns one (None) or refuses a busy one.
        port: int | None = wanted if network else _free_port(wanted, bind_address)
        name = f"llm-model-{short}-{i}"
        try:
            client.containers.get(name).remove(force=True)
        except docker.errors.DockerException as exc:  # usually NotFound: no old container to replace
            logger.debug("No old container %s to remove: %s", name, exc)
        report(60 + 10 * i / max(1, replicas), f"Starting container {name}" + (f" on port {port}" if port else ""))
        c = client.containers.run(
            tag,
            detach=True,
            name=name,
            ports={f"{CONTAINER_PORT}/tcp": (bind_address, port)},
            **({"network": network} if network else {}),
            labels={
                LABEL: deployment_id,
                f"{LABEL}.replica": str(i),
                **({START_LABEL: str(start_seconds)} if start_seconds else {}),
                **stack_labels(),
            },
            mem_limit=memory_limit,
            nano_cpus=int(cpus * 1e9),
            environment={
                "NUM_THREADS": str(max(1, int(cpus))),
                **({"API_KEY": api_key} if api_key else {}),
                **({"ROUTING_TOKEN": routing_token} if routing_token else {}),
                **({"POLICY_JSON": json.dumps(policy)} if policy else {}),
                **({"DEVICE": "cuda"} if gpu else {}),
                **({"RUNTIME_OPTIONS": json.dumps(runtime_options)} if runtime_options else {}),
            },
            **({"shm_size": plugin_runtime.shm_size} if plugin_runtime and plugin_runtime.shm_size else {}),
            restart_policy={"Name": "unless-stopped"},
            **({"device_requests": [gpu_request(gpu_count, gpu_device_ids)]} if gpu else {}),
        )
        containers.append(c)
        ports.append(port if port else _published_port(c))

    report(75, "Waiting for the model server to become healthy")
    endpoints = [f"http://localhost:{p}" for p in ports]
    # Where this process reaches each server: the published port, or the container by name on the shared network.
    probes = [f"http://{c.name}:{CONTAINER_PORT}" if network else ep for c, ep in zip(containers, endpoints, strict=True)]
    wait_healthy(containers, probes, health_timeout, should_stop)

    info = {}
    try:
        request = urllib.request.Request(probes[0] + "/info", headers={"X-API-Key": api_key} if api_key else {})
        with urllib.request.urlopen(request, timeout=10) as r:
            info = json.loads(r.read())
    except (OSError, http.client.HTTPException, ValueError) as exc:  # ValueError: invalid JSON
        logger.warning("Could not read model info from %s: %s", endpoints[0], exc)
    return {
        "endpoint": endpoints[0],
        "endpoints": endpoints,
        "deployment_id": deployment_id,
        "image": tag,
        "image_id": image.id,
        "image_size_mb": round(image.attrs.get("Size", 0) / 1e6, 1),
        "containers": [{"id": c.id[:12], "name": c.name, "port": p} for c, p in zip(containers, ports, strict=True)],
        "model_info": info,
        "routes": ", ".join(f"POST {e}" for e in info.get("endpoints") or []),
        "usage": usage(endpoints[0], model_path, with_key=bool(api_key)),
        "build_context": str(ctx),
        "bind_address": bind_address,
        "api_key_required": bool(api_key),
    }


def check_gpu_servable(src: Path, served: ModuleType) -> None:
    """Refuse a GPU for a model whose server would leave it idle: scikit-learn estimators, and graph models exported to
    ONNX (served with the CPU provider) or quantized to int8 (CPU kernels)."""
    if served is served_estimator:
        raise DeploymentError("A scikit-learn model serves on the CPU; deploy it without gpu")
    if served is served_graph:
        fmt = graph_runtime.read_json(src / graph_runtime.OPTIMIZATION_FILE).get("format")
        if fmt in ("onnx", "quantized_state_dict"):
            kind = "exported to ONNX" if fmt == "onnx" else "quantized to int8"
            raise DeploymentError(f"A graph model {kind} serves on the CPU; deploy it without gpu, or deploy the unoptimized model")


def check_gpu_runtime(client: Any) -> None:
    """Refuse a GPU deployment on a Docker daemon without the NVIDIA runtime, with what to do about it."""
    try:
        runtimes = (client.info() or {}).get("Runtimes") or {}
    except Exception as exc:
        raise DeploymentError(f"Could not ask Docker whether it has GPUs: {exc}") from exc
    if "nvidia" not in runtimes:
        raise DeploymentError(
            "This Docker daemon has no NVIDIA runtime: install the NVIDIA Container Toolkit (nvidia-ctk runtime "
            "configure --runtime=docker) and restart Docker, or deploy without gpu"
        )


def gpu_request(count: int, device_ids: str) -> Any:
    """Docker's request for GPUs: the listed host devices, or ``count`` of any."""
    import docker.types

    ids = [i for i in device_ids.split(",") if i]
    if ids:
        return docker.types.DeviceRequest(device_ids=ids, capabilities=[["gpu"]])
    return docker.types.DeviceRequest(count=max(1, count), capabilities=[["gpu"]])


def _replica_settings(container: Any) -> dict[str, Any]:
    """What ``upgrade_replicas`` keeps of a replica: host binding, limits, environment, networks, labels."""
    attrs = container.attrs or {}
    host = attrs.get("HostConfig") or {}
    bindings = (host.get("PortBindings") or {}).get(f"{CONTAINER_PORT}/tcp") or []
    published = (attrs.get("NetworkSettings", {}).get("Ports") or {}).get(f"{CONTAINER_PORT}/tcp") or []
    binding = (bindings or published or [{}])[0]
    env = dict(
        item.split("=", 1) for item in (attrs.get("Config") or {}).get("Env") or [] if "=" in item
    )
    networks = [n for n in ((attrs.get("NetworkSettings") or {}).get("Networks") or {}) if n not in ("bridge", "host")]
    return {
        "name": container.name,
        "bind_address": binding.get("HostIp") or "127.0.0.1",
        "host_port": int(binding["HostPort"]) if str(binding.get("HostPort") or "").isdigit() else None,
        "memory": host.get("Memory") or None,
        "nano_cpus": host.get("NanoCpus") or None,
        "num_threads": env.get("NUM_THREADS", "2"),
        "networks": networks,
        "labels": dict(container.labels or {}),
    }


def upgrade_replicas(
    model_path: str,
    deployment_id: str,
    context_root: Path,
    routing_token: str,
    api_key: str = "",
    report: Callable[[float | None, str], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    health_timeout: float = 180.0,
) -> dict[str, Any]:
    """Give an older deployment the current model server and a routing token, in place (ISS-0165).

    Deployments made before rollouts existed run an image without ``/metrics`` or ``/_routing`` and containers without
    ``ROUTING_TOKEN``. Their image is rebuilt from the same model with the current templates, and each replica is
    recreated with its own name, host address and port, limits, networks and labels, plus the token, so the endpoint
    clients use does not change. Requests during the swap fail (one replica at a time is down)."""
    from backend.core.platform.config import settings

    report = report or (lambda p, m: None)
    client = _client()
    replicas = [
        c
        for c in stack_containers(client, deployment_id)
        if container_label(c, ROLE_LABEL) != "candidate"
    ]
    if not replicas:
        raise DeploymentError("The deployment has no containers to upgrade; run its deployment step again")
    kept = [_replica_settings(c) for c in replicas]
    tag, _, _ = build_image(model_path, deployment_id, context_root, report, should_stop)
    started, probes = [], []
    for i, (old, keep) in enumerate(zip(replicas, kept, strict=True)):
        if should_stop():
            raise DeploymentError("Upgrade stopped by the user")
        report(60 + 30 * i / len(kept), f"Recreating {keep['name']}")
        old.remove(force=True)
        network = settings.DEPLOY_NETWORK or (keep["networks"][0] if keep["networks"] else None)
        c = client.containers.run(
            tag,
            detach=True,
            name=keep["name"],
            ports={f"{CONTAINER_PORT}/tcp": (keep["bind_address"], keep["host_port"])},
            **({"network": network} if network else {}),
            labels=keep["labels"],
            **({"mem_limit": keep["memory"]} if keep["memory"] else {}),
            **({"nano_cpus": keep["nano_cpus"]} if keep["nano_cpus"] else {}),
            environment={
                "NUM_THREADS": keep["num_threads"],
                **({"API_KEY": api_key} if api_key else {}),
                "ROUTING_TOKEN": routing_token,
            },
            restart_policy={"Name": "unless-stopped"},
        )
        for extra in keep["networks"]:
            if extra != network:
                client.networks.get(extra).connect(c)
        started.append(c)
        probes.append(
            f"http://{c.name}:{CONTAINER_PORT}" if settings.DEPLOY_NETWORK else f"http://localhost:{_published_port(c)}"
        )
    report(92, "Waiting for the upgraded replicas to become healthy")
    wait_healthy(started, probes, health_timeout, should_stop)
    return {"deployment_id": deployment_id, "upgraded_containers": [c.name for c in started], "image": tag}


def wait_healthy(
    containers: list[Any], probes: list[str], health_timeout: float, should_stop: Callable[[], bool]
) -> None:
    """Wait until every probe URL answers /health; fail when a container exits or the time is up."""
    deadline = time.time() + health_timeout
    pending = set(probes)
    while pending and time.time() < deadline:
        if should_stop():
            raise DeploymentError("Deployment stopped by the user while waiting for health")
        for ep in list(pending):
            try:
                with urllib.request.urlopen(ep + "/health", timeout=3) as r:
                    if r.status == HTTPStatus.OK:
                        pending.discard(ep)
            except (OSError, http.client.HTTPException) as exc:  # not up yet; URLError is an OSError
                logger.debug("Health check of %s failed: %s", ep, exc)
        for c in containers:
            c.reload()
            if c.status in ("exited", "dead", "restarting") or c.attrs.get("RestartCount", 0) > 0:
                logs = c.logs(tail=30).decode(errors="replace")
                raise DeploymentError(f"Container {c.name} exited while starting:\n{logs}")
        time.sleep(2)
    if pending:
        raise DeploymentError(f"Model server did not become healthy within {health_timeout:.0f}s: {sorted(pending)}")


LIBRARY_PACKAGES = {"transformers": "transformers", "timm": "timm", "torchvision": "torchvision"}


def library_packages(model_source: str) -> str:
    """`` pkg==version`` for each library a graph's library nodes build from (``mgir_library("<lib>.``), pinned to
    this host's version; torch is always in the image."""
    import importlib.metadata

    extra = ""
    for module, package in LIBRARY_PACKAGES.items():
        if f'mgir_library("{module}.' in model_source:
            try:
                extra += f" {package}=={importlib.metadata.version(package).split('+')[0]}"
            except importlib.metadata.PackageNotFoundError as exc:
                raise DeploymentError(f"The model uses {package} modules, which this host does not have") from exc
    return extra


def hears(spec: dict[str, Any]) -> bool:
    """Whether a model reads recordings from the fields of a record."""
    return any(i.get("encoding") == graph_runtime.SOUND for i in spec.get("inputs") or [])


def _example_record(inputs: list[dict[str, Any]]) -> dict[str, Any]:
    placeholder: dict[str, Any] = {
        graph_runtime.TEXT: "some text",
        graph_runtime.IMAGE: "<base64 image>",
        graph_runtime.SOUND: "<base64 WAV>",
        graph_runtime.CLIP: ["<base64 frame>", "<base64 frame>"],
        graph_runtime.EDGES: [[0, 1]],
    }
    nodes = {i["field"]: [[0.0] * int(i["shape"][1])] * 2 for i in inputs if i["encoding"] == graph_runtime.NODES}
    return {i["field"]: placeholder.get(i["encoding"], 0.0) for i in inputs} | nodes


def usage(endpoint: str, model_path: str, with_key: bool = False) -> dict[str, str]:
    """Example requests for the deployment summary (``$API_KEY`` stands for the key when one is required)."""
    key = ' -H "X-API-Key: $API_KEY"' if with_key else ""
    post = f"curl -X POST {endpoint}/{{path}}{key} -H 'Content-Type: application/json' -d '{{body}}'"
    out = {"health": f"curl {endpoint}/health", "info": f"curl{key} {endpoint}/info"}
    manifest = describe(model_path)
    if manifest.kind == "vision_language":
        out["caption"] = (
            f"curl -X POST {endpoint}/caption{key} -H 'Content-Type: application/json' "
            f'-d "{{\\"image\\": \\"$(base64 -w0 image.png)\\"}}"'
        )
        return out
    if manifest.kind == "assembled":
        described = Path(model_path) / pipeline_runtime.PIPELINE_FILE
        fields = json.loads(described.read_text(encoding="utf-8")).get("request") or []
        out["predict"] = post.format(path="predict", body=json.dumps({"records": [dict.fromkeys(fields, "...")]}))
        return out
    if not manifest.is_graph:
        out["generate"] = post.format(path="generate", body=json.dumps({"prompt": "Hello", "max_new_tokens": 40}))
        return out
    spec = graph_runtime.read_json(Path(model_path) / graph_runtime.SPEC_FILE)
    if spec.get("kind") == "language_model":
        body = {"prompt": "Once upon a time", "max_new_tokens": 40, "temperature": 0.8, "top_k": 40}
        out["generate"] = post.format(path="generate", body=json.dumps(body))
    elif spec.get("kind") == graph_runtime.SEQ2SEQ_KIND:
        sources = graph_runtime.source_inputs(spec)
        only_text = len(sources) == 1 and sources[0]["encoding"] == graph_runtime.TEXT
        body = {"prompt": "a source text"} if only_text else {"record": _example_record(sources)}
        out["generate"] = post.format(path="generate", body=json.dumps(body))
    elif spec.get("kind") == graph_runtime.TEXT_KIND:
        out["predict"] = post.format(path="predict", body=json.dumps({"texts": ["a short text to classify"]}))
    elif spec.get("kind") in graph_runtime.LM_KINDS:
        pass  # a masked language model has no serving endpoint yet
    elif spec.get("kind") == graph_runtime.RECORDS_KIND:
        body = {"records": [_example_record(spec.get("inputs") or [])]}
        out["predict"] = post.format(path="predict", body=json.dumps(body))
    elif spec.get("kind") == "image_folder":
        out["predict"] = (
            f"curl -X POST {endpoint}/predict{key} -H 'Content-Type: application/json' "
            f'-d "{{\\"images\\": [\\"$(base64 -w0 image.png)\\"]}}"'
        )
        if spec.get("audio"):
            out["predict_audio"] = (
                f"curl -X POST {endpoint}/predict{key} -H 'Content-Type: application/json' "
                f'-d "{{\\"audio\\": [\\"$(base64 -w0 clip.wav)\\"]}}"'
            )
    else:
        row = {f: 0 for f in spec.get("features") or []}
        out["predict"] = post.format(path="predict", body=json.dumps({"inputs": [row]}))
    return out


def list_deployments() -> list[dict[str, Any]]:
    client = _client()
    out = []
    for c in stack_containers(client):
        version = container_label(c, VERSION_LABEL) or ""
        ports = (c.attrs.get("NetworkSettings", {}).get("Ports") or {}).get(f"{CONTAINER_PORT}/tcp") or []
        port = ports[0]["HostPort"] if ports else None
        out.append(
            {
                "deployment_id": container_label(c, LABEL),
                "container": c.name,
                # Rollout candidates carry their registry version (serving_candidates.py); replicas carry none.
                "role": container_label(c, ROLE_LABEL) or "replica",
                "model_version": int(version) if version.isdigit() else None,
                "restart_count": int(c.attrs.get("RestartCount") or 0),
                "id": c.id[:12],
                "status": c.status,
                "image": (c.image.tags or [c.image.id])[0],
                "endpoint": f"http://localhost:{port}" if port else None,
                "started_at": (c.attrs.get("State") or {}).get("StartedAt"),
            }
        )
    return out


def restart(deployment_id: str) -> dict[str, Any]:
    """Restart every container of a deployment (the Deployments screen's Restart)."""
    client = _client()
    restarted = []
    for c in stack_containers(client, deployment_id):
        c.restart(timeout=RESTART_TIMEOUT_SECONDS)
        restarted.append(c.name)
    return {"deployment_id": deployment_id, "restarted_containers": restarted}


def _replicas_of(client: Any, deployment_id: str) -> list[Any]:
    return [c for c in stack_containers(client, deployment_id) if container_label(c, ROLE_LABEL) != "candidate"]


def stop_containers(deployment_id: str) -> dict[str, Any]:
    """Stop the replicas of a deployment and keep them, their image and their settings (the Deployments screen's Stop).

    Their restart policy is set to ``no`` so a Docker daemon restart does not bring a stopped deployment back."""
    client = _client()
    stopped = []
    for c in _replicas_of(client, deployment_id):
        c.update(restart_policy={"Name": "no"})
        c.stop(timeout=RESTART_TIMEOUT_SECONDS)
        stopped.append(c.name)
    return {"deployment_id": deployment_id, "stopped_containers": stopped}


def start_containers(deployment_id: str, health_timeout: float = 180.0) -> dict[str, Any]:
    """Start the stopped replicas of a deployment again and wait until they answer /health."""
    from backend.core.platform.config import settings

    client = _client()
    replicas = _replicas_of(client, deployment_id)
    for c in replicas:
        c.update(restart_policy={"Name": "unless-stopped"})
        c.start()
    probes = [
        f"http://{c.name}:{CONTAINER_PORT}" if settings.DEPLOY_NETWORK else f"http://localhost:{_published_port(c)}"
        for c in replicas
    ]
    slow = [int(s) for c in replicas if (s := container_label(c, START_LABEL)) and s.isdigit()]
    wait_healthy(replicas, probes, max([health_timeout, *slow]), lambda: False)
    return {"deployment_id": deployment_id, "started_containers": [c.name for c in replicas]}


def undeploy(deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
    import docker.errors

    client = _client()
    removed = []
    for c in stack_containers(client, deployment_id):
        c.remove(force=True)
        removed.append(c.name)
    try:  # the network rollouts create for a deployment's replicas and candidates (serving_candidates.py)
        client.networks.get(network_name(deployment_id)).remove()
    except docker.errors.DockerException as exc:  # usually NotFound: the deployment never had a rollout
        logger.debug("No rollout network to remove for %s: %s", deployment_id, exc)
    if remove_image:
        short = deployment_id.replace("-", "")[:12]
        try:  # the deployment's own image and its rollout candidates' (<prefix><short>:vN, ISS-0267), either name
            tags = [
                t
                for prefix in (IMAGE_PREFIX, LEGACY_IMAGE_PREFIX)
                for image in client.images.list(name=f"{prefix}{short}")
                for t in image.tags
            ]
        except docker.errors.DockerException as exc:
            logger.warning("Could not list the images of deployment %s: %s", deployment_id, exc)
            tags = [f"{IMAGE_PREFIX}{short}:latest"]
        for tag in tags:
            try:
                client.images.remove(tag, force=True)
            except docker.errors.DockerException as exc:  # best effort: the image may be gone or still in use
                logger.warning("Could not remove image %s of deployment %s: %s", tag, deployment_id, exc)
    return {"deployment_id": deployment_id, "removed_containers": removed}
