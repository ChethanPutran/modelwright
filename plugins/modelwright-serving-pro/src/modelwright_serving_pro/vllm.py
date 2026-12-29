"""The vLLM runtime: which models it takes, its settings and its image.

The image is vLLM's own, with the model and the server of ``server.py`` in front of vLLM.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime import graph_runtime, prompt_runtime, vlm_runtime
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.runtimes import ServingRuntime

VLLM_VERSION = "0.36.0"  # tested with this one; a new version is a change here
MIN_MEMORY_GB = 8  # vLLM itself takes 2 GB before it holds a model
START_SECONDS = 900  # loading a large model and compiling for it
CAUSAL = ("ForCausalLM", "LMHeadModel")  # how the classes of models that write text are named
OWN_FILES = ("quantized_state_dict", "torch_module", "onnx")  # optimized models whose files only the platform reads

DOCKERFILE = f"""FROM vllm/vllm-openai:v{VLLM_VERSION}
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
WORKDIR /app
RUN useradd --create-home --uid 10001 model
COPY server.py server_metrics.py /app/
COPY model /app/model
USER model
ENV HOME=/home/model
EXPOSE {{port}}
ENTRYPOINT []
CMD ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{{port}}"]
"""


def check(model: Path) -> str:
    """Why vLLM cannot serve the model in this folder, or ""."""
    if graph_runtime.is_graph_model(model):
        return "it was built in Model Studio; serve it with the FastAPI model server"
    if vlm_runtime.is_vlm_model(model):
        return "it reads images; serve it with the FastAPI model server"
    if prompt_runtime.is_prompt_model(model):
        return "it was fine-tuned with a learned prompt or prefix; serve it with the FastAPI model server"
    if not (model / "config.json").is_file():
        return "the folder has no config.json"
    architectures = graph_runtime.read_json(model / "config.json").get("architectures") or []
    if not any(str(name).endswith(CAUSAL) for name in architectures):
        named = ", ".join(map(str, architectures)) or "unknown"
        return f"it takes models that write text, and this one is {named}"
    if graph_runtime.read_json(model / graph_runtime.OPTIMIZATION_FILE).get("format") in OWN_FILES:
        return "it is quantized for the CPU; deploy the model it was made from"
    return ""


def _field(key: str, label: str, type_: str, **more: Any) -> dict[str, Any]:
    info = DeploymentConfig.model_fields[key]
    return {"key": key, "label": label, "type": type_, "default": info.default, "helperText": info.description, **more}


VLLM = ServingRuntime(
    id="vllm",
    label="vLLM (OpenAI-compatible API)",
    check=check,
    server=(files("modelwright_serving_pro") / "server.py").read_text(encoding="utf-8"),
    dockerfile=DOCKERFILE,
    options=("serving_max_length", "serving_gpu_share", "serving_dtype"),
    fields=(
        _field("serving_max_length", "Longest text (tokens, 0 = the model's limit)", "number", min=0, max=1_000_000),
        _field("serving_gpu_share", "Share of the GPU's memory", "number", min=0.05, max=0.98, step=0.05),
        _field(
            "serving_dtype",
            "Number format",
            "select",
            options=[
                {"value": "auto", "label": "As saved"},
                {"value": "bfloat16", "label": "bfloat16"},
                {"value": "float16", "label": "float16"},
                {"value": "float32", "label": "float32"},
            ],
        ),
    ),
    needs_gpu=True,
    start_seconds=START_SECONDS,
    min_memory_gb=MIN_MEMORY_GB,
    shm_size="2g",
)
