"""The software and hardware a run executes on, captured once per run for its reproducibility record (ISS-0093).

The code version comes from ``BUILD_COMMIT`` when the image was built with it (a Docker image has no ``.git``), else
from ``git rev-parse HEAD`` in the source checkout, else from the installed package version. Package versions are read
from the installed distributions' metadata, so capturing does not import them, except torch, which is imported to see
the device. The result is cached per process; ``capture_environment`` blocks (git, torch import), so call it in a
thread.
"""

from __future__ import annotations

import functools
import logging
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

Device = Literal["cpu", "cuda"]
VersionSource = Literal["build", "git", "package"]

PLATFORM_DISTRIBUTION = "backend"  # the backend's package name in backend/pyproject.toml
RECORDED_PACKAGES = ("torch", "transformers", "peft", "numpy")
GIT_TIMEOUT_SECONDS = 5
SHORT_COMMIT_CHARS = 7


class RunEnvironment(BaseModel):
    """What a run ran on: platform code version, Python and ML package versions, and the device."""

    code_version: str | None = Field(None, description="git commit of the platform, or the package version")
    code_version_source: VersionSource | None = Field(
        None, description="where code_version came from: BUILD_COMMIT, the git checkout, or the package metadata"
    )
    python: str = Field(description="Python version, e.g. '3.12.7'")
    packages: dict[str, str | None] = Field(description="installed version of torch, transformers, peft, numpy")
    device: Device = "cpu"
    gpu_name: str | None = None
    gpu_count: int = 0
    cuda_version: str | None = None
    captured_at: datetime


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("No git commit for the run environment: %s", exc)
        return None
    commit = completed.stdout.strip()
    return commit or None


def _code_version() -> tuple[str | None, VersionSource | None]:
    if settings.BUILD_COMMIT.strip():
        return settings.BUILD_COMMIT.strip(), "build"
    commit = _git_commit()
    if commit:
        return commit, "git"
    version = package_version(PLATFORM_DISTRIBUTION)
    return (version, "package") if version else (None, None)


def _device() -> tuple[Device, str | None, int, str | None]:
    """(device, first GPU's name, GPU count, CUDA version of the torch build)."""
    try:
        import torch
    except ImportError:
        return "cpu", None, 0, None
    cuda_version = getattr(torch.version, "cuda", None)
    if not torch.cuda.is_available():
        return "cpu", None, 0, cuda_version
    count = torch.cuda.device_count()
    return "cuda", torch.cuda.get_device_name(0) if count else None, count, cuda_version


@functools.cache
def _process_environment() -> RunEnvironment:
    code_version, source = _code_version()
    device, gpu_name, gpu_count, cuda_version = _device()
    return RunEnvironment(
        code_version=code_version,
        code_version_source=source,
        python=platform.python_version(),
        packages={name: package_version(name) for name in RECORDED_PACKAGES},
        device=device,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        cuda_version=cuda_version,
        captured_at=datetime.now(UTC),
    )


def capture_environment() -> RunEnvironment:
    """This process's environment, stamped now; everything else is computed once per process."""
    return _process_environment().model_copy(update={"captured_at": datetime.now(UTC)}, deep=True)


def short_commit(code_version: str | None, source: str | None) -> str | None:
    """A git commit shortened for display; a package version is returned as is."""
    if code_version and source in ("build", "git") and len(code_version) > SHORT_COMMIT_CHARS:
        return code_version[:SHORT_COMMIT_CHARS]
    return code_version


def describe_environment(environment: RunEnvironment) -> str:
    """One line for the screens, e.g. 'Python 3.12.7 · torch 2.5.1 · CUDA 12.4 · NVIDIA RTX 4090'."""
    parts = [f"Python {environment.python}"]
    torch_version = environment.packages.get("torch")
    if torch_version:
        parts.append(f"torch {torch_version}")
    if environment.device == "cuda":
        if environment.cuda_version:
            parts.append(f"CUDA {environment.cuda_version}")
        gpus = f"{environment.gpu_count}× " if environment.gpu_count > 1 else ""
        parts.append(f"{gpus}{environment.gpu_name or 'GPU'}")
    else:
        parts.append("CPU")
    return " · ".join(parts)
