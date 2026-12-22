"""The Hugging Face Hub as a place to store and to read models and datasets (D22, D24).

Three small pieces, all with the network calls injectable so tests run without one:

- ``parse_ref``: ``hf://owner/name`` (or ``hf://owner/name@revision``) names a Hub repository in a model field;
- ``pull_model``: downloads such a repository under ``<runtime>/models/hub`` and returns the local folder, which every
  stage reads like any model folder;
- ``push_folder``: uploads a model or dataset folder to a Hub repository (private by default).

A token is only ever a ``secret://NAME`` reference in a step's settings (``HubTokenMixin``); the value reaches this
module as an argument and is never logged.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

HUB_PREFIX = "hf://"
REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,127}$")
SECRET_REFERENCE = re.compile(r"^secret://[A-Z][A-Z0-9_]*$")
PUSH_IGNORED = ["checkpoints/*", "*.part", ".cache/*"]
PULL_IGNORED = ["*.msgpack", "*.h5", "*.ot", "onnx/*", "*.gguf"]  # other frameworks' copies of the same weights


class HubError(RuntimeError):
    """The Hub refused or could not complete a transfer; the message says what to change."""


@dataclass(frozen=True)
class HubRef:
    repo_id: str
    revision: str | None = None

    @property
    def folder(self) -> str:
        return f"{self.repo_id.replace('/', '__')}@{self.revision or 'main'}".replace("/", "_")


class HubTokenMixin(BaseModel):
    """A config that can read a private Hub repository: ``hub_token`` is a secret reference, never a token."""

    hub_token: str = Field(
        default="",
        description="secret://NAME holding a Hugging Face token: for a private model given as hf://owner/name, "
        "or (Release) to publish to the Hub",
    )

    @field_validator("hub_token")
    @classmethod
    def _reference_only(cls, value: str) -> str:
        value = value.strip()
        if value and not SECRET_REFERENCE.match(value):  # the value is not echoed: it may be a pasted token
            raise ValueError(
                "hub_token must be a secret reference (secret://NAME); store the token on the Secrets screen"
            )
        return value


def parse_ref(value: object) -> HubRef | None:
    """The repository an ``hf://`` value names; None for anything else (a path or a bare model name)."""
    if not isinstance(value, str) or not value.startswith(HUB_PREFIX):
        return None
    body = value[len(HUB_PREFIX) :].strip().rstrip("/")
    repo, _, revision = body.partition("@")
    if not REPO_ID.match(repo) or (revision and not REVISION.match(revision)) or ".." in body:
        raise ValueError(f"'{value}' is not a Hub repository: write hf://owner/name or hf://owner/name@revision")
    return HubRef(repo, revision or None)


def hub_root(runtime_path: str | Path) -> Path:
    return Path(runtime_path) / "models" / "hub"


Downloader = Callable[..., str]


@dataclass(frozen=True)
class Pulled:
    """A repository downloaded at one commit: where it is, and the commit (the revision as the Hub resolved it)."""

    folder: Path
    commit: str


def resolve_commit(ref: HubRef, token: str | None = None, api: Any = None) -> str:
    """The commit a revision (a branch, a tag or none = main) points to now, so the run can say what it used."""
    try:
        if api is None:
            import huggingface_hub  # imported when used

            api = huggingface_hub.HfApi()
        sha = api.model_info(ref.repo_id, revision=ref.revision, token=token or False).sha
    except ImportError as exc:
        raise HubError("Reading from the Hub needs the Python package huggingface_hub") from exc
    except Exception as exc:
        raise HubError(_explain(exc, ref.repo_id, bool(token))) from exc
    if not isinstance(sha, str) or not sha:
        raise HubError(f"Hugging Face did not say which commit {ref.repo_id} is at")
    return sha


def pull_model(
    ref: HubRef,
    runtime_path: str | Path,
    token: str | None = None,
    downloader: Downloader | None = None,
    api: Any = None,
) -> Pulled:
    """Download the repository at the commit its revision points to (an interrupted download resumes) and return the
    folder under ``models/hub`` with that commit. The folder is named by the commit, so two runs at different commits
    do not overwrite each other's files."""
    commit = resolve_commit(ref, token, api)
    target = hub_root(runtime_path) / HubRef(ref.repo_id, commit).folder
    target.mkdir(parents=True, exist_ok=True)
    try:
        if downloader is None:
            import huggingface_hub  # imported when used

            downloader = huggingface_hub.snapshot_download
        downloader(
            repo_id=ref.repo_id,
            revision=commit,
            local_dir=str(target),
            token=token or False,  # False: anonymous, never the server's own token
            ignore_patterns=PULL_IGNORED,
        )
    except ImportError as exc:
        raise HubError("Reading from the Hub needs the Python package huggingface_hub") from exc
    except Exception as exc:
        raise HubError(_explain(exc, ref.repo_id, bool(token))) from exc
    logger.info("Pulled %s at %s to %s", ref.repo_id, commit[:12], target)
    return Pulled(target, commit)


Uploader = Callable[..., Any]


def push_folder(
    repo_id: str,
    folder: Path,
    token: str,
    repo_type: Literal["model", "dataset"] = "model",
    private: bool = True,
    message: str = "Uploaded from Modelwright",
    api: Any = None,
) -> str:
    """Create the repository if needed and upload ``folder`` (a folder, or one file) to it; returns its URL."""
    if not REPO_ID.match(repo_id):
        raise ValueError(f"'{repo_id}' is not a Hub repository id: write owner/name")
    if not folder.exists():
        raise ValueError(f"Nothing to upload: {folder} does not exist")
    if not token:
        raise HubError("Publishing to the Hub needs a token: set 'Hub token' to a secret holding one with write access")
    try:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
        if folder.is_file():
            api.upload_file(
                path_or_fileobj=str(folder),
                path_in_repo=folder.name,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=message,
            )
        else:
            api.upload_folder(
                repo_id=repo_id,
                folder_path=str(folder),
                repo_type=repo_type,
                commit_message=message,
                ignore_patterns=PUSH_IGNORED,
            )
    except ImportError as exc:
        raise HubError("Publishing to the Hub needs the Python package huggingface_hub") from exc
    except Exception as exc:
        raise HubError(_explain(exc, repo_id, True)) from exc
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


def _explain(exc: Exception, repo_id: str, had_token: bool) -> str:
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        hint = (
            "the token may lack access" if had_token else "it is private: set 'Hub token' to a secret holding a token"
        )
        return f"Hugging Face refused {repo_id} ({code}): {hint}"
    if code == HTTPStatus.NOT_FOUND:
        return f"Hugging Face has no repository {repo_id} (or it is private and no token was given)"
    return f"Hugging Face transfer for {repo_id} failed: {type(exc).__name__}"
