"""The worker's folder (``MW_HOME`` or ``~/.modelwright``): its settings in ``.env`` and its output in ``var/``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, set_key

HOME_ENV = "MW_HOME"
# Settings of this command only; the backend ignores them.
TUNNEL_ENV = "MW_TUNNEL"
JOIN_TOKEN_ENV = "MW_JOIN_TOKEN"
_PRIVATE_FILE = 0o600
_PRIVATE_FOLDER = 0o700


class WorkerError(RuntimeError):
    """Something the user must fix; the message says what to do."""


@dataclass(frozen=True)
class WorkerHome:
    """The folder a worker keeps its settings and output in."""

    path: Path

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> WorkerHome:
        """The same folder as the backend's ``core/platform/config.home_dir`` picks for an installed worker."""
        named = environ.get(HOME_ENV, "").strip()
        return cls(Path(named).expanduser().resolve() if named else Path.home() / ".modelwright")

    @property
    def env_file(self) -> Path:
        return self.path / ".env"

    def create(self, values: Mapping[str, str]) -> None:
        """Create the folder and write ``values`` into ``.env``; other lines of an existing file are kept."""
        self.path.mkdir(mode=_PRIVATE_FOLDER, parents=True, exist_ok=True)
        (self.path / "var").mkdir(exist_ok=True)
        self.env_file.touch(mode=_PRIVATE_FILE, exist_ok=True)
        self.env_file.chmod(_PRIVATE_FILE)  # before any secret is written, also to a file that was there
        for name, value in values.items():
            set_key(self.env_file, name, value)
        self.env_file.chmod(_PRIVATE_FILE)  # set_key replaces the file

    def settings(self) -> dict[str, str]:
        """The values in ``.env``, without empty ones. Raises WorkerError when there is no file."""
        if not self.env_file.is_file():
            raise WorkerError(f"{self.env_file} does not exist. Run 'mw-worker init' first.")
        # No ${...} expansion: a password may hold any character.
        return {name: value for name, value in dotenv_values(self.env_file, interpolate=False).items() if value}

    def environment(self, environ: Mapping[str, str] | None = None) -> dict[str, str]:
        """The environment the worker runs in: ``.env``, then the shell's variables, which win as in the backend."""
        shell = os.environ if environ is None else environ
        merged = {**self.settings(), **shell, HOME_ENV: str(self.path)}
        if not merged.get(JOIN_TOKEN_ENV, "").strip():
            merged.pop(JOIN_TOKEN_ENV, None)  # set but empty would count as a token
        return merged
