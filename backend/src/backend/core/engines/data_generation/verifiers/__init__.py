"""The verifiers, by id, in the catalog's order.

Plugins of kind ``data_verifier`` add verifiers (``register_verifier``), listed after the built-in ones.
"""

from __future__ import annotations

from collections.abc import Callable

from backend.core.engines.data_generation.verifiers.base import Verifier, VerifierSettings, VerifyResult
from backend.core.engines.data_generation.verifiers.checks import VERIFIERS


def register_verifier(verifier: Verifier) -> Callable[[], None]:
    """Add a verifier (a plugin's); returns the undo. A taken id is refused."""
    if verifier.id in VERIFIERS:
        raise ValueError(f"verifier {verifier.id!r} is already registered")
    VERIFIERS[verifier.id] = verifier

    def undo() -> None:
        VERIFIERS.pop(verifier.id, None)

    return undo


__all__ = ["VERIFIERS", "Verifier", "VerifierSettings", "VerifyResult", "register_verifier"]
