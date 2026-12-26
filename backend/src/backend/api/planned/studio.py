"""Planned contracts: studio screens (docs/design/d21-screen-api-contracts.md).

Every studio route is implemented: custom components, comments, inspections, revisions and experiments
(``api/schemas``) and the Assistant (``api/schemas/assistant.py``). The empty router stays so a new planned studio route has a home.
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()
