"""ISS-0270: the project detail contract accepts every role the identity store hands out."""

from __future__ import annotations

import pytest

from backend.api.schemas.projects import ProjectDetail
from backend.core.tenancy.identity.store import ROLES


@pytest.mark.parametrize("role", list(ROLES))
def test_project_detail_accepts_every_platform_role(role: str) -> None:
    detail = ProjectDetail.model_validate({**ProjectDetail.EXAMPLE, "role": role})
    assert detail.role == role
