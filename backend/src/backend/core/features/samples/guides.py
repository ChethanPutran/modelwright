"""The guided projects a user can build step by step, in the order the UI offers them."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import (
    guided,
    guided_galaxies,
    guided_grids,
    guided_jellyfish,
    guided_logbooks,
    guided_storms,
    guided_street,
    guided_wells,
    guided_wildlife,
)
from backend.core.features.samples.catalog import Guide, SampleNotFoundError

GUIDES: list[Guide] = [
    guided.GUIDE,
    guided_wildlife.GUIDE,
    guided_galaxies.GUIDE,
    guided_grids.GUIDE,
    guided_jellyfish.GUIDE,
    guided_logbooks.GUIDE,
    guided_storms.GUIDE,
    guided_street.GUIDE,
    guided_wells.GUIDE,
]
DEFAULT_GUIDE_ID = guided.SAMPLE.id


def guide(guide_id: str) -> Guide:
    """One guide; raises SampleNotFoundError."""
    found = next((g for g in GUIDES if g.sample.id == guide_id), None)
    if found is None:
        raise SampleNotFoundError(f"No guided project {guide_id!r}; see GET /onboarding/tour")
    return found


def guided_projects() -> list[dict[str, Any]]:
    """The guided projects as the UI tells and draws them."""
    return [
        {
            "id": g.sample.id,
            "title": g.sample.title,
            "description": g.sample.description,
            "estimate": g.sample.estimate,
            "picture": g.picture,
            "story": g.story,
            "steps": g.steps,
            "finish": g.finish,
        }
        for g in GUIDES
    ]
