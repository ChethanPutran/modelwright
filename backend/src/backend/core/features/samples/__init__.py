"""Sample projects (d21 "Onboarding", ISS-0107): a project with a small generated dataset, a Model Studio graph
where the sample needs one, and a saved pipeline ready to run. Everything is generated locally; nothing is
downloaded.

Modules: ``data``, ``data_language`` and ``data_media`` (dataset generators), ``library`` (the samples), ``catalog``
(what a sample is), ``guided`` and ``guided_wells`` (the projects the user
builds step by step), ``guides`` (their list),
``starters`` (what a project made from a pipeline template starts with), ``service`` (creating one).
"""

from backend.core.features.samples.catalog import SampleNotFoundError, sample_projects
from backend.core.features.samples.guides import DEFAULT_GUIDE_ID, guide, guided_projects
from backend.core.features.samples.library import SAMPLES
from backend.core.features.samples.service import SampleProjects

__all__ = [
    "DEFAULT_GUIDE_ID",
    "SAMPLES",
    "SampleNotFoundError",
    "SampleProjects",
    "guide",
    "guided_projects",
    "sample_projects",
]
