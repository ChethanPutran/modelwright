"""Sample projects (d21 "Onboarding", ISS-0107): a project with a small generated dataset, a Model Studio graph
where the sample needs one, and a saved pipeline ready to run. Everything is generated locally; nothing is
downloaded.

Modules: ``data`` (dataset generators), ``catalog`` (the samples), ``starters`` (what a project made
from a pipeline template starts with), ``service`` (creating one).
"""

from backend.core.features.samples.catalog import SAMPLES, SampleNotFoundError, sample_projects
from backend.core.features.samples.service import SampleProjects

__all__ = ["SAMPLES", "SampleNotFoundError", "SampleProjects", "sample_projects"]
