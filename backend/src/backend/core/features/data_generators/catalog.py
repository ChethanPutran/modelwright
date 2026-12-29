"""``GET /data-generators/kinds`` and ``/verifiers``: every kind and verifier with its form fields (from the settings
models, like the data-pipeline step catalog), its default document and the run limits. Fields marked ``advanced`` go
under the form's Advanced section."""

from __future__ import annotations

from typing import Any

from backend.core.engines.data_generation import (
    DEFAULT_PREVIEW_ROWS,
    DEFAULT_RUN_ROWS,
    GENERATOR_KINDS,
    MAX_PREVIEW_ROWS,
    MAX_ROWS_PER_RUN,
    VERIFIERS,
    GeneratorKind,
    default_document,
)
from backend.core.engines.data_generation.kinds import KindSettings
from backend.core.features.data_pipelines.steps.base import field_specs
from backend.core.platform.first_party import install_hint, provided

LIMITS = {
    "max_rows": MAX_ROWS_PER_RUN,
    "default_rows": DEFAULT_RUN_ROWS,
    "preview_rows": DEFAULT_PREVIEW_ROWS,
    "max_preview_rows": MAX_PREVIEW_ROWS,
}


def _missing_kinds() -> list[GeneratorKind]:
    """The kinds of first-party plugins that are not installed: listed as unavailable, with the plugin to install.
    An id starts with the modality of what the kind makes."""
    return [
        GeneratorKind(
            id=kind_id,
            name=name,
            modality=kind_id.split(".", 1)[0],
            description=plugin.description,
            settings=KindSettings,
            output="table",
            disabled_note=install_hint(plugin),
        )
        for kind_id, name, plugin in provided("generator")
        if kind_id not in GENERATOR_KINDS
    ]


def kind_catalog() -> list[dict[str, Any]]:
    out = []
    for kind in (*GENERATOR_KINDS.values(), *_missing_kinds()):
        specs = field_specs(kind.settings) if kind.available else []
        out.append(
            {
                "id": kind.id,
                "name": kind.name,
                "modality": kind.modality,
                "description": kind.description,
                "output": kind.output,
                "fields": [s for s in specs if not s.get("advanced")],
                "advanced_fields": [s for s in specs if s.get("advanced")],
                "available": kind.available,
                "disabled_note": kind.disabled_note,
                "warning": kind.warning,
                "calls_model": kind.calls_model,
                "fits_model": kind.fits_model,
                "default_document": default_document(kind) if kind.available else None,
                "limits": LIMITS,
            }
        )
    return out


def verifier_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": v.id,
            "name": v.name,
            "description": v.description,
            "modalities": sorted(v.modalities),
            "default_for": sorted(v.default_for),
            "fields": field_specs(v.settings),
        }
        for v in VERIFIERS.values()
    ]
