"""Content a plugin adds (D27 §5, kind ``content``): pipeline templates, Model Studio graph templates, samples and
guided projects, appended to the built-in lists the galleries read, and the template gallery's groups (modalities)
its templates need, such as "Agents" for reinforcement learning.

Everything is checked before anything is added: ids must be new, pipeline templates must pass the same checks as the
built-in ones, and a sample or guided project may only name templates that exist once the plugin's own are added.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from backend.core.engines.model_studio.templates import TEMPLATES as GRAPH_TEMPLATES
from backend.core.features.samples.catalog import Guide, Sample
from backend.core.features.samples.guides import GUIDES
from backend.core.features.samples.library import SAMPLES
from backend.core.pipeline.engine.template_defs import TemplateDef
from backend.core.pipeline.engine.templates import MODALITY_LABELS, check_templates
from backend.core.pipeline.engine.templates import TEMPLATES as PIPELINE_TEMPLATES
from backend.core.platform.first_party import provider


class ContentError(ValueError):
    """Plugin content that clashes with what is there or does not fit the platform."""


def add_content(
    pipeline_templates: Sequence[TemplateDef],
    graph_templates: Sequence[dict[str, Any]],
    samples: Sequence[Sample],
    guides: Sequence[Guide],
    modality_labels: Mapping[str, str] | None = None,
) -> Callable[[], None]:
    """Add the content; returns the function that removes it again."""
    labels = dict(modality_labels or {})
    problems = _clashes("modality", list(labels), list(MODALITY_LABELS))
    if problems:
        raise ContentError("; ".join(problems))
    MODALITY_LABELS.update(labels)  # the template checks below accept the plugin's own modalities
    problems = _clashes("pipeline template", [t.id for t in pipeline_templates], [t.id for t in PIPELINE_TEMPLATES])
    problems += _clashes("graph template", [t["id"] for t in graph_templates], [t["id"] for t in GRAPH_TEMPLATES])
    known_samples = [s.id for s in SAMPLES] + [g.sample.id for g in GUIDES]
    problems += _clashes("sample", [s.id for s in samples] + [g.sample.id for g in guides], known_samples)
    problems += check_templates(list(pipeline_templates))
    pipelines = {t.id for t in PIPELINE_TEMPLATES} | {t.id for t in pipeline_templates}
    graphs = {t["id"] for t in GRAPH_TEMPLATES} | {t["id"] for t in graph_templates}
    for sample in [*samples, *(g.sample for g in guides)]:
        if sample.pipeline_template_id not in pipelines:
            problems.append(f"sample {sample.id}: no pipeline template {sample.pipeline_template_id!r}")
        for graph in [sample.graph_template, *sample.more_graphs.values()]:
            # One that another first-party plugin brings may come later or not at all; using it then names the plugin.
            if graph and graph not in graphs and provider("graph_template", graph) is None:
                problems.append(f"sample {sample.id}: no graph template {graph!r}")
    if problems:
        for key in labels:
            MODALITY_LABELS.pop(key, None)
        raise ContentError("; ".join(problems))
    added: list[tuple[list[Any], list[Any]]] = [
        (PIPELINE_TEMPLATES, list(pipeline_templates)),
        (GRAPH_TEMPLATES, list(graph_templates)),
        (SAMPLES, list(samples)),
        (GUIDES, list(guides)),
    ]
    for target, items in added:
        target.extend(items)

    def undo() -> None:
        for target, items in added:
            target[:] = [t for t in target if not any(t is item for item in items)]
        for key in labels:
            MODALITY_LABELS.pop(key, None)

    return undo


def _clashes(what: str, new: list[str], existing: list[str]) -> list[str]:
    repeated = sorted({i for i in new if new.count(i) > 1})
    taken = sorted(set(new) & set(existing))
    return [f"{what} {i!r} is listed twice" for i in repeated] + [f"{what} {i!r} is already registered" for i in taken]
