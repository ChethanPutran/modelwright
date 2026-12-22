"""Text from templates: each template is filled with values of its ``{slot}``s, chosen at random per row. A template
written ``label: text with {slot}`` gives its rows that label, so a template set is a small classification dataset."""

from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext

SLOT = re.compile(r"{(\w+)}")
LABELLED = re.compile(r"^\s*([\w-]+)\s*:\s*(.+)$")


class SlotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, pattern=r"^\w+$")
    values: list[str] = Field(min_length=1)


class TemplateSettings(KindSettings):
    templates: list[str] = Field(
        default_factory=lambda: [
            "billing: I was charged twice for {item} this {period}",
            "billing: Why is my {item} invoice higher this {period}?",
            "support: The {item} app crashes when I {action}",
            "support: I cannot {action} in the {item} app",
        ],
        min_length=1,
        max_length=500,
        description="One template per entry; 'label: text' sets the row's label; {slot} is filled from Slots",
        json_schema_extra={"label": "Templates", "type": "tags"},
    )
    slots: list[SlotSpec] = Field(
        default_factory=lambda: [
            SlotSpec(name="item", values=["Pro plan", "team plan", "storage add-on"]),
            SlotSpec(name="period", values=["month", "week", "year"]),
            SlotSpec(name="action", values=["log in", "upload a file", "share a folder"]),
        ],
        max_length=100,
        json_schema_extra={
            "label": "Slots",
            "type": "rows",
            "item_fields": [
                {"key": "name", "label": "Slot", "type": "text"},
                {"key": "values", "label": "Values", "type": "tags"},
            ],
        },
    )
    text_column: str = Field(
        default="text", min_length=1, json_schema_extra={"label": "Text column", "type": "text", "advanced": True}
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text", "advanced": True}
    )

    @model_validator(mode="after")
    def _slots_defined(self) -> TemplateSettings:
        known = {slot.name for slot in self.slots}
        for template in self.templates:
            missing = sorted(set(SLOT.findall(template)) - known)
            if missing:
                raise ValueError(f"template {template!r} uses undefined slot(s) {', '.join(missing)}")
        return self


def generate_templates(s: TemplateSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    rng = np.random.default_rng(ctx.seed)
    parsed = []
    for template in s.templates:
        match = LABELLED.match(template)
        parsed.append((match.group(1), match.group(2)) if match else (None, template))
    values = {slot.name: slot.values for slot in s.slots}
    for index in range(rows):
        if index % 1000 == 0:
            ctx.checkpoint()
        label, template = parsed[int(rng.integers(len(parsed)))]
        text = SLOT.sub(lambda m: values[m.group(1)][int(rng.integers(len(values[m.group(1)])))], template)
        fields = {s.text_column: text}
        if label is not None:
            fields[s.label_column] = label
        yield GeneratedRecord(fields)


KINDS = [
    GeneratorKind(
        id="text.template",
        name="Templates with slots",
        modality="text",
        description="Sentences from templates whose {slots} are filled at random; 'label: ...' templates give labels.",
        settings=TemplateSettings,
        output="table",
        label_field="label_column",
        generate=generate_templates,
    ),
    GeneratorKind(
        id="text.llm",
        name="Written by a language model",
        modality="text",
        description="Examples written by an LLM from a topic taxonomy or a few of your own examples.",
        settings=KindSettings,
        output="table",
        disabled_note="Coming soon (D25 phase 2)",
    ),
]
