"""The plugin's entry point (group ``modelwright.plugins``): the video data types, the templates and samples for clips and
three guided projects, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_video import guided_jellyfish, guided_storms, guided_wildlife
from modelwright_video.modality import VIDEO
from modelwright_video.pipelines import MODALITY_LABELS, PIPELINE_TEMPLATES
from modelwright_video.samples import SAMPLES
from modelwright_video.templates_clips import clip_templates
from modelwright_video.templates_questions import question_templates
from modelwright_video.templates_tokens import token_templates
from modelwright_video.templates_video import video_templates
from modelwright_video.video_text.modality import VIDEO_TEXT


def register(context: PluginContext) -> None:
    context.register_modality(VIDEO)
    context.register_modality(VIDEO_TEXT)
    context.register_content(
        pipeline_templates=PIPELINE_TEMPLATES,
        graph_templates=[*clip_templates(), *question_templates(), *video_templates(), *token_templates()],
        samples=SAMPLES,
        guides=[guided_wildlife.GUIDE, guided_jellyfish.GUIDE, guided_storms.GUIDE],
        modality_labels=MODALITY_LABELS,
    )
