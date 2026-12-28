"""The plugin's entry point (group ``modelwright.plugins``): the audio data types and the templates and samples for
sounds, speech and music, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_audio.audio_text.modality import AUDIO_TEXT
from modelwright_audio.modality import AUDIO
from modelwright_audio.pipelines import MODALITY_LABELS, PIPELINE_TEMPLATES
from modelwright_audio.samples import SAMPLES
from modelwright_audio.templates_joint import joint_templates
from modelwright_audio.templates_sequences import sequence_templates
from modelwright_audio.templates_sound import audio_templates
from modelwright_audio.templates_speech import speech_templates


def register(context: PluginContext) -> None:
    context.register_modality(AUDIO)
    context.register_modality(AUDIO_TEXT)
    context.register_content(
        pipeline_templates=PIPELINE_TEMPLATES,
        graph_templates=[*audio_templates(), *speech_templates(), *sequence_templates(), *joint_templates()],
        samples=SAMPLES,
        modality_labels=MODALITY_LABELS,
    )
