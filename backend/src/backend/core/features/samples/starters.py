"""What a new project made from a pipeline template starts with (ISS-0495): the template's own steps, all of them, on
a small generated dataset and with a Model Studio graph sized for it, so the project runs before the user brings data.

A template whose first step collects its own data (the text templates) needs no starter: only its pipeline is made.
"""

from __future__ import annotations

from dataclasses import replace

from backend.core.features.samples.catalog import Sample, sample
from backend.core.features.samples.library import SAMPLES
from backend.core.pipeline.engine import templates

# Settings on top of the template's, per pipeline template id. The title and texts come from the template.
BUILT_IN = len(SAMPLES)  # plugins add theirs after these
_HOUSE_PRICES = sample("house_prices")
_STARTERS: dict[str, Sample] = {
    "image_classifier": sample("shapes"),
    "tabular_classifier": replace(
        _HOUSE_PRICES, settings={**_HOUSE_PRICES.settings, "batch_inference": {"dataset_path": "{dataset}"}}
    ),
    "time_series_forecaster": sample("hourly_load"),
    "keyword_spotting": sample("tones"),
    "preference_tuning": sample("friendly_answers"),
    "rlhf": sample("friendly_answers_rlhf"),
    "reasoning_grpo": sample("sums"),
    "text_to_text": sample("date_formats"),
    "image_generation": sample("shape_painter"),
    "image_captioning": sample("captioned_shapes"),
    "video_classifier": sample("moving_balls"),
    "video_generation": sample("deep_sea_codes"),
    "video_enhancement": sample("sharp_jellyfish"),
    "video_editing": sample("jellyfish_edits"),
    "autoregressive_video": sample("written_jellyfish"),
    "masked_video_generation": sample("filled_in_jellyfish"),
    "video_world_model": sample("rover_world"),
    "audio_generation": sample("small_noises"),
    "sound_effects": sample("described_sounds"),
    "autoregressive_sound": sample("codec_noises"),
    "text_to_speech": sample("talking_robot"),
    "text_to_music": sample("small_tunes"),
    "speech_to_speech": sample("robot_interpreter"),
    "speech_recognition": sample("robot_dictation"),
    "speech_recognition_ctc": sample("robot_dictation_ctc"),
    "symbolic_music": sample("written_tunes"),
    "video_text_data": sample("captioned_clips"),
    "unified_autoregressive": sample("shapes_both_ways"),
    "unified_diffusion": sample("shapes_from_words"),
    "joint_audio_video": sample("bouncing_with_sound"),
    "multimodal_masked": sample("fill_in_shapes"),
}


def _plugin_starter(template_id: str) -> Sample | None:
    """A plugin's template starts with the plugin's own sample for it."""
    return next((s for s in SAMPLES[BUILT_IN:] if s.pipeline_template_id == template_id), None)


def starter(template_id: str) -> Sample:
    """The starting contents for a pipeline template. Raises TemplateNotFound, or ValueError for one that is not
    available yet."""
    template = templates.get_template(template_id)
    if template.disabled:
        raise ValueError(f"Template '{template_id}' is not available yet: {template.disabled_reason}")
    base = _STARTERS.get(template_id) or _plugin_starter(template_id) or Sample(
        id=template_id,
        title="",
        modality=template.modality,
        modality_label=template.modality_label,
        description="",
        data_summary="",
        estimate="",
        pipeline_template_id=template_id,
        generate=None,
    )
    return replace(base, id=template_id, title=template.name, description=template.description, skip=())
