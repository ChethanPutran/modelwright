"""
The pipeline stages the UI can build, with their settings forms.

Served at GET /api/v1/pipelines/stages. Options come from what is actually
implemented (scraper registry, tokenizer types, optimization methods,
deployment targets) and defaults come from the stage config models, so the
builder never offers something the backend can't run. Planned-but-missing
options are included with ``disabled: true`` so the roadmap stays visible.

Field schema (what the builder renders):
    key, label, type (text | number | select | multiselect | boolean | slider | artifact),
    options [{value, label, disabled?, note?}], default, min, max, step,
    required, placeholder, helperText, accept (artifact kinds), options_endpoint

Stage schema: id, name, color, fields, advancedFields, produces [{kind, key, label}], and requires: the artifact kinds
some earlier stage of the pipeline must produce before the builder lets this stage be added.
"""

from __future__ import annotations

from collections.abc import Container
from typing import Any, get_args

from pydantic import BaseModel

from backend.core.engines.runs.models import BestRound, Repeat
from backend.core.pipeline.engine.compare_metrics import compare_for

UPSTREAM_DATA = "Empty = output of the previous data step"
UPSTREAM_MODEL = "Empty = output of the previous model step"
COMING_SOON = "coming soon"


def _default(model: type[BaseModel], name: str) -> Any:
    f = model.model_fields[name]
    if f.default_factory is not None:
        return f.get_default(call_default_factory=True)
    return f.default


def _opt(value: str | int, label: str, disabled: bool = False, note: str | None = None) -> dict[str, Any]:
    o: dict[str, Any] = {"value": value, "label": label}
    if disabled:
        o["disabled"] = True
        o["note"] = note or COMING_SOON
    return o


def _field(key: str, label: str, type_: str, **extra: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "type": type_, **{k: v for k, v in extra.items() if v is not None}}


def _number_outputs(prefix: str, labels: dict[str, str]) -> list[dict[str, Any]]:
    """``conditionOutputs`` rows for numeric results: what a later step's ``run_if`` can compare (``<step>.<path>``)."""
    return [{"path": f"{prefix}{key}", "label": label, "type": "number"} for key, label in labels.items()]


# Validation metrics a training step can report (graph: val_*, language model: eval_*), for targets and conditions.
TRAINING_METRICS = {
    "train_loss": "Train loss",
    "eval_loss": "Eval loss (language model)",
    "eval_perplexity": "Eval perplexity (language model)",
    "val_loss": "Validation loss",
    "val_accuracy": "Validation accuracy",
    "val_macro_f1": "Validation macro F1",
    "val_macro_precision": "Validation macro precision",
    "val_macro_recall": "Validation macro recall",
    "val_weighted_f1": "Validation weighted F1",
    "val_rmse": "Validation RMSE",
    "val_mae": "Validation MAE",
    "val_r2": "Validation R²",
}


# ----------------------------------------------------------------- stages


def _missing(kind: str, here: Container[str]) -> list[dict[str, Any]]:
    """The entries of a kind from first-party plugins that are not installed: listed, disabled, with the plugin to install."""
    from backend.core.platform.first_party import install_hint, provided

    return [
        _opt(name, label, disabled=True, note=install_hint(plugin))
        for name, label, plugin in provided(kind)
        if name not in here
    ]


def _data_collection() -> dict[str, Any]:
    from backend.core.engines.data_collection.config import DataCollectionConfig
    from backend.core.engines.data_collection.sources import SCRAPER_CLASSES

    kind_label = {
        "encyclopedia": "encyclopedia",
        "academic": "academic papers",
        "web": "search + crawl",
        "book": "books",
        "dataset": "dataset import",
        "images": "images with captions",
    }
    sources = [_opt(sid, f"{cls.name} ({kind_label.get(cls.kind, cls.kind)})") for sid, cls in SCRAPER_CLASSES.items()]
    sources += _missing("scraper", SCRAPER_CLASSES)
    default_sources = [s for s in ("wikipedia", "arxiv", "web") if s in SCRAPER_CLASSES]
    C = DataCollectionConfig
    return {
        "id": "data_collection",
        "name": "Data collection",
        "color": "#2563eb",
        "produces": [{"kind": "raw_data", "key": "output_path", "label": "Raw Data"}],
        "requires": [],
        "fields": [
            _field("topic", "Topic", "text", placeholder="e.g., machine learning", required=True),
            _field(
                "sources",
                "Scrapers (run in parallel)",
                "multiselect",
                required=True,
                options=sources,
                default=default_sources,
                helperText="Each selected scraper collects an equal share of the limit",
            ),
            _field(
                "limit",
                "Documents Limit",
                "select",
                options=[_opt(str(n), str(n)) for n in (20, 50, 100, 500, 1000)],
                default=str(_default(C, "limit")),
            ),
        ],
        "advancedFields": [
            _field("max_depth", "Web Crawl Depth", "number", min=1, max=5, default=_default(C, "max_depth")),
            _field("timeout", "Request Timeout (seconds)", "number", min=5, max=120, default=_default(C, "timeout")),
            _field(
                "max_concurrency",
                "Parallel Requests per Scraper",
                "number",
                min=1,
                max=16,
                default=_default(C, "max_concurrency"),
            ),
            _field(
                "requests_per_second",
                "Rate Limit per Scraper (req/s)",
                "number",
                min=0.5,
                max=20,
                default=_default(C, "requests_per_second"),
            ),
            _field("image_pages", "Pages to read images from", "text", placeholder="one URL per line (empty = Wikimedia Commons)",
                   helperText=C.model_fields["image_pages"].description, showWhen={"sources": ["images"]}),
            _field("allow_unlicensed", "Keep images with no stated licence", "boolean",
                   default=_default(C, "allow_unlicensed"), helperText=C.model_fields["allow_unlicensed"].description,
                   showWhen={"sources": ["images"]}),
            _field("min_image_side", "Smallest image side (pixels)", "number", min=16, max=4096,
                   default=_default(C, "min_image_side"), showWhen={"sources": ["images"]}),
            _field("image_filter", "Safety filter", "select",
                   options=[_opt("default", "Decode and size only"), _opt("nsfw", "NSFW classifier (loads a Hub model)")],
                   default=_default(C, "image_filter"), helperText=C.model_fields["image_filter"].description,
                   showWhen={"sources": ["images"]}),
            *[
                _field(key, label, "text", default=_default(C, key), placeholder=hint,
                       helperText=C.model_fields[key].description, showWhen={"sources": ["huggingface"]})
                for key, label, hint in (
                    ("hf_dataset", "Hugging Face dataset", "e.g. stanfordnlp/imdb"),
                    ("hf_config", "Dataset configuration", "first one"),
                    ("hf_split", "Split", "train"),
                    ("hf_text_field", "Text column", "longest text column"),
                    ("hub_token", "Hub token (secret://NAME)", "secret://HF_TOKEN"),
                )
            ],
        ],
    }


def _engine_select(engines: list[Any], show_when: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The Engine select of a stage that plugins add engines to (ml/processing_engines.py): none when only the
    built-in engine exists."""
    from backend.core.engines.ml.processing_engines import DEFAULT_ENGINE, DEFAULT_LABEL

    if not engines:
        return []
    options = [_opt(DEFAULT_ENGINE, DEFAULT_LABEL), *[_opt(e.id, e.label) for e in engines]]
    extra = {"showWhen": show_when} if show_when else {}
    help_text = "Engines besides the single process come from plugins and run on compute units of their environment"
    return [_field("engine", "Engine", "select", default=DEFAULT_ENGINE, options=options, helperText=help_text, **extra)]


def _engine_fields(engines: list[Any], show_when: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Each engine's own fields, shown when it is chosen."""
    return [{**f, "showWhen": {**(show_when or {}), "engine": [e.id]}} for e in engines for f in e.fields]


def _preprocessing() -> dict[str, Any]:
    from backend.core.engines.ml.modalities.text.preprocessing_config import PreprocessingConfig as C
    from backend.core.engines.ml.processing_engines import preprocessing_engines

    engines = preprocessing_engines()
    return {
        "id": "preprocessing",
        "name": "Preprocessing",
        "color": "#7c3aed",
        "produces": [{"kind": "clean_data", "key": "output_path", "label": "Preprocessed Data"}],
        "requires": ["raw_data"],
        "fields": [
            _field("input_path", "Input Data", "artifact", accept=["raw_data"], helperText=UPSTREAM_DATA),
            *_engine_select(engines),
            _field(
                "clean_method",
                "Cleaning",
                "select",
                default=_default(C, "clean_method"),
                options=[
                    _opt("standard", "Standard (normalise, strip URLs/citations)"),
                    _opt("advanced", "Advanced (also drop boilerplate lines)"),
                ],
            ),
            _field(
                "chunk_size_words",
                "Chunk size (words)",
                "number",
                min=0,
                max=2000,
                default=_default(C, "chunk_size_words"),
            ),
            _field(
                "validation_split",
                "Validation split",
                "slider",
                min=0,
                max=0.5,
                step=0.05,
                default=_default(C, "validation_split"),
            ),
            _field(
                "test_split",
                "Test split (evaluation only)",
                "slider",
                min=0,
                max=0.4,
                step=0.05,
                default=_default(C, "test_split"),
            ),
        ],
        "advancedFields": [
            _field(
                "dedup_threshold",
                "Near-duplicate threshold (Jaccard)",
                "slider",
                min=0.5,
                max=1,
                step=0.05,
                default=_default(C, "dedup_threshold"),
            ),
            _field(
                "min_doc_length",
                "Minimum document length (chars)",
                "number",
                min=0,
                default=_default(C, "min_doc_length"),
            ),
            _field(
                "chunk_overlap_words",
                "Chunk overlap (words)",
                "number",
                min=0,
                max=500,
                default=_default(C, "chunk_overlap_words"),
            ),
            _field(
                "language",
                "Language filter",
                "select",
                default=_default(C, "language"),
                options=[_opt("en", "English"), _opt("any", "Any (no filter)")],
            ),
            _field("lowercase", "Lowercase text", "boolean", default=_default(C, "lowercase")),
            _field("remove_urls", "Remove URLs / e-mails", "boolean", default=_default(C, "remove_urls")),
            _field("extract_keywords", "Extract keywords", "boolean", default=_default(C, "extract_keywords")),
            _field("extract_entities", "Extract named entities", "boolean", default=_default(C, "extract_entities")),
            _field(
                "remove_stopwords",
                "Remove stopwords (hurts LM training)",
                "boolean",
                default=_default(C, "remove_stopwords"),
            ),
            *_engine_fields(engines),
        ],
    }


def _tokenization() -> dict[str, Any]:
    from backend.core.engines.ml.modalities.text.tokenization_config import TokenizationConfig as C
    from backend.core.engines.ml.modalities.text.tokenizer import SUPPORTED

    labels = {
        "bpe": "Byte-level BPE (GPT-style)",
        "wordpiece": "WordPiece (BERT-style)",
        "unigram": "Unigram (SentencePiece-style)",
    }
    return {
        "id": "tokenization",
        "name": "Tokenization",
        "color": "#0ea5e9",
        "produces": [{"kind": "tokenizer", "key": "output_path", "label": "Tokenizer"}],
        "requires": ["clean_data"],
        "fields": [
            _field(
                "tokenizer_type",
                "Tokenizer Type",
                "select",
                default="bpe",
                options=[_opt(t, labels.get(t, t)) for t in SUPPORTED],
            ),
            _field(
                "vocab_size",
                "Vocabulary Size",
                "select",
                default=str(_default(C, "vocab_size")),
                options=[_opt(str(n), str(n)) for n in (2000, 4000, 8000, 16000, 32000, 50000)],
            ),
            _field("corpus_path", "Corpus", "artifact", accept=["clean_data", "raw_data"], helperText=UPSTREAM_DATA),
        ],
        "advancedFields": [
            _field("min_frequency", "Minimum merge frequency", "number", min=1, default=_default(C, "min_frequency")),
            _field("lowercase", "Lowercase", "boolean", default=_default(C, "lowercase")),
        ],
    }


LM_FAMILIES = ["gpt", "bert"]
GRAPH_FAMILY = "graph"
COMPONENTS_FAMILY = "components"  # a run assembled from components a plugin brings (D29 §5)


def _components(kind: str) -> list[dict[str, Any]]:
    from backend.core.engines.ml.components import of_kind

    return [_opt(spec.name, spec.label) for spec in of_kind(kind)]  # type: ignore[arg-type]


def _missing_modalities() -> list[dict[str, Any]]:
    """The data types of first-party plugins that are not installed: listed, disabled, with the plugin to install."""
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.platform.first_party import install_hint, provided

    return [
        _opt(name, label, disabled=True, note=install_hint(plugin))
        for name, label, plugin in provided("modality")
        if name not in MODALITIES
    ]


def _missing_programs() -> list[dict[str, Any]]:
    """The training programs of first-party plugins that are not installed, disabled, with the plugin to install."""
    from backend.core.engines.ml.training.programs import PROGRAMS
    from backend.core.platform.first_party import install_hint, provided

    return [
        _opt(name, label, disabled=True, note=install_hint(plugin))
        for name, label, plugin in provided("training_program")
        if name not in PROGRAMS
    ]


def _missing_backend(name: str) -> dict[str, Any]:
    """Marks an option as disabled, with the plugin to install, when its training backend is not here."""
    from backend.core.engines.ml.backends import BACKENDS
    from backend.core.platform.first_party import install_hint, provider

    plugin = provider("training_backend", name)
    return {"disabled": True, "note": install_hint(plugin)} if plugin is not None and name not in BACKENDS else {}


def _featurize() -> dict[str, Any]:
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig as C
    from backend.core.engines.ml.processing_engines import featurize_engines

    engines = featurize_engines()

    modalities = [MODALITIES.get(n) for n in MODALITIES]
    text = {"modality": ["text"]}
    tabular = {"modality": ["tabular"]}
    ts = {"modality": ["timeseries"]}  # each featurizer's fields show only for its modality
    image = {"modality": ["image"]}
    audio = {"modality": ["audio"]}
    video = {"modality": ["video"]}
    clip_pairs = {"modality": ["video_text"]}
    audio_pairs = {"modality": ["audio_text"]}
    audio_clips = {"modality": ["audio_text", "multimodal"]}
    typed_parts = {"modality": ["multimodal"]}
    captioned = {"modality": ["image_text", "video_text", "multimodal"]}
    engine_data = {"modality": sorted({m for e in engines for m in e.featurize})}  # data types an added engine runs
    boxed = {"modality": ["image_text", "image_annotation", "multimodal"]}
    paired = {"modality": ["image_text", "video_text", "audio_text", "multimodal", "image_annotation"]}
    splitting = {"modality": ["tabular", "image_text", "video_text", "audio_text", "multimodal", "image_annotation"]}
    clouds = {"modality": ["point_cloud"]}
    shapes = {"modality": ["point_cloud", "graph"]}
    return {
        "id": "featurize",
        "name": "Featurize",
        "color": "#0d9488",
        "produces": [
            {"kind": "clean_data", "key": "output_path", "label": "Featurized Data"},
            {"kind": "normalization", "key": "normalization_path", "label": "Feature statistics"},
        ],
        "requires": ["raw_data"],
        "fields": [
            _field(
                "modality",
                "Data type",
                "select",
                # the config's default, unless its plugin is not installed; the form always sends the value it shows
                default=_default(C, "modality") if _default(C, "modality") in MODALITIES else "tabular",
                options=[_opt(m.name, m.label, disabled=m.featurize is None) for m in modalities] + _missing_modalities(),
                helperText="Text fits a tokenizer on the train split, like the Tokenization step",
            ),
            _field("dataset_path", "Input Data", "artifact", accept=["raw_data", "clean_data"], helperText=UPSTREAM_DATA),
            _field(
                "tokenizer_type", "Tokenizer", "select", default=_default(C, "tokenizer_type"), showWhen=text,
                options=[_opt("bpe", "BPE"), _opt("wordpiece", "WordPiece"), _opt("unigram", "Unigram")],
                helperText=C.model_fields["tokenizer_type"].description,
            ),
            _field(
                "vocab_size", "Vocabulary size", "number", min=100, max=200000, default=_default(C, "vocab_size"),
                showWhen=text,
            ),
            _field(
                "target_column", "Column to predict", "text", placeholder="empty = the last numeric column", showWhen=ts,
                columns="one",
            ),
            _field(
                "target_column", "Target column", "text", placeholder="empty = the last column", showWhen=tabular,
                helperText="Left out of the statistics", columns="one",
            ),
            _field(
                "validation_split", "Held-out share", "number", min=0, max=0.9, step=0.05,
                default=_default(C, "validation_split"), showWhen=splitting,
                helperText=C.model_fields["validation_split"].description,
            ),
            _field(
                "time_column", "Time column", "text", placeholder="empty = rows are already in time order", showWhen=ts,
                columns="one",
            ),
            _field(
                "window_size", "Window (steps)", "number", min=2, max=4096, default=_default(C, "window_size"), showWhen=ts
            ),
            _field(
                "horizon", "Horizon (steps ahead)", "number", min=1, max=1024, default=_default(C, "horizon"), showWhen=ts
            ),
            _field(
                "horizon_steps",
                "Steps to predict",
                "number",
                min=1,
                max=256,
                default=_default(C, "horizon_steps"),
                helperText="More than 1 predicts that many consecutive steps (columns target__h1..)",
                showWhen=ts,
            ),
            _field(
                "image_size", "Image size (px)", "number", min=8, max=1024, default=_default(C, "image_size"),
                showWhen=image,
            ),
            *_engine_select(engines, engine_data),
            *(f for e in engines for f in _engine_fields([e], {"modality": sorted(e.featurize)})),
            _field(
                "max_image_side", "Largest image side (px)", "number", min=32, max=2048,
                default=_default(C, "max_image_side"), showWhen=boxed,
                helperText=C.model_fields["max_image_side"].description,
            ),
            _field(
                "max_caption_chars", "Longest caption (characters)", "number", min=16, max=5000,
                default=_default(C, "max_caption_chars"), showWhen=captioned,
                helperText=C.model_fields["max_caption_chars"].description,
            ),
            _field(
                "max_audio_seconds", "Longest clip (seconds)", "number", min=1, max=3600,
                default=_default(C, "max_audio_seconds"), showWhen=audio_clips,
                helperText=C.model_fields["max_audio_seconds"].description,
            ),
            _field(
                "multimodal_rows", "Rows kept", "select", default=_default(C, "multimodal_rows"), showWhen=typed_parts,
                options=[_opt("all", "All rows"), _opt("one_image_and_text", "One image and text (trainable by a VLM)")],
                helperText=C.model_fields["multimodal_rows"].description,
            ),
            _field(
                "max_transcript_chars", "Longest transcript (characters)", "number", min=16, max=20000,
                default=_default(C, "max_transcript_chars"), showWhen=audio_pairs,
                helperText=C.model_fields["max_transcript_chars"].description,
            ),
            _field(
                "max_video_seconds", "Longest clip (seconds)", "number", min=1, max=3600,
                default=_default(C, "max_video_seconds"), showWhen=clip_pairs,
                helperText=C.model_fields["max_video_seconds"].description,
            ),
            _field("grayscale", "Grayscale", "boolean", default=_default(C, "grayscale"), showWhen=image),
            _field(
                "augment_copies", "Augmented copies per image", "number", min=0, max=10,
                default=_default(C, "augment_copies"), showWhen=image,
            ),
            _field(
                "sample_rate",
                "Sample rate (Hz)",
                "number",
                min=1000,
                max=96000,
                default=_default(C, "sample_rate"),
                showWhen=audio,
            ),
            _field(
                "clip_seconds",
                "Clip length (seconds)",
                "number",
                min=0.1,
                max=60,
                step=0.1,
                default=_default(C, "clip_seconds"),
                showWhen=audio,
            ),
            _field(
                "n_points", "Points per cloud", "number", min=16, max=65536, default=_default(C, "n_points"),
                showWhen=clouds, helperText=C.model_fields["n_points"].description,
            ),
            _field(
                "radial_bins", "Histogram bins", "number", min=2, max=64, default=_default(C, "radial_bins"),
                showWhen=shapes, helperText=C.model_fields["radial_bins"].description,
            ),
            _field(
                "frames_per_clip",
                "Frames per clip",
                "number",
                min=1,
                max=256,
                default=_default(C, "frames_per_clip"),
                showWhen=video,
                helperText="Evenly spaced; each frame becomes an image of the clip's class",
            ),
            _field(
                "frame_size",
                "Frame size (pixels)",
                "number",
                min=8,
                max=1024,
                default=_default(C, "frame_size"),
                showWhen=video,
            ),
        ],
        "advancedFields": [
            _field("min_frequency", "Minimum pair frequency", "number", min=1, default=_default(C, "min_frequency"), showWhen=text),
            _field("lowercase", "Lowercase", "boolean", default=_default(C, "lowercase"), showWhen=text),
            _field("text_field", "Text field", "text", default="", placeholder="content or text", showWhen=text),
            _field("stride", "Stride", "number", min=1, max=4096, default=_default(C, "stride"), showWhen=ts),
            _field("flip", "Random horizontal flip", "boolean", default=_default(C, "flip"), showWhen=image),
            _field(
                "rotate_degrees", "Random rotation (degrees)", "number", min=0, max=45,
                default=_default(C, "rotate_degrees"), showWhen=image,
            ),
            _field(
                "seed", "Split seed", "number", min=0, default=_default(C, "seed"), showWhen=paired,
                helperText="Fixes which images or clips go to the validation split",
            ),
            _field("seed", "Augmentation seed", "number", min=0, default=_default(C, "seed"), showWhen=image),
            _field("n_mels", "Mel bands", "number", min=8, max=256, default=_default(C, "n_mels"), showWhen=audio),
        ],
    }


def _training() -> dict[str, Any]:
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.tasks import TASKS
    from backend.core.engines.ml.training.config import TrainingConfig as C
    from backend.core.engines.ml.training.programs import LATENT_PROGRAMS, MULTIMODAL_PROGRAMS, PROGRAMS
    from backend.core.pipeline.engine.run_insights import METRIC_LABELS as RETENTION_METRICS

    lm = {"model_type": LM_FAMILIES}
    graph = {"model_type": [GRAPH_FAMILY]}
    vlm = {"model_type": ["vlm"]}
    # families that train on several processes or GPUs
    multi_process = {"model_type": [*LM_FAMILIES, GRAPH_FAMILY, "vlm", COMPONENTS_FAMILY]}
    assembled = {"model_type": [COMPONENTS_FAMILY]}
    # an assembled run takes its data type and task from its components
    not_assembled = {"model_type": [*LM_FAMILIES, GRAPH_FAMILY, "t5", "vit", "vlm"]}
    own_retention = {"checkpoint_retention": ["step"]}
    modalities = [MODALITIES.get(n) for n in MODALITIES]
    return {
        "id": "training",
        "name": "Training",
        "color": "#ea580c",
        "produces": [{"kind": "model", "key": "model_path", "label": "Trained Model"}],
        "requires": ["clean_data"],
        "conditionOutputs": [
            {"path": "target_met", "label": "Target metric reached", "type": "boolean"},
            *_number_outputs("metrics.", TRAINING_METRICS),
        ],
        # The step holds its input data, its model and the recipe; the hyperparameters (advancedFields) are a recipe's
        # settings, kept in the catalog because the recipe form and its validation are built from it (D22 §4.1).
        "settingsFromRecipe": True,
        "fields": [
            _field(
                "modality",
                "Data type",
                "select",
                default=_default(C, "modality"),
                showWhen=not_assembled,
                options=[_opt(m.name, m.label, disabled=not (m.available and m.trainable)) for m in modalities]
                + _missing_modalities(),
                helperText="What the data is; the other options appear as each data type is built",
            ),
            _field(
                "learning_task",
                "Task",
                "select",
                default=_default(C, "learning_task"),
                showWhen=not_assembled,
                options=[_opt("", "Infer from the model and data")]
                + [_opt(t.name, t.label) for t in map(TASKS.get, TASKS)],
                helperText="What is predicted; metrics and the served route follow from it",
            ),
            _field(
                "model_type",
                "Model family",
                "select",
                default="gpt",
                required=True,
                options=[
                    _opt("gpt", "GPT (causal LM, generates text)"),
                    _opt("bert", "BERT (masked LM, encoder)"),
                    _opt(GRAPH_FAMILY, "Custom graph (Model Studio)"),
                    _opt("t5", "T5 / BART (encoder-decoder)", disabled=True),
                    _opt("vit", "Vision Transformer", disabled=True),
                    _opt("vlm", "Vision-language model (LoRA fine-tune; image and caption data)", **_missing_backend("hf-vlm")),
                    # Listed once a plugin brings a source and a model to assemble.
                    *(
                        [_opt(COMPONENTS_FAMILY, "Custom components (from plugins)")]
                        if _components("source") and _components("model")
                        else []
                    ),
                ],
            ),
            _field("data_source", "Source", "select", showWhen=assembled, options=_components("source"),
                   helperText=C.model_fields["data_source"].description),
            _field("preprocess_components", "Preprocessing", "multiselect", default=[], showWhen=assembled,
                   options=_components("preprocess"),
                   helperText=C.model_fields["preprocess_components"].description),
            _field("model_component", "Model", "select", showWhen=assembled, options=_components("model"),
                   helperText=C.model_fields["model_component"].description),
            _field("loss_component", "Loss", "select", default=_default(C, "loss_component"), showWhen=assembled,
                   options=_components("loss"), helperText=C.model_fields["loss_component"].description),
            _field("metric_components", "Metrics", "multiselect", default=[], showWhen=assembled,
                   options=_components("metric"), helperText=C.model_fields["metric_components"].description),
            _field("decode_component", "Answer", "select", default=_default(C, "decode_component"), showWhen=assembled,
                   options=[_opt("", "Class probabilities or numbers"), *_components("decode")],
                   helperText=C.model_fields["decode_component"].description),
            _field("shuffle_buffer", "Shuffle buffer", "number", min=1, default=_default(C, "shuffle_buffer"), showWhen=assembled,
                   helperText=C.model_fields["shuffle_buffer"].description),
            _field("component_options", "Component settings", "text", default=_default(C, "component_options"),
                   showWhen=assembled, helperText=C.model_fields["component_options"].description, columns="one"),
            _field(
                "graph_artifact",
                "Graph from a Model Graph step",
                "artifact",
                accept=["model_graph"],
                showWhen=graph,
                helperText="A pinned revision from an upstream Model Graph step; when set it wins over the graph below",
            ),
            _field(
                "normalization_path",
                "Fitted feature statistics",
                "artifact",
                accept=["normalization"],
                showWhen=graph,
                helperText="From a Featurize step on tabular data; empty fits them on the train split here",
            ),
            _field(
                "model_graph",
                "Model Studio graph",
                "select",
                showWhen=graph,
                optionsUrl="/model-graphs",
                optionsValue="id",
                optionsLabel="name",
                helperText="Design and save it under Model Studio; its input and output shapes must fit the data. "
                "Leave empty when a Model Graph step feeds this one",
            ),
            _field(
                "graph_task",
                "Task",
                "select",
                default=_default(C, "graph_task"),
                showWhen=graph,
                options=[
                    _opt("auto", "Auto (from the target column)"),
                    _opt("classification", "Classification (cross-entropy)"),
                    _opt("regression", "Regression (MSE)"),
                    *[_opt(p.name, f"{p.label}: {p.summary}", disabled=not p.available)
                      for p in map(PROGRAMS.get, PROGRAMS) if p.name != "supervised"],
                    *_missing_programs(),
                ],
            ),
            _field(
                "latent_space", "Generate in a latent space", "boolean", default=_default(C, "latent_space"),
                showWhen={**graph, "graph_task": list(LATENT_PROGRAMS)}, helperText=C.model_fields["latent_space"].description,
            ),
            _field(
                "autoencoder", "Autoencoder", "artifact", accept=["model"],
                showWhen={**graph, "graph_task": list(LATENT_PROGRAMS), "latent_space": [True]},
                helperText=C.model_fields["autoencoder"].description,
            ),
            _field(
                "second_autoencoder", "Second tokenizer", "artifact", accept=["model"],
                showWhen={**graph, "graph_task": list(MULTIMODAL_PROGRAMS), "latent_space": [True]},
                helperText=C.model_fields["second_autoencoder"].description,
            ),
            _field(
                "program_options", "Program settings", "text", default=_default(C, "program_options"), showWhen=graph,
                helperText=C.model_fields["program_options"].description, columns="one",
            ),
            _field(
                "target_column",
                "Target column",
                "text",
                showWhen=graph,
                columns="one",
                placeholder="empty = last column (CSV / Parquet); image folders use sub-folder names",
            ),
            _field(
                "init",
                "Start from",
                "select",
                default=_default(C, "init"),
                showWhen=lm,
                options=[
                    _opt("auto", "Auto (scratch if a tokenizer step is upstream)"),
                    _opt("scratch", "Scratch (new small model)"),
                    _opt("pretrained", "Pretrained model"),
                ],
            ),
            _field(
                "model_name",
                "Pretrained model / tokenizer",
                "text",
                showWhen=lm,
                placeholder="e.g., distilgpt2 (empty = from scratch with the pipeline tokenizer)",
            ),
            _field(
                "model_name",
                "Pretrained vision-language model",
                "text",
                showWhen=vlm,
                placeholder="e.g., HuggingFaceTB/SmolVLM-256M-Instruct, or a local folder",
                helperText="Any image-text-to-text model with a processor; the vision encoder stays frozen",
                columns="one",
            ),
            _field("vlm_prompt", "Prompt", "text", default=_default(C, "vlm_prompt"), showWhen=vlm, columns="one",
                   helperText=C.model_fields["vlm_prompt"].description),
            _field("lora_r", "LoRA rank", "number", min=1, max=256, default=_default(C, "lora_r"), showWhen=vlm,
                   helperText=C.model_fields["lora_r"].description),
            _field("train_projector", "Train the projector", "boolean", default=_default(C, "train_projector"),
                   showWhen=vlm, helperText=C.model_fields["train_projector"].description),
            _field(
                "dataset_path",
                "Training Dataset",
                "artifact",
                accept=["clean_data", "raw_data"],
                helperText=UPSTREAM_DATA + " (custom graphs: a CSV / Parquet / JSONL file or an image folder)",
            ),
            _field(
                "recipe",
                "Recipe",
                "select",
                optionsUrl="/recipes",
                optionsValue="id",
                optionsLabel="name",
                allowEmpty=True,
                emptyLabel="None: the settings on this step",
                placeholder="rc_… (empty = the settings on this step)",
                helperText="Its settings, model and dataset are applied when the run starts and replace the values here",
            ),
            _field(
                "recipe_revision",
                "Recipe revision",
                "text",
                default=_default(C, "recipe_revision"),
                helperText="latest, or a revision number to pin",
            ),
        ],
        "advancedFields": [
            _field("max_steps", "Max steps (0 = use epochs)", "number", min=0, default=_default(C, "max_steps")),
            _field("num_epochs", "Epochs", "number", min=1, default=_default(C, "num_epochs"),
                   max=next(m.le for m in C.model_fields["num_epochs"].metadata if type(m).__name__ == "Le")),
            _field(
                "batch_size",
                "Batch Size",
                "select",
                default=str(_default(C, "batch_size")),
                options=[_opt(str(n), str(n)) for n in (2, 4, 8, 16, 32, 64, 128)],
            ),
            _field("learning_rate", "Learning Rate", "number", step=0.00001, default=0.0005),
            _field(
                "optimizer",
                "Optimizer",
                "select",
                default=_default(C, "optimizer"),
                options=[
                    _opt("adamw", "AdamW"),
                    _opt("adam", "Adam"),
                    _opt("sgd", "SGD (momentum 0.9)"),
                    _opt("rmsprop", "RMSprop"),
                    _opt("adagrad", "Adagrad"),
                    _opt("adamax", "Adamax"),
                    _opt("nadam", "NAdam"),
                    _opt("radam", "RAdam"),
                    _opt("muon", "Muon (AdamW for all but matrices)"),
                    _opt("adafactor", "Adafactor (language models)"),
                ],
            ),
            _field(
                "weight_decay", "Weight decay", "number", min=0, max=1, step=0.001,
                default=_default(C, "weight_decay"),
            ),
            _field(
                "scheduler",
                "LR schedule",
                "select",
                default=_default(C, "scheduler"),
                options=[_opt("cosine", "Cosine"), _opt("linear", "Linear"), _opt("constant", "Constant")],
            ),
            _field(
                "warmup_ratio", "Warmup share of steps", "number", min=0, max=0.5, step=0.01,
                default=_default(C, "warmup_ratio"), showWhen=lm,
            ),
            _field(
                "grad_clip", "Gradient clip (0 = off)", "number", min=0, max=100, step=0.1,
                default=_default(C, "grad_clip"),
            ),
            _field(
                "early_stopping_patience", "Early stopping patience (validations, 0 = off)", "number", min=0, max=100,
                default=_default(C, "early_stopping_patience"),
                helperText=C.model_fields["early_stopping_patience"].description,
            ),
            _field(
                "target_metric", "Stop when metric reaches target", "select", default=_default(C, "target_metric"),
                helperText=C.model_fields["target_metric"].description,
                options=[_opt("", "No target"), *(
                    _opt(key, TRAINING_METRICS[key]) for key in get_args(C.model_fields["target_metric"].annotation) if key
                )],
            ),
            _field(
                "target_op", "Target comparison", "select", default=_default(C, "target_op"),
                options=[_opt("<=", "at most"), _opt(">=", "at least")],
            ),
            _field(
                "target_value", "Target value", "number", step=0.01, default=_default(C, "target_value"),
            ),
            _field(
                "mixed_precision",
                "Mixed precision",
                "select",
                default=_default(C, "mixed_precision"),
                helperText=C.model_fields["mixed_precision"].description,
                options=[_opt("no", "Off (fp32)"), _opt("bf16", "bf16"), _opt("fp16", "fp16 (GPU)")],
            ),
            _field(
                "gradient_accumulation_steps", "Gradient accumulation (batches per update)", "number", min=1, max=128,
                default=_default(C, "gradient_accumulation_steps"),
            ),
            _field(
                "gradient_checkpointing", "Save memory (gradient checkpointing)", "boolean", showWhen=lm,
                default=_default(C, "gradient_checkpointing"), helperText=C.model_fields["gradient_checkpointing"].description,
            ),
            _field(
                "ema_decay", "EMA decay (0 = off)", "number", min=0, max=0.99999, step=0.001,
                default=_default(C, "ema_decay"), helperText=C.model_fields["ema_decay"].description,
            ),
            _field(
                "no_decay_bias_norm", "No weight decay on biases and norms", "boolean",
                default=_default(C, "no_decay_bias_norm"), helperText=C.model_fields["no_decay_bias_norm"].description,
            ),
            _field(
                "lr_multipliers", "Learning-rate multipliers per parameter group", "text",
                default=_default(C, "lr_multipliers"), helperText=C.model_fields["lr_multipliers"].description,
                columns="one",
            ),
            _field(
                "deterministic", "Deterministic algorithms", "boolean", default=_default(C, "deterministic"),
                helperText=C.model_fields["deterministic"].description,
            ),
            _field(
                "distributed_strategy", "Distributed training", "select", default=_default(C, "distributed_strategy"),
                helperText=C.model_fields["distributed_strategy"].description, showWhen=multi_process,
                options=[_opt("none", "Single process"), _opt("ddp", "DDP (data parallel)"),
                         _opt("fsdp", "FSDP (sharded)"),
                         _opt("deepspeed", "DeepSpeed (ZeRO)",
                              note="Runs in its own engine environment")],
            ),
            _field(
                "zero_stage", "ZeRO stage", "select", default=_default(C, "zero_stage"),
                helperText=C.model_fields["zero_stage"].description, showWhen=multi_process,
                options=[_opt(1, "1 (optimizer state)"), _opt(2, "2 (optimizer state and gradients)")],
            ),
            _field(
                "num_processes", "Processes on this node (one per GPU)", "number", min=1, max=64,
                default=_default(C, "num_processes"), showWhen=multi_process,
            ),
            _field(
                "num_nodes", "Nodes", "number", min=1, max=64, default=_default(C, "num_nodes"), showWhen=multi_process,
                helperText=C.model_fields["num_nodes"].description,
            ),
            _field(
                "node_rank", "This node's rank", "number", min=0, max=63, default=_default(C, "node_rank"),
                showWhen=multi_process, helperText=C.model_fields["node_rank"].description,
            ),
            _field(
                "master_addr", "Master address (multi-node)", "text", default=_default(C, "master_addr"), showWhen=multi_process,
            ),
            _field(
                "master_port", "Master port (multi-node)", "number", min=1024, max=65535,
                default=_default(C, "master_port"), showWhen=multi_process,
            ),
            _field(
                "distributed_backend", "Distributed backend", "select", default=_default(C, "distributed_backend"),
                showWhen=multi_process, options=[_opt("auto", "Auto"), _opt("nccl", "NCCL (GPU)"), _opt("gloo", "Gloo (CPU)")],
            ),
            _field(
                "checkpoint_steps", "Checkpoint every N steps (0 = on stop only)", "number", min=0,
                default=_default(C, "checkpoint_steps"), showWhen=lm,
            ),
            _field(
                "checkpoint_every_epochs", "Checkpoint every N epochs (0 = on stop only)", "number", min=0, max=1000,
                default=_default(C, "checkpoint_every_epochs"), showWhen=graph,
                helperText=C.model_fields["checkpoint_every_epochs"].description,
            ),
            _field(
                "save_total_limit", "Checkpoints kept while training", "number", min=1, max=50,
                default=_default(C, "save_total_limit"), showWhen=lm,
                helperText=C.model_fields["save_total_limit"].description,
            ),
            _field(
                "checkpoint_retention", "Checkpoints kept after the step", "select",
                default=_default(C, "checkpoint_retention"),
                options=[_opt("project", "Project policy (Checkpoints screen)"), _opt("step", "This step's settings")],
                helperText=C.model_fields["checkpoint_retention"].description,
            ),
            _field(
                "keep_best", "Keep the best N checkpoints", "number", min=0, max=50,
                default=_default(C, "keep_best"), showWhen=own_retention,
                helperText=C.model_fields["keep_best"].description,
            ),
            _field(
                "keep_best_metric", "Rank checkpoints by", "select", default=_default(C, "keep_best_metric"),
                options=[_opt(k, v) for k, v in RETENTION_METRICS.items()], showWhen=own_retention,
                helperText=C.model_fields["keep_best_metric"].description,
            ),
            _field(
                "keep_last", "Keep the newest checkpoint", "boolean", default=_default(C, "keep_last"),
                showWhen=own_retention, helperText=C.model_fields["keep_last"].description,
            ),
            _field(
                "distillation", "Learn from a teacher", "select", default=_default(C, "distillation"), showWhen=graph,
                options=[
                    _opt("off", "Off"),
                    _opt("logits", "Match a trained model's answers"),
                    _opt("features", "Match a trained model's layer"),
                    _opt("self", "Match an average of itself"),
                ],
                helperText=C.model_fields["distillation"].description,
            ),
            _field(
                "teacher_model", "Teacher model", "artifact", accept=["model"],
                showWhen={**graph, "distillation": ["logits", "features"]},
                helperText=C.model_fields["teacher_model"].description,
            ),
            _field(
                "distill_features", "Layers to match", "text", default=_default(C, "distill_features"),
                showWhen={**graph, "distillation": ["features"]},
                helperText=C.model_fields["distill_features"].description,
            ),
            _field(
                "distill_alpha", "Weight of the teacher", "number", min=0.05, max=1, step=0.05,
                default=_default(C, "distill_alpha"), showWhen={**graph, "distillation": ["logits", "features", "self"]},
                helperText=C.model_fields["distill_alpha"].description,
            ),
            _field(
                "distill_temperature", "Temperature", "number", min=0.5, max=100, step=0.5,
                default=_default(C, "distill_temperature"), showWhen={**graph, "distillation": ["logits", "self"]},
                helperText=C.model_fields["distill_temperature"].description,
            ),
            _field(
                "distill_decay", "Teacher's averaging", "number", min=0.5, max=0.9999, step=0.01,
                default=_default(C, "distill_decay"), showWhen={**graph, "distillation": ["self"]},
                helperText=C.model_fields["distill_decay"].description,
            ),
            _field(
                "cv_folds", "Cross-validation folds (estimator graphs, 0 = off)", "number", min=0, max=20,
                default=_default(C, "cv_folds"), showWhen=graph,
                helperText=C.model_fields["cv_folds"].description,
            ),
            _field(
                "resume_from", "Resume from (output folder of a stopped run)", "text",
                default=_default(C, "resume_from"),
                helperText=C.model_fields["resume_from"].description,
            ),
            _field(
                "validation_split", "Validation split", "number", min=0, max=0.5, step=0.05,
                default=_default(C, "validation_split"), showWhen=graph,
            ),
            _field(
                "seed", "Seed", "number", min=0, default=_default(C, "seed"),
                helperText=C.model_fields["seed"].description,
            ),
            _field(
                "data_seed", "Data split seed", "number", min=0, default=None, showWhen=graph,
                helperText=C.model_fields["data_seed"].description,
            ),
            _field(
                "max_length", "Tokens per block", "number", min=16, max=2048,
                default=_default(C, "max_length"), showWhen=lm,
            ),
            _field("n_layer", "Layers (scratch)", "number", min=1, max=24, default=_default(C, "n_layer"), showWhen=lm),
            _field(
                "n_head", "Attention heads (scratch)", "number", min=1, max=32, default=_default(C, "n_head"), showWhen=lm
            ),
            _field(
                "n_embd", "Hidden size (scratch)", "number", min=16, max=2048, default=_default(C, "n_embd"), showWhen=lm
            ),
        ],
    }


def _finetuning() -> dict[str, Any]:
    from backend.core.engines.ml.modalities.text.adapters import PROMPTS, STRATEGIES
    from backend.core.engines.ml.training.finetuning_config import FinetuningConfig as C
    from backend.core.engines.ml.training.finetuning_methods import METHODS, REWARD_SOURCES, methods_of

    sampled = {"method": methods_of("rollout")}
    low_rank = {"strategy_type": [k for k in STRATEGIES if STRATEGIES.get(k).low_rank]}

    def setting(key: str, label: str, type_: str = "number", **extra: Any) -> dict[str, Any]:
        help_text = C.model_fields[key].description
        return _field(key, label, type_, **{"default": _default(C, key), "helperText": help_text, **extra})

    return {
        "id": "finetuning",
        "name": "Fine-tuning",
        "color": "#db2777",
        "produces": [
            {"kind": "finetuned_model", "key": "model_path", "label": "Fine-tuned Model"},
            {"kind": "reward_model", "key": "reward_model_path", "label": "Reward Model"},
        ],
        "requires": ["model"],
        "fields": [
            _field(
                "base_model",
                "Base Model",
                "artifact",
                accept=["model", "finetuned_model"],
                helperText="Empty = previous model step, or the model name below",
            ),
            _field("model_name", "…or Hugging Face model", "text", placeholder="e.g., distilgpt2"),
            setting(
                "method", "Method", "select",
                options=[_opt(k, METHODS.get(k).label) for k in METHODS] + _missing("finetuning_method", METHODS),
            ),
            _field(
                "strategy_type",
                "Strategy",
                "select",
                default="lora",
                options=[_opt(k, STRATEGIES.get(k).label) for k in STRATEGIES]
                + _missing("finetuning_strategy", STRATEGIES),
                helperText="Preference and reinforcement learning train with LoRA or the full model",
            ),
            _field("dataset", "Dataset", "artifact", accept=["clean_data", "raw_data"], helperText=UPSTREAM_DATA),
            setting(
                "reward_source", "Reward", "select", showWhen=sampled,
                options=[_opt(k, label) for k, label in REWARD_SOURCES.items()],
            ),
            setting(
                "reward_model", "Reward model", "artifact", accept=["reward_model"],
                showWhen={**sampled, "reward_source": ["reward_model"]},
            ),
            setting("judge_model", "Judge", "text", showWhen={**sampled, "reward_source": ["ai_judge"]}),
            setting(
                "judge_criteria", "The judge looks for", "text", showWhen={**sampled, "reward_source": ["ai_judge"]}
            ),
        ],
        "advancedFields": [
            _field("max_steps", "Max steps (0 = use epochs)", "number", min=0, default=_default(C, "max_steps")),
            _field("learning_rate", "Learning Rate", "number", step=0.00001, default=_default(C, "learning_rate")),
            _field("num_epochs", "Epochs", "number", min=1, max=20, default=_default(C, "num_epochs")),
            _field(
                "batch_size",
                "Batch Size",
                "select",
                default=str(_default(C, "batch_size")),
                options=[_opt(str(n), str(n)) for n in (2, 4, 8, 16)],
            ),
            setting(
                "method_beta", "Preference strength", min=0, max=10, step=0.01,
                showWhen={"method": [m for m in METHODS if m not in ("sft", "reward_model")]},
            ),
            setting("simpo_margin", "Margin", min=0, max=20, step=0.1, showWhen={"method": ["simpo"]}),
            setting("num_generations", "Answers per prompt", min=1, max=64, showWhen=sampled),
            setting("max_new_tokens", "Longest answer (tokens)", min=1, max=2048, showWhen=sampled),
            setting("temperature", "Sampling temperature", min=0.1, max=5, step=0.1, showWhen=sampled),
            setting(
                "update_epochs", "Passes over each batch", min=1, max=16,
                showWhen={"method": [m for m in sampled["method"] if m != "rloo"]},
            ),
            setting(
                "clip_range", "Clip range", min=0.01, max=1, step=0.01,
                showWhen={"method": [m for m in sampled["method"] if m != "rloo"]},
            ),
            setting("value_coef", "Value loss weight", min=0, max=10, step=0.1, showWhen={"method": ["ppo"]}),
            _field(
                "checkpoint_steps", "Checkpoint every N steps (0 = on stop only)", "number", min=0,
                default=_default(C, "checkpoint_steps"), helperText=C.model_fields["checkpoint_steps"].description, showWhen={"method": ["sft"]},
            ),
            _field(
                "save_total_limit", "Checkpoints kept while training", "number", min=1, max=50,
                default=_default(C, "save_total_limit"), helperText=C.model_fields["save_total_limit"].description, showWhen={"method": ["sft"]},
            ),
            _field("lora_r", "LoRA rank", "number", min=1, max=128, default=_default(C, "lora_r"), showWhen=low_rank),
            _field(
                "lora_alpha", "LoRA alpha", "number", min=1, max=256, default=_default(C, "lora_alpha"), showWhen=low_rank
            ),
            setting(
                "virtual_tokens", "Learned tokens", min=1, max=512,
                showWhen={"method": ["sft"], "strategy_type": list(PROMPTS)},
            ),
            setting(
                "unfreeze_every", "Open a block every N steps", min=0,
                showWhen={"method": ["sft"], "strategy_type": ["full"]},
            ),
            setting(
                "gradient_checkpointing", "Save memory (gradient checkpointing)", "boolean",
                showWhen={"method": ["sft"], "strategy_type": [k for k in STRATEGIES if k != "prefix_tuning"]},
            ),
        ],
    }


def _evaluation() -> dict[str, Any]:
    from backend.core.engines.ml.evaluation.benchmarks import BENCHMARKS
    from backend.core.engines.ml.evaluation.config import EvaluationConfig as C
    from backend.core.engines.ml.evaluation.metrics import METRIC_LABELS

    return {
        "id": "evaluation",
        "name": "Evaluation",
        "color": "#0f766e",
        "produces": [{"kind": "report", "key": "report_path", "label": "Evaluation Report"}],
        "requires": [],
        "gatesLaterSteps": True,  # an arrow from it may only order a later step (its run_if reads criteria_passed)
        "conditionOutputs": [
            {"path": "criteria_passed", "label": "Pass criteria met", "type": "boolean"},
            *_number_outputs("metrics.", METRIC_LABELS),
        ],
        "fields": [
            _field(
                "model_path",
                "Model",
                "artifact",
                accept=["model", "finetuned_model", "optimized_model"],
                helperText=UPSTREAM_MODEL,
            ),
            _field(
                "dataset_path",
                "Dataset",
                "artifact",
                accept=["clean_data", "raw_data"],
                helperText="Empty = previous data step (validation split)",
            ),
            _field(
                "score_predictions", "Score a predictions file", "boolean", default=_default(C, "score_predictions"),
                helperText=C.model_fields["score_predictions"].description,
            ),
            _field(
                "benchmark", "Benchmark", "select", default=_default(C, "benchmark"),
                options=[_opt("", "None: score the dataset"), *(_opt(k, BENCHMARKS.get(k).label) for k in BENCHMARKS)],
                helperText=C.model_fields["benchmark"].description,
            ),
            _field(
                "prompts", "Sample prompts (one per line)", "textarea", placeholder="e.g., Volcanoes are", rows=3,
                default=_default(C, "prompts"), helperText=C.model_fields["prompts"].description,
            ),
            _field(
                "criteria", "Pass criteria", "text", default="", placeholder="e.g. accuracy >= 0.9, macro_f1 >= 0.85",
                helperText=C.model_fields["criteria"].description,
                suggestions=[{"value": key, "label": label, "type": "number"} for key, label in METRIC_LABELS.items()],
                separator=",",
            ),
        ],
        "advancedFields": [
            _field(
                "max_batches", "Max batches", "number", min=1, max=100_000, default=_default(C, "max_batches"),
                helperText=C.model_fields["max_batches"].description,
            ),
            _field(
                "max_length", "Sequence length (tokens)", "number", min=8, max=8192, default=_default(C, "max_length"),
                helperText=C.model_fields["max_length"].description,
            ),
            _field(
                "batch_size", "Batch size", "number", min=1, max=1024, default=_default(C, "batch_size"),
                helperText=C.model_fields["batch_size"].description,
            ),
            _field(
                "judge_model", "Judge model", "text", default=_default(C, "judge_model"),
                placeholder="e.g., Qwen/Qwen2.5-0.5B-Instruct", helperText=C.model_fields["judge_model"].description,
            ),
            _field(
                "judge_criteria", "The judge looks for", "text", default=_default(C, "judge_criteria"),
                helperText=C.model_fields["judge_criteria"].description,
            ),
            _field(
                "benchmark_limit", "Benchmark questions", "number", min=0, max=1_000_000,
                default=_default(C, "benchmark_limit"), helperText=C.model_fields["benchmark_limit"].description,
            ),
            _field(
                "ranking_k", "Ranking cut-off (k)", "number", min=1, max=1000, default=_default(C, "ranking_k"),
                helperText=C.model_fields["ranking_k"].description,
            ),
            _field("fail_on_criteria", "Fail the step when a criterion is not met", "boolean",
                   default=_default(C, "fail_on_criteria"), helperText=C.model_fields["fail_on_criteria"].description),
        ],
    }


def _model_graph() -> dict[str, Any]:
    from backend.core.engines.model_studio.config import ModelGraphStageConfig as C

    return {
        "id": "model_graph",
        "name": "Model Graph",
        "color": "#0d9488",
        "produces": [{"kind": "model_graph", "key": "model_graph", "label": "Pinned Model Graph"}],
        "requires": [],
        "fields": [
            _field(
                "model_graph",
                "Model Studio graph",
                "select",
                required=True,
                optionsUrl="/model-graphs",
                optionsValue="id",
                optionsLabel="name",
                helperText="Validated and pinned at one revision, so later steps train exactly this design",
            ),
        ],
        "advancedFields": [
            _field("graph_revision", "Revision", "text", default="", helperText=C.model_fields["graph_revision"].description),
            _field("allow_warnings", "Allow validation warnings", "boolean", default=_default(C, "allow_warnings")),
        ],
    }


def _data_pipeline() -> dict[str, Any]:
    return {
        "id": "data_pipeline",
        "name": "Data Pipeline",
        "color": "#0891b2",
        "produces": [{"kind": "clean_data", "key": "output_path", "label": "Dataset version"}],
        "requires": [],
        "fields": [
            _field(
                "pipeline_id",
                "Data pipeline",
                "select",
                required=True,
                optionsUrl="/data-pipelines",
                optionsValue="id",
                optionsLabel="name",
                helperText="Built into a new dataset version when the run reaches this step: its latest saved revision, "
                "recorded on the run. Edit the steps on the Data pipelines screen",
            ),
        ],
        "advancedFields": [
            _field(
                "revision", "Revision", "number", min=0, default=0,
                helperText="0 = the latest saved revision; a number builds that revision again, whatever was saved since",
            ),
        ],
    }


def _dataset_publish() -> dict[str, Any]:
    from backend.core.engines.ml.hub_config import DatasetPublishConfig as C

    return {
        "id": "dataset_publish",
        "name": "Publish dataset",
        "color": "#f59e0b",
        "produces": [],
        "requires": [],
        "fields": [
            _field("dataset_path", "Dataset", "artifact", accept=["raw_data", "clean_data"],
                   helperText=UPSTREAM_DATA),
            _field("hub_repo", "Hugging Face dataset repository", "text", required=True, default="",
                   helperText=C.model_fields["hub_repo"].description),
            _field("hub_private", "Private repository", "boolean", default=_default(C, "hub_private"),
                   helperText=C.model_fields["hub_private"].description),
        ],
        "advancedFields": [_field("description", "Commit message", "text", default="")],
    }


def _wait_for_labels() -> dict[str, Any]:
    from backend.core.engines.datasets.data_job_configs import WaitForLabelsConfig as C

    return {
        "id": "wait_for_labels",
        "name": "Wait for labels",
        "color": "#0ea5e9",
        "produces": [{"kind": "clean_data", "key": "output_path", "label": "Labeled data"}],
        "requires": [],
        "fields": [
            _field("task_id", "Labeling task", "select", required=True, default="", optionsUrl="/labeling-tasks",
                   optionsValue="id", optionsLabel="name", helperText=C.model_fields["task_id"].description),
            _field("wait_until", "Wait for", "select", default=_default(C, "wait_until"),
                   options=[_opt("all_labeled", "Every item labeled"), _opt("new_labels", "More labeled items")],
                   helperText=C.model_fields["wait_until"].description),
            _field("new_labels", "How many more", "number", default=_default(C, "new_labels"), min=1, step=1,
                   helperText=C.model_fields["new_labels"].description),
        ],
        "advancedFields": [
            _field("rule", "When labelers disagree", "select", default=_default(C, "rule"),
                   options=[_opt("exclude", "Leave the item out"), _opt("majority", "Take the majority"),
                            _opt("first", "Take the first label")]),
        ],
    }


def _release() -> dict[str, Any]:
    from backend.core.engines.ml.serving.release_config import ReleaseConfig as C

    return {
        "id": "release",
        "name": "Release",
        "color": "#16a34a",
        "produces": [{"kind": "model", "key": "released_model", "label": "Registered model version"}],
        "requires": ["model"],
        "fields": [
            _field(
                "model_path",
                "Model",
                "artifact",
                accept=["model", "finetuned_model", "optimized_model"],
                helperText=UPSTREAM_MODEL,
            ),
            _field("model_name", "Registered model name", "text", required=True, default="",
                   helperText=C.model_fields["model_name"].description),
            _field("stage", "Start in stage", "select", default=_default(C, "stage"),
                   options=[_opt("", "No stage"), _opt("staging", "Staging"), _opt("production", "Production")],
                   helperText=C.model_fields["stage"].description),
        ],
        "advancedFields": [
            _field("hub_repo", "Also publish to the Hugging Face Hub", "text", default="",
                   helperText=C.model_fields["hub_repo"].description),
            _field("hub_private", "Private Hub repository", "boolean", default=_default(C, "hub_private")),
            _field("task", "Task of a new model", "select", default=_default(C, "task"),
                   options=[_opt(k, k.replace("_", " ").capitalize()) for k in get_args(C.model_fields["task"].annotation)]),
            _field("description", "Version note", "text", default=""),
        ],
    }


def _batch_inference() -> dict[str, Any]:
    from backend.core.engines.ml.inference.config import BatchInferenceConfig as C

    def num(key: str, label: str, **extra: Any) -> dict[str, Any]:
        info = C.model_fields[key]
        bounds = {type(m).__name__: m for m in info.metadata}
        low, high = bounds.get("Ge"), bounds.get("Le")
        return _field(key, label, "number", default=_default(C, key), helperText=info.description,
                      min=getattr(low, "ge", None), max=getattr(high, "le", None), **extra)

    inputs = (
        "Table rows or an image folder for graph models, texts for language models, images (a folder, or an "
        "image-caption dataset) for vision-language models"
    )
    return {
        "id": "batch_inference",
        "name": "Batch Inference",
        "color": "#7c3aed",
        "produces": [{"kind": "predictions", "key": "output_path", "label": "Predictions (JSONL)"}],
        "requires": ["model"],
        "fields": [
            _field(
                "model_path",
                "Model",
                "artifact",
                accept=["model", "finetuned_model", "optimized_model"],
                helperText=UPSTREAM_MODEL,
                jobHelperText="A trained, fine-tuned or optimized model",
            ),
            _field(
                "dataset_path",
                "Inputs",
                "artifact",
                accept=["clean_data", "raw_data"],
                helperText=f"{inputs}; {UPSTREAM_DATA[0].lower()}{UPSTREAM_DATA[1:]}",
                jobHelperText=inputs,
            ),
            num("max_rows", "Rows to process (0 = all)"),
        ],
        "advancedFields": [
            num("batch_size", "Batch size"),
            num("top_k", "Top classes per prediction", modelKinds=["graph"]),
            num("prompt_words", "Prompt words (language models)", modelKinds=["language_model"]),
            num("max_new_tokens", "New tokens (language models)", modelKinds=["language_model", "vlm"]),
            num("temperature", "Temperature (0 = greedy)", step=0.1, modelKinds=["language_model"]),
            _field("text_field", "Text field", "text", default="", helperText=C.model_fields["text_field"].description,
                   modelKinds=["language_model"]),
            _field("prompt", "Prompt (vision-language models)", "text", default="", columns="one", modelKinds=["vlm"], helperText=C.model_fields["prompt"].description),
        ],
    }


def _optimization() -> dict[str, Any]:
    from backend.core.engines.ml.optimization.config import OptimizationConfig as C
    from backend.core.engines.ml.optimization.optimize import SUPPORTED

    labels = {
        "quantization": "Int8 dynamic quantization (smaller, faster on CPU)",
        "pruning": "Magnitude pruning",
        "half_precision": "Half precision (bfloat16, half the size)",
    }
    from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS
    from backend.core.platform.first_party import install_hint, provided

    options = [_opt(t, labels.get(t, t)) for t in SUPPORTED]
    options += [_opt(m.id, m.label) for m in map(OPTIMIZATIONS.get, OPTIMIZATIONS)]  # from plugins (D27 §5)
    options += [
        _opt(entry, label, disabled=True, note=install_hint(plugin))
        for entry, label, plugin in provided("optimization")
        if entry not in OPTIMIZATIONS
    ]
    options += [
        _opt("distillation", "Knowledge distillation", disabled=True),
    ]
    return {
        "id": "optimization",
        "name": "Optimization",
        "color": "#f59e0b",
        "produces": [{"kind": "optimized_model", "key": "model_path", "label": "Optimized Model"}],
        "requires": ["model"],
        "fields": [
            _field(
                "input_model",
                "Model to Optimize",
                "artifact",
                accept=["model", "finetuned_model"],
                helperText=UPSTREAM_MODEL,
            ),
            _field("optimization_type", "Optimization Type", "select", default="quantization", options=options),
        ],
        "advancedFields": [
            _field(
                "target_sparsity",
                "Target Sparsity (pruning)",
                "slider",
                min=0,
                max=0.9,
                step=0.05,
                default=_default(C, "target_sparsity"),
            ),
        ],
    }


def _deployment() -> dict[str, Any]:
    from backend.core.engines.ml.serving.cloud.registry import catalog as cloud_catalog
    from backend.core.engines.ml.serving.config import PLANNED_TARGETS
    from backend.core.engines.ml.serving.config import DeploymentConfig as C
    from backend.core.engines.ml.serving.runtimes import SERVING_RUNTIMES

    targets = [_opt("local", "This machine (Docker)"), _opt("kubernetes", "Kubernetes (manifests, optional kubectl apply)")]
    k8s = {"deployment_target": ["kubernetes"]}
    local = {"deployment_target": ["local"]}
    clouds = cloud_catalog()
    # An unavailable cloud target (plugin or SDK not installed) is listed, disabled, with the reason as its note.
    targets += [_opt(t["id"], t["label"], disabled=not t["available"], note=t["reason"] or None) for t in clouds]
    targets += [_opt(k, v, disabled=True) for k, v in PLANNED_TARGETS.items() if k != "cloud"]
    cloud = {"deployment_target": [t["id"] for t in clouds]}
    container_targets = {"deployment_target": ["local", "kubernetes"]}
    registry_targets = {"deployment_target": ["kubernetes", *[t["id"] for t in clouds if "image_registry" in
                                                              t["required_settings"]]]}

    def _when(*settings: str) -> dict[str, list[str]]:
        return {"deployment_target": [t["id"] for t in clouds if set(settings) & set(t["required_settings"])]}

    def _cloud_field(key: str, label: str, type_: str = "text", **extra: Any) -> dict[str, Any]:
        return _field(key, label, type_, default=_default(C, key), helperText=C.model_fields[key].description, **extra)
    return {
        "id": "deployment",
        "name": "Deployment",
        "color": "#10b981",
        "produces": [{"kind": "endpoint", "key": "endpoint", "label": "Serving Endpoint"}],
        "requires": ["model"],
        "fields": [
            _field(
                "model_path",
                "Model to Deploy",
                "artifact",
                accept=["model", "finetuned_model", "optimized_model"],
                helperText=UPSTREAM_MODEL,
            ),
            _field("deployment_target", "Target", "select", default="local", options=targets),
            _field(
                "serving_framework",
                "Serving",
                "select",
                default=_default(C, "serving_framework"),
                options=[
                    _opt("docker", "FastAPI model server in Docker (/generate)"),
                    _opt("torchserve", "TorchServe", disabled=True),
                    _opt("triton", "NVIDIA Triton Inference Server", disabled=True),
                    *[_opt(r.id, r.label) for r in SERVING_RUNTIMES.values()],
                    *_missing("serving_runtime", SERVING_RUNTIMES),
                    _opt("onnxruntime", "ONNX Runtime server", disabled=True),
                ],
            ),
        ],
        "advancedFields": [
            *({**f, "showWhen": {"serving_framework": [r.id]}} for r in SERVING_RUNTIMES.values() for f in r.fields),
            _field("k8s_namespace", "Namespace", "text", default=_default(C, "k8s_namespace"), showWhen=k8s),
            _field(
                "k8s_service_type",
                "Service type",
                "select",
                default=_default(C, "k8s_service_type"),
                showWhen=k8s,
                options=[_opt("ClusterIP", "ClusterIP (inside the cluster)"), _opt("NodePort", "NodePort"),
                         _opt("LoadBalancer", "LoadBalancer")],
            ),
            _field("image_registry", "Image registry", "text", default="", showWhen=registry_targets,
                   helperText=C.model_fields["image_registry"].description),
            _cloud_field("cloud_credentials", "Credentials (secret://NAME)", showWhen=cloud),
            _cloud_field("cloud_region", "Region", showWhen=_when("cloud_region")),
            _cloud_field("cloud_instance_type", "Instance type", showWhen=cloud),
            _cloud_field("cloud_endpoint_name", "Endpoint name", showWhen=cloud),
            _cloud_field("cloud_wait_minutes", "Wait for the endpoint (minutes)", "number", min=1, max=120,
                         showWhen=cloud),
            _cloud_field("hf_namespace", "Hugging Face namespace", showWhen=_when("hf_namespace")),
            _cloud_field("hf_vendor", "Runs on", "select", showWhen=_when("hf_namespace"),
                         options=[_opt("aws", "AWS"), _opt("azure", "Azure"), _opt("gcp", "Google Cloud")]),
            _cloud_field("sagemaker_role_arn", "SageMaker execution role ARN", showWhen=_when("sagemaker_role_arn")),
            _cloud_field("gcp_project", "Google Cloud project", showWhen=_when("gcp_project")),
            _cloud_field("azure_subscription_id", "Azure subscription", showWhen=_when("azure_subscription_id")),
            _cloud_field("azure_resource_group", "Azure resource group", showWhen=_when("azure_resource_group")),
            _cloud_field("azure_workspace", "Azure ML workspace", showWhen=_when("azure_workspace")),
            _field("k8s_apply", "Apply with kubectl", "boolean", default=_default(C, "k8s_apply"), showWhen=k8s,
                   helperText=C.model_fields["k8s_apply"].description),
            _field("kube_context", "kubectl context", "text", default="", showWhen=k8s),
            _field("replicas", "Containers", "number", min=1, max=8, default=_default(C, "replicas")),
            _field("host_port", "Host port (empty = any free port)", "number", min=1024, max=65535, showWhen=local),
            _field("memory_limit", "Memory limit per container", "text", default=_default(C, "memory_limit"),
                   showWhen=container_targets),
            _field("cpus", "CPUs per container", "number", min=0.5, max=16, default=_default(C, "cpus"),
                   showWhen=container_targets),
            _field(
                "bind_address",
                "Reachable from",
                "select",
                default=_default(C, "bind_address"),
                showWhen=local,
                helperText=C.model_fields["bind_address"].description,
                options=[_opt("127.0.0.1", "This machine only"), _opt("0.0.0.0", "Every network interface")],
            ),
            _field(
                "require_api_key", "Require an API key", "boolean", default=_default(C, "require_api_key"),
                helperText=C.model_fields["require_api_key"].description,
                showWhen=container_targets,
            ),
            _field("gpu", "Use GPUs", "boolean", default=_default(C, "gpu"), showWhen=container_targets,
                   helperText=C.model_fields["gpu"].description),
            _field("gpu_count", "GPUs per container", "number", min=1, max=8, default=_default(C, "gpu_count"),
                   showWhen={"deployment_target": ["local", "kubernetes"], "gpu": [True]}),
            _field("gpu_device_ids", "Pin to GPUs (e.g. 0,2)", "text", default=_default(C, "gpu_device_ids"),
                   helperText=C.model_fields["gpu_device_ids"].description,
                   showWhen={"deployment_target": ["local"], "gpu": [True]}),
            _field("rate_limit_per_minute", "Rate limit (requests a minute per key, 0 = off)", "number", min=0,
                   max=100000, default=_default(C, "rate_limit_per_minute"), showWhen=container_targets,
                   helperText="Counted per container: with several containers the limit is their number times this"),
            _field("rate_limit_burst", "Rate limit burst", "number", min=1, max=10000,
                   default=_default(C, "rate_limit_burst"), showWhen=container_targets,
                   helperText=C.model_fields["rate_limit_burst"].description),
            _field("max_concurrent", "Concurrent requests per container (0 = no limit)", "number", min=0, max=1000,
                   default=_default(C, "max_concurrent"), showWhen=container_targets,
                   helperText="Throttling: more requests wait in a queue"),
            _field("queue_limit", "Waiting requests allowed", "number", min=0, max=10000,
                   default=_default(C, "queue_limit"), showWhen=container_targets,
                   helperText=C.model_fields["queue_limit"].description),
            _field("request_timeout_s", "Request timeout (seconds)", "number", min=1, max=3600,
                   default=_default(C, "request_timeout_s"), showWhen=container_targets),
            _field("max_body_mb", "Largest request body (MB)", "number", min=1, max=512,
                   default=_default(C, "max_body_mb"), showWhen=container_targets),
            _field("cors_origins", "Browser origins allowed (comma separated, * = any)", "text", default="",
                   showWhen=container_targets, helperText=C.model_fields["cors_origins"].description),
            _field("store_inputs", "Store a sample of the requests", "boolean", default=_default(C, "store_inputs"),
                   showWhen=container_targets, helperText=C.model_fields["store_inputs"].description),
            _field("store_inputs_sample_rate", "Share of requests stored", "number", min=0, max=1, step=0.05,
                   default=_default(C, "store_inputs_sample_rate"),
                   showWhen={"deployment_target": ["local", "kubernetes"], "store_inputs": [True]}),
            _field("store_inputs_retention_days", "Days to keep them", "number", min=1, max=365,
                   default=_default(C, "store_inputs_retention_days"),
                   showWhen={"deployment_target": ["local", "kubernetes"], "store_inputs": [True]}),
        ],
    }


BUILDERS = [
    _data_collection,
    _preprocessing,
    _tokenization,
    _featurize,
    _data_pipeline,
    _model_graph,
    _training,
    _finetuning,
    _evaluation,
    _optimization,
    _deployment,
    _batch_inference,
    _release,
    _dataset_publish,
    _wait_for_labels,
]


RUN_IF_FIELD = _field(
    "run_if", "Run only if", "text", default="", suggest="step_outputs",
    helperText="Skip this step unless an earlier step's output says so, e.g. train.target_met or "
    "train.metrics.eval_loss <= 2. A skipped step is recorded as skipped, not failed",
)


# Where a step runs (D23 §8.1): every stage has these advanced settings; blank or "auto" = the defaults of its job type.
COMPUTE_FIELDS = [
    _field(
        "compute_pool", "Compute pool", "select", default="auto",
        options=[
            _opt("auto", "Automatic (by step type)"),
            _opt("gpu", "GPU units"),
            _opt("cpu", "CPU units"),
            _opt("deploy", "Deployment units"),
        ],
        helperText="Which compute units may run this step. Automatic: model steps on GPU units, data steps on CPU "
        "units, deployments on deployment units, each falling back to CPU units when there are none",
    ),
    _field(
        "compute_gpus", "GPUs", "number", default=None, min=0, max=64, step=1,
        helperText="How many GPUs the unit must have; blank = no requirement",
    ),
    _field(
        "compute_node", "Run on node", "text", default="",
        helperText="Only units of this node (its machine id); blank = any node",
    ),
]


HUB_TOKEN_STAGES = ("evaluation", "batch_inference", "optimization", "deployment", "release", "dataset_publish")


def _hub_token_field() -> dict[str, Any]:
    from backend.core.engines.ml.hub import HubTokenMixin

    return _field(
        "hub_token", "Hub token (secret://NAME)", "text", default="",
        helperText=HubTokenMixin.model_fields["hub_token"].description,
    )


# The icon of each stage in the palette and on the pipeline canvas: names of the UI's designIcons drawings.
STAGE_ICONS: dict[str, str] = {
    "data_collection": "globe",
    "data_pipeline": "datapipe",
    "preprocessing": "filterLines",
    "featurize": "tableGrid",
    "tokenization": "tokens",
    "model_graph": "studio",
    "training": "lossCurve",
    "finetuning": "sliders",
    "evaluation": "evaluation",
    "optimization": "bolt",
    "batch_inference": "batch",
    "release": "labeling",
    "dataset_publish": "upload",
    "wait_for_labels": "labeling",
    "deployment": "deployments",
}


def stage_catalog() -> list[dict[str, Any]]:
    stages = [build() for build in BUILDERS]
    training = next((s for s in stages if s["id"] == "training"), None)
    recipe_fields = [  # any stage can take its settings from a recipe's entry for that stage (D22 §4.1)
        {**f, "pipelineOnly": True}
        for f in (training or {}).get("fields", [])
        if f["key"] in ("recipe", "recipe_revision")
    ]
    # Settings of a step in a pipeline: a form that starts the stage as a job of its own leaves them out (ISS-0677).
    step_fields = [{**f, "pipelineOnly": True} for f in (RUN_IF_FIELD, *COMPUTE_FIELDS)]
    for stage in stages:
        stage["icon"] = STAGE_ICONS[stage["id"]]
        stage["compare"] = compare_for(stage["id"])  # the kind of run it makes and the metrics Compare lines up
    for stage in stages:  # every stage can be gated (D22 §4.7)
        extra = recipe_fields if stage["id"] != "training" else []
        if stage["id"] in HUB_TOKEN_STAGES:
            extra = [*extra, _hub_token_field()]
        stage["advancedFields"] = [
            *stage.get("advancedFields", []), *extra, *(dict(f) for f in step_fields)
        ]
        if stage.pop("settingsFromRecipe", False):
            # The keys the builder shows on the step; the other settings come from the recipe it names.
            stage["stepFields"] = [f["key"] for f in stage["fields"]] + [RUN_IF_FIELD["key"]]
            stage["stepFields"] += [f["key"] for f in COMPUTE_FIELDS]
    from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGES, catalog_entry

    for plugin_stage in map(PLUGIN_STAGES.get, PLUGIN_STAGES):  # D27 §5: listed after the built-in stages
        entry = catalog_entry(plugin_stage)
        entry["compare"] = compare_for(entry["id"])
        entry["advancedFields"] = [*entry["advancedFields"], *(dict(f) for f in step_fields)]
        stages.append(entry)
    return stages


# The builder's stage palette: groups of rows, each a stage of the catalog or a planned one (shown, not addable).
PALETTE: list[dict[str, Any]] = [
    {
        "id": "data",
        "label": "Data",
        "items": [
            {"label": "Dataset", "stage": None, "note": COMING_SOON, "icon": "datasets"},
            {"label": "Data pipeline", "stage": "data_pipeline"},
            {"label": "Collect from web", "stage": "data_collection"},
            {"label": "Preprocess", "stage": "preprocessing"},
            {"label": "Featurize", "stage": "featurize"},
            {"label": "Wait for labels", "stage": "wait_for_labels"},
            {"label": "Augment", "stage": None, "note": COMING_SOON, "icon": "automations"},
        ],
    },
    {
        "id": "model",
        "label": "Model",
        "items": [
            {"label": "Model graph", "stage": "model_graph"},
            {"label": "Tokenizer", "stage": "tokenization"},
            {"label": "Train", "stage": "training"},
            {"label": "Fine-tune", "stage": "finetuning"},
        ],
    },
    {
        "id": "ship",
        "label": "Evaluate & ship",
        "items": [
            {"label": "Evaluate", "stage": "evaluation"},
            {"label": "Optimize", "stage": "optimization"},
            {"label": "Batch inference", "stage": "batch_inference"},
            {"label": "Release", "stage": "release"},
            {"label": "Publish dataset", "stage": "dataset_publish"},
            {"label": "Deploy", "stage": "deployment"},
        ],
    },
]


def repeat_fields() -> list[dict[str, Any]]:
    """The form of a repeat (D29 §11). ``source`` names what the builder fills a field from: ``steps`` are the steps on
    the canvas, ``conditions`` what their results can be asked."""
    return [
        _field("name", "Name", "text", default=_default(Repeat, "name")),
        _field("steps", "Steps that run each round", "multiselect", default=[], source="steps"),
        _field("until", "Stop once", "text", source="conditions",
               helperText="Checked after each round, such as evaluate.metrics.accuracy >= 0.9"),
        _field("max_rounds", "Rounds at most", "number", default=3, min=1, max=100, step=1),
        _field("best_value", "Keep the best round by", "text", source="conditions",
               helperText="Optional. The steps after the repeat read this round; without it, the last one"),
        _field("best_mode", "Better is", "select", default=_default(BestRound, "mode"),
               options=[_opt("max", "Higher"), _opt("min", "Lower")]),
        _field("patience", "Stop after this many rounds without a better value", "number", min=1, step=1),
        _field("carry_source", "Carry to the next round: from", "select", source="steps", allowEmpty=True),
        _field("carry_kind", "What is carried", "select", default="model",
               options=[_opt("model", "Model"), _opt("data", "Data")]),
        _field("carry_target", "Into", "select", source="steps", allowEmpty=True),
        _field("fail_when_unmet", "Fail the run if it never holds", "boolean",
               default=_default(Repeat, "fail_when_unmet")),
    ]


def stage_palette() -> list[dict[str, Any]]:
    """The palette's groups; a row of a stage takes the stage's icon, a planned row names its own."""
    from backend.core.pipeline.engine.plugin_stages import palette_group

    plugins = palette_group()
    return [
        {**group, "items": [{"icon": STAGE_ICONS.get(item["stage"] or ""), **item} for item in group["items"]]}
        for group in PALETTE
    ] + ([plugins] if plugins else [])
