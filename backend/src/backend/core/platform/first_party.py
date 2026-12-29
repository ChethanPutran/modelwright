"""The plugins that ship in the repository's ``plugins/`` folder, for the Plugins screen's "Available" list and
for naming the plugin when something it provides is used without it (D27 §7).

These are the only plugins the screen can install (``features/plugins/installer.py``), since plugin code runs in the API process. An
operator can also add one with a ``plugin-<name>`` extra of the backend, or the ``PLUGINS`` build argument of the Docker
image.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FirstPartyPlugin:
    name: str
    label: str
    kind: str
    description: str
    needs: str = ""  # what the machine must have besides Python packages
    # What moved here from the core, by plugin kind: id -> label. Used to say which plugin is missing.
    provides: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    @property
    def extra(self) -> str:
        return f"plugin-{self.name}"

    @property
    def install(self) -> str:
        return f"cd backend && uv sync --inexact --extra cpu --extra cloud-storage --extra {self.extra}"

    @property
    def docker(self) -> str:
        return f'docker build --build-arg PLUGINS="{self.name}" --build-context plugins=plugins -t <image> backend'


FIRST_PARTY: tuple[FirstPartyPlugin, ...] = (
    FirstPartyPlugin(
        "polars", "Polars", "data_framework", "Run data-pipeline table steps on Polars instead of pandas."
    ),
    FirstPartyPlugin(
        "spark",
        "Apache Spark",
        "processing_engine",
        "Spark for data pipelines, text preprocessing and image-caption cleaning.",
        needs='Java 17 or later on the server. In Docker, build the image with PLUGINS="spark" instead, which adds it.',
    ),
    FirstPartyPlugin(
        "web-text",
        "Web text",
        "data_step",
        "Data-pipeline steps for web text: WARC source, extract text, detect language, tokenize.",
    ),
    FirstPartyPlugin(
        "rl",
        "Reinforcement learning",
        "stage",
        "Environments, recorded episodes, policies (DQN, PPO, SAC, behaviour cloning, CQL) and their evaluation.",
    ),
    FirstPartyPlugin(
        "robotics",
        "Robot learning",
        "stage",
        "A simulated arm, demonstrations (recorded or from LeRobot), imitation learning and a small VLA.",
    ),
    FirstPartyPlugin(
        "sciml",
        "Scientific machine learning",
        "stage",
        "Physics simulations, physics-informed networks, neural operators and learned laws of motion.",
    ),
    FirstPartyPlugin(
        "onnx",
        "ONNX",
        "optimization",
        "Export Model Studio models to ONNX, checked against PyTorch, and run exported models.",
        provides={"optimization": {"onnx": "ONNX export (Model Studio graph models)"}},
    ),
    FirstPartyPlugin(
        "graph",
        "Graph networks",
        "modality",
        "Data of nodes and edges: graph network components and templates, a sample and the guided project Lights out.",
        provides={
            "modality": {"graph": "Graph"},
            "pipeline_template": {"graph_classifier": "Graph classifier"},
            "component": {
                "pack.gnn.GraphAttention": "Graph attention",
                "pack.gnn.GraphIsomorphism": "Graph isomorphism (GIN)",
                "pack.gnn.GraphTransformerLayer": "Graph Transformer layer",
                "pack.gnn.GraphReadout": "Graph readout",
            },
        },
    ),
    FirstPartyPlugin(
        "3d",
        "Point clouds",
        "modality",
        "3D shapes as lists of points: shape descriptors to train on, and components that read the points.",
        provides={
            "modality": {"point_cloud": "Point cloud"},
            "component": {
                "pack.pointcloud.SharedMLP": "Shared MLP (per point)",
                "pack.pointcloud.MaxPoolPoints": "Max-pool over points",
                "pack.pointcloud.FarthestPointSample": "Farthest-point sampling",
                "pack.pointcloud.KNNGroup": "kNN grouping",
            },
        },
    ),
    FirstPartyPlugin(
        "timeseries",
        "Time series",
        "modality",
        "Values measured over time: windows to train on, a forecaster with its pipeline template, and a sample.",
        provides={
            "modality": {"timeseries": "Time series"},
            "pipeline_template": {"time_series_forecaster": "Time-series forecaster"},
        },
    ),
    FirstPartyPlugin(
        "generative",
        "Generative models",
        "training_program",
        "Models that make pictures: diffusion, flow matching, autoencoders, GANs and token generators.",
        provides={
            "training_program": {
                "gan": "GAN",
                "vae": "VAE",
                "diffusion": "Diffusion (DDPM)",
                "flow_matching": "Flow matching",
                "tokenizer": "Tokenizer for pictures and clips",
                "token_autoregressive": "Token generation, one by one",
                "token_masked": "Token generation by filling in",
                "multimodal_autoregressive": "Multimodal tokens, one by one",
                "multimodal_masked": "Multimodal tokens, by filling in",
            },
            "component": {
                "pack.diffusion.TimestepEmbedding": "Timestep embedding",
                "pack.diffusion.DiTBlock": "DiT block",
                "pack.diffusion.LoopedDiT": "Looped DiT",
                "pack.vae.Reparameterize": "Reparameterize",
                "pack.vae.GaussianKL": "Gaussian KL",
                "pack.quant.FiniteScalar": "Finite scalar quantizer",
                "pack.flow.ActNorm": "ActNorm",
                "pack.flow.AffineCoupling": "Affine coupling",
                "pack.flow.Invertible1x1": "Invertible 1x1",
            },
            "pipeline_template": {
                "image_generation": "Image generation",
                "unified_autoregressive": "Unified autoregressive (text and pictures)",
                "unified_diffusion": "Unified diffusion (MMDiT)",
                "multimodal_masked": "Multimodal masked generator (any to any)",
            },
            "graph_template": {
                "tiny_dit": "Diffusion Transformer (DiT)",
                "picture_tokenizer": "Picture tokenizer",
                "unified_writer": "Unified autoregressive",
                "unified_flow": "Unified diffusion",
                "multimodal_filler": "Multimodal masked generator",
            },
        },
    ),
    FirstPartyPlugin(
        "audio",
        "Audio",
        "modality",
        "Recordings, speech and music: data types, and models that recognise, transcribe, speak and compose.",
        provides={
            "modality": {"audio": "Audio", "audio_text": "Audio and transcript"},
            "pipeline_template": {
                "keyword_spotting": "Keyword spotting",
                "audio_generation": "Audio generation",
                "sound_effects": "Sound effects from a description",
                "autoregressive_sound": "Autoregressive sound",
                "text_to_speech": "Text to speech",
                "text_to_music": "Text to music",
                "speech_to_speech": "Speech to speech",
                "speech_recognition": "Speech recognition",
                "speech_recognition_ctc": "Speech recognition (CTC)",
                "symbolic_music": "Symbolic music",
                "joint_audio_video": "Joint audio and video",
            },
        },
    ),
    FirstPartyPlugin(
        "video",
        "Video",
        "modality",
        "Clips and clips with texts: models that recognise, make, restore, edit and continue video, and guided projects.",
        provides={
            "modality": {"video": "Video", "video_text": "Video and caption"},
            "pipeline_template": {
                "video_classifier": "Video classifier",
                "video_generation": "Video generation (latent diffusion)",
                "video_enhancement": "Video enhancement",
                "video_editing": "Video editing by instruction",
                "autoregressive_video": "Autoregressive video",
                "masked_video_generation": "Masked video generation",
                "video_world_model": "Video world model",
                "video_text_data": "Video and caption data",
            },
            "graph_template": {
                "small_3d_cnn": "Small 3D CNN",
                "video_transformer": "Video Transformer",
                "video_question_answerer": "Video question answerer",
                "video_dit": "Video diffusion Transformer",
                "looped_video_dit": "Looped video generator",
                "video_vae": "Video autoencoder (VAE)",
                "latent_video_dit": "Video latent diffusion",
                "video_enhancer": "Video enhancement",
                "video_editor": "Video editing by instruction",
                "video_tokenizer": "Video tokenizer",
                "video_token_writer": "Autoregressive video",
                "masked_video_generator": "Masked video generation",
                "video_world_model": "Video world model",
            },
        },
    ),
    FirstPartyPlugin(
        "vision",
        "Vision",
        "training_backend",
        "Pictures with words and boxes: fine-tuning of vision-language models, captioning models and labelled boxes.",
        provides={
            "training_backend": {"hf-vlm": "a pretrained vision-language model"},
            "modality": {"image_annotation": "Image and boxes"},
            "pipeline_template": {"image_captioning": "Image captioning"},
            "graph_template": {
                "image_captioner": "Image captioner",
                "image_question_classifier": "Image + question classifier",
            },
        },
    ),
    FirstPartyPlugin(
        "llm",
        "Language-model tuning",
        "finetuning",
        "Teach language models from preferences and rewards (DPO, PPO, GRPO), with an AI judge, and QLoRA for large ones.",
        provides={
            "finetuning_method": {
                "dpo": "DPO: prefer the chosen answer",
                "ipo": "IPO: DPO with a bounded preference margin",
                "simpo": "SimPO: preference without a reference model",
                "orpo": "ORPO: supervised and preference loss in one",
                "kto": "KTO: learn from good and bad answers, no pairs needed",
                "reward_model": "Reward model: score answers (for PPO and GRPO)",
                "ppo": "PPO: maximise a reward (RLHF)",
                "grpo": "GRPO: compare a group of sampled answers",
                "dr_grpo": "Dr. GRPO: GRPO without its length and spread bias",
                "gspo": "GSPO: GRPO with whole-answer ratios",
                "rloo": "RLOO: REINFORCE with a leave-one-out baseline",
            },
            "finetuning_strategy": {"qlora": "QLoRA (LoRA on a 4-bit base model)"},
            "data_step": {"judge_preferences": "Judge answers", "filter_preferences": "Filter answer pairs"},
            "pipeline_template": {
                "preference_tuning": "Preference tuning (DPO)",
                "rlhf": "RLHF with PPO",
                "reasoning_grpo": "Correct answers with GRPO",
            },
        },
    ),
    FirstPartyPlugin(
        "scrapers",
        "Site scrapers",
        "scraper",
        "Collect texts from Wikipedia, arXiv, Project Gutenberg and Open Library, and images with captions.",
        provides={
            "scraper": {
                "wikipedia": "Wikipedia",
                "arxiv": "arXiv",
                "gutenberg": "Project Gutenberg",
                "openlibrary": "Open Library",
                "images": "Image-caption pairs",
            },
        },
    ),
    FirstPartyPlugin(
        "hubs",
        "Dataset hubs",
        "connector",
        "Search and import datasets from Kaggle and OpenML.",
        provides={"connector": {"kaggle": "Kaggle", "openml": "OpenML"}},
    ),
    FirstPartyPlugin(
        "labeling",
        "Labeling",
        "feature",
        "Label images and tables: queues, boxes, agreement, model suggestions, export and new dataset versions.",
        provides={"feature": {"labeling": "Labeling"}},
    ),
    FirstPartyPlugin(
        "datagen",
        "Data generation",
        "generator",
        "Generators that use a model: rows learned from a table, texts, images from prompts, speech.",
        provides={
            "generator": {
                "tabular.fitted": "Learned from a real table",
                "image.diffusion": "Images from prompts (diffusion)",
                "audio.speech": "Speech from text (SpeechT5)",
                "text.llm": "Written by a language model",
            },
        },
    ),
    FirstPartyPlugin(
        "cloud",
        "Clouds",
        "deployment_target",
        "Deploy to SageMaker, Azure ML, Vertex AI or Hugging Face, and rent GPU machines from Lambda Cloud or RunPod.",
        needs="An account at the provider. Azure ML and Vertex AI also need the provider's Python packages.",
        provides={
            "deployment_target": {
                "aws_sagemaker": "AWS SageMaker",
                "azure_ml": "Azure Machine Learning",
                "gcp_vertex_ai": "Google Cloud Vertex AI",
                "hf_inference_endpoints": "Hugging Face Inference Endpoints",
            },
            "compute_provider": {
                "lambda": "Lambda Cloud GPU instances",
                "runpod": "RunPod pods",
            },
        },
    ),
    FirstPartyPlugin(
        "distributed",
        "Distributed",
        "execution_backend",
        "Run steps on a Ray cluster, and workers as pods of a Kubernetes cluster.",
        needs="A Ray or Kubernetes cluster. The machine that runs a Kubernetes node's agent needs the plugin too.",
        provides={
            "execution_backend": {"ray": "Ray cluster"},
            "compute_runtime": {"kubernetes": "Kubernetes pods"},
        },
    ),
    FirstPartyPlugin(
        "mlflow",
        "MLflow",
        "tracker",
        "Copy every finished run to MLflow: settings, metrics and loss curves.",
        needs="An MLflow server, or nothing: without one it writes to a folder.",
        provides={"tracker": {"mlflow": "MLflow"}},
    ),
    FirstPartyPlugin(
        "serving-pro",
        "Fast serving",
        "serving_runtime",
        "Serve large language models with vLLM: many requests at once, and an OpenAI-compatible API.",
        needs="An NVIDIA GPU and the NVIDIA Container Toolkit. The first deployment downloads vLLM's image (about 12 GB).",
        provides={"serving_runtime": {"vllm": "vLLM (OpenAI-compatible API)"}},
    ),
    FirstPartyPlugin(
        "boosting",
        "Boosting",
        "component",
        "XGBoost and LightGBM classifiers and regressors for tables, in Model Studio.",
        provides={
            "component": {
                "estimator.boost.XGBClassifier": "XGBoost classifier",
                "estimator.boost.XGBRegressor": "XGBoost regressor",
                "estimator.boost.LGBMClassifier": "LightGBM classifier",
                "estimator.boost.LGBMRegressor": "LightGBM regressor",
            },
        },
    ),
    FirstPartyPlugin(
        "federated",
        "Federated learning",
        "feature",
        "Train one model over several simulated sites that share only their updates: FedAvg, FedProx, clipping and noise.",
        provides={"feature": {"federated": "Federated learning"}},
    ),
    FirstPartyPlugin(
        "classroom",
        "Classroom",
        "feature",
        "A course in a project: assignments, students' progress and results, submissions linked to runs.",
        provides={"feature": {"classroom": "Classroom"}},
    ),
    FirstPartyPlugin(
        "automations",
        "Automations",
        "feature",
        "Start pipelines, promote models or notify on a schedule, a finished run, new data or drift.",
        provides={"feature": {"automations": "Automations"}},
    ),
    FirstPartyPlugin(
        "assistant",
        "Assistant",
        "feature",
        "A chat that explains failed runs and drafts pipeline steps, with Claude or a model you run yourself.",
        needs="A Claude API key, or a server with an OpenAI-compatible API. What the assistant reads is sent to that model.",
        provides={"feature": {"assistant": "The assistant"}},
    ),
)


def provider(kind: str, entry_id: str) -> FirstPartyPlugin | None:
    """The first-party plugin that provides this entry of a kind, e.g. ``provider("optimization", "onnx")``."""
    return next((p for p in FIRST_PARTY if entry_id in p.provides.get(kind, {})), None)


def provided(kind: str) -> list[tuple[str, str, FirstPartyPlugin]]:
    """(id, label, plugin) of every entry of a kind that a first-party plugin provides."""
    return [(entry, label, p) for p in FIRST_PARTY for entry, label in p.provides.get(kind, {}).items()]


def install_hint(plugin: FirstPartyPlugin) -> str:
    return f"install or enable the {plugin.label} plugin on the Plugins screen"


def is_installed(plugin: FirstPartyPlugin, installed_ids: set[str]) -> bool:
    """Whether a registered plugin is this one (its id or source is the name or ``modelwright-<name>``)."""
    wanted = {plugin.name, f"modelwright-{plugin.name}", f"modelwright_{plugin.name.replace('-', '_')}"}
    return bool(wanted & installed_ids)
