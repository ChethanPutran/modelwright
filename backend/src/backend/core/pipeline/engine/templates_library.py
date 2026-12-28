"""Pipeline templates for language models taught by preference and reward, generated images, text pairs, captions,
video and graph data. The samples (``core/features/samples``) fill them with generated data."""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef, TemplateStepDef

# A GPT small enough to train from scratch on a CPU; longer than the prompt and the answer together.
SMALL_GPT: dict[str, Any] = {"model_type": "gpt", "init": "scratch", "max_length": 128}


def _step(key: str, stage: str, label: str, kind: str, **config: Any) -> TemplateStepDef:
    return TemplateStepDef(key=key, stage=stage, label=label, kind=kind, config=config)


def _language_model() -> list[TemplateStepDef]:
    """A tokenizer and a small GPT trained on the ``text`` column: the model the next steps teach. The texts are not
    preprocessed, so the line break between a prompt and its answer is what the next steps see too."""
    return [
        _step("tokenizer", "tokenization", "Train a tokenizer", "tokenize"),
        _step("sft", "training", "Small GPT on the example answers", "train", **SMALL_GPT),
    ]


_TEXT_INPUTS = [
    TemplateInputDef(step=step, field=field, help="Example texts, in a text column.")
    for step, field in (("tokenizer", "corpus_path"), ("sft", "dataset_path"))
]

LIBRARY_TEMPLATES: list[TemplateDef] = [
    TemplateDef(
        id="preference_tuning",
        name="Preference tuning (DPO)",
        summary="Teach a language model from better and worse answers.",
        description=(
            "Train a small GPT on example answers, then teach it with direct preference optimization to prefer the "
            "better of two answers. Change the method to IPO, SimPO, ORPO or KTO in the last step."
        ),
        modality="text",
        tags=["gpt", "dpo", "preferences", "alignment"],
        chips=["Tokenizer", "Train", "DPO"],
        source="Pairs of answers",
        steps=[
            *_language_model(),
            _step("dpo", "finetuning", "Prefer the better answers (DPO)", "train", method="dpo", strategy_type="full"),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="dpo", field="dataset", help="Rows with prompt, chosen and rejected."),
        ],
        provide="A JSONL file with the columns text, prompt, chosen and rejected.",
        estimate="Several minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="rlhf",
        name="RLHF with PPO",
        summary="Example answers, a reward model, then PPO.",
        description=(
            "The three stages of reinforcement learning from human feedback: train on example answers, learn a reward "
            "model from people's preferences, then improve the language model against it with PPO. For feedback from "
            "a model (RLAIF), make the preferences with the Judge answers step of a data pipeline."
        ),
        modality="text",
        tags=["gpt", "rlhf", "rlaif", "ppo", "reward model", "alignment"],
        chips=["Train", "Reward", "PPO"],
        source="Pairs of answers",
        steps=[
            *_language_model(),
            _step(
                "reward",
                "finetuning",
                "Reward model from preferences",
                "train",
                method="reward_model",
                strategy_type="full",
            ),
            _step(
                "ppo",
                "finetuning",
                "Improve against the reward (PPO)",
                "train",
                method="ppo",
                reward_source="reward_model",
                strategy_type="full",
            ),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="reward", field="dataset", help="Rows with prompt, chosen and rejected."),
            TemplateInputDef(step="ppo", field="dataset", help="Rows with a prompt."),
        ],
        provide="A JSONL file with the columns text, prompt, chosen and rejected.",
        estimate="About 10 minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="reasoning_grpo",
        name="Correct answers with GRPO",
        summary="Reward right answers the model finds itself.",
        description=(
            "Train a small GPT on worked examples, then let it answer each question several times and reinforce the "
            "answers that are right (GRPO). Dr. GRPO, GSPO and RLOO are options of the last step."
        ),
        modality="text",
        tags=["gpt", "grpo", "reinforcement learning", "reasoning"],
        chips=["Tokenizer", "Train", "GRPO"],
        source="Questions with answers",
        steps=[
            *_language_model(),
            _step(
                "grpo",
                "finetuning",
                "Reinforce right answers (GRPO)",
                "train",
                method="grpo",
                reward_source="answer_match",
                strategy_type="full",
            ),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="grpo", field="dataset", help="Rows with a prompt and the right answer."),
        ],
        provide="A JSONL file with the columns text, prompt and answer.",
        estimate="About 10 minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="text_to_text",
        name="Text to text",
        summary="Turn one text into another with an encoder-decoder.",
        description="Train an encoder-decoder Transformer from Model Studio on pairs of texts, and score it with BLEU.",
        modality="text",
        tags=["model studio", "translation", "seq2seq"],
        chips=["Pairs", "Train", "Eval"],
        source="Pairs of texts",
        steps=[
            _step("graph", "model_graph", "Encoder-decoder graph", "model"),
            _step("train", "training", "Train", "train", model_type="graph", graph_task="seq2seq"),
            _step("evaluate", "evaluation", "Evaluate (BLEU, exact match)", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph with a source and a target input."),
            TemplateInputDef(step="train", field="dataset_path", help="Rows with source and target."),
        ],
        provide="A JSONL file with the columns source and target.",
        estimate="Several minutes on the CPU",
    ),
    TemplateDef(
        id="image_generation",
        name="Image generation",
        summary="A diffusion Transformer that learns to draw your images.",
        description=(
            "Train the small diffusion Transformer (DiT) from Model Studio to turn noise into images like yours. "
            "Flow matching is an option of the training step."
        ),
        modality="image",
        tags=["model studio", "diffusion", "dit", "generative"],
        chips=["Images", "DiT", "Diffusion"],
        source="Folder of images",
        steps=[
            _step("graph", "model_graph", "Diffusion Transformer graph", "model"),
            _step("train", "training", "Train to remove noise", "train", model_type="graph", graph_task="diffusion"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph with an image and a time input."),
            TemplateInputDef(step="train", field="dataset_path", help="An uploaded image folder."),
        ],
        provide="A folder of images in one or more sub-folders.",
        estimate="Hours on the CPU for good pictures; a GPU is advised",
    ),
    TemplateDef(
        id="image_captioning",
        name="Image captioning",
        summary="Fine-tune a vision-language model on captions.",
        description=(
            "Check image and caption pairs, fine-tune SmolVLM with LoRA to write captions in their style, and score "
            "it with BLEU and CIDEr."
        ),
        modality="image",
        tags=["vlm", "pretrained", "lora", "captions"],
        chips=["Captions", "Fine-tune", "Eval"],
        source="Images with captions",
        steps=[
            _step("prepare", "featurize", "Check the pairs", "prep", modality="image_text"),
            _step(
                "train",
                "training",
                "SmolVLM fine-tune",
                "train",
                modality="image_text",
                model_type="vlm",
                model_name="HuggingFaceTB/SmolVLM-256M-Instruct",
            ),
            _step("evaluate", "evaluation", "Evaluate (BLEU, CIDEr)", "eval"),
        ],
        inputs=[TemplateInputDef(step="prepare", field="dataset_path", help="images/ and manifest.jsonl.")],
        provide="A dataset with images/ and a manifest.jsonl of image and caption.",
        estimate="Downloads SmolVLM first; a GPU is advised",
    ),
    TemplateDef(
        id="video_classifier",
        name="Video classifier",
        summary="Tell clips apart by how things move.",
        description="Sample frames from clips and train a small 3D convolutional network that sees motion.",
        modality="video",
        tags=["model studio", "classification", "video"],
        chips=["Video", "Frames", "Train", "Eval"],
        source="Folder of clips",
        steps=[
            _step("frames", "featurize", "Sample frames", "prep", modality="video", frame_size=32),
            _step("graph", "model_graph", "Small 3D CNN graph", "model"),
            _step("train", "training", "Train", "train", model_type="graph", graph_task="classification"),
            _step("evaluate", "evaluation", "Evaluate", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="frames", field="dataset_path", help="One sub-folder of clips per class."),
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio (small 3D CNN)."),
        ],
        provide="A folder with one sub-folder of short clips per class.",
        estimate="A few minutes on the CPU for short clips",
    ),
    TemplateDef(
        id="video_generation",
        name="Video generation (latent diffusion)",
        summary="Squeeze clips into codes, then learn to make new codes.",
        description=(
            "Train the video autoencoder from Model Studio on your clips, then a small diffusion Transformer that makes "
            "its codes instead of pixels. The generated clips are on the page of the run."
        ),
        modality="video",
        tags=["model studio", "diffusion", "vae", "generative", "video"],
        chips=["Clips", "VAE", "Latent DiT"],
        source="Folder of clips",
        steps=[
            _step(
                "autoencoder", "training", "Video autoencoder", "train", modality="video", model_type="graph",
                graph_task="vae", program_options="beta=0.01",
            ),
            _step(
                "generator", "training", "Generator in the latent space", "train", modality="video", model_type="graph",
                graph_task="flow_matching", latent_space=True,
            ),
        ],
        inputs=[
            TemplateInputDef(step="autoencoder", field="model_graph", help="The Video autoencoder template."),
            TemplateInputDef(step="autoencoder", field="dataset_path", help="A folder of short clips."),
            TemplateInputDef(step="generator", field="model_graph", help="The Video latent diffusion template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same clips."),
        ],
        provide="A folder of short clips, in one or more sub-folders.",
        estimate="About 15 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="video_enhancement",
        name="Video enhancement",
        summary="Make sharp clips from small, noisy ones.",
        description=(
            "Every clip is shrunk and made noisy, and a small diffusion Transformer learns to bring the sharp clip back. "
            "The page of the run shows poor clips above their restored ones and how close they are to the real ones."
        ),
        modality="video",
        tags=["model studio", "diffusion", "super-resolution", "video"],
        chips=["Clips", "Degrade", "Restore"],
        source="Folder of clips",
        steps=[
            _step(
                "train", "training", "Train to restore", "train", modality="video", model_type="graph",
                graph_task="flow_matching", program_options="degrade=4,steps=10",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Video enhancement template."),
            TemplateInputDef(step="train", field="dataset_path", help="A folder of short, sharp clips."),
        ],
        provide="A folder of short clips, in one or more sub-folders. The poor copies are made for you.",
        estimate="About 45 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="video_editing",
        name="Video editing by instruction",
        summary="Change a clip as a sentence says.",
        description=(
            "Learn from pairs of clips, before and after a change that a sentence describes. The page of the run shows "
            "clips above their edited versions."
        ),
        modality="video",
        tags=["model studio", "diffusion", "instructions", "video"],
        chips=["Clip", "Instruction", "Edited clip"],
        source="Pairs of clips with an instruction",
        steps=[
            _step(
                "train", "training", "Train to edit", "train", modality="video_text", model_type="graph",
                graph_task="flow_matching",
                program_options="input_map=source:video|instruction:caption,target_field=target,steps=10",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Video editing template."),
            TemplateInputDef(step="train", field="dataset_path", help="videos/ and manifest.jsonl."),
        ],
        provide="videos/ and a manifest.jsonl of video, caption (what to change) and target (the changed clip).",
        estimate="About 50 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="autoregressive_video",
        name="Autoregressive video",
        summary="Turn clips into tokens, then write new ones token by token.",
        description=(
            "A tokenizer turns every clip into a row of tokens. A causal Transformer then learns to write such rows, as a "
            "language model writes words, and the tokenizer turns them into clips."
        ),
        modality="video",
        tags=["model studio", "autoregressive", "tokenizer", "generative", "video"],
        chips=["Clips", "Tokens", "Writer"],
        source="Folder of clips",
        steps=[
            _step(
                "tokenizer", "training", "Video tokenizer", "train", modality="video", model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator", "training", "Token writer", "train", modality="video", model_type="graph",
                graph_task="token_autoregressive", latent_space=True,
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Video tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="A folder of short clips."),
            TemplateInputDef(step="generator", field="model_graph", help="The Autoregressive video template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same clips."),
        ],
        provide="A folder of short clips, in one or more sub-folders.",
        estimate="About 30 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="masked_video_generation",
        name="Masked video generation",
        summary="Turn clips into tokens, then learn to fill in hidden ones.",
        description=(
            "A tokenizer turns every clip into a row of tokens. A Transformer then learns to fill in tokens that are hidden, "
            "so it makes a clip in about twelve passes instead of one pass for every token."
        ),
        modality="video",
        tags=["model studio", "masked", "tokenizer", "generative", "video"],
        chips=["Clips", "Tokens", "Fill in"],
        source="Folder of clips",
        steps=[
            _step(
                "tokenizer", "training", "Video tokenizer", "train", modality="video", model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator", "training", "Token filler", "train", modality="video", model_type="graph",
                graph_task="token_masked", latent_space=True,
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Video tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="A folder of short clips."),
            TemplateInputDef(step="generator", field="model_graph", help="The Masked video generation template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same clips."),
        ],
        provide="A folder of short clips, in one or more sub-folders.",
        estimate="About 30 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="video_world_model",
        name="Video world model",
        summary="Predict the next frames of a clip from actions.",
        description=(
            "A tokenizer turns every clip into tokens. A Transformer then sees the first two frames and a list of actions, and "
            "writes the frames that follow. The page of the run shows what really happened above what the model expects."
        ),
        modality="video",
        tags=["model studio", "world model", "tokenizer", "video"],
        chips=["Clips", "Actions", "Next frames"],
        source="Clips with actions",
        steps=[
            _step(
                "tokenizer", "training", "Video tokenizer", "train", modality="video", model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator", "training", "World model", "train", modality="video_text", model_type="graph",
                graph_task="token_autoregressive", latent_space=True, program_options="keep=64,temperature=0.1,target_field=video",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Video tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="videos/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Video world model template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same clips."),
        ],
        provide="videos/ and a manifest.jsonl of video and action (a number for every step after the first).",
        estimate="About 30 minutes on the CPU for tiny clips; a GPU for larger ones",
    ),
    TemplateDef(
        id="video_text_data",
        name="Video and caption data",
        summary="Check and split clips with captions.",
        description=(
            "Check that every clip opens and has a caption, drop the rest and hold out a validation split. Training "
            "on video and text is not built yet."
        ),
        modality="video",
        tags=["video", "captions", "data"],
        chips=["Clips", "Captions", "Split"],
        source="Clips with captions",
        steps=[_step("prepare", "featurize", "Check the pairs", "prep", modality="video_text")],
        inputs=[TemplateInputDef(step="prepare", field="dataset_path", help="videos/ and manifest.jsonl.")],
        provide="A dataset with videos/ and a manifest.jsonl of video and caption.",
        estimate="Seconds",
    ),
    TemplateDef(
        id="unified_autoregressive",
        name="Unified autoregressive (text and pictures)",
        summary="One model that draws from a caption and writes the caption of a picture.",
        description=(
            "A tokenizer turns every picture into a row of tokens. One causal Transformer then learns sequences that hold "
            "a caption and those tokens, sometimes the caption first and sometimes the picture, so the same model draws "
            "from a text and describes what it sees. Held-out records score both directions."
        ),
        modality="multimodal",
        tags=["model studio", "autoregressive", "tokenizer", "multimodal", "any to any"],
        chips=["Captions", "Picture tokens", "One sequence"],
        source="Pictures with captions",
        steps=[
            _step(
                "tokenizer", "training", "Picture tokenizer", "train", modality="image", model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator", "training", "Unified writer", "train", modality="image_text", model_type="graph",
                graph_task="multimodal_autoregressive", latent_space=True,
                program_options="parts=caption+image,order=random,temperature=0.5",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Picture tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="images/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Unified autoregressive template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same pictures with captions."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures; a GPU for larger ones",
    ),
    TemplateDef(
        id="unified_diffusion",
        name="Unified diffusion (MMDiT)",
        summary="Draw from a caption with one Transformer over the words and the picture.",
        description=(
            "The letters of a caption and the patches of a noisy picture go through the same Transformer blocks as one "
            "sequence, so every patch attends to the words and the words to the picture. Flow matching teaches it to turn "
            "noise into the picture the caption describes."
        ),
        modality="multimodal",
        tags=["model studio", "flow matching", "multimodal", "text to image"],
        chips=["Captions", "Joint attention", "Pictures"],
        source="Pictures with captions",
        steps=[
            _step(
                "train", "training", "Train to draw", "train", modality="image_text", model_type="graph",
                graph_task="flow_matching", program_options="input_map=text:caption,target_field=image,steps=20",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Unified diffusion template."),
            TemplateInputDef(step="train", field="dataset_path", help="images/ and manifest.jsonl."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures",
    ),
    TemplateDef(
        id="multimodal_masked",
        name="Multimodal masked generator (any to any)",
        summary="Fill in whatever is missing: the picture, the caption or parts of both.",
        description=(
            "A tokenizer turns pictures into tokens. A Transformer that sees a caption and those tokens at once learns to "
            "fill in hidden ones, many at a time; half of the time a whole part is hidden. It then makes a picture from a "
            "caption, a caption from a picture, or completes both."
        ),
        modality="multimodal",
        tags=["model studio", "masked", "tokenizer", "multimodal", "any to any"],
        chips=["Captions", "Picture tokens", "Filling in"],
        source="Pictures with captions",
        steps=[
            _step(
                "tokenizer", "training", "Picture tokenizer", "train", modality="image", model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator", "training", "Filler", "train", modality="image_text", model_type="graph",
                graph_task="multimodal_masked", latent_space=True, program_options="parts=caption+image,steps=12",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Picture tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="images/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Multimodal masked generator template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same pictures with captions."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures",
    ),
]

__all__ = ["LIBRARY_TEMPLATES"]
