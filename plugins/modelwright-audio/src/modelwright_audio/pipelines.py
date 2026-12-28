"""The plugin's pipeline templates, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef, TemplateStepDef
from backend.core.pipeline.engine.templates_library import _step

MODALITY_LABELS = {"audio": "Audio"}

PIPELINE_TEMPLATES = [
    TemplateDef(
        id="keyword_spotting",
        name="Keyword spotting",
        summary="Short audio clips into mel spectrograms and a small CNN.",
        description=(
            "Turn short WAV clips into log-mel spectrograms, train a small CNN from Model Studio to spot keywords, "
            "evaluate it and package it as a model server that takes raw WAV clips."
        ),
        modality="audio",
        tags=["model studio", "classification", "audio"],
        chips=["Audio", "Mel", "Train", "Serve"],
        source="Folder of WAV clips",
        steps=[
            TemplateStepDef(key="mel", stage="featurize", config={"modality": "audio"}, label="Mel spectrograms"),
            TemplateStepDef(key="graph", stage="model_graph", label="Small CNN graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "classification"},
                label="Train",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate", kind="eval"),
            TemplateStepDef(key="serve", stage="deployment", label="Docker model server (WAV in)", kind="deploy"),
        ],
        inputs=[
            TemplateInputDef(
                step="mel", field="dataset_path", help="An uploaded folder of WAV clips, one sub-folder per keyword."
            ),
            TemplateInputDef(
                step="graph",
                field="model_graph",
                help="A graph saved in Model Studio (the small ResNet CNN template, one output per keyword).",
            ),
        ],
        provide="A folder with one sub-folder of short WAV clips per keyword (and one for silence or other words).",
        estimate="About 3 min on the CPU for 2,000 one-second clips",
    ),
    TemplateDef(
        id="audio_generation",
        name="Audio generation",
        summary="Learn to make short sounds like yours.",
        description=(
            "A small diffusion Transformer learns the spectrograms of your sounds and makes new ones. The page of the run "
            "shows them and plays them."
        ),
        modality="audio",
        tags=["model studio", "diffusion", "generative", "audio"],
        chips=["Sounds", "Spectrograms", "DiT"],
        source="WAV files",
        steps=[
            _step(
                "train",
                "training",
                "Train the generator",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="flow_matching",
                program_options="steps=20",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Audio diffusion Transformer template."),
            TemplateInputDef(step="train", field="dataset_path", help="A folder of short WAV files."),
        ],
        provide="A folder of WAV files; the first 1.3 seconds of each are used.",
        estimate="About 20 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="sound_effects",
        name="Sound effects from a description",
        summary="Turn a few words into a sound.",
        description=(
            "A small diffusion Transformer learns which sound a description means, and makes new sounds from held-out "
            "descriptions. The page of the run plays them."
        ),
        modality="audio",
        tags=["model studio", "diffusion", "text to audio", "audio"],
        chips=["Words", "Sound", "DiT"],
        source="Sounds with descriptions",
        steps=[
            _step(
                "train",
                "training",
                "Train the generator",
                "train",
                modality="audio_text",
                model_type="graph",
                graph_task="flow_matching",
                program_options="input_map=instruction:transcript,target_field=audio,steps=20",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Sound effects template."),
            TemplateInputDef(step="train", field="dataset_path", help="audio/ and manifest.jsonl."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio and transcript (the description).",
        estimate="About 25 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="autoregressive_sound",
        name="Autoregressive sound",
        summary="Turn waveforms into tokens, then write new ones.",
        description=(
            "A neural codec turns every waveform into a row of tokens and back. A causal Transformer learns to write such rows, "
            "and the codec plays them. The page of the run has the sounds."
        ),
        modality="audio",
        tags=["model studio", "autoregressive", "tokenizer", "audio"],
        chips=["Waveform", "Codec", "Writer"],
        source="WAV files",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Neural audio codec",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Token writer",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="token_autoregressive",
                latent_space=True,
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Neural audio codec template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="A folder of short WAV files."),
            TemplateInputDef(step="generator", field="model_graph", help="The Autoregressive sound template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same recordings."),
        ],
        provide="A folder of WAV files; the first second of each is used.",
        estimate="About 30 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="text_to_speech",
        name="Text to speech",
        summary="Learn a voice that says any text of its kind.",
        description=(
            "A tokenizer turns recordings into tokens. A Transformer then reads a text and writes the tokens of the speech, "
            "looking back at the letters for every one. Held-out texts are played on the page of the run."
        ),
        modality="audio",
        tags=["model studio", "autoregressive", "tokenizer", "speech"],
        chips=["Text", "Tokens", "Speech"],
        source="Recordings with texts",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Sound tokenizer",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Speech writer",
                "train",
                modality="audio_text",
                model_type="graph",
                graph_task="token_autoregressive",
                latent_space=True,
                program_options="input_map=text:transcript,target_field=audio,temperature=0.6",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Sound tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="audio/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Text to speech template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same recordings."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio and transcript.",
        estimate="About 30 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="text_to_music",
        name="Text to music",
        summary="Turn a description into a tune.",
        description=(
            "A tokenizer turns tunes into tokens. A Transformer then reads a description, such as a slow rising flute, and "
            "writes the tokens of a tune that fits. The page of the run plays them."
        ),
        modality="audio",
        tags=["model studio", "autoregressive", "tokenizer", "music"],
        chips=["Words", "Tokens", "Tune"],
        source="Tunes with descriptions",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Sound tokenizer",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Music writer",
                "train",
                modality="audio_text",
                model_type="graph",
                graph_task="token_autoregressive",
                latent_space=True,
                program_options="input_map=text:transcript,target_field=audio,temperature=0.6",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Sound tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="audio/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Text to music template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same recordings."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio and transcript (the description).",
        estimate="About 30 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="speech_to_speech",
        name="Speech to speech",
        summary="Listen to a sentence and say it in another language.",
        description=(
            "A tokenizer turns recordings into tokens. A Transformer then listens to a recording and writes the tokens of "
            "another one, without a text in between. The page of the run plays recordings and their translations."
        ),
        modality="audio",
        tags=["model studio", "autoregressive", "tokenizer", "speech", "translation"],
        chips=["Speech", "Tokens", "Speech"],
        source="Pairs of recordings",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Sound tokenizer",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Speech translator",
                "train",
                modality="audio_text",
                model_type="graph",
                graph_task="token_autoregressive",
                latent_space=True,
                program_options="input_map=source:audio,target_field=target,temperature=0.6",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Sound tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="audio/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Speech to speech template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same recordings."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio (what is heard) and target (what to say).",
        estimate="About 30 minutes on the CPU; a GPU for longer sounds",
    ),
    TemplateDef(
        id="speech_recognition",
        name="Speech recognition",
        summary="Write down what a recording says.",
        description="Train an encoder-decoder Transformer from Model Studio on recordings and their texts, and score it with the word error rate.",
        modality="audio",
        tags=["model studio", "speech", "seq2seq"],
        chips=["Recordings", "Train", "Eval"],
        source="Recordings with texts",
        steps=[
            _step("graph", "model_graph", "Speech recognition graph", "model"),
            _step(
                "train",
                "training",
                "Train",
                "train",
                model_type="graph",
                graph_task="seq2seq",
                program_options="target_field=transcript",
            ),
            _step("evaluate", "evaluation", "Evaluate (word error rate)", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="The Speech recognition template."),
            TemplateInputDef(step="train", field="dataset_path", help="audio/ and manifest.jsonl."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio and transcript.",
        estimate="About 15 minutes on the CPU",
    ),
    TemplateDef(
        id="speech_recognition_ctc",
        name="Speech recognition (CTC)",
        summary="Write down what a recording says, all letters at once.",
        description="Train a recognizer without a decoder on recordings and their texts. It is smaller and answers in one pass.",
        modality="audio",
        tags=["model studio", "speech", "ctc"],
        chips=["Recordings", "CTC", "Eval"],
        source="Recordings with texts",
        steps=[
            _step("graph", "model_graph", "Speech recognition (CTC) graph", "model"),
            _step(
                "train",
                "training",
                "Train",
                "train",
                model_type="graph",
                graph_task="ctc",
                program_options="target_field=transcript",
            ),
            _step("evaluate", "evaluation", "Evaluate (word error rate)", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="The Speech recognition (CTC) template."),
            TemplateInputDef(step="train", field="dataset_path", help="audio/ and manifest.jsonl."),
        ],
        provide="audio/ with WAV files and a manifest.jsonl of audio and transcript.",
        estimate="About 15 minutes on the CPU",
    ),
    TemplateDef(
        id="symbolic_music",
        name="Symbolic music",
        summary="Learn to write melodies as notes.",
        description="Train a small causal Transformer on written tunes. The evaluation shows how it continues tunes.",
        modality="audio",
        tags=["model studio", "music", "language model"],
        chips=["Notes", "Train", "Eval"],
        source="Written tunes",
        steps=[
            _step("graph", "model_graph", "Symbolic music graph", "model"),
            _step("train", "training", "Train", "train", model_type="graph", graph_task="language_modeling"),
            _step("evaluate", "evaluation", "Evaluate and continue tunes", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="The Symbolic music template."),
            TemplateInputDef(step="train", field="dataset_path", help="A JSONL file with the column text."),
        ],
        provide="A JSONL file of tunes, written as text in the column text.",
        estimate="About 15 minutes on the CPU",
    ),
    TemplateDef(
        id="joint_audio_video",
        name="Joint audio and video",
        summary="Write a clip and its sound together, from a description.",
        description=(
            "One tokenizer turns clips into tokens and another does the same for their sounds. A causal Transformer then "
            "writes a description, the clip and the sound in one sequence, so what is heard fits what is seen: a knock "
            "when the ball meets the floor. Held-out descriptions are turned into clips and sounds."
        ),
        modality="multimodal",
        tags=["model studio", "autoregressive", "tokenizer", "multimodal", "video", "audio"],
        chips=["Description", "Clip tokens", "Sound tokens"],
        source="Clips with their sounds and descriptions",
        steps=[
            _step(
                "clip_tokenizer",
                "training",
                "Video tokenizer",
                "train",
                modality="video",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "sound_tokenizer",
                "training",
                "Sound tokenizer",
                "train",
                modality="audio",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Clip and sound writer",
                "train",
                modality="video_text",
                model_type="graph",
                graph_task="multimodal_autoregressive",
                latent_space=True,
                autoencoder="@stage:clip_tokenizer:model",
                second_autoencoder="@stage:sound_tokenizer:model",
                program_options="parts=description+clip+sound,temperature=0.5",
            ),
        ],
        inputs=[
            TemplateInputDef(step="clip_tokenizer", field="model_graph", help="The Video tokenizer template."),
            TemplateInputDef(step="clip_tokenizer", field="dataset_path", help="videos/, audio/ and manifest.jsonl."),
            TemplateInputDef(step="sound_tokenizer", field="model_graph", help="The Sound tokenizer template."),
            TemplateInputDef(step="sound_tokenizer", field="dataset_path", help="The same folder."),
            TemplateInputDef(step="generator", field="model_graph", help="The Joint audio and video template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same folder."),
        ],
        provide="videos/ with short MP4 clips, audio/ with a WAV file for each and a manifest.jsonl of description, clip "
        "and sound.",
        estimate="About an hour on the CPU; a GPU for longer clips",
    ),
]
