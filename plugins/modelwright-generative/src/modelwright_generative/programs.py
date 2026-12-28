"""The plugin's training programs (``ml/training/programs.py``), under the names they had in the core, and the GAN trainer
as one of them: it owns its loop (``kind="runner"``), so ``run_gan`` maps the shared ``ProgramParams`` onto its settings."""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.programs import ProgramParams, ProgramSpec

PROGRAMS = [
    ProgramSpec(
        "gan",
        "GAN",
        "This graph generates; it needs a 'discriminator' submodel to train against",
        "modelwright_generative.programs:run_gan",
        kind="runner",
    ),
    ProgramSpec(
        "vae",
        "VAE",
        "Reconstruction plus a KL term on the latent",
        "modelwright_generative.generative:VaeProgram",
    ),
    ProgramSpec(
        "diffusion",
        "Diffusion (DDPM)",
        "Noise prediction with a DDPM schedule and ancestral sampler",
        "modelwright_generative.generative:DiffusionProgram",
    ),
    ProgramSpec(
        "flow_matching",
        "Flow matching",
        "Velocity regression along straight paths from noise, Euler sampler",
        "modelwright_generative.generative:FlowMatchingProgram",
    ),
    ProgramSpec(
        "tokenizer",
        "Tokenizer for pictures and clips",
        "Rebuilds its input through a quantizer, whose codes are tokens",
        "modelwright_generative.token_programs:TokenizerProgram",
    ),
    ProgramSpec(
        "token_autoregressive",
        "Token generation, one by one",
        "A causal model writes the tokens of a trained tokenizer",
        "modelwright_generative.token_programs:TokenAutoregressiveProgram",
    ),
    ProgramSpec(
        "token_masked",
        "Token generation by filling in",
        "Predicts hidden tokens of a trained tokenizer, many at a time (MaskGIT)",
        "modelwright_generative.token_programs:TokenMaskedProgram",
    ),
    ProgramSpec(
        "multimodal_autoregressive",
        "Multimodal tokens, one by one",
        "A causal model writes a text and the tokens of pictures, clips or sounds in one sequence, in any order",
        "modelwright_generative.multimodal_programs:MultimodalAutoregressiveProgram",
    ),
    ProgramSpec(
        "multimodal_masked",
        "Multimodal tokens, by filling in",
        "Fills in any hidden part of a text and of picture, clip or sound tokens, many at a time (4M)",
        "modelwright_generative.multimodal_programs:MultimodalMaskedProgram",
    ),
]


def run_gan(params: ProgramParams, hooks: RunHooks) -> dict[str, Any]:
    """Options: ``discriminator_steps``."""
    from modelwright_generative.gan import GanTrainingParams, train_gan

    return train_gan(
        GanTrainingParams(
            package=params.package,
            dataset_path=params.dataset_path,
            output_dir=params.output_dir,
            learning_rate=params.learning_rate,
            batch_size=params.batch_size,
            num_epochs=params.num_epochs,
            max_steps=params.max_steps,
            discriminator_steps=params.options.get("discriminator_steps", 1),
            seed=params.seed,
            device=params.device,
            optimizer="adam" if params.optimizer == "adamw" else params.optimizer,
            weight_decay=params.weight_decay,
            mixed_precision=params.mixed_precision,
            gradient_accumulation_steps=params.gradient_accumulation_steps,
            extras=params.extras,
        ),
        hooks,
    )
