# modelwright-generative

A Modelwright plugin for **models that make things**: pictures, and with the audio and video plugins sounds and clips.

- **Training step:** the tasks *GAN*, *VAE*, *Diffusion (DDPM)*, *Flow matching*, *Tokenizer for pictures and clips*, *Token
  generation* (one by one, or by filling in) and *Multimodal tokens* for Model Studio graphs, on pixels or in the latent
  space of a trained autoencoder.
- **Model Studio:** the timestep embedding, DiT blocks, the parts of a VAE, the finite scalar quantizer and normalizing-flow
  layers; starter graphs: Diffusion Transformer, Picture tokenizer, Unified autoregressive, Unified diffusion and Multimodal
  masked generator.
- **Pipeline templates, samples and a guided project:** Image generation and three that join pictures with captions, with
  Shape painter, Shapes both ways, Shapes from words, Fill in shapes and Galaxy painter.

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. Models that were already trained load without it.

The `audio` and `video` plugins need this one: their generators use its components and training tasks. Installing one of
them installs it too.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-generative   # with the other extras you use
```

In Docker: `PLUGINS="generative"` (Compose installs it by default, with the other domains).
