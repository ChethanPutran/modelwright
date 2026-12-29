# modelwright-datagen

A Modelwright plugin with **data generators that use a model**, for the Generators screen and the Generator step of
data pipelines:

- **Learned from a real table:** a Gaussian copula, a TVAE or a CTGAN fitted to one of your tables.
- **Written by a language model:** texts from Claude or an OpenAI-compatible server, with a cost cap and cached answers.
  This sends your prompts and examples to that service, so it is installed on purpose.
- **Images from prompts:** a diffusion model (SD-Turbo by default), one class per prompt.
- **Speech from text:** SpeechT5, in up to seven voices.

These were part of the platform before this plugin and keep their ids, so saved generators and pipelines work as before
once it is installed. The generators that follow rules (tables, time series, shapes, text templates) and every verifier
need no plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-datagen   # with the other extras you use
```

In Docker: `PLUGINS="datagen"` (Compose installs it by default). It replaces the backend extra `diffusion`.
