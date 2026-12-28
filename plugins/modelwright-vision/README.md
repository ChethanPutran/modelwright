# modelwright-vision

A Modelwright plugin for **pictures with words and boxes**.

- **Training step:** the model family *Vision-language model* fine-tunes a pretrained one (LLaVA, SmolVLM, Idefics...) on
  pictures with captions, with LoRA, on one or several GPUs (training backend `hf-vlm`).
- **Featurize step:** the data type *Image and boxes* cleans pictures with labelled boxes.
- **Model Studio:** starter graphs that write a caption, and that answer a question about a picture by class.
- **Pipeline template, sample and guided project:** Image captioning, Captioned shapes and Street eyes.

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. The platform itself reads pictures and pictures with captions, trains Model Studio graphs on them, and
evaluates and serves vision-language models that were already trained.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-vision   # with the other extras you use
```

In Docker: `PLUGINS="vision"` (Compose installs it by default, with the other domains).
