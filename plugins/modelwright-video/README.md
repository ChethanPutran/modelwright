# modelwright-video

A Modelwright plugin for **video**: clips, and clips with texts.

- **Featurize step:** the data type Video samples frames of clips, one sub-folder per class, into an image folder that image
  and clip models train on. Video and caption cleans clips that come with texts.
- **Model Studio:** starter graphs that classify clips, answer questions about them, make them (diffusion, tokens, a latent
  space), restore and edit them, and a world model that continues a clip as actions say.
- **Pipeline templates and samples:** video classifier, video generation, enhancement and editing, autoregressive and masked
  video, the world model, and the preparation of captioned clips.
- **Guided projects:** Forest camera, Deep-sea film and Storm watch.

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. The platform itself reads clips, so models that were already trained run and are served without it.

The template "Joint audio and video" of `modelwright-audio` trains the video tokenizer of this plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-video   # with the other extras you use
```

In Docker: `PLUGINS="video"` (Compose installs it by default, with `onnx`, `graph`, `3d`, `timeseries` and `audio`).
