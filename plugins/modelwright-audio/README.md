# modelwright-audio

A Modelwright plugin for **sound**: recordings, speech and music.

- **Featurize step:** the data type Audio turns WAV clips, one sub-folder per class, into pictures of their frequencies
  (mel spectrograms) that an image model trains on. Audio and transcript cleans recordings that come with texts.
- **Model Studio:** starter graphs that recognise speech, write it, make sound effects and music, turn sound into tokens and
  back, and write a clip together with its sound.
- **Pipeline templates and samples:** keyword spotting, audio generation, sound effects, text to speech, text to music,
  speech to speech, speech recognition, written music, and joint audio and video.

These were part of the platform before this plugin and keep their ids, so saved graphs and pipelines work as before once
it is installed. The platform itself reads and writes sound, so models that were already trained run and are served without
it.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-audio   # with the other extras you use
```

In Docker: `PLUGINS="audio"` (Compose installs it by default, with `onnx`, `graph`, `3d` and `timeseries`).
