"""Multimodal modality: examples of typed parts (image, audio, text) and a target (D24 §3.2).

A dataset folder holds ``multimodal.jsonl`` plus the ``images/`` and ``audio/`` its parts use; ``data.py`` reads it,
``featurize.py`` cleans each part by its kind, and ``pairs.py`` turns the examples of one image plus text into the
(image, prompt, answer) pairs the vision-language trainer reads. Audio parts are carried and cleaned, not trained on."""
