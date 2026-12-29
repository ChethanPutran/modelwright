# modelwright-labeling

A Modelwright plugin with the **labeling tool** (the Labeling screen):

- **Tasks** on a version of an image dataset or a table, with classes, keyboard keys and boxes.
- **Each labeler's queue:** in order, shuffled, or the items a model is least sure of first. Items can be skipped and
  annotations undone.
- **Agreement** between labelers (Cohen's kappa) and the items they disagree on.
- **Export** to Label Studio JSON, CSV or COCO, and saving the labels as the next version of the dataset.
- **Suggestions** from a classifier trained in Model Studio.

This was part of the platform before this plugin. The tasks and annotations are in the platform's database: they are
kept while the plugin is not installed and are there again once it is.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-labeling   # with the other extras you use
```

In Docker: `PLUGINS="labeling"` (Compose installs it by default).
