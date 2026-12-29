# modelwright-hubs

A Modelwright plugin with **more dataset hubs for the Data sources screen**:

- **Kaggle:** search, details and import of a dataset's files. It needs a project secret with the value
  `USERNAME:API_KEY`, picked on the screen.
- **OpenML:** search, details and import of a table as Parquet, with its default target recorded. No account needed.

Imports keep to the size limit of dataset uploads and can be stopped.

These were part of the platform before this plugin and keep their ids, so datasets already imported still show as
imported. The Hugging Face Hub, the torchvision datasets and connected storage need no plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-hubs   # with the other extras you use
```

In Docker: `PLUGINS="hubs"` (Compose installs it by default).
