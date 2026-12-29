# modelwright-scrapers

A Modelwright plugin with **sources for the Data collection step**:

- **Texts:** Wikipedia articles, arXiv titles and abstracts, Project Gutenberg books and Open Library descriptions.
- **Images with captions:** from Wikimedia Commons, or from pages you list, as a dataset for vision models. Licences,
  `robots.txt` and "no AI" marks are respected.

They run side by side, each with its own rate limit, and can be paused or stopped one by one. All requests go through the
platform's polite HTTP client, which refuses private addresses.

These were part of the platform before this plugin and keep their ids, so saved pipelines work as before once it is
installed. The web crawler and the Hugging Face Hub need no plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-scrapers   # with the other extras you use
```

In Docker: `PLUGINS="scrapers"` (Compose installs it by default).
