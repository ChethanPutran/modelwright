# modelwright-web-text

A Modelwright plugin that adds data-pipeline steps for cleaning web text, such as a Common Crawl WARC file, into a
training dataset. A default Modelwright install does not include these steps or their packages.

| Step | What it does | Package |
|---|---|---|
| **WARC file** (source) | One row per HTML page of a `.warc` or `.warc.gz` file, or a folder of them: `url`, `date`, `html` | warcio |
| **Extract text** | The main text of each page, without menus, footers and ads; pages without text are dropped | trafilatura |
| **Detect language** | Adds `language` and `language_score` and keeps the languages you list | fastText (`fasttext-predict`) |
| **Tokenize** | Adds `input_ids`, `attention_mask` and `n_tokens`, truncated and optionally padded | transformers (from the backend) |

All four are for text rows, as are the built-in text steps (clean, filter, near duplicates, chunk).

## Install

Install the plugin into the backend's environment:

```bash
cd backend
uv sync --extra cpu --extra plugin-web-text
```

The backend's `plugin-web-text` extra installs the plugin from this folder (editable). Keep the extra in every later
`uv sync`, with your other extras; a sync without it removes the plugin. In Docker, name it in the image's `PLUGINS`
build argument (see `docs/DEPLOYMENT.md`).

Restart the backend. The plugin has no permissions to approve, so it loads at start-up and shows on the **Plugins**
page. Disabling it there removes the steps. A saved pipeline that uses them is then refused until the plugin is enabled
again.

## Use

A pipeline in the style of a web-crawl cleaning job:

WARC file → Extract text → Filter texts (length) → Detect language (keep `en`) → Remove near duplicates → Tokenize →
Write dataset

- **Detect language** uses fastText's `lid.176.ftz` model (176 languages, under 1 MB, CC BY-SA 3.0). It is downloaded
  once into `<RUNTIME_PATH>/models/fasttext/`. On a server without internet access, copy the file under the runtime
  folder or `INPUT_PATH_ROOTS` and enter its path in **Model file**.
- **Tokenize** takes a Hugging Face Hub name (downloaded by transformers), or the absolute path of a tokenizer folder or
  `tokenizer.json` (a tokenizer trained on the platform, for example).

## Limits

- A preview reads the first pages of the crawl, not a random sample.
- The steps run on the built-in engine with every framework. The Code view shows them as comments.
