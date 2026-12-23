"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds four data-pipeline steps for web text, for text rows: a WARC source (``warc``), Extract text
(``extract``, trafilatura), Detect language (``language``, fastText) and Tokenize (``tokens``). With the built-in
text steps (clean, filter, near duplicates, chunk) they build a web-crawl cleaning pipeline. Disabling the plugin
removes the steps.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_web_text import extract, language, tokens, warc

MANIFEST = {
    "name": "modelwright-web-text",
    "version": "0.1.0",
    "description": "Data-pipeline steps for web text: a WARC source, text extraction, language detection, tokenize.",
    "kinds": ["data_step"],
    "plugin_api": "1.0",
}

STEPS = (warc.STEP, extract.STEP, language.STEP, tokens.STEP)


def register(context: PluginContext) -> None:
    for step in STEPS:
        context.register_data_step(step)
