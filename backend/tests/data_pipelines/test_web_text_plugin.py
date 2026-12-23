"""The ``modelwright-web-text`` plugin (kinds ``data_step`` and ``data_verifier``): a WARC crawl becomes clean,
English, deduplicated, tokenized text through its steps and the built-in text steps; its language verifier drops
generated text in other languages; both leave with the plugin."""

from __future__ import annotations

import io
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from first_party_plugins import registered, web_text_ready

from backend.core.engines.data_generation import GeneratedRecord, GenerationContext, generate, parse
from backend.core.engines.data_generation.records import GeneratorError
from backend.core.engines.data_generation.verifiers import VERIFIERS, Verifier, register_verifier
from backend.core.features.data_generators.catalog import verifier_catalog
from backend.core.features.data_pipelines import DocumentError, engine, graph, step_catalog
from backend.core.features.data_pipelines.rows import Row
from backend.core.features.data_pipelines.steps import STEPS, StepDef
from backend.core.features.plugins.context import PluginContext, PluginError

from .test_frameworks import context, edges, node, store  # noqa: F401  (a fixture)

pytestmark = pytest.mark.skipif(not web_text_ready(), reason="needs warcio, trafilatura and fasttext-predict")

STORY = (
    "The river valley was settled by farmers who grew wheat and barley along the banks. Over many centuries the "
    "villages grew into towns, and the towns traded grain, wool and timber with the cities of the coast. "
)
GREEK = "Ο ποταμός κυλούσε ήσυχα μέσα από την κοιλάδα και τα χωριά μεγάλωναν γύρω του σιγά σιγά. " * 3


def page(body: str) -> str:
    return (
        "<html><head><title>Valley</title></head><body><nav>Home | About | Login</nav>"
        f"<article><h1>The valley</h1><p>{body}</p><p>{body}</p></article>"
        "<footer>Cookie policy · All rights reserved</footer></body></html>"
    )


PAGES = [
    ("https://a.example/valley", "text/html; charset=utf-8", page(STORY)),
    ("https://b.example/copy", "text/html", page(STORY)),  # the same article on another site
    ("https://c.example/greek", "text/html; charset=utf-8", page(GREEK)),
    ("https://d.example/logo.png", "image/png", "not html"),
    ("https://e.example/empty", "text/html", "<html><body><nav>Menu</nav></body></html>"),
]


def write_warc(path: Path) -> Path:
    from warcio.statusandheaders import StatusAndHeaders
    from warcio.warcwriter import WARCWriter

    with path.open("wb") as out:
        writer = WARCWriter(out, gzip=True)
        for url, content_type, body in PAGES:
            headers = StatusAndHeaders("200 OK", [("Content-Type", content_type)], protocol="HTTP/1.1")
            record = writer.create_warc_record(
                url, "response", payload=io.BytesIO(body.encode("utf-8")), http_headers=headers
            )
            writer.write_record(record)
    return path


class FakeLanguageModel:
    """fastText's ``predict`` for the two languages in the crawl."""

    def predict(self, text: str, k: int = 1) -> tuple[tuple[str, ...], tuple[float, ...]]:
        greek = sum("α" <= c <= "ω" for c in text) > len(text) / 3
        return ((f"__label__{'el' if greek else 'en'}",), (0.98,))


def write_tokenizer(path: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    words = sorted({w for w in STORY.replace(".", " ").replace(",", " ").split()} | {"The", "valley"})
    vocab = {"[UNK]": 0, "[PAD]": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path))
    return path


@pytest.fixture
def plugin(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    with registered("modelwright-web-text") as module:
        from modelwright_web_text import language

        monkeypatch.setattr(language, "load_model", lambda path: FakeLanguageModel())
        yield module


def unload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove what the plugin registers, for this test: an app start-up in this process may have loaded it."""
    for step_id in ("warc_source", "extract_text", "detect_language", "tokenize"):
        monkeypatch.delitem(STEPS, step_id, raising=False)
    monkeypatch.delitem(VERIFIERS, "language", raising=False)


def run(store: Any, *steps: tuple[str, dict[str, Any]]) -> list[Row]:
    nodes = [node(f"s{i}", step, **settings) for i, (step, settings) in enumerate(steps)]
    ids = [n["id"] for n in nodes]
    result = engine.run_graph({"nodes": nodes, "edges": edges(*pairwise(ids))}, ids[-1], context(store))
    assert result.error is None, result.error
    return result.rows(ids[-1])


def test_a_crawl_becomes_clean_english_unique_tokenized_text(plugin: Any, store: Any, tmp_path: Path) -> None:
    warc = write_warc(tmp_path / "crawl.warc.gz")
    tokenizer = write_tokenizer(tmp_path / "tokenizer.json")

    rows = run(
        store,
        ("warc_source", {"path": str(warc)}),
        ("extract_text", {}),
        ("filter_text", {"min_chars": 50}),
        ("detect_language", {"keep": "en"}),
        ("remove_near_duplicates", {}),
        ("tokenize", {"tokenizer": str(tokenizer), "max_length": 16, "padding": "max_length"}),
    )

    # b repeats a, c is Greek, d is an image and e has only a menu
    assert [row.fields["url"] for row in rows] == ["https://a.example/valley"]
    fields = rows[0].fields
    assert "html" not in fields
    assert "Login" not in fields["text"] and "Cookie" not in fields["text"] and "wheat and barley" in fields["text"]
    assert (fields["language"], fields["language_score"]) == ("en", 0.98)
    assert len(fields["input_ids"]) == 16 and fields["n_tokens"] == 16  # truncated to 16, so nothing is padding


def test_a_preview_reads_the_first_pages_and_the_steps_name_bad_settings(
    plugin: Any, store: Any, tmp_path: Path
) -> None:
    warc = write_warc(tmp_path / "crawl.warc.gz")
    ctx = context(store)
    ctx.sample_rows = 2
    source = STEPS["warc_source"]

    pages = source.run("w", source.parse("w", {"path": str(warc)}), [], ctx)  # type: ignore[misc]

    assert [row.fields["url"] for row in pages.rows] == ["https://a.example/valley", "https://b.example/copy"]
    tokenize = STEPS["tokenize"]
    with pytest.raises(Exception, match="Enter a tokenizer"):
        tokenize.run("t", tokenize.parse("t", {}), [Row("r", {"text": "x"})], ctx)  # type: ignore[misc]


def test_the_plugin_adds_text_steps_and_disabling_removes_them(monkeypatch: pytest.MonkeyPatch) -> None:
    def catalog() -> dict[str, Any]:
        return {step["id"]: step for step in step_catalog()}

    unload(monkeypatch)

    assert "warc_source" not in catalog()
    with registered("modelwright-web-text"):
        steps = catalog()
        assert {"warc_source", "extract_text", "detect_language", "tokenize"} <= set(steps)
        assert steps["extract_text"]["modalities"] == ["text"]
        images = {
            "nodes": [node("img", "image_folder", path="pets"), node("x", "extract_text")],
            "edges": edges(("img", "x")),
        }
        with pytest.raises(DocumentError, match="x works on text rows"):
            graph.check_document(images)
    assert "warc_source" not in catalog()
    with pytest.raises(DocumentError, match="needs the plugin enabled"):
        graph.check_document({"nodes": [node("w", "warc_source")], "edges": []})


def test_a_data_step_needs_its_kind_and_a_free_id() -> None:
    step = StepDef(
        id="clean_text", name="Mine", category="transform", description="", settings=STEPS["combine"].settings
    )
    with pytest.raises(PluginError, match="does not declare the kind 'data_step'"):
        PluginContext("p", ["data_framework"]).register_data_step(step)
    context_ = PluginContext("p", ["data_step"])
    with pytest.raises(PluginError, match="already registered"):
        context_.register_data_step(step)


def test_the_language_verifier_drops_generated_text_in_other_languages(plugin: Any) -> None:
    doc = {
        "modality": "text",
        "kind": "text.template",
        "settings": {"templates": ["greek: " + GREEK, "english: " + STORY]},
        "verifiers": [{"id": "language", "settings": {"columns": ["text"], "keep": ["en"]}}],
        "output": {"format": "csv"},
    }
    result = generate(parse(doc), 40, GenerationContext(seed=0))
    assert result.records and all(r.fields["label"] == "english" for r in result.records)
    assert result.dropped["language:wrong_language"] == 40 - len(result.records)

    verifier = VERIFIERS["language"]
    rows = [GeneratedRecord({"text": STORY, "response": GREEK}), GeneratedRecord({"text": STORY, "other": GREEK})]
    checked = verifier.check(rows, verifier.settings(), GenerationContext(seed=0))
    assert checked.kept == rows[1:] and checked.dropped == {"wrong_language": 1}
    assert checked.metrics["languages"] == {"el": 1, "en": 2}
    unsure = verifier.check(rows[1:], verifier.settings(min_score=0.99), GenerationContext(seed=0))
    assert unsure.kept == []
    with pytest.raises(GeneratorError, match="at least one language"):
        verifier.check(rows, verifier.settings(keep=[" "]), GenerationContext(seed=0))


def test_the_language_verifier_leaves_with_the_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    unload(monkeypatch)
    with registered("modelwright-web-text"):
        listed = {v["id"]: v for v in verifier_catalog()}
        assert listed["language"]["modalities"] == ["text"]
        assert {f["key"] for f in listed["language"]["fields"]} >= {"columns", "keep", "min_score"}
    assert "language" not in VERIFIERS
    doc = {"modality": "text", "kind": "text.template", "verifiers": [{"id": "language"}], "output": {"format": "csv"}}
    with pytest.raises(GeneratorError, match="needs the plugin enabled"):
        parse(doc)


def test_a_data_verifier_needs_its_kind_and_a_free_id() -> None:
    taken = Verifier(**{**VERIFIERS["dedup"].__dict__})
    with pytest.raises(PluginError, match="does not declare the kind 'data_verifier'"):
        PluginContext("p", ["data_step"]).register_data_verifier(taken)
    with pytest.raises(PluginError, match="already registered"):
        PluginContext("p", ["data_verifier"]).register_data_verifier(taken)
    undo = register_verifier(Verifier(**{**VERIFIERS["dedup"].__dict__, "id": "mine"}))
    assert "mine" in VERIFIERS
    undo()
    assert "mine" not in VERIFIERS
