"""Filter by domain: rows whose URL is on a list of domains (typed or from a file) are dropped, or kept alone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.core.features.data_pipelines import engine
from backend.core.features.data_pipelines.steps.url_filter import host_of, listed, parse_domains

from .test_frameworks import context, edges, node, store  # noqa: F401  (a fixture)

PAGES = [
    {"url": "https://news.Example.com:8443/a?b=1", "text": "a"},
    {"url": "http://example.com.evil.org/x", "text": "b"},  # example.com is only a part of this host
    {"url": "bad.example.net/page", "text": "c"},  # no scheme
    {"url": "https://good.org/", "text": "d"},
    {"url": "", "text": "e"},  # no host
    {"url": "http://[::1", "text": "f"},  # malformed
    {"text": "g"},  # no URL column
]


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    path = tmp_path / "pages.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in PAGES))
    return path


def texts(store: Any, path: Path, **settings: Any) -> list[str]:
    document = {
        "nodes": [node("src", "table_file", path=str(path)), node("f", "filter_by_domain", **settings)],
        "edges": edges(("src", "f")),
    }
    run = engine.run_graph(document, "f", context(store))
    assert run.error is None, run.error
    return [row.fields["text"] for row in run.rows("f")]


def test_hosts_and_lists_are_normalised() -> None:
    assert host_of("HTTPS://News.Example.com:8443/x") == "news.example.com"
    assert host_of("example.org/path") == "example.org"
    assert host_of("") is None and host_of(None) is None and host_of("http://[::1") is None
    assert parse_domains(["# UT1 adult", "*.Bad.example.net", "https://x.org/page  # a URL", "", "ok.com."]) == {
        "bad.example.net",
        "x.org",
        "ok.com",
    }
    assert listed("a.b.example.com", {"example.com"}) and not listed("example.com.evil.org", {"example.com"})


def test_listed_domains_and_their_subdomains_are_dropped(store: Any, pages: Path) -> None:
    assert texts(store, pages, domains="example.com, example.net") == ["b", "d", "e", "f", "g"]


def test_keep_only_the_listed_domains(store: Any, pages: Path) -> None:
    assert texts(store, pages, domains="example.com good.org", mode="keep") == ["a", "d", "g"]


def test_a_list_file_adds_to_the_typed_domains(store: Any, pages: Path, tmp_path: Path) -> None:
    listing = tmp_path / "blacklist" / "domains"
    listing.parent.mkdir()
    listing.write_text("# a blacklist\nexample.net\n\ngood.org # a comment\n")

    assert texts(store, pages, domains="example.com", list_file=str(listing)) == ["b", "e", "f", "g"]


@pytest.mark.parametrize(
    ("settings", "field", "message"),
    [
        ({}, "domains", "Enter the domains"),
        ({"domains": " , "}, "domains", "Enter the domains"),
        ({"domains": "x.org", "column": "link"}, "column", "No column 'link'"),
        ({"domains": "x.org", "list_file": "missing.txt"}, "list_file", "does not exist"),
        ({"domains": "x.org", "list_file": "/etc/hosts"}, "list_file", ""),  # outside the allowed folders
    ],
)
def test_bad_settings_name_their_field(
    store: Any, pages: Path, settings: dict[str, Any], field: str, message: str
) -> None:
    document = {
        "nodes": [node("src", "table_file", path=str(pages)), node("f", "filter_by_domain", **settings)],
        "edges": edges(("src", "f")),
    }
    run = engine.run_graph(document, "f", context(store))
    assert run.error is not None and run.error.node_id == "f" and run.error.field == field
    assert message in str(run.error)
