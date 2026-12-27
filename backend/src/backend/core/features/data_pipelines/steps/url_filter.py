"""Filter by domain: drops (or keeps only) the rows whose URL is on a list of domains, such as a blacklist of web
crawl hosts. A domain also covers its subdomains: ``example.com`` matches ``news.example.com``.

The list is the domains typed in the step and, optionally, a text file with one domain per line (``#`` starts a
comment), in the format of public blacklists such as UT1's. A list entry may be a host, a URL or a host with a path; its
host is what counts. A row without the URL column passes through unchanged; a value that is not a URL with a host is
not on the list. The step works on any rows with a URL column, so it carries no ``modalities``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt


class UrlFilterSettings(StepSettings):
    column: str = Field(default="url", json_schema_extra={"label": "URL column", "type": "text", "columns": "one"})
    domains: str = Field(
        default="",
        description="Separated by commas or spaces; a domain also matches its subdomains",
        json_schema_extra={"label": "Domains", "type": "text"},
    )
    list_file: str = Field(
        default="",
        description="A text file with one domain per line (# starts a comment), under the data folder or an allowed "
        "input folder",
        json_schema_extra={"label": "Domain list file", "type": "text"},
    )
    mode: Literal["drop", "keep"] = Field(
        default="drop",
        json_schema_extra={
            "label": "Rows on the list",
            "type": "select",
            "options": [opt("drop", "Drop them"), opt("keep", "Keep only them")],
        },
    )


def host_of(value: object) -> str | None:
    """The lower-case host of a URL or of a bare host (with or without a path or port); None when there is none."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        host = urlsplit(text if "://" in text else f"//{text}").hostname
    except ValueError:  # a malformed URL (an unclosed IPv6 bracket)
        return None
    if not host:
        return None
    return host.strip(".") or None


def parse_domains(lines: Iterable[str]) -> set[str]:
    """The hosts of the list's entries; blank lines and ``#`` comments are skipped."""
    out: set[str] = set()
    for line in lines:
        entry = line.split("#", 1)[0].strip()
        host = host_of(entry.removeprefix("*.")) if entry else None
        if host:
            out.add(host)
    return out


def listed(host: str, domains: set[str]) -> bool:
    """``host`` or one of its parent domains is in ``domains``."""
    labels = host.split(".")
    return any(".".join(labels[i:]) in domains for i in range(len(labels)))


def _domains(node_id: str, s: UrlFilterSettings, ctx: RunContext) -> set[str]:
    domains = parse_domains(s.domains.replace(",", " ").split())
    if s.list_file.strip():
        try:
            path = ctx.check_path(s.list_file.strip())
        except StepError as exc:
            raise StepError(str(exc), node_id, "list_file") from exc
        if not path.is_file():
            raise StepError(f"{s.list_file.strip()} is not a file", node_id, "list_file")
        with path.open(encoding="utf-8", errors="replace") as lines:
            domains |= parse_domains(lines)
    if not domains:
        raise StepError("Enter the domains, or a domain list file with at least one", node_id, "domains")
    return domains


def run_url_filter(node_id: str, s: UrlFilterSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.column.strip():
        raise StepError("Enter the URL column", node_id, "column")
    if rows and not any(s.column in row.fields for row in rows):
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    domains = _domains(node_id, s, ctx)
    keep_listed = s.mode == "keep"
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields:
            out.append(row)
            continue
        host = host_of(row.fields[s.column])
        if (host is not None and listed(host, domains)) == keep_listed:
            out.append(row)
    return StepResult(out, outputs=f"{len(rows) - len(out):,} rows dropped")


def _summary(s: UrlFilterSettings) -> str:
    source = ", ".join(part for part in (s.domains.strip() and "typed domains", s.list_file.strip()) if part)
    return f"{'drop' if s.mode == 'drop' else 'keep only'} {source or 'no list yet'}"


STEPS = [
    StepDef(
        id="filter_by_domain",
        name="Filter by domain",
        category="transform",
        icon="globe",
        description="Drops the rows whose URL is on a list of domains (a blacklist), or keeps only those. A domain "
        "covers its subdomains; the list is typed in or read from a file with one domain per line.",
        settings=UrlFilterSettings,
        run=run_url_filter,
        summary=_summary,
    ),
]
