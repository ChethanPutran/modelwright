"""The WARC source: the HTML pages of a WARC file (a web crawl, such as Common Crawl's), one row per page."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import Field
from warcio.archiveiterator import ArchiveIterator
from warcio.exceptions import ArchiveLoadFailed

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult
from backend.core.features.data_pipelines.steps.sources import SourceSettings, source_path

WARC_SUFFIXES = (".warc", ".warc.gz")
HTML_TYPES = ("text/html", "application/xhtml+xml")


class WarcSettings(SourceSettings):
    max_pages: int = Field(
        default=0, ge=0, json_schema_extra={"label": "Most pages to read (0 = all)", "type": "number"}
    )


def warc_files(path: Path, node_id: str) -> list[Path]:
    """The WARC file, or the WARC files of a folder in name order."""
    files = [path] if path.is_file() else sorted(f for f in path.rglob("*") if f.name.endswith(WARC_SUFFIXES))
    if not files or not files[0].name.endswith(WARC_SUFFIXES):
        raise StepError(f"{path.name}: no {' or '.join(WARC_SUFFIXES)} file", node_id, "path")
    return files


def _charset(content_type: str) -> str:
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.lower() == "charset" and value:
            return value.strip("\"' ")
    return "utf-8"


def html_pages(files: list[Path], node_id: str) -> Iterator[dict[str, Any]]:
    """The HTTP responses with an HTML body, as url, date and the decoded page."""
    for file in files:
        try:
            with file.open("rb") as stream:
                for record in ArchiveIterator(stream):
                    if record.rec_type != "response" or record.http_headers is None:
                        continue
                    content_type = record.http_headers.get_header("Content-Type") or ""
                    if not content_type.lower().startswith(HTML_TYPES):
                        continue
                    body = record.content_stream().read()
                    try:
                        html = body.decode(_charset(content_type), errors="replace")
                    except LookupError:  # an unknown charset name
                        html = body.decode("utf-8", errors="replace")
                    yield {
                        "url": record.rec_headers.get_header("WARC-Target-URI"),
                        "date": record.rec_headers.get_header("WARC-Date"),
                        "html": html,
                    }
        except (ArchiveLoadFailed, OSError, EOFError) as exc:
            raise StepError(f"Cannot read {file.name}: {exc}", node_id, "path") from exc


def run_warc(node_id: str, s: WarcSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    files = warc_files(source_path(node_id, s, ctx), node_id)
    limits = [n for n in (s.max_pages, ctx.sample_rows) if n]
    limit = min(limits) if limits else None  # a preview reads the first pages, not a random sample of a crawl
    out = []
    for index, page in enumerate(html_pages(files, node_id)):
        if limit is not None and index >= limit:
            break
        ctx.checkpoint()
        out.append(Row(id=f"w{index}", fields=page))
    if not out:
        raise StepError(f"No HTML pages in {', '.join(f.name for f in files)}", node_id, "path")
    return StepResult(out, outputs=f"{len(out):,} pages from {len(files)} file(s)")


STEP = StepDef(
    id="warc_source",
    name="WARC file",
    category="source",
    description="The HTML pages of a WARC web crawl (.warc or .warc.gz, or a folder of them): url, date and html.",
    settings=WarcSettings,
    run=run_warc,
    summary=lambda s: s.path or s.dataset_id or "—",
    modalities=("text",),
)
