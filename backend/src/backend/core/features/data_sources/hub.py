"""The Hugging Face Hub, read through its public HTTP APIs (search, repository info, the dataset viewer).

Every request goes through an HTTP client with ``PoliteHttpClient``'s interface (``core/engines/data_collection/sources.py``):
public addresses only, timeouts, a request rate limit and retries. Tests pass a fake client. Nothing is cached or
stored here except what an import downloads.

- Search: ``GET https://huggingface.co/api/{datasets|models}?search=&sort=&filter=&limit=`` (no total count; the
  API pages by cursor in a Link header that the client does not expose, so pages are cut from one longer answer).
- Details: the repository info (licence, gated, files) and the dataset viewer's ``/info`` (configs, splits, columns)
  and ``/size`` (bytes of the Parquet files an import downloads).
- Import files: the dataset viewer's ``/parquet`` list of Parquet files per config and split. Gated and private
  datasets need a Hugging Face token (the import's ``token_secret``, sent as a bearer token by the HTTP client).
  Datasets the viewer has not converted to Parquet (loading scripts, some very large ones) cannot be imported (ISS-0199).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from backend.core.features.data_sources.models import DataSourceError, DataSourceNotFoundError, HubUnreachableError

logger = logging.getLogger(__name__)

API = "https://huggingface.co/api"
VIEWER = "https://datasets-server.huggingface.co"
NO_PARQUET_HINT = (
    "Gated or private datasets need a Hugging Face access token: store it as a project secret allowed for "
    "data_collection and name it in token_secret. Datasets with a loading script, or too large for the dataset "
    "viewer, have no Parquet conversion and cannot be imported yet."
)
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$")
MAX_SEARCH = 100
MAX_DESCRIPTION_CHARS = 300
SORT_KEYS = {"downloads": "downloads", "updated": "lastModified", "likes": "likes"}
# Licences without use restrictions beyond attribution or share-alike.
OPEN_LICENSES = {
    "apache-2.0",
    "mit",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "odc-by",
    "pddl",
    "odbl",
    "bsd-3-clause",
    "bsd-2-clause",
    "bsd",
    "unlicense",
    "cdla-permissive-2.0",
    "cdla-permissive-1.0",
}


class HubHttp(Protocol):
    """What the hub needs of an HTTP client (``PoliteHttpClient`` has it)."""

    async def request(
        self, url: str, *, params: dict[str, Any] | None = None, as_json: bool = False
    ) -> tuple[Any, str]: ...

    async def download(
        self, url: str, dest: Path, on_progress: Callable[[int, int | None], Awaitable[None]]
    ) -> None: ...


@dataclass
class ParquetFile:
    config: str
    split: str
    url: str
    filename: str
    size: int


def check_ref(ref: str) -> str:
    """A Hub repository id ('owner/name' or 'name'); DataSourceError for anything else (it goes into URLs)."""
    ref = (ref or "").strip()
    if not REF_RE.match(ref) or ".." in ref:
        raise DataSourceError(f"{ref!r} is not a Hugging Face repository id ('owner/name')")
    return ref


async def _get(http: HubHttp, url: str, params: dict[str, Any] | None = None) -> Any:
    import aiohttp

    from backend.core.engines.data_collection.sources import BlockedAddressError, HttpError

    try:
        body, _ = await http.request(url, params=params, as_json=True)
    except HttpError as exc:
        if exc.status in (401, 403, 404):
            raise DataSourceNotFoundError(f"The Hub has no public item at {url} (HTTP {exc.status})") from exc
        raise HubUnreachableError(f"The Hub answered HTTP {exc.status} for {url}") from exc
    except BlockedAddressError as exc:
        raise HubUnreachableError(str(exc)) from exc
    except (TimeoutError, OSError, aiohttp.ClientError) as exc:
        raise HubUnreachableError(f"The Hub did not answer: {exc}") from exc
    return body


def _tag(tags: list[str], prefix: str) -> str | None:
    return next((t.split(":", 1)[1] for t in tags if t.startswith(prefix + ":")), None)


def assessment(license_id: str | None, gated: bool) -> dict[str, str]:
    """How usable an item is, from its licence and access: ``good`` for an open licence, ``warning`` for gated,
    non-commercial or restricted ones, ``neutral`` when no licence is stated."""
    if gated:
        return {"level": "warning", "text": "Gated: request access on the Hub first"}
    if not license_id:
        return {"level": "neutral", "text": "No licence stated"}
    lic = license_id.lower()
    if "-nc" in lic or "noncommercial" in lic:
        return {"level": "warning", "text": "Non-commercial licence"}
    if lic in OPEN_LICENSES:
        return {"level": "good", "text": "Open licence"}
    if lic in ("other", "unknown"):
        return {"level": "neutral", "text": "Licence: see the dataset card"}
    return {"level": "warning", "text": "Licence may limit use; read it first"}


def _result(hit: dict[str, Any], result_type: str) -> dict[str, Any]:
    tags = [str(t) for t in hit.get("tags") or []]
    license_id = _tag(tags, "license")
    gated = bool(hit.get("gated"))
    text = str(hit.get("description") or "").strip()
    if not text and result_type == "models":
        text = str(hit.get("pipeline_tag") or "")
    if len(text) > MAX_DESCRIPTION_CHARS:
        text = text[: MAX_DESCRIPTION_CHARS - 1] + "…"
    downloads = hit.get("downloads")
    return {
        "ref": str(hit.get("id")),
        "description": " ".join(text.split()),
        "downloads": int(downloads) if isinstance(downloads, int) else None,
        "size_bytes": None,  # the search API does not give sizes; details does
        "license": license_id,
        "assessment": assessment(license_id, gated),
        "imported": None,
    }


async def search(
    http: HubHttp, q: str, result_type: str, sort: str, filters: list[str], offset: int, limit: int
) -> tuple[list[dict[str, Any]], bool]:
    """One page of search results and whether more follow."""
    wanted = min(MAX_SEARCH, offset + limit + 1)
    params: dict[str, Any] = {"limit": wanted, "sort": SORT_KEYS.get(sort, "downloads"), "direction": -1}
    if q:
        params["search"] = q
    if filters:
        params["filter"] = ",".join(filters)
    if result_type == "datasets":
        params["full"] = "false"
    hits = await _get(http, f"{API}/{result_type}", params)
    if not isinstance(hits, list):
        raise HubUnreachableError("The Hub's search answer was not a list")
    page = [_result(h, result_type) for h in hits[offset : offset + limit] if isinstance(h, dict) and h.get("id")]
    return page, len(hits) > offset + limit


def _column_type(feature: Any) -> str:
    if isinstance(feature, dict):
        kind = str(feature.get("_type") or "")
        return str(feature.get("dtype")) if kind == "Value" and feature.get("dtype") else kind or "unknown"
    if isinstance(feature, list):
        return "Sequence"
    return "unknown"


async def details(http: HubHttp, ref: str) -> dict[str, Any]:
    """``HubItemDetails`` of a dataset: configs with split row counts, columns of the first config, Parquet size,
    licence, gated and whether it ships a loading script."""
    ref = check_ref(ref)
    repo = await _get(http, f"{API}/datasets/{ref}")
    card = repo.get("cardData") or {}
    tags = [str(t) for t in repo.get("tags") or []]
    license_id = card.get("license") if isinstance(card.get("license"), str) else _tag(tags, "license")
    siblings = [str(s.get("rfilename", "")) for s in repo.get("siblings") or [] if isinstance(s, dict)]
    out: dict[str, Any] = {
        "ref": ref,
        "configs": [],
        "columns": [],
        "size_bytes": None,
        "license": license_id,
        "gated": bool(repo.get("gated")),
        "has_remote_code": any(name.endswith(".py") and "/" not in name for name in siblings),
    }
    try:
        info = (await _get(http, f"{VIEWER}/info", {"dataset": ref})).get("dataset_info") or {}
    except (DataSourceNotFoundError, HubUnreachableError) as exc:
        logger.info("No dataset viewer info for %s: %s", ref, exc)
        return out
    for name, config in info.items():
        splits = config.get("splits") or {}
        out["configs"].append(
            {"name": name, "splits": [{"name": s, "rows": v.get("num_examples")} for s, v in splits.items()]}
        )
    if info:
        features = next(iter(info.values())).get("features") or {}
        out["columns"] = [{"name": n, "type": _column_type(f)} for n, f in features.items()]
    try:
        size = (await _get(http, f"{VIEWER}/size", {"dataset": ref})).get("size") or {}
        out["size_bytes"] = (size.get("dataset") or {}).get("num_bytes_parquet_files")
    except (DataSourceNotFoundError, HubUnreachableError) as exc:
        logger.info("No dataset viewer size for %s: %s", ref, exc)
    return out


async def parquet_files(http: HubHttp, ref: str, config: str | None, splits: list[str]) -> list[ParquetFile]:
    """The Parquet files of one config (default: the first) and the given splits (empty: all)."""
    ref = check_ref(ref)
    try:
        listed = (await _get(http, f"{VIEWER}/parquet", {"dataset": ref})).get("parquet_files") or []
    except DataSourceNotFoundError as exc:
        raise DataSourceError(f"The dataset viewer gives no Parquet files of {ref}. {NO_PARQUET_HINT}") from exc
    files = [
        ParquetFile(str(f["config"]), str(f["split"]), str(f["url"]), str(f["filename"]), int(f.get("size") or 0))
        for f in listed
        if isinstance(f, dict) and f.get("url") and f.get("filename")
    ]
    if not files:
        raise DataSourceError(f"{ref} has no Parquet files in the dataset viewer. {NO_PARQUET_HINT}")
    configs = list(dict.fromkeys(f.config for f in files))
    chosen = config or configs[0]
    if chosen not in configs:
        raise DataSourceError(f"{ref} has no config {chosen!r}; it has {', '.join(configs)}")
    files = [f for f in files if f.config == chosen]
    known = {f.split for f in files}
    missing = sorted(set(splits) - known)
    if missing:
        raise DataSourceError(f"{ref} ({chosen}) has no split {', '.join(missing)}; it has {', '.join(sorted(known))}")
    return [f for f in files if not splits or f.split in splits]
