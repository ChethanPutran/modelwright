"""Reading an uploaded ``.mwbundle`` safely: structure, signature and file hashes, records, and unpacking files.

The archive is untrusted. It is never extracted as a whole: entries are read by the names the manifest lists, after
checking the archive's entry count, unpacked size, links and paths. Blocking (zip and hashing): call from a thread.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.core.features.bundles.service import BUNDLE_FORMAT, GROUP_LABELS, signing_key

MANIFEST = "manifest.json"
SIGNATURE = "signature.json"
MAX_ENTRIES = 200_000
MAX_JSON_BYTES = 64 * 2**20
RECORD_NAME = "record.json"
FILES_DIR = "files"
CHUNK_BYTES = 1 << 20
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

ItemKind = Literal["model_graph", "dataset_version", "run_record", "comments"]


class BundleImportError(ValueError):
    """The upload is not a bundle this platform can read (not a zip, no manifest, unsafe entries, bad record)."""


class ManifestFile(BaseModel):
    path: str
    sha256: str


class ManifestItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    kind: ItemKind
    label: str
    option: str | None = None
    files: list[ManifestFile] = Field(default_factory=list)

    @property
    def base(self) -> str:
        """The item's folder in the archive: ``items/<kind>/<id>``."""
        return f"items/{self.kind}/{self.key.split(':', 1)[1]}"

    @property
    def record_path(self) -> str:
        return f"{self.base}/{RECORD_NAME}"

    def data_files(self) -> list[ManifestFile]:
        """The item's data files (a dataset carried in full), without the record."""
        prefix = f"{self.base}/{FILES_DIR}/"
        return [f for f in self.files if f.path.startswith(prefix)]


class ManifestProject(BaseModel):
    id: str
    name: str


class Manifest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    format: Literal["modelwright.bundle/1"]
    project: ManifestProject
    items: list[ManifestItem]


class CheckedBundle(BaseModel):
    """What the checks found: the manifest and whether the signature and every file hash hold."""

    manifest: Manifest
    signature_valid: bool
    hashes_valid: bool


def _safe_name(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not name.startswith("/") and "\\" not in name and ".." not in path.parts


def _check_entries(archive: zipfile.ZipFile, max_bytes: int) -> None:
    members = archive.infolist()
    if len(members) > MAX_ENTRIES:
        raise BundleImportError(f"The bundle has {len(members)} entries; at most {MAX_ENTRIES} are allowed")
    if sum(m.file_size for m in members) > max_bytes:
        raise BundleImportError(f"The bundle unpacks to more than {max_bytes // 2**20} MB")
    for member in members:
        if stat.S_ISLNK(member.external_attr >> 16):
            raise BundleImportError(f"The bundle contains a link ({member.filename}); links are not allowed")
        if not _safe_name(member.filename):
            raise BundleImportError(f"The bundle entry {member.filename!r} has an unsafe path")


def _read_json(archive: zipfile.ZipFile, name: str) -> Any:
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise BundleImportError(f"The bundle has no {name}") from exc
    if info.file_size > MAX_JSON_BYTES:
        raise BundleImportError(f"{name} is larger than {MAX_JSON_BYTES // 2**20} MB")
    try:
        return json.loads(archive.read(info))
    except (ValueError, UnicodeDecodeError) as exc:
        raise BundleImportError(f"{name} is not valid JSON") from exc


def _check_manifest(manifest: Manifest) -> None:
    keys = set()
    for item in manifest.items:
        kind, _, item_id = item.key.partition(":")
        if kind != item.kind or not item_id or "/" in item_id or not _safe_name(item_id):
            raise BundleImportError(f"The bundle item key {item.key!r} is malformed")
        if item.key in keys:
            raise BundleImportError(f"The bundle lists {item.key!r} twice")
        keys.add(item.key)
        if item.kind not in GROUP_LABELS:
            raise BundleImportError(f"The bundle item {item.key!r} has an unknown kind")
        if not any(f.path == item.record_path for f in item.files):
            raise BundleImportError(f"The bundle item {item.key!r} has no {RECORD_NAME}")
        for file in item.files:
            if not file.path.startswith(item.base + "/") or not _safe_name(file.path):
                raise BundleImportError(f"The bundle item {item.key!r} lists a file outside its folder")
            if not _SHA256.match(file.sha256):
                raise BundleImportError(f"The bundle file {file.path!r} has a malformed hash")


def _sha256(archive: zipfile.ZipFile, name: str) -> str | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        return None
    digest = hashlib.sha256()
    with archive.open(info) as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path: Path, max_bytes: int) -> CheckedBundle:
    """Open and verify a bundle: safe entries, a valid manifest, the platform signature and every file's SHA-256."""
    try:
        with zipfile.ZipFile(path) as archive:
            _check_entries(archive, max_bytes)
            manifest_bytes = archive.read(MANIFEST) if MANIFEST in archive.namelist() else None
            if manifest_bytes is None:
                raise BundleImportError(f"The bundle has no {MANIFEST}")
            try:
                manifest = Manifest.model_validate_json(manifest_bytes)
            except ValidationError as exc:
                raise BundleImportError(f"The bundle manifest is not a {BUNDLE_FORMAT} manifest: {exc}") from exc
            _check_manifest(manifest)
            signature = _read_json(archive, SIGNATURE)
            expected = hmac.new(signing_key(), manifest_bytes, hashlib.sha256).hexdigest()
            signature_valid = (
                isinstance(signature, dict)
                and signature.get("algorithm") == "HMAC-SHA256"
                and hmac.compare_digest(str(signature.get("signature", "")), expected)
            )
            hashes_valid = all(
                _sha256(archive, file.path) == file.sha256 for item in manifest.items for file in item.files
            )
    except zipfile.BadZipFile as exc:
        raise BundleImportError("The upload is not a .mwbundle archive (not a zip file)") from exc
    return CheckedBundle(manifest=manifest, signature_valid=signature_valid, hashes_valid=hashes_valid)


def read_records(path: Path, manifest: Manifest) -> dict[str, dict[str, Any]]:
    """Each item's ``record.json`` by item key."""
    records: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(path) as archive:
        for item in manifest.items:
            record = _read_json(archive, item.record_path)
            if not isinstance(record, dict):
                raise BundleImportError(f"The record of {item.key!r} is not a JSON object")
            records[item.key] = record
    return records


def extract_files(path: Path, item: ManifestItem, target: Path) -> Path | None:
    """Unpack an item's data files under ``target`` (checking each hash again); returns the single file, the folder,
    or None when the bundle carries no files for it (a metadata-only dataset)."""
    files = item.data_files()
    if not files:
        return None
    prefix = f"{item.base}/{FILES_DIR}/"
    root = target.resolve()
    with zipfile.ZipFile(path) as archive:
        for file in files:
            dest = (target / file.path[len(prefix) :]).resolve()
            if not dest.is_relative_to(root) or dest == root:
                raise BundleImportError(f"The bundle file {file.path!r} points outside the dataset folder")
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.open(file.path) as src, dest.open("wb") as out:
                for chunk in iter(lambda: src.read(CHUNK_BYTES), b""):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != file.sha256:
                raise BundleImportError(f"The bundle file {file.path!r} does not match its hash")
    entries = list(target.iterdir())
    return entries[0] if len(entries) == 1 and entries[0].is_file() else target
