"""``@handle`` mentions in comment text, resolved against the project's members.

A handle matches a member's email local part, their name without spaces, or their first name when only one member has
it (case-insensitive). Unknown handles stay plain text (ISS-0283).
"""

from __future__ import annotations

import re
from typing import Any

HANDLE = re.compile(r"(?<![\w@.])@([A-Za-z0-9][A-Za-z0-9._-]*)")


def _keys(member: dict[str, Any]) -> list[str]:
    name = str(member.get("name") or "")
    email = str(member.get("email") or "")
    keys = [name.replace(" ", "").lower()]
    if "@" in email:
        keys.append(email.split("@", 1)[0].lower())
    return [k for k in keys if k]


def handle(member: dict[str, Any]) -> str:
    """The handle the autocomplete inserts for a member: their name without spaces, which ``resolve`` always accepts."""
    return str(member.get("name") or "").replace(" ", "")


def resolve(text: str, members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The members the text mentions, once each, in order of appearance."""
    first_names: dict[str, list[dict[str, Any]]] = {}
    for member in members:
        words = str(member.get("name") or "").split()
        if words:
            first_names.setdefault(words[0].lower(), []).append(member)
    found: list[dict[str, Any]] = []
    for handle in HANDLE.findall(text):
        key = handle.rstrip(".-_").lower()
        match = next((m for m in members if key in _keys(m)), None)
        if match is None and len(first_names.get(key, [])) == 1:
            match = first_names[key][0]
        if match is not None and match not in found:
            found.append(match)
    return found
