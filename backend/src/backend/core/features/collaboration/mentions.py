"""``@handle`` mentions in comment text, resolved against the project's members.

Every member has one handle (``handles``), which the autocomplete inserts and ``resolve`` always reads back: the name
without spaces, brackets and punctuation. A member can also be named by the local part of their email or by their first
name, when only one member has it. Case does not matter, and unknown handles stay plain text (ISS-0283).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

HANDLE = re.compile(r"(?<![\w@.])@([^\W_][\w.-]*)")
BRACKETED = re.compile(r"\([^)]*\)")  # "Asha Kumar (demo)"
NOT_IN_HANDLE = re.compile(r"[^\w.-]+")
EDGES = "._-"  # a handle does not start or end with these: "@Asha." is a sentence that ends


def _plain(text: str) -> str:
    """``text`` as a handle can hold it: "Zoë O'Neil Jr." is ZoëONeilJr."""
    return NOT_IN_HANDLE.sub("", unicodedata.normalize("NFC", text)).strip(EDGES)


def _own_name(member: dict[str, Any]) -> str:
    return _plain(BRACKETED.sub("", str(member.get("name") or "")))


def _email_name(member: dict[str, Any]) -> str:
    email = str(member.get("email") or "")
    return _plain(email.split("@", 1)[0]) if "@" in email else ""


def handles(members: list[dict[str, Any]]) -> dict[str, str]:
    """``{user_id: handle}``, a different handle for each member: their name; for members who share a name, their email
    name; failing that the name with their user id."""
    names = Counter(_own_name(m).lower() for m in members)
    found: dict[str, str] = {}
    taken = {name for name in names if name}
    for member in members:
        user_id, name, email = str(member["user_id"]), _own_name(member), _email_name(member)
        if name and names[name.lower()] == 1:
            found[user_id] = name
        elif email and email.lower() not in taken:
            found[user_id] = email
        else:
            found[user_id] = f"{name or 'user'}-{_plain(user_id)}"
        taken.add(found[user_id].lower())
    return found


def resolve(text: str, members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The members the text mentions, once each, in order of appearance."""
    own = handles(members)
    by_handle = {own[str(m["user_id"])].lower(): m for m in members}
    others: dict[str, list[dict[str, Any]]] = {}
    for member in members:
        words = str(member.get("name") or "").split()
        for key in {_email_name(member).lower(), _plain(words[0]).lower() if words else ""} - {""}:
            others.setdefault(key, []).append(member)
    found: list[dict[str, Any]] = []
    for handle in HANDLE.findall(unicodedata.normalize("NFC", text)):
        key = handle.rstrip(EDGES).lower()
        match = by_handle.get(key)
        if match is None and len(others.get(key, [])) == 1:
            match = others[key][0]
        if match is not None and match not in found:
            found.append(match)
    return found
