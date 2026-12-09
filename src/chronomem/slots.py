"""Slot normalisation.

A *slot* is the address of a single-valued attribute: "the user's residence",
"this project's database", "my preferred editor". Two facts sharing a slot
compete for the same truth; two facts in different slots never conflict.

Normalisation matters more than it looks. Without it, "lives_in", "residence"
and "home city" all produce different slots, contradictions never get detected,
and the system silently degrades to mem0-style append-only accumulation.
"""

from __future__ import annotations

import re

_SEPARATOR = re.compile(r"[_\-]+")
_SPACE = re.compile(r"\s+")

# Canonical predicate families. Extend as the extractor grows; every entry here
# is one fewer class of missed contradictions in evaluation.
PREDICATE_SYNONYMS: dict[str, str] = {
    # residence
    "lives in": "residence",
    "lives at": "residence",
    "residence": "residence",
    "address": "residence",
    "home city": "residence",
    "home": "residence",
    "location": "residence",
    "located in": "residence",
    # employment
    "works at": "employer",
    "works for": "employer",
    "employer": "employer",
    "company": "employer",
    "job": "employer",
    "employed by": "employer",
    # tooling / stack
    "uses": "uses",
    "uses tool": "uses",
    "tooling": "uses",
    "stack": "uses",
    "runs on": "uses",
    # preference
    "prefers": "preference",
    "preference": "preference",
    "favourite": "preference",
    "favorite": "preference",
    "likes": "preference",
    # role
    "role": "role",
    "title": "role",
    "position": "role",
    "works as": "role",
}

# Leading articles carry no discriminating power for a subject.
_ARTICLES = ("the ", "a ", "an ")


def _normalise_text(text: str) -> str:
    text = _SEPARATOR.sub(" ", text.strip().lower())
    text = _SPACE.sub(" ", text)
    for article in _ARTICLES:
        if text.startswith(article):
            text = text[len(article) :]
            break
    return text.strip()


def canonical_predicate(predicate: str) -> str:
    norm = _normalise_text(predicate)
    return PREDICATE_SYNONYMS.get(norm, norm)


def slot_key(subject: str, predicate: str) -> str:
    """Stable address for a single-valued attribute."""
    return f"{_normalise_text(subject)}::{canonical_predicate(predicate)}"
