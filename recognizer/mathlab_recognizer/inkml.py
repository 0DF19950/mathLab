"""Reading MathWriting InkML files.

Adapted from Google Research's `mathwriting_code_examples.ipynb`
(Apache License 2.0). A regex-based fast path is used because the dataset has
~650k files and ElementTree parsing dominates preprocessing time.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np

_ANNOTATION_RE = re.compile(r'<annotation type="([^"]+)">(.*?)</annotation>', re.S)
_TRACE_RE = re.compile(r"<trace(?:\s[^>]*)?>(.*?)</trace>", re.S)

_XML_UNESCAPE = {"&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'", "&amp;": "&"}
_XML_ENTITY_RE = re.compile("|".join(map(re.escape, _XML_UNESCAPE)))


def _unescape(s: str) -> str:
    return _XML_ENTITY_RE.sub(lambda m: _XML_UNESCAPE[m.group(0)], s)


@dataclasses.dataclass
class Ink:
    """A single ink.

    strokes: list of arrays of shape (3, n_points) holding (x, y, t).
    annotations: metadata from the InkML file (label, normalizedLabel, ...).
    """

    strokes: list[np.ndarray]
    annotations: dict[str, str]

    @property
    def label(self) -> str:
        return self.annotations.get("normalizedLabel") or self.annotations.get("label", "")


def parse_inkml(text: str) -> Ink:
    annotations = {k: _unescape(v) for k, v in _ANNOTATION_RE.findall(text)}
    strokes = []
    for trace in _TRACE_RE.findall(text):
        rows = [p.split() for p in trace.strip().split(",") if p.strip()]
        arr = np.array([[float(v) for v in r[:3]] + [0.0] * (3 - len(r[:3])) for r in rows], dtype=np.float64)
        strokes.append(arr.T)
    return Ink(strokes=strokes, annotations=annotations)


def read_inkml_file(filename: str) -> Ink:
    with open(filename, "r", encoding="utf-8") as f:
        return parse_inkml(f.read())
