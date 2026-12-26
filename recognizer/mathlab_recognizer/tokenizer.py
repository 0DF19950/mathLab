"""LaTeX tokenizer and vocabulary.

`tokenize_expression` is the reference tokenizer from the MathWriting
notebook (Apache License 2.0), so CER numbers are comparable with the paper.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_COMMAND_RE = re.compile(r"\\(mathbb{[a-zA-Z]}|begin{[a-z]+}|end{[a-z]+}|operatorname\*|[a-zA-Z]+|.)")


def tokenize_expression(s: str) -> list[str]:
    tokens: list[str] = []
    while s:
        if s[0] == "\\":
            m = _COMMAND_RE.match(s)
            tokens.append(m.group(0) if m else s[0])
        else:
            tokens.append(s[0])
        s = s[len(tokens[-1]):]
    return tokens


def detokenize(tokens: list[str]) -> str:
    out = ""
    for tok in tokens:
        # A command followed by a letter needs a separating space (\alpha x).
        if out and re.search(r"\\[a-zA-Z]+$", out) and re.match(r"[a-zA-Z]", tok):
            out += " "
        out += tok
    return out


class Vocab:
    """Token <-> id mapping. Id 0 is reserved for the CTC blank."""

    BLANK = "<blank>"
    UNK = "<unk>"

    def __init__(self, tokens: list[str]):
        self.itos = [self.BLANK, self.UNK] + [t for t in tokens if t not in (self.BLANK, self.UNK)]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, latex: str) -> list[int]:
        unk = self.stoi[self.UNK]
        return [self.stoi.get(t, unk) for t in tokenize_expression(latex)]

    def decode(self, ids: list[int]) -> str:
        return detokenize([self.itos[i] for i in ids if i > 1])

    @classmethod
    def build(cls, labels, min_count: int = 2) -> "Vocab":
        counts = Counter(t for lab in labels for t in tokenize_expression(lab))
        return cls([t for t, c in counts.most_common() if c >= min_count])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False, indent=0))

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text())[2:])
