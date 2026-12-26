"""Character (token) error rate, as defined in the MathWriting notebook."""

from __future__ import annotations

from .tokenizer import tokenize_expression


def _edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def compute_cer(truth_and_output: list[tuple[str, str]]) -> float:
    """Token-level CER over (ground truth, prediction) pairs."""
    errors = total = 0
    for truth, output in truth_and_output:
        t, o = tokenize_expression(truth), tokenize_expression(output)
        errors += _edit_distance(t, o)
        total += len(t)
    return errors / max(total, 1)
