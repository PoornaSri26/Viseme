"""Transcript metrics: Levenshtein, WER/CER on whole corpora, and WildVSR's Rank_wer.

WildVSR (arXiv 2311.14063) proposes Rank_wer = mu * (1 + sigma) so that a model with an
unstable WER across utterances is penalised instead of being rewarded for its mean.
"""

from __future__ import annotations

from statistics import mean, pstdev
from typing import Iterable, List, Sequence, Tuple


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("-", " ").split())


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    return levenshtein(r, h) / max(1, len(r))


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    return levenshtein(r, h) / max(1, len(r))


def corpus_wer(pairs: Iterable[Tuple[str, str]]) -> float:
    """Length-weighted WER: edits summed over the corpus / reference words summed."""
    edits = refs = 0
    for ref, hyp in pairs:
        r, h = normalize(ref).split(), normalize(hyp).split()
        edits += levenshtein(r, h)
        refs += max(1, len(r))
    return edits / max(1, refs)


def corpus_cer(pairs: Iterable[Tuple[str, str]]) -> float:
    edits = refs = 0
    for ref, hyp in pairs:
        r, h = normalize(ref), normalize(hyp)
        edits += levenshtein(r, h)
        refs += max(1, len(r))
    return edits / max(1, refs)


def rank_wer(per_utterance: List[float]) -> dict:
    """mu * (1 + sigma) plus the components, so the number can be audited."""
    if not per_utterance:
        return {"rank_wer": float("nan"), "mean_wer": float("nan"), "std_wer": float("nan")}
    mu, sd = mean(per_utterance), pstdev(per_utterance)
    return {"rank_wer": mu * (1.0 + sd), "mean_wer": mu, "std_wer": sd}


def bootstrap_ci(values: List[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile CI for a mean over utterances (the unit that varies is the utterance)."""
    import numpy as np

    if not values:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    boot = np.array([rng.choice(arr, size=arr.size, replace=True).mean() for _ in range(n_boot)])
    return {
        "mean": float(arr.mean()),
        "lo": float(np.quantile(boot, alpha / 2)),
        "hi": float(np.quantile(boot, 1 - alpha / 2)),
    }
