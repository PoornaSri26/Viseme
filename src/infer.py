"""CTC greedy decoding, lexicon decoding (the phoneme->text stage) and split inference."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from .lexicon import PRON, WORD_BOUNDARY
from .text import levenshtein

BLANK = 0


def greedy_decode(logits: torch.Tensor, blank: int = BLANK) -> List[List[int]]:
    """logits (B, T, V) -> per-sequence id lists with repeats and blanks collapsed."""
    ids = logits.argmax(dim=-1).tolist()
    out = []
    for seq in ids:
        collapsed: List[int] = []
        prev = None
        for idx in seq:
            if idx != prev and idx != blank:
                collapsed.append(idx)
            prev = idx
        out.append(collapsed)
    return out


def sequence_confidence(logits: torch.Tensor, blank: int = BLANK) -> List[float]:
    """Mean emission probability of the tokens the decoder actually kept (0..1).

    This is the per-utterance score used for the risk-coverage curve; it is *not* a
    calibrated probability (see `reports` section of the README).
    """
    logp = logits.log_softmax(dim=-1)
    ids = logits.argmax(dim=-1)
    probs = []
    for row_ids, row_logp in zip(ids.tolist(), logp.tolist()):
        kept, prev = [], None
        for idx, lp in zip(row_ids, row_logp):
            if idx != prev and idx != blank:
                kept.append(float(np.exp(lp[idx])))
            prev = idx
        probs.append(float(np.mean(kept)) if kept else 0.0)
    return probs


def tokens_to_text(ids: Sequence[int], idx2tok: Sequence[str], target: str) -> str:
    toks = [idx2tok[i] for i in ids if 0 <= i < len(idx2tok)]
    if target == "char":
        return "".join(toks)
    return " ".join(toks)


def _nearest_word(chunk: Sequence[str]) -> str:
    """Lexicon lookup for one phoneme chunk: best normalised edit distance, no LM."""
    if not chunk:
        return ""
    best, best_d = "", 2.0
    for word, pron in PRON.items():
        d = levenshtein(chunk, pron.split()) / max(1, len(pron.split()))
        if d < best_d:
            best, best_d = word, d
    return best


def lexicon_decode(ids: Sequence[int], idx2tok: Sequence[str]) -> str:
    """Phonemes -> text via the pronunciation lexicon.

    VALLR replaces this with a LoRA-tuned LLM reading phoneme sequences; the lexicon is the
    cheapest thing that makes the phoneme-first pipeline runnable and comparable end to end
    (it has no language model prior, so it cannot fix homophenes such as "c"/"d").
    """
    toks = [idx2tok[i] for i in ids if 0 <= i < len(idx2tok)]
    words, chunk = [], []
    for tok in toks + [WORD_BOUNDARY]:
        if tok == WORD_BOUNDARY:
            words.append(_nearest_word(chunk))
            chunk = []
        else:
            chunk.append(tok)
    return " ".join(w for w in words if w)


@torch.no_grad()
def run_inference(model, loader, idx2tok: Sequence[str], target: str, device: str = "cpu") -> List[Dict]:
    model.eval()
    records: List[Dict] = []
    for batch in loader:
        logits, _ = model(batch["frames"].to(device))
        decoded = greedy_decode(logits)
        confs = sequence_confidence(logits)
        for meta, ids, conf in zip(batch["meta"], decoded, confs):
            if target == "phoneme":
                hyp = lexicon_decode(ids, idx2tok)
                hyp_phone = tokens_to_text(ids, idx2tok, "phoneme")
            else:
                hyp = tokens_to_text(ids, idx2tok, "char")
                hyp_phone = ""
            records.append(
                {
                    "utt_id": meta["utt_id"],
                    "speaker": meta["speaker"],
                    "ref": meta["text"],
                    "hyp": hyp,
                    "hyp_phonemes": hyp_phone,
                    "confidence": conf,
                    "n_frames": meta["n_frames"],
                    "n_words": len(meta["text"].split()),
                }
            )
    return records
