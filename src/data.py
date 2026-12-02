"""Mouth-ROI clip dataset, synthetic sanity generator, and leak-proof speaker splits.

Real data contract
------------------
Replace the synthetic generator with a manifest built from your corpus. `index.csv` columns:

    utt_id, speaker, text, phonemes, n_frames, path, subset

* `path` is relative to `data.root` and points at a `uint8` array of shape (T, H, W).
* Mouth ROI convention (the one used by most end-to-end VSR code): face detected, landmarks
  fitted, crop centred on the mouth, 96x96 (64x64 here to keep CPU runs cheap), grayscale,
  resampled to 25 fps, per-clip mean/std normalised at load time.

GRID: 34 speakers, ~1000 utterances each, frontal studio lighting, fixed 6-slot grammar.
LRS2 (BBC) / LRS3 (TED, 400+ h) for real-world scale; WildVSR (arXiv 2311.14063, 4.8 h,
2854 utterances, 478 YouTube videos) as the *independent* test set. Check each licence.

Splits
------
`mode: speaker` is the only split that may be quoted as a result. `mode: overlapped`
reproduces the old utterance-level protocol so you can compare with pre-2018 papers; it is
written to `splits/overlapped/` and labelled as non-comparable in the report.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .lexicon import (
    VISEME_OF,
    VISEME_STYLE,
    build_vocab,
    phoneme_sequence,
    sentence_words,
    tokenize,
)
from .utils import save_json, sha1_file, write_csv

# ---------------------------------------------------------------------------
# synthetic generator (sanity harness only -- never report numbers from this)
# ---------------------------------------------------------------------------


def _coords(size: int):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    return yy / (size - 1) * 2 - 1, xx / (size - 1) * 2 - 1


def _render_frame(viseme: str, yy, xx, style: Dict[str, float], rng: np.random.Generator) -> np.ndarray:
    oh, width, teeth = VISEME_STYLE[viseme]
    # a little per-frame jitter: head motion / landmark noise in the real pipeline
    cy = style["cy"] + rng.normal(0, 0.008)
    cx = style["cx"] + rng.normal(0, 0.008)
    y = (yy - cy) / style["scale"]
    x = (xx - cx) / style["scale"]

    outer = (y / (oh + 0.30)) ** 2 + (x / (width + 0.26)) ** 2 <= 1.0
    inner = (y / oh) ** 2 + (x / width) ** 2 <= 1.0
    img = np.full(yy.shape, 0.16, dtype=np.float32)          # skin
    img = np.where(outer, 0.52, img)                          # lips
    img = np.where(inner, 0.06, img)                          # mouth interior
    if teeth > 0:
        teeth_mask = inner & (y < -0.25 * oh) & (np.abs(x) < 0.85 * width)
        img = np.where(teeth_mask, 0.55 + 0.30 * teeth, img)
    img *= style["brightness"]
    img += rng.normal(0.0, style["noise"], img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def build_synthetic(
    root: str | Path,
    *,
    speakers: int = 6,
    utts_per_speaker: int = 12,
    frames_per_phoneme: int = 2,
    image_size: int = 64,
    seed: int = 0,
) -> List[dict]:
    root = Path(root)
    clips = root / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed)
    yy, xx = _coords(image_size)

    rows: List[dict] = []
    for s in range(speakers):
        style = {
            "brightness": float(rng.uniform(0.80, 1.15)),
            "scale": float(rng.uniform(0.90, 1.10)),
            "cy": float(rng.uniform(-0.06, 0.06)),
            "cx": float(rng.uniform(-0.05, 0.05)),
            "noise": float(rng.uniform(0.02, 0.05)),
        }
        speaker = f"spk{s:02d}"
        for u in range(utts_per_speaker):
            words = sentence_words(rng_py)
            phones = phoneme_sequence(words)
            frames = []
            for p in phones:
                for _ in range(frames_per_phoneme):
                    frames.append(_render_frame(VISEME_OF[p], yy, xx, style, rng))
            arr = (np.stack(frames) * 255.0).astype(np.uint8)
            utt_id = f"{speaker}_{u:04d}"
            np.save(clips / f"{utt_id}.npy", arr)
            rows.append(
                {
                    "utt_id": utt_id,
                    "speaker": speaker,
                    "text": " ".join(words),
                    "phonemes": " ".join(phones),
                    "n_frames": int(arr.shape[0]),
                    "path": f"clips/{utt_id}.npy",
                    "subset": "synthetic",
                }
            )

    write_csv(rows, root / "index.csv")
    return rows


def load_index(root: str | Path) -> List[dict]:
    root = Path(root)
    with open(root / "index.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["n_frames"] = int(r["n_frames"])
    return rows


def ensure_data(cfg: dict) -> List[dict]:
    root = Path(cfg["data"]["root"])
    index = root / "index.csv"
    if index.exists():
        return load_index(root)
    print(f"[data] no manifest at {index} -> generating synthetic sanity clips")
    rows = build_synthetic(
        root,
        speakers=cfg["data"].get("speakers", 6),
        utts_per_speaker=cfg["data"].get("utts_per_speaker", 12),
        frames_per_phoneme=cfg["data"].get("frames_per_phoneme", 2),
        image_size=cfg["data"].get("image_size", 64),
        seed=cfg["data"].get("seed", 0),
    )
    return rows


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def make_splits(rows: Sequence[dict], cfg: dict, out_dir: str | Path) -> Dict[str, List[dict]]:
    """Write train/val/test CSVs and a manifest with their hashes.

    Raises if a speaker appears in more than one fold under `mode: speaker` -- that check is
    the whole point, so it is an assertion, not a warning.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.get("mode", "speaker")
    seed = int(cfg.get("seed", 0))
    rows = list(rows)

    if mode == "speaker":
        speakers = sorted({r["speaker"] for r in rows})
        rng = random.Random(seed)
        rng.shuffle(speakers)
        n_test = int(cfg.get("test_speakers", 2))
        n_val = int(cfg.get("val_speakers", 1))
        if len(speakers) <= n_test + n_val:
            raise ValueError(f"need more speakers than test+val ({len(speakers)} available)")
        test_s = set(speakers[:n_test])
        val_s = set(speakers[n_test : n_test + n_val])
        train_s = set(speakers[n_test + n_val :])
        splits = {
            "train": [r for r in rows if r["speaker"] in train_s],
            "val": [r for r in rows if r["speaker"] in val_s],
            "test": [r for r in rows if r["speaker"] in test_s],
        }
        groups = {"train": train_s, "val": val_s, "test": test_s}
        for a in groups:
            for b in groups:
                if a < b:
                    assert not (groups[a] & groups[b]), f"speaker leak between {a} and {b}"
    elif mode == "overlapped":
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        n = len(shuffled)
        n_test, n_val = int(0.1 * n), int(0.1 * n)
        splits = {
            "train": shuffled[n_test + n_val :],
            "val": shuffled[n_test : n_test + n_val],
            "test": shuffled[:n_test],
        }
        groups = {}
    else:
        raise ValueError(f"unknown split mode {mode!r}")

    manifest = {
        "mode": mode,
        "seed": seed,
        "n": {k: len(v) for k, v in splits.items()},
        "speakers": {k: sorted({r["speaker"] for r in v}) for k, v in splits.items()},
        "hash": {},
        "comparable_to_literature": mode == "speaker",
        "note": (
            "speaker-disjoint: this is the only split that may be reported as a result"
            if mode == "speaker"
            else "utterance-level overlap: reproduces legacy protocols, NOT a result"
        ),
    }
    for name, rs in splits.items():
        path = out_dir / f"{name}.csv"
        write_csv(
            [{"utt_id": r["utt_id"], "speaker": r["speaker"], "text": r["text"]} for r in rs], path
        )
        manifest["hash"][name] = sha1_file(path)
        assert (out_dir / f"{name}.csv").exists()

    save_json(manifest, out_dir / "split.json")
    return splits


# ---------------------------------------------------------------------------
# torch dataset
# ---------------------------------------------------------------------------


def check_ctc_feasibility(
    rows: Sequence[dict], *, target: str, max_frames: int, min_frames_per_token: int = 2
) -> None:
    """Fail loudly when a clip is too short for its CTC label sequence.

    CTC needs T >= U + (number of repeated adjacent labels). When T < U, CTCLoss returns
    inf and a training loop that guards for non-finite loss silently skips every step: the
    model never learns and the loss prints as 0. This check is the difference between a
    wasted afternoon and a one-line config fix.
    """
    problems = []
    for r in rows:
        source = r["text"] if target == "char" else r["phonemes"]
        toks = tokenize(source, target)
        repeats = sum(1 for a, b in zip(toks, toks[1:]) if a == b)
        need = (len(toks) + repeats) * min_frames_per_token
        have = min(int(r["n_frames"]), int(max_frames))
        if need > have:
            problems.append((r["utt_id"], need, have))
    if problems:
        head = "; ".join(f"{u}: needs ~{n} frames, has {h}" for u, n, h in problems[:3])
        raise ValueError(
            f"{len(problems)}/{len(rows)} clips cannot express their {target} CTC target "
            f"({head}). Raise data.frames_per_phoneme (3 is realistic for 25 fps mouth "
            f"crops) or data.max_frames, or use fewer words per utterance."
        )


class MouthClipDataset(Dataset):
    def __init__(
        self,
        rows: Sequence[dict],
        root: str | Path,
        *,
        vocab: Sequence[str],
        target: str = "char",
        max_frames: int = 320,
        augment: dict | None = None,
        train: bool = False,
    ) -> None:
        self.rows = list(rows)
        self.root = Path(root)
        self.tok2idx = {t: i for i, t in enumerate(vocab)}
        self.target = target
        self.max_frames = max_frames
        self.aug = augment or {}
        self.train = train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        arr = np.load(self.root / r["path"])
        frames = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(1)  # (T,1,H,W)

        if self.train and self.aug.get("brightness"):
            b = 1.0 + float(self.aug["brightness"]) * float(torch.empty(1).uniform_(-1, 1).item())
            frames = frames * b
        frames = (frames - frames.mean()) / (frames.std() + 1e-5)

        t = frames.shape[0]
        if t > self.max_frames:
            if self.train:
                start = int(torch.randint(0, t - self.max_frames + 1, (1,)).item())
            else:
                start = (t - self.max_frames) // 2
            frames = frames[start : start + self.max_frames]

        if self.train and self.aug.get("time_mask"):
            width = int(self.aug["time_mask"])
            t = frames.shape[0]
            if t > width + 1:
                start = int(torch.randint(0, t - width, (1,)).item())
                frames[start : start + width] = 0.0

        source = r["text"] if self.target == "char" else r["phonemes"]
        ids = [self.tok2idx[tok] for tok in tokenize(source, self.target) if tok in self.tok2idx]
        return {
            "frames": frames,
            "target": torch.tensor(ids, dtype=torch.long),
            "utt_id": r["utt_id"],
            "speaker": r["speaker"],
            "text": r["text"],
            "phonemes": r["phonemes"],
            "n_frames": frames.shape[0],
        }


def collate(batch: Sequence[dict]) -> dict:
    max_t = max(int(b["frames"].shape[0]) for b in batch)
    _, c, h, w = batch[0]["frames"].shape
    frames = torch.zeros(len(batch), max_t, c, h, w)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        t = b["frames"].shape[0]
        frames[i, :t] = b["frames"]
        lengths[i] = t
    targets = torch.cat([b["target"] for b in batch]) if batch else torch.zeros(0, dtype=torch.long)
    target_lengths = torch.tensor([len(b["target"]) for b in batch], dtype=torch.long)
    return {
        "frames": frames,
        "lengths": lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "meta": [
            {k: b[k] for k in ("utt_id", "speaker", "text", "phonemes", "n_frames")} for b in batch
        ],
    }


def make_vocab(cfg: dict) -> List[str]:
    return build_vocab(cfg.get("target", "char"))
