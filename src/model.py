"""3D-conv front-end -> BiGRU -> CTC, the proven end-to-end VSR recipe.

Design notes that come from the literature, not taste:

* **no temporal pooling in the front-end**: CTC needs at least one frame per token, so the
  receptive field grows through stacked 3D convs while the time axis stays stride 1. All the
  compute savings come from *spatial* stride/pooling, which is what makes this run on a CPU
  without changing the sequence length;
* Mish + BatchNorm3d throughout, matching the Auto-AVSR-style stacks;
* the character and phoneme variants share this class; the phoneme variant is decoded with
  `src/infer.py::lexicon_decode`, the cheap stand-in for VALLR's LoRA-tuned LLM
  (VALLR, arXiv 2503.21408: phoneme-first 18.7% WER vs 25.6% without the phoneme stage).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Conv3dBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm3d(cout),
            nn.Mish(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LipNet(nn.Module):
    """(B, T, 1, H, W) -> logits (B, T, V) and log-probs (T, B, V) for CTC."""

    def __init__(self, vocab_size: int, width: int = 16, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        w = width
        self.front = nn.Sequential(
            Conv3dBlock(1, w, kernel=(5, 5, 5), stride=(1, 2, 2), padding=(2, 2, 2)),
            nn.MaxPool3d((1, 2, 2)),                 # 64 -> 16 px, time untouched
            Conv3dBlock(w, w * 2),
            Conv3dBlock(w * 2, w * 2),
            nn.MaxPool3d((1, 2, 2)),                 # 16 -> 8 px
            Conv3dBlock(w * 2, w * 4),
        )
        self.rnn = nn.GRU(w * 4, hidden, batch_first=True, bidirectional=True, num_layers=1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, frames: torch.Tensor):
        x = frames.transpose(1, 2)                       # (B, 1, T, H, W)
        x = self.front(x)                                # (B, C, T, H', W')
        x = x.mean(dim=(3, 4)).transpose(1, 2)           # (B, T, C)
        h, _ = self.rnn(x)
        logits = self.fc(self.drop(h))                   # (B, T, V)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1).contiguous()  # (T, B, V)
        return logits, log_probs

    def param_groups(self, lr: float, weight_decay: float):
        """No weight decay on norms and biases -- standard for CTC training."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 or "bias" in name else decay).append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]


def build_model(cfg: dict, vocab_size: int) -> LipNet:
    t = cfg.get("train", {})
    return LipNet(
        vocab_size=vocab_size,
        width=int(t.get("width", 16)),
        hidden=int(t.get("hidden", 128)),
        dropout=float(t.get("dropout", 0.1)),
    )
