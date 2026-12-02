"""Toy GRID-style grammar, pronunciation lexicon and phoneme -> viseme map.

Structure mirrors the real thing so the pipeline does not change when you swap in
GRID / LRS2 / LRS3 / WildVSR manifests:

* a **fixed 6-slot command grammar** (the property that makes GRID "too easy": a strong
  language model can guess the sentence from three visible slots);
* word-level transcripts plus ARPAbet-style pronunciations per word;
* 32-ish phonemes collapsed onto a much smaller set of **visemes** -- the ambiguity that
  caps visual-only accuracy (/p/, /b/, /m/ look alike; "c" and "d" are homophenes here).

Replace `PRON` with the CMU pronouncing dictionary subset you actually use; the phoneme
inventory is derived from the lexicon, never hard-coded in the model.
"""

from __future__ import annotations

import random
from typing import Iterable, List, Sequence

SLOTS = ("verb", "color", "prep", "letter", "digit", "adverb")
WORD_BOUNDARY = "|"

WORDS = {
    "verb": ["bin", "lay", "place", "set"],
    "color": ["blue", "green", "red", "white"],
    "prep": ["at", "by", "in", "with"],
    "letter": ["a", "b", "c", "d", "e", "f"],
    "digit": ["zero", "one", "two", "three", "four", "five"],
    "adverb": ["again", "now", "please", "soon"],
}

# ARPAbet-style, one pronunciation per word (enough for a sanity harness).
PRON = {
    "bin": "B IH N",
    "lay": "L EY",
    "place": "P L EY S",
    "set": "S EH T",
    "blue": "B L UW",
    "green": "G R IY N",
    "red": "R EH D",
    "white": "W AY T",
    "at": "AE T",
    "by": "B AY",
    "in": "IH N",
    "with": "W IH DH",
    "a": "EY",
    "b": "B IY",
    "c": "S IY",
    "d": "D IY",
    "e": "IY",
    "f": "EH F",
    "zero": "Z IH R OW",
    "one": "W AH N",
    "two": "T UW",
    "three": "TH R IY",
    "four": "F AO R",
    "five": "F AY V",
    "again": "AH G EH N",
    "now": "N AW",
    "please": "P L IY Z",
    "soon": "S UW N",
}

# ---------------------------------------------------------------------------
# visemes: the visual classes the mouth actually distinguishes
# name -> (openness, width, teeth visibility) used by the frame renderer
# ---------------------------------------------------------------------------
VISEME_STYLE = {
    "silence": (0.08, 0.42, 0.0),
    "bilabial": (0.05, 0.40, 0.0),      # B P M  -- closed lips
    "labiodental": (0.10, 0.46, 0.4),   # F V
    "dental": (0.13, 0.50, 0.8),        # TH DH
    "alveolar": (0.17, 0.50, 0.7),      # T D N S Z L
    "retroflex": (0.20, 0.42, 0.2),     # R
    "velar": (0.23, 0.47, 0.1),         # K G
    "rounded": (0.24, 0.31, 0.0),       # UW OW AO W
    "vowel_front": (0.22, 0.56, 0.5),   # IY IH EY EH
    "vowel_mid": (0.26, 0.50, 0.3),     # AH A
    "vowel_open": (0.34, 0.58, 0.4),    # AE
    "diphthong": (0.18, 0.40, 0.2),     # AY AW
}
VISEMES = list(VISEME_STYLE)

VISEME_OF = {
    "B": "bilabial", "P": "bilabial", "M": "bilabial",
    "F": "labiodental", "V": "labiodental",
    "TH": "dental", "DH": "dental",
    "T": "alveolar", "D": "alveolar", "N": "alveolar", "S": "alveolar",
    "Z": "alveolar", "L": "alveolar",
    "R": "retroflex",
    "K": "velar", "G": "velar",
    "UW": "rounded", "OW": "rounded", "AO": "rounded", "W": "rounded",
    "IY": "vowel_front", "IH": "vowel_front", "EY": "vowel_front", "EH": "vowel_front",
    "AH": "vowel_mid", "A": "vowel_mid",
    "AE": "vowel_open",
    "AY": "diphthong", "AW": "diphthong",
    WORD_BOUNDARY: "silence",
}


def sentence_words(rng: random.Random, n_words: int | None = None) -> List[str]:
    """One GRID-style sentence: exactly one word per slot, in slot order."""
    words = [rng.choice(WORDS[slot]) for slot in SLOTS]
    if n_words is not None:                       # for length-controlled stress tests
        words = words[:n_words]
    return words


def word_phonemes(word: str) -> List[str]:
    return PRON[word].split()


def phoneme_sequence(words: Sequence[str]) -> List[str]:
    """Phonemes with an explicit word-boundary symbol between words."""
    seq: List[str] = []
    for i, w in enumerate(words):
        if i:
            seq.append(WORD_BOUNDARY)
        seq.extend(word_phonemes(w))
    return seq


def build_vocab(target: str) -> List[str]:
    """Index 0 is always the CTC blank. The rest is sorted for reproducibility."""
    if target == "char":
        tokens = sorted({c for w in PRON for c in w} | {" "})
    elif target == "phoneme":
        tokens = sorted({p for ph in PRON.values() for p in ph.split()} | {WORD_BOUNDARY})
    else:
        raise ValueError(f"unknown target {target!r} (expected 'char' or 'phoneme')")
    return ["<blank>"] + tokens


def tokenize(text_or_phones: str, target: str) -> List[str]:
    return list(text_or_phones) if target == "char" else text_or_phones.split()


def detokenize(tokens: Iterable[str], target: str) -> str:
    if target == "char":
        return "".join(tokens)
    return " ".join(tokens)
