"""Correctness tests for the lip-reading pipeline: metrics, lexicon, split and CTC guards.

No training and no corpus: every test is analytic or uses a handful of fake manifest rows.
    py -3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data import check_ctc_feasibility, make_splits  # noqa: E402
from src.lexicon import (  # noqa: E402
    PRON,
    SLOTS,
    VISEME_OF,
    WORD_BOUNDARY,
    WORDS,
    build_vocab,
    detokenize,
    phoneme_sequence,
    sentence_words,
    tokenize,
    word_phonemes,
)
from src.text import cer, corpus_wer, levenshtein, rank_wer, wer  # noqa: E402


def fake_rows(n_speakers: int = 8, per_speaker: int = 3, frames: int = 40) -> list[dict]:
    rows = []
    for s in range(n_speakers):
        for u in range(per_speaker):
            rows.append(
                {
                    "utt_id": f"s{s:02d}_{u}",
                    "speaker": f"spk{s:02d}",
                    "text": "bin blue at a zero again",
                    "phonemes": "B IH N | B L UW | AE T | EY | Z IH R OW | AH G EH N",
                    "n_frames": frames,
                }
            )
    return rows


class TestTextMetrics(unittest.TestCase):
    def test_levenshtein_known_values(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("same", "same"), 0)

    def test_wer_and_cer(self):
        self.assertAlmostEqual(wer("a b c d", "a b x d"), 0.25)
        self.assertAlmostEqual(cer("abcd", "abxd"), 0.25)
        # normalisation: case and whitespace must not count as errors
        self.assertEqual(wer("A  B", "a b"), 0.0)

    def test_corpus_wer_is_length_weighted(self):
        pairs = [("a b c d e f g h", "a b c d e f g h"), ("x y", "x z")]
        # 0 edits over 8 words + 1 edit over 2 words = 1/10, not the mean of 0 and 0.5
        self.assertAlmostEqual(corpus_wer(pairs), 0.1)

    def test_rank_wer_penalises_variance(self):
        steady = rank_wer([0.2, 0.2])["rank_wer"]
        unstable = rank_wer([0.0, 0.4])["rank_wer"]
        self.assertAlmostEqual(steady, 0.2)
        self.assertGreater(unstable, steady)  # same mean, unstable model ranks worse


class TestLexicon(unittest.TestCase):
    def test_every_grammar_word_has_a_pronunciation(self):
        for slot in SLOTS:
            for word in WORDS[slot]:
                self.assertIn(word, PRON, f"{word} has no pronunciation")
                self.assertTrue(word_phonemes(word))

    def test_every_phoneme_maps_to_a_viseme(self):
        phones = {p for pron in PRON.values() for p in pron.split()} | {WORD_BOUNDARY}
        missing = phones - set(VISEME_OF)
        self.assertEqual(missing, set())
        for name in VISEME_OF.values():
            self.assertIn(name, VISEME_OF.values())

    def test_sentence_is_one_word_per_slot(self):
        import random

        words = sentence_words(random.Random(0))
        self.assertEqual(len(words), len(SLOTS))
        for word, slot in zip(words, SLOTS):
            self.assertIn(word, WORDS[slot])

    def test_phoneme_sequence_inserts_word_boundaries(self):
        self.assertEqual(phoneme_sequence(["bin", "blue"]),
                         ["B", "IH", "N", WORD_BOUNDARY, "B", "L", "UW"])
        self.assertEqual(len(phoneme_sequence(["bin"])), 3)

    def test_tokenize_roundtrip(self):
        self.assertEqual(tokenize("abc", "char"), ["a", "b", "c"])
        self.assertEqual(detokenize(tokenize("abc", "char"), "char"), "abc")
        phones = "B IH N | B L UW"
        self.assertEqual(detokenize(tokenize(phones, "phoneme"), "phoneme"), phones)

    def test_vocab_shape(self):
        for target in ("char", "phoneme"):
            vocab = build_vocab(target)
            self.assertEqual(vocab[0], "<blank>")
            self.assertEqual(len(vocab), len(set(vocab)))
        self.assertIn(WORD_BOUNDARY, build_vocab("phoneme"))


class TestSplits(unittest.TestCase):
    def test_speakers_are_disjoint_and_everything_is_used(self):
        rows = fake_rows()
        cfg = {"mode": "speaker", "seed": 0, "test_speakers": 2, "val_speakers": 1}
        with tempfile.TemporaryDirectory() as td:
            splits = make_splits(rows, cfg, td)
            groups = {k: {r["speaker"] for r in v} for k, v in splits.items()}
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["train"] & groups["val"])
            self.assertFalse(groups["val"] & groups["test"])
            used = sum(len(v) for v in splits.values())
            self.assertEqual(used, len(rows))
            manifest = json.loads((Path(td) / "split.json").read_text())
            self.assertTrue(manifest["comparable_to_literature"])
            for name in ("train", "val", "test"):
                self.assertEqual(len(manifest["hash"][name]), 40)

    def test_too_few_speakers_is_an_error(self):
        cfg = {"mode": "speaker", "seed": 0, "test_speakers": 2, "val_speakers": 1}
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_splits(fake_rows(n_speakers=3, per_speaker=1), cfg, td)

    def test_overlapped_mode_is_labelled_not_comparable(self):
        cfg = {"mode": "overlapped", "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            make_splits(fake_rows(n_speakers=4, per_speaker=4), cfg, td)
            manifest = json.loads((Path(td) / "split.json").read_text())
            self.assertFalse(manifest["comparable_to_literature"])


class TestCTCFeasibility(unittest.TestCase):
    def test_short_clip_is_rejected_loudly(self):
        rows = fake_rows(n_speakers=1, per_speaker=1, frames=4)
        with self.assertRaises(ValueError) as ctx:
            check_ctc_feasibility(rows, target="char", max_frames=320)
        self.assertIn("frames", str(ctx.exception))

    def test_adequate_clip_passes(self):
        rows = fake_rows(n_speakers=1, per_speaker=1, frames=400)
        check_ctc_feasibility(rows, target="char", max_frames=320)
        check_ctc_feasibility(rows, target="phoneme", max_frames=320)


if __name__ == "__main__":
    unittest.main()
