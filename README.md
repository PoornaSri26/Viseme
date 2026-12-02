# Project 1 — Read lips from silent video

GRID → LRS2/LRS3 → WildVSR, with the speaker-disjoint protocol enforced in code.

```
python -m src.train --config configs/grid_char.yaml            # stage A: char CTC
python -m src.train --config configs/grid_phoneme_lexicon.yaml # stage B-lite: phonemes + lexicon
python -m src.eval  --run reports/runs/grid_char_seed0
```

First run generates a synthetic sanity corpus in `data/synthetic/` (~17 MB) and writes
`splits/{train,val,test}.csv` + `splits/split.json` with SHA-1 hashes.

## Layout

```
src/lexicon.py   toy GRID grammar, ARPAbet pronunciations, phoneme->viseme map
src/data.py      synthetic clip generator, leak-proof speaker splits, dataset/collate
src/model.py     3D-conv front-end + BiGRU + CTC
src/infer.py     greedy CTC decode, per-utterance confidence, phoneme->lexicon decode
src/train.py     training (OneCycle, grad clip), val-selected checkpoint, metrics.json
src/eval.py      test report: slices, Rank_wer, CI, risk-coverage, failures.csv
configs/         one YAML per experiment
```

## Real data

1. **GRID** (34 speakers × ~1000 utterances, frontal/studio, fixed grammar). Use it as a
   debug/sanity set only: the fixed grammar lets an LM guess the sentence.
2. **LRS2** (BBC) and **LRS3** (TED/TEDx, 400+ h) for the main result.
3. **WildVSR** (arXiv 2311.14063: 4.8 h, 2854 utterances, 478 YouTube videos) as an
   **independent** test set. This is where models collapse: 19.1% WER on LRS3 → 38.6% on
   WildVSR for the same model.

Build the manifest with these columns and point `data.root` at it:

```
utt_id,speaker,text,phonemes,n_frames,path,subset
```

`phonemes` is space-separated ARPAbet with `|` between words (derive it from a CMUdict
subset). `path` is relative to `data.root` and holds a `uint8` array `(T, H, W)`.

Preprocessing (do it once, cache it): face detect + landmarks → mouth-centred crop → 96×96
grayscale (64×64 here for CPU speed) → 25 fps → per-clip mean/std at load time.

## Workflow, in the order the plan argues for

**Stage A — sanity.** Char CTC, speaker-disjoint split, augmentation (time mask, brightness,
time crop). Report held-out-speaker WER and say so explicitly. Run the legacy `mode:
overlapped` split only to compare with pre-2018 papers, and mark it non-comparable.

**Stage B — real model.** Start from a published VSR checkpoint (Auto-AVSR) instead of from
scratch. Switch the target to phonemes, then add the phoneme→text LLM (LoRA, trained on
**text-only** phoneme/sentence pairs — free data, cheapest accuracy gain: 25.6% → 18.7% WER in
VALLR). Optional: speaker-adversarial training, and pseudo-labelling unlabeled video with an
ASR model filtered by ASR confidence.

**Stage C — evaluation ladder.**
1. GRID unseen speakers (debug).
2. LRS2 / LRS3.
3. **WildVSR** as the independent column.
4. Rank_wer = µ(1+σ) so unstable models are not rewarded.
5. Slices: clip length, head pose, speaker gender, native/non-native.
6. Viseme confusion matrix for the ambiguous classes.
7. Resolution / compression stress tests (surveillance-like degradations).
8. Risk–coverage: mark low-confidence words instead of guessing.

## What the numbers here mean

`reports/runs/<run>/test_report.md` is generated from the validation-selected checkpoint and
never re-tunes on test. On the shipped synthetic corpus the task is procedurally learnable,
so a good WER proves the harness works — nothing about real lipreading. Set `caveat` in the
report when you swap in real data.

## Next steps
- Replace the lexicon decoder with an n-gram LM or a LoRA-tuned LLM over phoneme sequences.
- Add a `configs/overlapped_reference.yaml` run for the literature comparison table.
- Add pose/compression degradations to `augment` and rerun the stress column.
