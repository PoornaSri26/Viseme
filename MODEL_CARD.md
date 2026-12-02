# Model card — CTC lipreading (project 1)

## Intended use
Research baseline for **silent-video speech recognition**: transcript hypotheses from mouth
ROI video, with a confidence score per utterance so low-confidence output can be discarded.
Intended for benchmark work on GRID / LRS2 / LRS3 / WildVSR and for studying
speaker-independent generalisation.

## Not intended for
- Surveillance transcription, interview transcription, or any evidential use.
- Any decision about a person. Visual-only speech recognition confuses homophenes
  (/p, b, m/; "c" vs "d") and the error rate on in-the-wild video is roughly double the
  benchmark number.

## Training data
Shipped default: **procedurally generated mouth crops** (see `src/data.py`). Those runs exist
to prove the pipeline; their metrics must not be reported.
Real use: GRID (studio, fixed grammar), LRS2/LRS3 (broadcast/TED), WildVSR for the independent
test column. Check licences before redistribution.

## Architecture
3D-convolutional front-end (stride 1 in time, spatial pooling only) → BiGRU → CTC.
Character target or phoneme target; the phoneme variant decodes to text through the
pronunciation lexicon (`src/infer.py::lexicon_decode`), which stands in for VALLR's
LoRA-tuned LLM stage.

## Metrics reported
- corpus WER / CER, per-utterance WER mean ± std, **Rank_wer = µ(1+σ)**
- bootstrap 95% CI over utterances
- WER sliced by utterance length and by speaker
- **risk–coverage**: WER at 100/75/50/25/10% coverage after ranking by confidence
- failure CSV with the 50 worst utterances

## Known limitations
1. **GRID is too easy.** Fixed 6-slot grammar, studio lighting, frontal pose: a strong LM
   prior can guess the sentence. Treat GRID as a debug set, not a result.
2. **Speaker leakage** is common in the literature. This repo asserts speaker-disjointness
   and marks the legacy overlapped split as non-comparable.
3. **Distribution gap.** LRS3 19.1% → WildVSR 38.6% WER in the WildVSR paper. Expect your
   own out-of-distribution column to be much worse than your headline.
4. **Homophenes.** Visually identical phonemes are unrecoverable without context; per-word
   confidence flags them but does not fix them.
5. **Self-supervised pretraining is out of reach on a free tier** (~3.6× the compute of
   supervised Auto-AVSR); this baseline is supervised-only.
6. Head pose, non-native speech (~8 WER points worse in the cited studies), short clips and
   compression are not covered by the default augmentations.

## Confidence
`sequence_confidence` is the mean emission probability of the kept tokens. It is monotone-ish
with correctness and useful for ranking/abstaining, but it is **not calibrated**: do not read
it as a probability of a correct transcript. Fit a calibrator on a held-out speaker set before
quoting any probability.

## Ethical notes
Misread speech has real consequences. Publish only aggregate metrics; do not release
transcripts of identifiable people; do not present output as a transcript, only as a
hypothesis with a confidence.
