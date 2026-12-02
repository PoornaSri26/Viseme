# smoke_char — test report

- split mode: **speaker** (comparable)
- test utterances: 5
- corpus WER: **1.000**   CER: 0.967
- Rank_wer: 1.000 (mu 1.000 x (1 + sigma 0.000))
- WER 95% bootstrap CI (utterance bootstrap): [1.000, 1.000]
- WER at 50% coverage (highest-confidence half): 1.000

## By utterance length

| bucket | n | WER | CER |
|---|---|---|---|
| medium(5-6) | 5 | 1.000 | 0.967 |

## By speaker

| speaker | n | WER |
|---|---|---|
| spk02 | 5 | 1.000 |

## Reading the numbers

Synthetic sanity data: visual categories are procedurally generated, so a low WER here
means the harness works, nothing more. On GRID, quote the held-out-speaker number and
state that GRID's fixed grammar lets a language model guess the sentence. On LRS3 add
WildVSR as a second, independent column (19.1 -> 38.6 WER in the WildVSR paper).