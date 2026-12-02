"""Evaluate a trained run: distribution slices, risk-coverage, failure list.

`python -m src.eval --run reports/runs/grid_char_seed0`

Produces `test_report.json`, `test_report.md`, `slices.csv`, `risk_coverage.csv` and
`failures.csv` next to the run's metrics. Everything is computed from the checkpoint that
scored best on validation -- eval never re-picks a model on test.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .data import MouthClipDataset, collate, ensure_data, make_splits, make_vocab
from .infer import run_inference
from .model import build_model
from .text import bootstrap_ci, corpus_cer, corpus_wer, levenshtein, normalize, rank_wer, wer
from .utils import load_config, save_json, torch_device, write_csv


def _length_bucket(n_words: int) -> str:
    return "short(<=4)" if n_words <= 4 else ("medium(5-6)" if n_words <= 6 else "long(7+)")


def _slices(records, key):
    grouped = defaultdict(list)
    for r in records:
        grouped[r[key]].append((r["ref"], r["hyp"]))
    rows = []
    for name, pairs in sorted(grouped.items()):
        rows.append(
            {
                key: name,
                "n": len(pairs),
                "corpus_wer": corpus_wer(pairs),
                "corpus_cer": corpus_cer(pairs),
            }
        )
    return rows


def _risk_coverage(records):
    ordered = sorted(records, key=lambda r: -r["confidence"])
    rows, coverages = [], (1.0, 0.75, 0.5, 0.25, 0.1)
    for cov in coverages:
        n = max(1, int(round(cov * len(ordered))))
        subset = ordered[:n]
        rows.append(
            {
                "coverage": n / len(ordered),
                "n": n,
                "wer": corpus_wer([(r["ref"], r["hyp"]) for r in subset]),
            }
        )
    return rows


def evaluate_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    state = torch.load(run_dir.parent.parent.parent / "checkpoints" / run_dir.name / "best.pt",
                       map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    device = torch_device()

    rows = ensure_data(cfg)
    splits = make_splits(rows, cfg.get("split", {}), Path("splits"))
    vocab = make_vocab(cfg)
    target = cfg.get("target", "char")
    ds = MouthClipDataset(
        splits["test"],
        cfg["data"]["root"],
        vocab=vocab,
        target=target,
        max_frames=int(cfg["data"].get("max_frames", 320)),
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=int(cfg["train"].get("batch_size", 4)), collate_fn=collate
    )

    model = build_model(cfg, len(vocab))
    model.load_state_dict(state["model"])
    model.to(device)

    records = run_inference(model, loader, vocab, target, device)
    for r in records:
        r["words_error"] = wer(r["ref"], r["hyp"])
        r["edits"] = levenshtein(normalize(r["ref"]).split(), normalize(r["hyp"]).split())
        r["bucket"] = _length_bucket(r["n_words"])

    pairs = [(r["ref"], r["hyp"]) for r in records]
    per_utt = [r["words_error"] for r in records]
    ci = bootstrap_ci(per_utt)
    ranked = rank_wer(per_utt)
    slices_words = _slices(records, "bucket")
    slices_speakers = _slices(records, "speaker")
    risk_cov = _risk_coverage(records)

    word_errors = Counter()
    for r in records:
        ref_words, hyp_words = normalize(r["ref"]).split(), normalize(r["hyp"]).split()
        if ref_words != hyp_words:
            for w in set(ref_words) - set(hyp_words):
                word_errors[w] += 1

    report = {
        "run_id": run_dir.name,
        "n_test": len(records),
        "corpus_wer": corpus_wer(pairs),
        "corpus_cer": corpus_cer(pairs),
        "mean_utterance_wer": ranked["mean_wer"],
        "std_utterance_wer": ranked["std_wer"],
        "rank_wer": ranked["rank_wer"],
        "utterance_wer_ci95": ci,
        "slices_by_length": slices_words,
        "slices_by_speaker": slices_speakers,
        "risk_coverage": risk_cov,
        "wer_at_50pct_coverage": risk_cov[2]["wer"] if len(risk_cov) > 2 else None,
        "top_missed_words": word_errors.most_common(10),
        "split_mode": cfg.get("split", {}).get("mode", "speaker"),
        "caveat": "synthetic sanity data unless data.root points at a real corpus",
    }
    save_json(report, run_dir / "test_report.json")
    write_csv(slices_words + [{"bucket": "ALL", **{"n": len(records), "corpus_wer": report["corpus_wer"], "corpus_cer": report["corpus_cer"]}}],
              run_dir / "slices.csv")
    write_csv(risk_cov, run_dir / "risk_coverage.csv")
    write_csv(
        sorted(records, key=lambda r: -r["edits"])[:50],
        run_dir / "failures.csv",
    )

    md = [
        f"# {run_dir.name} — test report",
        "",
        f"- split mode: **{report['split_mode']}** "
        f"({'comparable' if report['split_mode'] == 'speaker' else 'NOT a result'})",
        f"- test utterances: {len(records)}",
        f"- corpus WER: **{report['corpus_wer']:.3f}**   CER: {report['corpus_cer']:.3f}",
        f"- Rank_wer: {report['rank_wer']:.3f} "
        f"(mu {ranked['mean_wer']:.3f} x (1 + sigma {ranked['std_wer']:.3f}))",
        f"- WER 95% bootstrap CI (utterance bootstrap): "
        f"[{ci['lo']:.3f}, {ci['hi']:.3f}]",
        f"- WER at 50% coverage (highest-confidence half): {report['wer_at_50pct_coverage']:.3f}",
        "",
        "## By utterance length",
        "",
        "| bucket | n | WER | CER |",
        "|---|---|---|---|",
    ]
    for row in slices_words:
        md.append(f"| {row['bucket']} | {row['n']} | {row['corpus_wer']:.3f} | {row['corpus_cer']:.3f} |")
    md += ["", "## By speaker", "", "| speaker | n | WER |", "|---|---|---|"]
    for row in slices_speakers:
        md.append(f"| {row['speaker']} | {row['n']} | {row['corpus_wer']:.3f} |")
    md += [
        "",
        "## Reading the numbers",
        "",
        "Synthetic sanity data: visual categories are procedurally generated, so a low WER here",
        "means the harness works, nothing more. On GRID, quote the held-out-speaker number and",
        "state that GRID's fixed grammar lets a language model guess the sentence. On LRS3 add",
        "WildVSR as a second, independent column (19.1 -> 38.6 WER in the WildVSR paper).",
    ]
    (run_dir / "test_report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="reports/runs/<run_id>")
    args = ap.parse_args()
    report = evaluate_run(args.run)
    print(
        f"WER {report['corpus_wer']:.3f} | CER {report['corpus_cer']:.3f} | "
        f"Rank_wer {report['rank_wer']:.3f} | n={report['n_test']}"
    )


if __name__ == "__main__":
    main()
