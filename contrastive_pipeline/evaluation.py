"""trec_eval wrappers for the positive, negative, and contrastive runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from .utils import run_pyserini_eval, save_config


def evaluate_run_file(
    run_file: Path,
    qrels_name: str,
    metrics: List[str],
    eval_dir: Path,
    label: str,
    rel_level: int = 1,
) -> Dict[str, float]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    result = run_pyserini_eval(
        qrels_name=qrels_name, run_file=run_file, metrics=metrics, rel_level=rel_level
    )
    save_config(result["metrics"], eval_dir / f"{label}_metrics.json")
    with open(eval_dir / f"{label}_results.txt", "w") as f:
        f.write(result["raw_output"])
    return result["metrics"]


def _remap_negative_run(run_path: Path, output_path: Path, neg_index: int) -> int:
    """Map {qid}_neg{j} back to {qid} so it can be scored against original qrels."""
    suffix = f"_neg{neg_index}"
    count = 0
    with open(run_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            parts = line.split()
            if len(parts) < 6 or not parts[0].endswith(suffix):
                continue
            parts[0] = parts[0][: -len(suffix)]
            fout.write(" ".join(parts) + "\n")
            count += 1
    return count


def evaluate_negative_queries(
    run_file: Path,
    qrels_name: str,
    metrics: List[str],
    eval_dir: Path,
    max_negatives: int = 10,
    rel_level: int = 1,
) -> Dict[str, Any]:
    """Evaluate each negative index (remapped to original qids), then average."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    per_index: Dict[str, Dict[str, float]] = {}

    for neg_idx in range(max_negatives):
        remapped = eval_dir / f"run_negative_neg{neg_idx}_remapped.txt"
        if _remap_negative_run(run_file, remapped, neg_idx) == 0:
            continue
        result = run_pyserini_eval(
            qrels_name=qrels_name, run_file=remapped, metrics=metrics, rel_level=rel_level
        )
        per_index[f"neg{neg_idx}"] = result["metrics"]

    if not per_index:
        logging.warning("No negative query runs found to evaluate")
        return {"per_index": {}, "averaged": {}}

    all_keys = {key for m in per_index.values() for key in m}
    averaged: Dict[str, float] = {}
    for key in all_keys:
        vals = [m[key] for m in per_index.values() if key in m]
        if vals:
            averaged[key] = sum(vals) / len(vals)

    summary = {"per_index": per_index, "averaged": averaged}
    save_config(summary, eval_dir / "negative_eval_summary.json")

    with open(eval_dir / "negative_eval_summary.txt", "w") as f:
        f.write("Negative Query Evaluation (remapped to original qids)\n")
        f.write("=" * 72 + "\n\n")
        for idx, m in per_index.items():
            f.write(f"--- {idx} ---\n")
            for k, v in sorted(m.items()):
                f.write(f"  {k:25s}: {v:.4f}\n")
            f.write("\n")
        f.write("--- averaged across negative indices ---\n")
        for k, v in sorted(averaged.items()):
            f.write(f"  {k:25s}: {v:.4f}\n")

    return summary


def print_metrics(label: str, metrics: Dict[str, float]) -> None:
    # trec_eval emits measure labels with underscores (e.g. "ndcg_cut_10",
    # "recall_1000"), so a fixed dotted-key list never matched and only "map"
    # was ever printed. Print whatever metrics were actually computed.
    logging.info("  %s:", label)
    for key, value in sorted(metrics.items()):
        logging.info("    %-20s: %.4f", key, value)
