"""trec_eval wrappers for the positive, negative, and contrastive runs."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .utils import run_pyserini_eval, save_config


def load_qrels(qrels_source: str) -> Dict[str, Dict[str, int]]:
    """Load qrels from a local TREC file or a Pyserini qrels name."""
    path = Path(qrels_source)
    if path.is_file():
        qrels: Dict[str, Dict[str, int]] = {}
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 4:
                    continue
                qid, docid, rel = parts[0], parts[2], parts[3]
                qrels.setdefault(str(qid), {})[str(docid)] = int(rel)
        return qrels

    from pyserini.search import get_qrels

    raw = get_qrels(qrels_source)
    return {
        str(qid): {str(did): int(rel) for did, rel in docs.items()}
        for qid, docs in raw.items()
    }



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


def _negative_indices(run_path: Path) -> List[int]:
    """Distinct negative-query indices i present in a run (qids like {qid}_neg{i})."""
    pat = re.compile(r"_neg(\d+)$")
    idxs = set()
    with open(run_path) as f:
        for line in f:
            parts = line.split()
            if parts:
                m = pat.search(parts[0])
                if m:
                    idxs.add(int(m.group(1)))
    return sorted(idxs)


def _remap_negative_run(
    run_path: Path,
    output_path: Path,
    neg_index: int,
    allowed_qids: Optional[Set[str]] = None,
) -> int:
    """Map {qid}_neg{j} back to {qid} so it can be scored against original qrels.

    When ``allowed_qids`` is set, only rows whose remapped qid appears in qrels
    are kept. trec_eval errors if a run contains no queries with relevance info.

    Returns the number of distinct original qids written (0 if none matched).
    """
    suffix = f"_neg{neg_index}"
    qids = set()
    with open(run_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            parts = line.split()
            if len(parts) < 6 or not parts[0].endswith(suffix):
                continue
            parts[0] = parts[0][: -len(suffix)]
            if allowed_qids is not None and parts[0] not in allowed_qids:
                continue
            fout.write(" ".join(parts) + "\n")
            qids.add(parts[0])
    return len(qids)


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
    query_counts: Dict[str, int] = {}
    qrels_qids = set(load_qrels(qrels_name).keys())

    # Evaluate exactly the negative indices present in the run (the LLM may emit
    # more or fewer than the old hardcoded range(10)); max_negatives is a soft cap.
    indices = _negative_indices(run_file)
    if len(indices) > max_negatives:
        logging.warning(
            "Found %d negative indices in %s; evaluating all (max_negatives=%d is a soft cap)",
            len(indices), run_file.name, max_negatives,
        )

    for neg_idx in indices:
        remapped = eval_dir / f"run_negative_neg{neg_idx}_remapped.txt"
        n_qids = _remap_negative_run(
            run_file, remapped, neg_idx, allowed_qids=qrels_qids
        )
        if n_qids == 0:
            remapped.unlink(missing_ok=True)  # don't leave empty remapped files behind
            logging.warning(
                "Skipping neg%d: no remapped queries overlap qrels %s",
                neg_idx,
                qrels_name,
            )
            continue
        result = run_pyserini_eval(
            qrels_name=qrels_name, run_file=remapped, metrics=metrics, rel_level=rel_level
        )
        per_index[f"neg{neg_idx}"] = result["metrics"]
        query_counts[f"neg{neg_idx}"] = n_qids

    if not per_index:
        logging.warning("No negative query runs found to evaluate")
        return {"per_index": {}, "averaged": {}, "query_counts": {}}

    # Weight each index by the number of queries it covers: indices cover
    # different query subsets, so an unweighted mean of aggregate metrics is
    # ill-defined.
    all_keys = {key for m in per_index.values() for key in m}
    averaged: Dict[str, float] = {}
    for key in all_keys:
        num, den = 0.0, 0
        for idx, m in per_index.items():
            if key in m:
                w = query_counts.get(idx, 1)
                num += m[key] * w
                den += w
        if den:
            averaged[key] = num / den

    summary = {"per_index": per_index, "averaged": averaged, "query_counts": query_counts}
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
