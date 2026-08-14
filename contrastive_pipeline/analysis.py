"""
Post-retrieval analysis for ContrastiveQR experiments (aggregate-level only).

Analyses implemented (none are per-query):
  1. overlap_at_k        – mean Jaccard doc overlap between runs at various
                           cutoffs, including positive ∩ negative (negatives
                           aggregated per parent query by union of top-k).
  2. rank_change_delta   – aggregate rank movement in the top 10 / top 100
                           after contrastive reranking (original → contrastive).
  3. relevant_doc_tracking – per-run recall of relevant docs, gains/losses vs
                           baseline.

Public entry point: ``run_analysis(experiment_dir, qrels, ...)``
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import argparse

log = logging.getLogger(__name__)

# ── TREC run-file I/O ──────────────────────────────────────────────────────

RunEntries = Dict[str, List[Tuple[str, int, float]]]  # qid -> [(docid, rank, score)]


def load_run(path: Path) -> RunEntries:
    """Parse a TREC run file into {qid: [(docid, rank, score), ...]}."""
    run: RunEntries = defaultdict(list)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank, score, _ = parts[:6]
            run[qid].append((docid, int(rank), float(score)))
    for qid in run:
        run[qid].sort(key=lambda x: x[1])
    return dict(run)


def _topk_docids(run: RunEntries, qid: str, k: int) -> Set[str]:
    return {docid for docid, rank, _ in run.get(qid, []) if rank <= k}


def _doc_rank_map(run: RunEntries, qid: str) -> Dict[str, int]:
    return {docid: rank for docid, rank, _ in run.get(qid, [])}


# ── Qrels ───────────────────────────────────────────────────────────────────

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
    return {str(qid): {str(did): int(rel) for did, rel in docs.items()} for qid, docs in raw.items()}


def load_qrels_from_pyserini(qrels_name: str) -> Dict[str, Dict[str, int]]:
    return load_qrels(qrels_name)


def _relevant_docs(qrels: Dict[str, Dict[str, int]], qid: str, min_rel: int = 1) -> Set[str]:
    return {did for did, rel in qrels.get(qid, {}).items() if rel >= min_rel}


# Recovers the parent qid from a "{qid}_neg{i}" negative sub-query id via exact
# suffix match (mirrors retrieval.contrastive_rerank; avoids prefix collisions).
_NEG_QID_RE = re.compile(r"^(.+)_neg\d+$")


def aggregate_negative_run(negative_run: RunEntries) -> RunEntries:
    """
    Collapse a negative run (multiple ``{qid}_neg{i}`` sub-queries per parent)
    into one entry list per parent qid.

    A doc's rank is the BEST (minimum) rank it achieved across the parent's
    negative sub-queries, so ``_topk_docids`` at cutoff k yields the UNION of
    the sub-queries' top-k docs. Score is the max seen for that doc.
    """
    best_rank: Dict[str, Dict[str, int]] = defaultdict(dict)
    best_score: Dict[str, Dict[str, float]] = defaultdict(dict)

    for neg_qid, entries in negative_run.items():
        m = _NEG_QID_RE.match(neg_qid)
        if m is None:
            continue
        parent = m.group(1)
        for docid, rank, score in entries:
            if docid not in best_rank[parent] or rank < best_rank[parent][docid]:
                best_rank[parent][docid] = rank
            if docid not in best_score[parent] or score > best_score[parent][docid]:
                best_score[parent][docid] = score

    agg: RunEntries = {}
    for parent, ranks in best_rank.items():
        entries = [(docid, ranks[docid], best_score[parent][docid]) for docid in ranks]
        entries.sort(key=lambda x: x[1])
        agg[parent] = entries
    return agg


# ── 1. Overlap analysis ────────────────────────────────────────────────────

def overlap_at_k(
    runs: Dict[str, RunEntries],
    qids: List[str],
    cutoffs: Sequence[int] = (10, 50, 100, 1000),
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    For each pair of runs, compute mean Jaccard overlap at each cutoff.

    Returns: {pair_label: {k: {"jaccard_mean": .., "jaccard_std": .., "overlap_count_mean": ..}}}
    """
    names = list(runs.keys())
    results: Dict[str, Dict[int, Dict[str, float]]] = {}

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            label = f"{a} ∩ {b}"
            results[label] = {}
            for k in cutoffs:
                jaccards, overlaps = [], []
                for qid in qids:
                    sa = _topk_docids(runs[a], qid, k)
                    sb = _topk_docids(runs[b], qid, k)
                    if not sa and not sb:
                        continue
                    inter = len(sa & sb)
                    union = len(sa | sb)
                    jaccards.append(inter / union if union else 0.0)
                    overlaps.append(inter)
                if jaccards:
                    mean_j = sum(jaccards) / len(jaccards)
                    std_j = math.sqrt(sum((v - mean_j) ** 2 for v in jaccards) / max(len(jaccards) - 1, 1))
                    results[label][k] = {
                        "jaccard_mean": round(mean_j, 4),
                        "jaccard_std": round(std_j, 4),
                        "overlap_count_mean": round(sum(overlaps) / len(overlaps), 1),
                    }
    return results


# ── 2. Rank-change delta after contrastive reranking ───────────────────────

def rank_change_delta(
    base_run: RunEntries,
    compare_run: RunEntries,
    qids: List[str],
    cutoffs: Sequence[int] = (10, 100),
    base_name: str = "original",
    compare_name: str = "contrastive",
) -> Dict[str, Any]:
    """
    Aggregate rank movement in the top-k after reranking (base → compare).

    For each cutoff k and each query, docs are split into:
      - stayed:  in base top-k AND compare top-k (rank delta is defined)
      - left:    in base top-k but NOT in compare top-k (dropped out)
      - entered: in compare top-k but NOT in base top-k (newly promoted)

    Rank delta = compare_rank - base_rank (negative = moved up / improved).
    All figures are means across queries (per-query counts are not reported).
    """
    per_cutoff: Dict[int, Dict[str, float]] = {}

    for k in cutoffs:
        signed_deltas: List[float] = []
        abs_deltas: List[float] = []
        stayed_per_q: List[int] = []
        left_per_q: List[int] = []
        entered_per_q: List[int] = []
        n_queries = 0

        for qid in qids:
            base_ranks = _doc_rank_map(base_run, qid)
            comp_ranks = _doc_rank_map(compare_run, qid)
            base_top = {d for d, r in base_ranks.items() if r <= k}
            comp_top = {d for d, r in comp_ranks.items() if r <= k}
            if not base_top and not comp_top:
                continue
            n_queries += 1

            stayed = base_top & comp_top
            left = base_top - comp_top
            entered = comp_top - base_top

            stayed_per_q.append(len(stayed))
            left_per_q.append(len(left))
            entered_per_q.append(len(entered))

            for d in stayed:
                delta = comp_ranks[d] - base_ranks[d]
                signed_deltas.append(delta)
                abs_deltas.append(abs(delta))

        per_cutoff[k] = {
            "num_queries": n_queries,
            "mean_signed_rank_delta": round(sum(signed_deltas) / len(signed_deltas), 3) if signed_deltas else 0.0,
            "mean_abs_rank_delta": round(sum(abs_deltas) / len(abs_deltas), 3) if abs_deltas else 0.0,
            "mean_stayed": round(sum(stayed_per_q) / n_queries, 2) if n_queries else 0.0,
            "mean_left_topk": round(sum(left_per_q) / n_queries, 2) if n_queries else 0.0,
            "mean_entered_topk": round(sum(entered_per_q) / n_queries, 2) if n_queries else 0.0,
        }

    return {
        "pair": f"{base_name} → {compare_name}",
        "cutoffs": per_cutoff,
    }


# ── 3. Relevant document tracking ──────────────────────────────────────────

def relevant_doc_tracking(
    runs: Dict[str, RunEntries],
    qrels: Dict[str, Dict[str, int]],
    qids: List[str],
    cutoff: int = 1000,
    min_rel: int = 1,
) -> Dict[str, Any]:
    """
    Per run: how many relevant docs are retrieved, how many lost vs baseline.
    """
    run_names = list(runs.keys())
    baseline = run_names[0]
    summary: Dict[str, Dict[str, float]] = {}

    for name in run_names:
        retrieved_counts, lost_counts, gained_counts = [], [], []
        for qid in qids:
            rel = _relevant_docs(qrels, qid, min_rel)
            if not rel:
                continue
            docs_this = _topk_docids(runs[name], qid, cutoff)
            docs_base = _topk_docids(runs[baseline], qid, cutoff)
            found = rel & docs_this
            retrieved_counts.append(len(found) / len(rel))
            if name != baseline:
                lost_counts.append(len((rel & docs_base) - docs_this))
                gained_counts.append(len((rel & docs_this) - docs_base))

        n = len(retrieved_counts)
        summary[name] = {
            "mean_recall_relevant": round(sum(retrieved_counts) / n, 4) if n else 0.0,
        }
        if lost_counts:
            summary[name]["mean_lost_vs_baseline"] = round(sum(lost_counts) / len(lost_counts), 2)
            summary[name]["mean_gained_vs_baseline"] = round(sum(gained_counts) / len(gained_counts), 2)

    return {"cutoff": cutoff, "baseline": baseline, "runs": summary}


# ── Formatters ──────────────────────────────────────────────────────────────

def _format_overlap(data: Dict) -> str:
    lines = ["=" * 72, "1. Document Overlap (Jaccard @ k)", "=" * 72]
    for pair, by_k in data.items():
        lines.append(f"\n  {pair}:")
        for k, stats in sorted(by_k.items()):
            lines.append(
                f"    @{k:<5d}  Jaccard={stats['jaccard_mean']:.4f} ± {stats['jaccard_std']:.4f}"
                f"   overlap={stats['overlap_count_mean']:.0f}"
            )
    return "\n".join(lines)


def _format_rank_change(data: Dict) -> str:
    lines = ["\n" + "=" * 72, "2. Rank-Change Delta After Contrastive Reranking", "=" * 72]
    lines.append(f"  Pair: {data['pair']}   (Δrank = compare - base; negative = moved up)")
    header = (
        f"  {'@k':>5}  {'queries':>7}  {'signed_Δ':>9}  {'abs_Δ':>7}  "
        f"{'stayed':>7}  {'left':>6}  {'entered':>7}"
    )
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for k, stats in sorted(data["cutoffs"].items()):
        lines.append(
            f"  {k:>5}  {stats['num_queries']:>7}  "
            f"{stats['mean_signed_rank_delta']:>+9.3f}  {stats['mean_abs_rank_delta']:>7.3f}  "
            f"{stats['mean_stayed']:>7.2f}  {stats['mean_left_topk']:>6.2f}  {stats['mean_entered_topk']:>7.2f}"
        )
    return "\n".join(lines)


def _format_rel_tracking(data: Dict) -> str:
    lines = ["\n" + "=" * 72, "3. Relevant Document Tracking", "=" * 72]
    lines.append(f"  Cutoff: {data['cutoff']}, Baseline: {data['baseline']}")
    for name, stats in data["runs"].items():
        line = f"  {name:<15}  recall_rel={stats['mean_recall_relevant']:.4f}"
        if "mean_lost_vs_baseline" in stats:
            line += f"  lost={stats['mean_lost_vs_baseline']:.1f}  gained={stats['mean_gained_vs_baseline']:.1f}"
        lines.append(line)
    return "\n".join(lines)


# ── Orchestrator ────────────────────────────────────────────────────────────

def run_analysis(
    experiment_dir: Path,
    qrels_name: Optional[str] = None,
    cutoffs: Sequence[int] = (10, 50, 100, 1000),
    alpha: Optional[float] = None,
    metric: str = "ndcg_cut_10",
    output_file: Optional[Path] = None,
) -> str:
    """
    Run all (aggregate) analyses for a ContrastiveQR experiment directory.

    Args:
        experiment_dir: Path to experiment (contains runs/, eval/, pipeline_summary.json)
        qrels_name: Pyserini qrels name (auto-read from summary if None)
        cutoffs: Overlap analysis cutoffs
        alpha: Contrastive λ (auto-read from summary if None; informational;
            accepts legacy contrastive_alpha)
        metric: Kept for CLI compatibility (unused; per-query analysis removed)
        output_file: Write report to this path (also returned as string)

    Returns:
        Full analysis report as a string.
    """
    experiment_dir = Path(experiment_dir).resolve()

    summary_path = experiment_dir / "pipeline_summary.json"
    summary: Dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    if qrels_name is None:
        qrels_name = summary.get("qrels")
    if qrels_name is None:
        raise ValueError("Cannot determine qrels. Pass --qrels-name or ensure pipeline_summary.json has 'qrels'.")

    if alpha is None:
        alpha = summary.get(
            "lambda",
            summary.get("contrastive_lambda", summary.get("contrastive_alpha", 1.0)),
        )

    qrels = load_qrels_from_pyserini(qrels_name)

    runs_dir = experiment_dir / "runs"
    available_runs: Dict[str, RunEntries] = {}
    for name in ("original", "positive", "negative", "contrastive"):
        path = runs_dir / f"run_{name}.txt"
        if path.exists() and path.stat().st_size > 0:
            available_runs[name] = load_run(path)
            log.info("Loaded run: %s (%d queries)", name, len(available_runs[name]))

    if not available_runs:
        raise FileNotFoundError(f"No run files found in {runs_dir}")

    base_name = "original" if "original" in available_runs else list(available_runs.keys())[0]
    qids = sorted(available_runs[base_name].keys())
    log.info("Analysing %d queries", len(qids))

    report_parts: List[str] = [
        f"ContrastiveQR Analysis: {experiment_dir.name}",
        f"Qrels: {qrels_name}  |  Queries: {len(qids)}  |  Alpha: {alpha}",
    ]

    # 1. Overlap: original/positive/contrastive pairs + positive ∩ negative
    #    and negative ∩ contrastive (leftover distractor docs after reranking)
    ordered_runs = {n: available_runs[n] for n in ("original", "positive", "contrastive") if n in available_runs}
    overlap_results: Dict[str, Dict[int, Dict[str, float]]] = {}
    if len(ordered_runs) >= 2:
        overlap_results.update(overlap_at_k(ordered_runs, qids, cutoffs))
    if "negative" in available_runs:
        neg_agg = aggregate_negative_run(available_runs["negative"])
        if "positive" in available_runs:
            overlap_results.update(
                overlap_at_k({"positive": available_runs["positive"], "negative": neg_agg}, qids, cutoffs)
            )
        if "contrastive" in available_runs:
            overlap_results.update(
                overlap_at_k({"negative": neg_agg, "contrastive": available_runs["contrastive"]}, qids, cutoffs)
            )
    if overlap_results:
        report_parts.append(_format_overlap(overlap_results))

    # 2. Rank-change delta @10 / @100: original → contrastive
    if "original" in available_runs and "contrastive" in available_runs:
        report_parts.append(_format_rank_change(
            rank_change_delta(available_runs["original"], available_runs["contrastive"], qids)
        ))

    # 3. Relevant document tracking
    if qrels and len(ordered_runs) >= 2:
        report_parts.append(_format_rel_tracking(
            relevant_doc_tracking(ordered_runs, qrels, qids)
        ))

    report = "\n\n".join(report_parts) + "\n"

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            f.write(report)
        log.info("Report written: %s", output_file)

    return report


# ── CLI ─────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(description="Analyse a ContrastiveQR experiment")
    p.add_argument("experiment_dir", type=Path, help="Experiment directory")
    p.add_argument("--qrels-name", help="Pyserini qrels name (auto from summary)")
    p.add_argument("--alpha", type=float, help="Contrastive alpha (auto from summary)")
    p.add_argument("--metric", default="ndcg_cut_10", help="(unused; kept for compatibility)")
    p.add_argument("--output", type=Path, help="Save report to file")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")

    output_file = args.output or (args.experiment_dir / "analysis_report.txt")
    print(f"Output file: {output_file}")
    report = run_analysis(
        experiment_dir=args.experiment_dir,
        qrels_name=args.qrels_name,
        alpha=args.alpha,
        metric=args.metric,
        output_file=output_file,
    )
    print(report)


if __name__ == "__main__":
    main()
