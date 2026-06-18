"""
Post-retrieval analysis for ContrastiveQR experiments.

Analyses implemented:
  1. overlap_at_k         – doc overlap between runs at various cutoffs
  2. rank_movement        – per-relevant-doc rank across original/positive/contrastive
  3. score_deltas         – score changes for shared docs (original vs positive/contrastive)
  4. relevant_doc_tracking – where do qrel docs land in each ranking, gains/losses
  5. contrastive_penalty  – largest penalties from contrastive rerank + relevance labels
  6. negative_collateral  – how often negative queries retrieve relevant docs
  7. per_query_summary    – per-query metric deltas across runs (sorted by biggest win/loss)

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


def _doc_score_map(run: RunEntries, qid: str) -> Dict[str, float]:
    return {docid: score for docid, _, score in run.get(qid, [])}


# ── Qrels ───────────────────────────────────────────────────────────────────

def load_qrels_from_pyserini(qrels_name: str) -> Dict[str, Dict[str, int]]:
    from pyserini.search import get_qrels
    raw = get_qrels(qrels_name)
    return {str(qid): {str(did): int(rel) for did, rel in docs.items()} for qid, docs in raw.items()}


def _relevant_docs(qrels: Dict[str, Dict[str, int]], qid: str, min_rel: int = 1) -> Set[str]:
    return {did for did, rel in qrels.get(qid, {}).items() if rel >= min_rel}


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


# ── 2. Rank movement ───────────────────────────────────────────────────────

def rank_movement(
    runs: Dict[str, RunEntries],
    qrels: Dict[str, Dict[str, int]],
    qids: List[str],
    min_rel: int = 1,
) -> List[Dict[str, Any]]:
    """
    For each relevant document, report its rank in every run.
    Rank is None when the doc is not in the top-k of that run.
    """
    rows: List[Dict[str, Any]] = []
    run_names = list(runs.keys())
    for qid in qids:
        rel_docs = _relevant_docs(qrels, qid, min_rel)
        rank_maps = {name: _doc_rank_map(runs[name], qid) for name in run_names}
        for docid in sorted(rel_docs):
            row: Dict[str, Any] = {
                "qid": qid,
                "docid": docid,
                "relevance": qrels[qid][docid],
            }
            for name in run_names:
                row[f"rank_{name}"] = rank_maps[name].get(docid)
            rows.append(row)
    # Deterministic order: relevance desc, then (qid, docid) so the table is
    # not dominated by whichever query happens to sort first by grade alone.
    rows.sort(key=lambda r: (-r["relevance"], r["qid"], r["docid"]))
    return rows


# ── 3. Score deltas ────────────────────────────────────────────────────────

def score_deltas(
    base_run: RunEntries,
    compare_run: RunEntries,
    qids: List[str],
    base_name: str = "original",
    compare_name: str = "positive",
) -> Dict[str, Any]:
    """
    For docs appearing in both base and compare, compute score delta stats.
    """
    all_deltas: List[float] = []
    per_query: Dict[str, Dict[str, float]] = {}

    for qid in qids:
        base_scores = _doc_score_map(base_run, qid)
        comp_scores = _doc_score_map(compare_run, qid)
        shared = set(base_scores) & set(comp_scores)
        if not shared:
            continue
        deltas = [comp_scores[d] - base_scores[d] for d in shared]
        all_deltas.extend(deltas)
        per_query[qid] = {
            "num_shared": len(shared),
            "mean_delta": round(sum(deltas) / len(deltas), 6),
            "max_delta": round(max(deltas), 6),
            "min_delta": round(min(deltas), 6),
        }

    if not all_deltas:
        return {"pair": f"{compare_name} - {base_name}", "num_shared_total": 0}

    mean = sum(all_deltas) / len(all_deltas)
    return {
        "pair": f"{compare_name} - {base_name}",
        "num_shared_total": len(all_deltas),
        "mean_delta": round(mean, 6),
        "std_delta": round(math.sqrt(sum((d - mean) ** 2 for d in all_deltas) / max(len(all_deltas) - 1, 1)), 6),
        "per_query": per_query,
    }


# ── 4. Relevant document tracking ──────────────────────────────────────────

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


# ── 5. Contrastive penalty analysis ────────────────────────────────────────

# Recovers the parent qid from a "{qid}_neg{i}" negative sub-query id via exact
# suffix match (mirrors retrieval.contrastive_rerank; avoids prefix collisions).
_NEG_QID_RE = re.compile(r"^(.+)_neg\d+$")


def contrastive_penalty_analysis(
    positive_run: RunEntries,
    negative_run: RunEntries,
    contrastive_run: RunEntries,
    qrels: Dict[str, Dict[str, int]],
    qids: List[str],
    alpha: float = 1.0,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """
    For each query, find docs with largest contrastive penalty.
    Shows whether penalised docs were relevant or not.
    """
    rows: List[Dict[str, Any]] = []

    for qid in qids:
        pos_scores = _doc_score_map(positive_run, qid)
        cont_scores = _doc_score_map(contrastive_run, qid)

        neg_max: Dict[str, float] = {}
        for neg_qid, entries in negative_run.items():
            m = _NEG_QID_RE.match(neg_qid)
            if m is None or m.group(1) != qid:
                continue
            for docid, _, score in entries:
                if docid not in neg_max or score > neg_max[docid]:
                    neg_max[docid] = score

        for docid in pos_scores:
            # Skip only docs with no negative hit at all; a doc that a negative
            # query scored (even negatively) carries a real penalty and belongs
            # in the table, matching the corrected rerank.
            if docid not in neg_max:
                continue
            penalty = alpha * neg_max[docid]
            rel = qrels.get(qid, {}).get(docid, 0)
            pos_rank = _doc_rank_map(positive_run, qid).get(docid)
            cont_rank = _doc_rank_map(contrastive_run, qid).get(docid)
            rows.append({
                "qid": qid,
                "docid": docid,
                "relevance": int(rel) if not isinstance(rel, int) else rel,
                "pos_score": round(pos_scores[docid], 6),
                "penalty": round(penalty, 6),
                "contrastive_score": round(pos_scores[docid] - penalty, 6),
                "rank_positive": pos_rank,
                "rank_contrastive": cont_rank,
            })

    rows.sort(key=lambda r: r["penalty"], reverse=True)
    return rows[:top_n]


# ── 6. Negative collateral damage ──────────────────────────────────────────

def negative_collateral(
    negative_run: RunEntries,
    qrels: Dict[str, Dict[str, int]],
    qids: List[str],
    cutoff: int = 100,
    min_rel: int = 1,
) -> Dict[str, Any]:
    """
    How often do negative queries retrieve actually-relevant docs?
    Aggregated per original qid.
    """
    per_query: Dict[str, Dict[str, Any]] = {}

    for qid in qids:
        rel = _relevant_docs(qrels, qid, min_rel)
        if not rel:
            continue
        total_retrieved_rel = 0
        neg_count = 0
        for neg_qid in sorted(negative_run):
            if not neg_qid.startswith(f"{qid}_neg"):
                continue
            neg_count += 1
            neg_docs = _topk_docids(negative_run, neg_qid, cutoff)
            total_retrieved_rel += len(neg_docs & rel)

        if neg_count:
            per_query[qid] = {
                "num_relevant": len(rel),
                "num_neg_queries": neg_count,
                "total_relevant_in_neg_top_k": total_retrieved_rel,
                "mean_relevant_per_neg": round(total_retrieved_rel / neg_count, 2),
            }

    total = sum(v["total_relevant_in_neg_top_k"] for v in per_query.values())
    return {
        "cutoff": cutoff,
        "total_relevant_retrieved_by_negatives": total,
        "num_queries_with_collateral": sum(1 for v in per_query.values() if v["total_relevant_in_neg_top_k"] > 0),
        "per_query": per_query,
    }


# ── 7. Per-query metric deltas ─────────────────────────────────────────────

def per_query_metric_deltas(
    summary_path: Path,
    eval_dir: Path,
    metric: str = "ndcg_cut_10",
) -> List[Dict[str, Any]]:
    """
    Parse per-query metric values from eval results and compute
    positive-original and contrastive-original deltas per query.
    Sorted by largest improvement.
    """
    def _parse_per_query_from_results(result_file: Path, metric_key: str) -> Dict[str, float]:
        if not result_file.exists():
            return {}
        scores: Dict[str, float] = {}
        with open(result_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3 or parts[0] != metric_key:
                    continue
                qid = parts[1]
                if qid == "all":
                    continue
                try:
                    scores[qid] = float(parts[2])
                except ValueError:
                    continue
        return scores

    # trec_eval prints measure labels with underscores (e.g. "ndcg_cut_10",
    # "recall_1000"), so normalize any dotted form to match parts[0].
    metric_flag = metric.replace(".", "_")

    orig_scores = _parse_per_query_from_results(
        eval_dir / "original" / "original_results.txt", metric_flag
    )
    pos_label = "positive"
    pos_scores = _parse_per_query_from_results(
        eval_dir / pos_label / f"{pos_label}_results.txt", metric_flag
    )
    if not pos_scores:
        pos_label = "boolean"
        pos_scores = _parse_per_query_from_results(
            eval_dir / pos_label / f"{pos_label}_results.txt", metric_flag
        )

    cont_scores = _parse_per_query_from_results(
        eval_dir / "contrastive" / "contrastive_results.txt", metric_flag
    )

    qids = sorted(set(orig_scores) | set(pos_scores) | set(cont_scores))
    rows: List[Dict[str, Any]] = []
    for qid in qids:
        o = orig_scores.get(qid)
        p = pos_scores.get(qid)
        c = cont_scores.get(qid)
        rows.append({
            "qid": qid,
            f"original_{metric}": o,
            f"{pos_label}_{metric}": p,
            f"contrastive_{metric}": c,
            f"delta_{pos_label}": round(p - o, 4) if p is not None and o is not None else None,
            "delta_contrastive": round(c - o, 4) if c is not None and o is not None else None,
        })
    rows.sort(key=lambda r: r.get(f"delta_{pos_label}") or 0.0, reverse=True)
    return rows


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


def _format_rank_movement(rows: List[Dict], run_names: List[str], top_n: int = 30) -> str:
    lines = ["\n" + "=" * 72, "2. Rank Movement of Relevant Docs", "=" * 72]
    header = f"  {'qid':<10} {'docid':<12} {'rel':>3}"
    for name in run_names:
        header += f"  {'rank_' + name:>16}"
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in rows[:top_n]:
        line = f"  {row['qid']:<10} {row['docid']:<12} {row['relevance']:>3}"
        for name in run_names:
            r = row.get(f"rank_{name}")
            line += f"  {str(r) if r is not None else '-':>16}"
        lines.append(line)
    if len(rows) > top_n:
        lines.append(f"  ... ({len(rows) - top_n} more rows)")
    return "\n".join(lines)


def _format_score_deltas(data: Dict) -> str:
    lines = ["\n" + "=" * 72, "3. Score Deltas", "=" * 72]
    lines.append(f"  Pair: {data['pair']}")
    lines.append(f"  Shared docs: {data.get('num_shared_total', 0)}")
    if data.get("mean_delta") is not None:
        lines.append(f"  Mean Δ: {data['mean_delta']:+.6f}  Std: {data['std_delta']:.6f}")
    return "\n".join(lines)


def _format_rel_tracking(data: Dict) -> str:
    lines = ["\n" + "=" * 72, "4. Relevant Document Tracking", "=" * 72]
    lines.append(f"  Cutoff: {data['cutoff']}, Baseline: {data['baseline']}")
    for name, stats in data["runs"].items():
        line = f"  {name:<15}  recall_rel={stats['mean_recall_relevant']:.4f}"
        if "mean_lost_vs_baseline" in stats:
            line += f"  lost={stats['mean_lost_vs_baseline']:.1f}  gained={stats['mean_gained_vs_baseline']:.1f}"
        lines.append(line)
    return "\n".join(lines)


def _format_penalties(rows: List[Dict]) -> str:
    lines = ["\n" + "=" * 72, "5. Top Contrastive Penalties", "=" * 72]
    lines.append(f"  {'qid':<10} {'docid':<12} {'rel':>3} {'pos_score':>10} {'penalty':>10} {'cont_score':>11}  {'Δrank':>6}")
    lines.append("  " + "-" * 70)
    for r in rows:
        pr = r["rank_positive"]
        cr = r["rank_contrastive"]
        delta_r = f"{cr - pr:+d}" if pr is not None and cr is not None else "-"
        lines.append(
            f"  {r['qid']:<10} {r['docid']:<12} {r['relevance']:>3} "
            f"{r['pos_score']:>10.4f} {r['penalty']:>10.4f} {r['contrastive_score']:>11.4f}  {delta_r:>6}"
        )
    return "\n".join(lines)


def _format_collateral(data: Dict) -> str:
    lines = ["\n" + "=" * 72, "6. Negative Collateral Damage", "=" * 72]
    lines.append(f"  Cutoff: {data['cutoff']}")
    lines.append(f"  Total relevant docs retrieved by negatives: {data['total_relevant_retrieved_by_negatives']}")
    lines.append(f"  Queries with collateral: {data['num_queries_with_collateral']}")
    lines.append("\n  Per query (top affected):")
    pq = sorted(data["per_query"].items(), key=lambda x: x[1]["total_relevant_in_neg_top_k"], reverse=True)
    for qid, stats in pq[:15]:
        lines.append(
            f"    {qid:<10}  relevant={stats['num_relevant']:>3}  "
            f"neg_queries={stats['num_neg_queries']}  "
            f"rel_in_neg={stats['total_relevant_in_neg_top_k']:>3}  "
            f"mean/neg={stats['mean_relevant_per_neg']:.1f}"
        )
    return "\n".join(lines)


def _format_per_query_deltas(rows: List[Dict], metric: str) -> str:
    lines = ["\n" + "=" * 72, f"7. Per-Query Metric Deltas ({metric})", "=" * 72]
    if not rows:
        lines.append("  (no data)")
        return "\n".join(lines)
    keys = [k for k in rows[0] if k != "qid"]
    header = f"  {'qid':<10}" + "".join(f"  {k:>16}" for k in keys)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row in rows[:20]:
        line = f"  {row['qid']:<10}"
        for k in keys:
            v = row[k]
            line += f"  {v:>16.4f}" if v is not None else f"  {'-':>16}"
        lines.append(line)
    if len(rows) > 20:
        lines.append(f"  ... ({len(rows) - 20} more queries)")

    deltas = [r for r in rows if r.get(keys[-2]) is not None]
    wins = sum(1 for r in deltas if r[keys[-2]] > 0)
    losses = sum(1 for r in deltas if r[keys[-2]] < 0)
    ties = len(deltas) - wins - losses
    lines.append(f"\n  Summary: {wins} improved, {losses} degraded, {ties} unchanged")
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
    Run all analyses for a ContrastiveQR experiment directory.

    Args:
        experiment_dir: Path to experiment (contains runs/, eval/, pipeline_summary.json)
        qrels_name: Pyserini qrels name (auto-read from summary if None)
        cutoffs: Overlap analysis cutoffs
        alpha: Contrastive alpha (auto-read from summary if None)
        metric: Metric for per-query deltas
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
        alpha = summary.get("contrastive_alpha", 1.0)

    qrels = load_qrels_from_pyserini(qrels_name)

    runs_dir = experiment_dir / "runs"
    available_runs: Dict[str, RunEntries] = {}
    for name in ("original", "positive", "boolean", "negative", "contrastive"):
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

    # 1. Overlap
    ordered_runs = {n: available_runs[n] for n in ("original", "positive", "contrastive") if n in available_runs}
    if len(ordered_runs) >= 2:
        report_parts.append(_format_overlap(overlap_at_k(ordered_runs, qids, cutoffs)))

    # 2. Rank movement
    if qrels and len(ordered_runs) >= 2:
        rows = rank_movement(ordered_runs, qrels, qids)
        report_parts.append(_format_rank_movement(rows, list(ordered_runs.keys())))

    # 3. Score deltas
    if "original" in available_runs:
        for comp_name in ("positive", "contrastive"):
            if comp_name in available_runs:
                report_parts.append(
                    _format_score_deltas(
                        score_deltas(available_runs["original"], available_runs[comp_name], qids,
                                     "original", comp_name)
                    )
                )

    # 4. Relevant document tracking
    if qrels and len(ordered_runs) >= 2:
        report_parts.append(_format_rel_tracking(
            relevant_doc_tracking(ordered_runs, qrels, qids)
        ))

    # 5. Contrastive penalty
    if all(n in available_runs for n in ("positive", "negative", "contrastive")):
        penalties = contrastive_penalty_analysis(
            available_runs["positive"], available_runs["negative"],
            available_runs["contrastive"], qrels, qids, alpha=alpha,
        )
        report_parts.append(_format_penalties(penalties))

    # 6. Negative collateral
    if "negative" in available_runs and qrels:
        report_parts.append(_format_collateral(
            negative_collateral(available_runs["negative"], qrels, qids)
        ))

    # 7. Per-query metric deltas
    eval_dir = experiment_dir / "eval"
    if eval_dir.is_dir():
        rows = per_query_metric_deltas(summary_path, eval_dir, metric)
        if rows:
            report_parts.append(_format_per_query_deltas(rows, metric))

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
    p.add_argument("--metric", default="ndcg_cut_10", help="Metric for per-query deltas")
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
