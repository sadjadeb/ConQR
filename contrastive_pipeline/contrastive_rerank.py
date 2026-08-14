"""Shared contrastive reranking from score maps or Pyserini retrieval hits."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

NEG_QID_RE = re.compile(r"^(.+)_neg\d+$")


def relative_penalty(neg: float, pos: float) -> float:
    """Relative negative penalty: ``max(0, neg - pos)``."""
    return max(0.0, neg - pos)


def minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """Per-query min-max scale a docid->score map onto [0, 1]."""
    if not scores:
        return scores
    vals = scores.values()
    lo, hi = min(vals), max(vals)
    rng = hi - lo
    if rng <= 0:
        return {docid: 0.0 for docid in scores}
    return {docid: (score - lo) / rng for docid, score in scores.items()}


def load_run_scores(path: str | Path) -> Dict[str, Dict[str, float]]:
    """Parse a TREC run file into {qid: {docid: score}} (best score per doc)."""
    scores: Dict[str, Dict[str, float]] = defaultdict(dict)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, docid, _rank, score, _tag = parts[:6]
            s = float(score)
            cur = scores[qid].get(docid)
            if cur is None or s > cur:
                scores[qid][docid] = s
    return dict(scores)


def neg_maps_by_parent(
    neg_scores: Dict[str, Dict[str, float]],
) -> Dict[str, List[Dict[str, float]]]:
    """Group ``{qid}_neg{i}`` maps by parent qid: {parent: [map_0, map_1, ...]}."""
    by_parent_idx: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for neg_qid, docmap in neg_scores.items():
        m = NEG_QID_RE.match(neg_qid)
        if m is None:
            continue
        parent = m.group(1)
        idx = int(neg_qid.rsplit("_neg", 1)[1])
        by_parent_idx[parent][idx] = docmap
    return {p: [idxs[i] for i in sorted(idxs)] for p, idxs in by_parent_idx.items()}


def collect_neg_score_maps_from_hits(
    negative_hits: Dict[str, List[Any]],
    qid: str,
) -> List[Dict[str, float]]:
    """One docid→score map per ``{qid}_neg{i}`` sub-query (sorted by i)."""
    by_index: Dict[int, Dict[str, float]] = {}
    for neg_qid, hits in negative_hits.items():
        m = NEG_QID_RE.match(neg_qid)
        if m is None or m.group(1) != qid:
            continue
        idx = int(neg_qid.rsplit("_neg", 1)[1])
        by_index[idx] = {hit.docid: hit.score for hit in hits}
    return [by_index[i] for i in sorted(by_index)]


def rerank_from_score_maps(
    orig: Dict[str, Dict[str, float]],
    pos: Dict[str, Dict[str, float]],
    neg_maps_by_parent: Dict[str, List[Dict[str, float]]],
    qids: List[str],
    lambda_: float,
    k: int,
    *,
    penalty_mode: str = "max",
    alpha: float = 1.0,
    normalize_scores: bool = False,
) -> Dict[str, List[Tuple[str, float]]]:
    """Rerank over orig ∪ pos with contrastive interpolation.

    score = (1-λ)*orig + λ*pos - α*penalty
    """
    mode = (penalty_mode or "max").lower()
    if mode not in ("max", "relative"):
        raise ValueError(
            f"Unknown penalty_mode '{penalty_mode}' (choose 'max' or 'relative')"
        )

    reranked: Dict[str, List[Tuple[str, float]]] = {}
    for qid in qids:
        orig_scores = dict(orig.get(qid, {}))
        pos_scores = dict(pos.get(qid, {}))
        neg_maps = list(neg_maps_by_parent.get(qid, []))

        if normalize_scores:
            orig_scores = minmax_normalize(orig_scores)
            pos_scores = minmax_normalize(pos_scores)
            neg_maps = [minmax_normalize(m) for m in neg_maps]

        scored: List[Tuple[str, float]] = []
        for docid in set(orig_scores) | set(pos_scores):
            orig_s = orig_scores.get(docid, 0.0)
            pos_s = pos_scores.get(docid, 0.0)
            neg_list = [m.get(docid, 0.0) for m in neg_maps]
            neg_s = max(neg_list) if neg_list else 0.0
            penalty = relative_penalty(neg_s, pos_s) if mode == "relative" else neg_s
            score = (1.0 - lambda_) * orig_s + lambda_ * pos_s - alpha * penalty
            scored.append((docid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        reranked[qid] = scored[:k]
    return reranked


def contrastive_rerank_from_hits(
    original_hits: Dict[str, List[Any]],
    positive_hits: Dict[str, List[Any]],
    negative_hits: Dict[str, List[Any]],
    original_qids: List[str],
    lambda_: float,
    k: int,
    *,
    normalize_scores: bool = False,
    penalty_mode: str = "max",
    alpha: float = 1.0,
) -> Dict[str, List[Tuple[str, float]]]:
    """Rerank Pyserini hit dicts (used by the main pipeline)."""
    orig: Dict[str, Dict[str, float]] = {}
    pos: Dict[str, Dict[str, float]] = {}
    neg_maps_by_parent: Dict[str, List[Dict[str, float]]] = {}

    for qid in original_qids:
        orig[qid] = {hit.docid: hit.score for hit in original_hits.get(qid, [])}
        pos[qid] = {hit.docid: hit.score for hit in positive_hits.get(qid, [])}
        neg_maps_by_parent[qid] = collect_neg_score_maps_from_hits(negative_hits, qid)

    return rerank_from_score_maps(
        orig,
        pos,
        neg_maps_by_parent,
        original_qids,
        lambda_,
        k,
        penalty_mode=penalty_mode,
        alpha=alpha,
        normalize_scores=normalize_scores,
    )


def write_contrastive_run(
    reranked: Dict[str, List[Tuple[str, float]]],
    query_ids: List[str],
    run_path: Path,
    *,
    run_name: str = "ContrastiveQR",
) -> None:
    run_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_path, "w") as f:
        for qid in query_ids:
            for rank, (docid, score) in enumerate(reranked.get(qid, []), start=1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {run_name}\n")
