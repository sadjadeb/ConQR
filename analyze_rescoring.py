#!/usr/bin/env python3
"""Offline rescoring lab for ContrastiveQR.

Reads the full-pool scored runs (run_{original,positive,negative}_scored.txt)
from an experiment dir and evaluates alternative scoring rules WITHOUT any new
retrieval or LLM calls.

λ is swept per rule with a fast in-process nDCG@10 (graded gains, matches
trec_eval's ndcg_cut ordering). The winning ranking of every rule — plus the
oracle bounds, original-only and positive-only — is then re-scored with the
*same* pyserini trec_eval the pipeline uses, so the reported final numbers are
pipeline-authoritative.

Rules:
  - relative      : orig + λ(pos − max(0, neg−pos))          [current pipeline]

Oracle bounds on top of the best relative run (reorder only the top-`band`):
  - reorder by POSITIVE score : best any intent signal could do here
  - reorder by TRUE relevance : relevance-shaped headroom (upper bound)

Usage:
  python analyze_rescoring.py <exp_dir> [<exp_dir> ...] --qrels dl19-passage --rel-level 2
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


# ── run IO ───────────────────────────────────────────────────────────────────

def load_run(path: str) -> dict:
    d: dict = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 6:
                continue
            d.setdefault(p[0], {})[p[2]] = float(p[4])
    return d


def neg_aggregate(root: Path) -> dict:
    neg = load_run(str(root / "run_negative_scored.txt"))
    agg: dict = {}
    for k, v in neg.items():
        parent = k.rsplit("_neg", 1)[0]
        for doc, sc in v.items():
            agg.setdefault(parent, {})
            agg[parent][doc] = max(agg[parent].get(doc, -1e9), sc)
    return agg


# ── trec_eval (pipeline-identical) ─────────────────────────────────────────────

def default_eval_python() -> str:
    cand = Path(sys.executable).resolve().parents[1] / "envs" / "pyserini" / "bin" / "python"
    return str(cand) if cand.exists() else sys.executable


def trec_env(eval_python: str) -> dict:
    env = os.environ.copy()
    jvm = Path(eval_python).resolve().parents[1] / "lib" / "jvm"
    if jvm.is_dir():
        env["JAVA_HOME"] = str(jvm)
        env["PATH"] = str(jvm / "bin") + os.pathsep + env.get("PATH", "")
    return env


def trec_eval(eval_python, qrels, run_path, measure, metric_key, rel_level) -> float:
    cmd = [eval_python, "-m", "pyserini.eval.trec_eval", "-c", "-q"]
    if rel_level > 1 and ("map" in measure.lower() or "recall" in measure.lower()):
        cmd += ["-l", str(rel_level)]
    cmd += ["-m", measure, qrels, run_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=trec_env(eval_python))
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "").strip())
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == metric_key and parts[1] == "all":
            return float(parts[-1])
    raise RuntimeError(f"metric {metric_key} not found")


def write_run(ranking: dict, path: str, tag="rescore") -> None:
    with open(path, "w") as f:
        for qid, docs in ranking.items():
            for rank, doc in enumerate(docs, start=1):
                f.write(f"{qid} Q0 {doc} {rank} {1.0 / rank:.6f} {tag}\n")


def score_ranking(ranking, tmp, ev, qrels, meas, metric, rel) -> float:
    write_run(ranking, tmp)
    return trec_eval(ev, qrels, tmp, meas, metric, rel)


# ── fast in-process nDCG (for λ sweep only) ────────────────────────────────────

def ndcg_at_k(ranked_docs, rel_map, k=10) -> float:
    dcg = 0.0
    for i, d in enumerate(ranked_docs[:k]):
        g = rel_map.get(d, 0)
        if g > 0:
            dcg += (2 ** g - 1) / math.log2(i + 2)
    ideal = sorted(rel_map.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal) if g > 0)
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg(ranking, qrels_map, k=10) -> float:
    vals = [ndcg_at_k(docs, qrels_map.get(qid, {}), k)
            for qid, docs in ranking.items() if qrels_map.get(qid)]
    return float(np.mean(vals)) if vals else 0.0


# ── per-query data ─────────────────────────────────────────────────────────────

class Query:
    __slots__ = ("docs", "o", "p", "n")

    def __init__(self, docs, o, p, n):
        self.docs = docs
        self.o = o
        self.p = p
        self.n = n


def build_queries(root: Path):
    orig = load_run(str(root / "run_original_scored.txt"))
    pos = load_run(str(root / "run_positive_scored.txt"))
    nag = neg_aggregate(root)
    out = {}
    for qid in orig:
        docs = list(set(orig[qid]) | set(pos.get(qid, {})))
        o = np.array([orig[qid].get(d, 0.0) for d in docs])
        p = np.array([pos.get(qid, {}).get(d, 0.0) for d in docs])
        n = np.array([nag.get(qid, {}).get(d, 0.0) for d in docs])
        out[qid] = Query(docs, o, p, n)
    return out


def rank_by(q: Query, score: np.ndarray, k=1000):
    order = np.argsort(-score)[:k]
    return [q.docs[i] for i in order]


# ── scoring rules ──────────────────────────────────────────────────────────────

def score_relative(q, lam):
    return q.o + lam * (q.p - np.maximum(0.0, q.n - q.p))


def build_ranking(queries, score_fn, k=1000):
    return {qid: rank_by(q, score_fn(q), k) for qid, q in queries.items()}


def sweep_rule(queries, score_of_lam, lams, qrels_map):
    """Return (best_ranking, best_lam) chosen by fast in-process nDCG@10."""
    best = (-1.0, None, None)
    for lam in lams:
        ranking = build_ranking(queries, lambda q, l=lam: score_of_lam(q, l))
        v = mean_ndcg(ranking, qrels_map)
        if v > best[0]:
            best = (v, lam, ranking)
    return best[2], best[1]


def oracle_reorder(queries, base_score, key_fn, band, k=1000):
    out = {}
    for qid, q in queries.items():
        order = list(np.argsort(-base_score(q)))
        head = order[:band]
        kv = key_fn(qid, q, head)
        head_sorted = [head[j] for j in np.argsort(-np.asarray(kv))]
        new = head_sorted + order[band:k]
        out[qid] = [q.docs[i] for i in new]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dirs", type=Path, nargs="+")
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--rel-level", type=int, default=1)
    ap.add_argument("--metric", default="ndcg_cut_10")
    ap.add_argument("--measure", default="ndcg_cut.10")
    ap.add_argument("--band", type=int, default=30)
    ap.add_argument("--lam-max", type=float, default=3.0)
    ap.add_argument("--lam-step", type=float, default=0.05)
    ap.add_argument("--eval-python", default=None)
    args = ap.parse_args()

    ev = args.eval_python or default_eval_python()
    from pyserini.search import get_qrels

    qrels_map = get_qrels(args.qrels)
    qrels_map = {str(k): {str(d): int(x) for d, x in v.items()} for k, v in qrels_map.items()}

    lams = [round(x, 3) for x in np.arange(0.0, args.lam_max + 1e-9, args.lam_step)]
    fd, tmp = tempfile.mkstemp(prefix="rescore_", suffix=".txt"); os.close(fd)
    m, meas, rel = args.metric, args.measure, args.rel_level

    def rel_of(qid, q, head):
        rm = qrels_map.get(qid, {})
        return [rm.get(q.docs[i], 0) for i in head]

    def T(ranking):
        return score_ranking(ranking, tmp, ev, args.qrels, meas, m, rel)

    for exp in args.exp_dirs:
        queries = build_queries(exp / "runs")

        orig_v = T(build_ranking(queries, lambda q: q.o))
        pos_v = T(build_ranking(queries, lambda q: q.p))

        rel_rank, rel_lam = sweep_rule(queries, score_relative, lams, qrels_map)
        rel_v = T(rel_rank)

        base = lambda q: score_relative(q, rel_lam)
        orc_pos = T(oracle_reorder(queries, base, lambda qid, q, h: q.p[h], args.band))
        orc_rel = T(oracle_reorder(queries, base, rel_of, args.band))

        print(f"\n=== {exp.name}")
        print(f"    ({m} via trec_eval, {len(queries)} queries, band={args.band})")
        print(f"  original-only               : {orig_v:.4f}")
        print(f"  positive-only               : {pos_v:.4f}")
        print(f"  relative  (current pipeline) : {rel_v:.4f}   (lam={rel_lam})")
        print(f"  [ub] reorder top{args.band} by POS   : {orc_pos:.4f}   (intent ceiling)")
        print(f"  [ub] reorder top{args.band} by REL   : {orc_rel:.4f}   (relevance ceiling)")
        sys.stdout.flush()

    os.remove(tmp)


if __name__ == "__main__":
    main()
