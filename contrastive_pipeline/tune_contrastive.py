"""Tune the contrastive re-ranking weights (alpha, beta) with Syne Tune.

The contrastive re-ranker combines three precomputed retrieval runs of an
experiment via::

    score = orig_score - alpha * penalty(doc) + beta * pos_score(doc)

so searching over (alpha, beta) needs NO re-retrieval and NO LLM calls — each
trial just reloads ``runs/run_{original,positive,negative}.txt``, reranks, and
scores the result with ``trec_eval``. This module wraps that inner loop in a
Syne Tune ``Tuner`` (Bayesian optimization by default) to find the (alpha, beta)
that maximize a chosen metric.

python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense

python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense \\
    --metric map --num-trials 80 --scheduler tpe \\
    --alpha-max 0.5 --beta-max 1.0

The best (alpha, beta) — and a materialized ``run_contrastive_best.txt`` — are
written to ``<experiment_dir>/tune_alpha_beta/``. Reproduce the winning run with
``main.py --contrastive-alpha <a> --contrastive-beta <b>``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .utils import parse_trec_eval_output
except ImportError:
    from utils import parse_trec_eval_output

log = logging.getLogger("tune_contrastive")

_DEFAULT_EVAL_METRICS = ["map", "ndcg_cut.10", "recall.1000"]

# This file doubles as the Syne Tune trial entry point.
_TRIAL_ENTRY_POINT = os.path.abspath(__file__)

# Recovers the parent qid from a "{qid}_neg{i}" negative sub-query id via exact
# suffix match (mirrors retrieval._NEG_QID_RE / analysis._NEG_QID_RE).
_NEG_QID_RE = re.compile(r"^(.+)_neg\d+$")


# ── Rerank + eval core (used by both trial and orchestrator) ─────────────────

def _load_scores(path: str) -> Dict[str, Dict[str, float]]:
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


def _max_neg_by_parent(neg_scores: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Collapse {qid}_neg{i} sub-queries into {parent_qid: {docid: max_neg_score}}."""
    out: Dict[str, Dict[str, float]] = defaultdict(dict)
    for neg_qid, docmap in neg_scores.items():
        m = _NEG_QID_RE.match(neg_qid)
        if m is None:
            continue
        parent = m.group(1)
        pm = out[parent]
        for docid, score in docmap.items():
            if docid not in pm or score > pm[docid]:
                pm[docid] = score
    return dict(out)


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid (mirrors retrieval._sigmoid)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _gate_negative(neg: float, pos: float, margin_gated: bool, soft_gate_tau: Optional[float]) -> float:
    """Gate the negative penalty (mirrors retrieval.gate_negative).

    Soft gate (``soft_gate_tau`` set) scales the penalty by σ((neg-pos)/tau) and
    takes precedence over the hard ``margin_gated`` step gate.
    """
    if soft_gate_tau is not None:
        return neg * _sigmoid((neg - pos) / soft_gate_tau)
    if margin_gated and neg <= pos:
        return 0.0
    return neg


def _rerank(
    orig: Dict[str, Dict[str, float]],
    pos: Dict[str, Dict[str, float]],
    neg_by_parent: Dict[str, Dict[str, float]],
    qids: List[str],
    alpha: float,
    beta: float,
    k: int,
    margin_gated: bool,
    soft_gate_tau: Optional[float] = None,
) -> Dict[str, List[Tuple[str, float]]]:
    """score = orig - alpha * penalty + beta * pos  (see retrieval.contrastive_rerank)."""
    reranked: Dict[str, List[Tuple[str, float]]] = {}
    for qid in qids:
        orig_scores = orig.get(qid, {})
        pos_scores = pos.get(qid, {})
        neg_scores = neg_by_parent.get(qid, {})

        # Rerank the original candidate set only (matches
        # retrieval.contrastive_rerank): positive-only docs are excluded so the
        # reranked list stays a permutation of the original top-k.
        scored: List[Tuple[str, float]] = []
        for docid, orig_s in orig_scores.items():
            pos_s = pos_scores.get(docid, 0.0)
            neg_s = neg_scores.get(docid, 0.0)
            neg_s = _gate_negative(neg_s, pos_s, margin_gated, soft_gate_tau)
            score = orig_s - alpha * neg_s + beta * pos_s
            scored.append((docid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        reranked[qid] = scored[:k]
    return reranked


def _write_run(reranked: Dict[str, List[Tuple[str, float]]], qids: List[str], path: str) -> None:
    with open(path, "w") as f:
        for qid in qids:
            for rank, (docid, score) in enumerate(reranked.get(qid, []), start=1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} ContrastiveQR-tune\n")


def _trec_env(eval_python: str) -> Dict[str, str]:
    """Build subprocess env with JAVA_HOME for pyserini trec_eval."""
    env = os.environ.copy()
    jvm = Path(eval_python).resolve().parents[1] / "lib" / "jvm"
    if jvm.is_dir():
        env["JAVA_HOME"] = str(jvm)
        env["PATH"] = str(jvm / "bin") + os.pathsep + env.get("PATH", "")
    return env


def _trec_eval(
    eval_python: str,
    qrels_name: str,
    run_path: str,
    measure: str,
    metric_key: str,
    rel_level: int,
) -> float:
    """Run trec_eval via the pyserini-env Python; return the aggregate metric value."""
    cmd = [eval_python, "-m", "pyserini.eval.trec_eval", "-c", "-q"]
    if rel_level > 1 and ("map" in measure.lower() or "recall" in measure.lower()):
        cmd.extend(["-l", str(rel_level)])
    cmd.extend(["-m", measure, qrels_name, run_path])

    proc = subprocess.run(cmd, capture_output=True, text=True, env=_trec_env(eval_python))
    if proc.returncode != 0:
        raise RuntimeError(
            f"trec_eval failed (exit {proc.returncode}):\n"
            f"{(proc.stderr or proc.stdout or '').strip()}"
        )
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == metric_key and parts[1] == "all":
            return float(parts[-1])
    raise RuntimeError(
        f"Metric '{metric_key}' not found in trec_eval output for measure "
        f"'{measure}'. Output head:\n{proc.stdout[:500]}"
    )


def _score_config(
    runs: Dict[str, Path],
    alpha: float,
    beta: float,
    *,
    k: int,
    margin_gated: bool,
    soft_gate_tau: Optional[float] = None,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
    out_run: Path,
) -> tuple:
    """Rerank with (alpha, beta), write the run to ``out_run``, return (value, path)."""
    orig = _load_scores(str(runs["original"]))
    pos = _load_scores(str(runs["positive"]))
    neg = _max_neg_by_parent(_load_scores(str(runs["negative"])))
    qids = list(orig.keys()) or list(pos.keys())
    reranked = _rerank(orig, pos, neg, qids, alpha, beta, k, margin_gated, soft_gate_tau)
    _write_run(reranked, qids, str(out_run))
    value = _trec_eval(eval_python, qrels_name, str(out_run), measure, metric, rel_level)
    return value, out_run


def _score_run_file(
    run_path: Path,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
) -> tuple:
    value = _trec_eval(eval_python, qrels_name, str(run_path), measure, metric, rel_level)
    return value, run_path


def _eval_metrics_for_summary(summary: Dict[str, Any]) -> List[str]:
    return list(summary.get("eval_metrics") or _DEFAULT_EVAL_METRICS)


def _eval_run_file(
    eval_python: str,
    qrels_name: str,
    run_path: Path,
    eval_metrics: List[str],
    rel_level: int,
) -> Dict[str, float]:
    """Score a run on every pipeline eval metric."""
    env = _trec_env(eval_python)
    all_metrics: Dict[str, float] = {}
    for measure in eval_metrics:
        cmd = [eval_python, "-m", "pyserini.eval.trec_eval", "-c", "-q"]
        if rel_level > 1 and ("map" in measure.lower() or "recall" in measure.lower()):
            cmd.extend(["-l", str(rel_level)])
        cmd.extend(["-m", measure, qrels_name, str(run_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"trec_eval failed for measure '{measure}' (exit {proc.returncode}):\n"
                f"{(proc.stderr or proc.stdout or '').strip()}"
            )
        all_metrics.update(parse_trec_eval_output(proc.stdout))
    return all_metrics


def _report_best_run_metrics(
    best_run_path: Path,
    original_run_path: Path,
    s: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    """Evaluate the best run on all pipeline metrics (reporting only; objective unchanged)."""
    eval_metrics = _eval_metrics_for_summary(s["summary"])
    best_metrics = _eval_run_file(
        s["eval_python"], s["qrels_name"], best_run_path, eval_metrics, s["rel_level"]
    )
    original_metrics = _eval_run_file(
        s["eval_python"], s["qrels_name"], original_run_path, eval_metrics, s["rel_level"]
    )

    log.info("Best-run metrics (%s):", best_run_path.name)
    for key, value in sorted(best_metrics.items()):
        orig_v = original_metrics.get(key)
        delta = f"  (original={orig_v:.4f}, {value - orig_v:+.4f})" if orig_v is not None else ""
        log.info("  %-20s: %.4f%s", key, value, delta)

    return {"best_metrics": best_metrics, "original_metrics": original_metrics}


def _load_all_runs(runs: Dict[str, Path]):
    """Load original/positive/negative runs once (reused across many configs)."""
    orig = _load_scores(str(runs["original"]))
    pos = _load_scores(str(runs["positive"]))
    neg = _max_neg_by_parent(_load_scores(str(runs["negative"])))
    qids = list(orig.keys()) or list(pos.keys())
    return orig, pos, neg, qids


def _score_loaded(
    loaded,
    alpha: float,
    beta: float,
    *,
    k: int,
    margin_gated: bool,
    soft_gate_tau: Optional[float] = None,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
    tmp_run: Path,
) -> float:
    """Rerank preloaded runs with (alpha, beta) into ``tmp_run`` and score it.

    ``tmp_run`` is reused (overwritten) across calls so a large grid does not
    spawn thousands of temp files.
    """
    orig, pos, neg, qids = loaded
    reranked = _rerank(orig, pos, neg, qids, alpha, beta, k, margin_gated, soft_gate_tau)
    _write_run(reranked, qids, str(tmp_run))
    return _trec_eval(eval_python, qrels_name, str(tmp_run), measure, metric, rel_level)


# ── Trial mode (launched per-trial by Syne Tune's LocalBackend) ──────────────

def _build_trial_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Hyperparameters (sampled by the scheduler).
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--beta", type=float, required=True)
    # Fixed constants forwarded from the tuner's config space. Syne Tune emits
    # them as ``--{config_key} {value}`` (keys verbatim), so option names use
    # underscores to match the config-space keys exactly.
    p.add_argument("--run_original", required=True)
    p.add_argument("--run_positive", required=True)
    p.add_argument("--run_negative", required=True)
    p.add_argument("--qrels_name", required=True)
    p.add_argument("--metric", required=True, help="trec_eval metric key, e.g. ndcg_cut_10")
    p.add_argument("--measure", required=True, help="trec_eval -m measure spec, e.g. ndcg_cut.10")
    p.add_argument("--rel_level", type=int, default=1)
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--margin_gated", type=int, default=1)
    # Syne Tune forwards a value for every config key as ``--key value``, so a
    # non-positive sentinel (<= 0) encodes "no soft gate" (fall back to
    # margin_gated); any positive value is the soft-gate tau.
    p.add_argument("--soft_gate_tau", type=float, default=-1.0)
    p.add_argument("--eval_python", required=True)
    return p


def _run_trial() -> None:
    from syne_tune import Reporter

    # Syne Tune injects extra args (e.g. --st_checkpoint_dir); ignore unknowns.
    args, _ = _build_trial_parser().parse_known_args()

    orig = _load_scores(args.run_original)
    pos = _load_scores(args.run_positive)
    neg_by_parent = _max_neg_by_parent(_load_scores(args.run_negative))

    # Rerank over the original run's queries (candidate pool = orig ∪ positive).
    qids = list(orig.keys()) or list(pos.keys())

    soft_gate_tau = float(args.soft_gate_tau) if args.soft_gate_tau > 0 else None
    reranked = _rerank(
        orig, pos, neg_by_parent, qids,
        alpha=args.alpha, beta=args.beta, k=args.k,
        margin_gated=bool(args.margin_gated), soft_gate_tau=soft_gate_tau,
    )

    # Unique temp run file so parallel trials (n_workers > 1) never collide.
    fd, run_path = tempfile.mkstemp(prefix="run_contrastive_trial_", suffix=".txt")
    os.close(fd)
    try:
        _write_run(reranked, qids, run_path)
        value = _trec_eval(
            eval_python=args.eval_python,
            qrels_name=args.qrels_name,
            run_path=run_path,
            measure=args.measure,
            metric_key=args.metric,
            rel_level=args.rel_level,
        )
    finally:
        try:
            os.remove(run_path)
        except OSError:
            pass

    Reporter()(**{args.metric: value})


# ── Metric helpers ──────────────────────────────────────────────────────────

def metric_to_measure(metric: str) -> str:
    """Convert a trec_eval metric key to a ``-m`` measure spec.

    ``ndcg_cut_10`` -> ``ndcg_cut.10``, ``recall_1000`` -> ``recall.1000``,
    ``P_10`` -> ``P.10``, ``map`` -> ``map``, ``recip_rank`` -> ``recip_rank``.
    """
    m = re.match(r"^(.*)_(\d+)$", metric)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return metric


def _default_eval_python() -> str:
    """Locate a Python that has pyserini (for trec_eval).

    Defaults to ``<conda_root>/envs/pyserini/bin/python`` relative to the current
    interpreter; falls back to ``sys.executable`` (overridable via --eval-python).
    """
    candidate = Path(sys.executable).resolve().parents[1] / "envs" / "pyserini" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


# ── Experiment introspection ─────────────────────────────────────────────────

def _load_summary(experiment_dir: Path) -> Dict[str, Any]:
    summary_path = experiment_dir / "pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    with open(summary_path) as f:
        return json.load(f)


def _require_runs(experiment_dir: Path) -> Dict[str, Path]:
    runs_dir = experiment_dir / "runs"
    paths = {
        "original": runs_dir / "run_original.txt",
        "positive": runs_dir / "run_positive.txt",
        "negative": runs_dir / "run_negative.txt",
    }
    missing = [str(p) for p in paths.values() if not (p.exists() and p.stat().st_size > 0)]
    if missing:
        raise FileNotFoundError(
            "Contrastive alpha/beta tuning needs the original, positive, and "
            "negative run files (dense mode). Missing/empty:\n  " + "\n  ".join(missing)
        )
    return paths


def _resolve_settings(
    experiment_dir: Path,
    metric: str,
    k: Optional[int],
    margin_gated: Optional[bool],
    rel_level: Optional[int],
    qrels_name: Optional[str],
    eval_python: Optional[str],
    soft_gate_tau: Optional[float] = None,
) -> Dict[str, Any]:
    """Shared resolution of runs, qrels, eval settings from the experiment summary."""
    summary = _load_summary(experiment_dir)
    mode = summary.get("reformulation_mode") or summary.get("reformulation", {}).get("mode")
    if mode == "sparse":
        raise ValueError(
            "Experiment is sparse mode: contrastive alpha/beta reranking only "
            "applies to dense experiments (sparse uses a Boolean NOT clause)."
        )
    runs = _require_runs(experiment_dir)
    qrels_name = qrels_name or summary.get("qrels")
    if not qrels_name:
        raise ValueError("Cannot determine qrels; pass --qrels-name.")
    if rel_level is None:
        rel_level = int(summary.get("relevance_level", 1))
    if margin_gated is None:
        margin_gated = bool(summary.get("margin_gated_penalty", True))
    # None on the CLI means "inherit from the experiment summary" (which may also
    # be None -> hard margin gate). A CLI value always overrides.
    if soft_gate_tau is None:
        soft_gate_tau = summary.get("soft_gate_tau")
    soft_gate_tau = float(soft_gate_tau) if soft_gate_tau is not None else None
    if k is None:
        k = 1000
    eval_python = eval_python or _default_eval_python()
    return {
        "summary": summary,
        "runs": runs,
        "qrels_name": str(qrels_name),
        "rel_level": int(rel_level),
        "margin_gated": bool(margin_gated),
        "soft_gate_tau": soft_gate_tau,
        "k": int(k),
        "eval_python": str(eval_python),
        "measure": metric_to_measure(metric),
    }


def _gate_desc(s: Dict[str, Any]) -> str:
    """Human-readable gate description for logs (soft gate wins over margin)."""
    if s.get("soft_gate_tau") is not None:
        return f"soft(tau={s['soft_gate_tau']:g})"
    return "margin" if s["margin_gated"] else "none"


def _reproduce_gate_flags(s: Dict[str, Any]) -> str:
    """The main.py flags that reproduce this run's gating choice."""
    if s.get("soft_gate_tau") is not None:
        return f" --soft-gate-tau {s['soft_gate_tau']:g}"
    return "" if s["margin_gated"] else " --no-margin-gated-penalty"


def _grid_values(vmin: float, vmax: float, step: float) -> List[float]:
    """Inclusive grid ``[vmin, vmin+step, ..., vmax]`` with float-safe rounding."""
    if step <= 0:
        raise ValueError(f"grid step must be > 0 (got {step})")
    n = int(round((vmax - vmin) / step))
    ndigits = max(0, -int(round(__import__("math").log10(step)))) + 2
    return [round(vmin + i * step, ndigits) for i in range(n + 1)]


# ── Grid search (full alpha x beta) ──────────────────────────────────────────

def run_grid(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
    beta_min: float = 0.0,
    beta_max: float = 1.0,
    grid_step: float = 0.02,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    soft_gate_tau: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    device: Optional[str] = None,
    output_subdir: str = "tune_alpha_beta",
) -> Dict[str, Any]:
    """Exhaustively evaluate every (alpha, beta) on the grid; write a heatmap."""
    import time

    experiment_dir = Path(experiment_dir).resolve()
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    s = _resolve_settings(experiment_dir, metric, k, margin_gated, rel_level, qrels_name,
                          eval_python, soft_gate_tau)

    alphas = _grid_values(alpha_min, alpha_max, grid_step)
    betas = _grid_values(beta_min, beta_max, grid_step)
    total = len(alphas) * len(betas)

    log.info("Contrastive alpha/beta GRID search")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  metric     : %s (measure %s, maximize)", metric, s["measure"])
    log.info("  alpha grid : %d values in [%.3g, %.3g] step %.3g", len(alphas), alpha_min, alpha_max, grid_step)
    log.info("  beta grid  : %d values in [%.3g, %.3g] step %.3g", len(betas), beta_min, beta_max, grid_step)
    log.info("  total evals: %d   gate: %s   k: %d", total, _gate_desc(s), s["k"])

    loaded = _load_all_runs(s["runs"])
    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_run = output_dir / ".grid_tmp_run.txt"

    import numpy as np

    # matrix[row=beta index, col=alpha index]
    matrix = np.full((len(betas), len(alphas)), np.nan, dtype=float)
    rows: List[Dict[str, float]] = []
    best = {"alpha": None, "beta": None, "value": float("-inf")}

    t0 = time.time()
    done = 0
    for bi, b in enumerate(betas):
        for ai, a in enumerate(alphas):
            v = _score_loaded(
                loaded, a, b, k=s["k"], margin_gated=s["margin_gated"],
                soft_gate_tau=s["soft_gate_tau"],
                eval_python=s["eval_python"], qrels_name=s["qrels_name"],
                measure=s["measure"], metric=metric, rel_level=s["rel_level"],
                tmp_run=tmp_run,
            )
            matrix[bi, ai] = v
            rows.append({"alpha": a, "beta": b, metric: v})
            if v > best["value"]:
                best = {"alpha": a, "beta": b, "value": v}
            done += 1
            if done % 100 == 0 or done == total:
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                log.info("  grid %d/%d  (%.0fs elapsed, ~%.0fs left)  best %s=%.4f @ a=%.3g b=%.3g",
                         done, total, elapsed, eta, metric, best["value"], best["alpha"], best["beta"])

    tmp_run.unlink(missing_ok=True)

    # Persist raw grid: long CSV + a matrix CSV for external tools.
    csv_path = output_dir / f"grid_{metric}.csv"
    with open(csv_path, "w") as f:
        f.write(f"alpha,beta,{metric}\n")
        for r in rows:
            f.write(f"{r['alpha']},{r['beta']},{r[metric]:.6f}\n")

    original_value, _ = _score_run_file(
        s["runs"]["original"], s["eval_python"], s["qrels_name"], s["measure"], metric, s["rel_level"]
    )

    # Materialize the best run.
    best_value, best_run_path = _score_config(
        s["runs"], best["alpha"], best["beta"], k=s["k"], margin_gated=s["margin_gated"],
        soft_gate_tau=s["soft_gate_tau"],
        eval_python=s["eval_python"], qrels_name=s["qrels_name"], measure=s["measure"],
        metric=metric, rel_level=s["rel_level"], out_run=output_dir / "run_contrastive_best.txt",
    )

    metrics_report = _report_best_run_metrics(best_run_path, s["runs"]["original"], s)

    heatmap_path = output_dir / f"grid_heatmap_{metric}.png"
    _plot_heatmap(matrix, alphas, betas, metric, experiment_dir.name,
                  best["alpha"], best["beta"], original_value, heatmap_path)

    result = {
        "search": "grid",
        "experiment": experiment_dir.name,
        "metric": metric,
        "measure": s["measure"],
        "alpha_range": [alpha_min, alpha_max],
        "beta_range": [beta_min, beta_max],
        "grid_step": grid_step,
        "num_evals": total,
        "margin_gated": s["margin_gated"],
        "soft_gate_tau": s["soft_gate_tau"],
        "rel_level": s["rel_level"],
        "k": s["k"],
        "qrels": s["qrels_name"],
        "best": {
            "alpha": best["alpha"],
            "beta": best["beta"],
            metric: best_value,
            "metrics": metrics_report["best_metrics"],
        },
        "baseline": {
            f"original_{metric}": original_value,
            "original_metrics": metrics_report["original_metrics"],
        },
        "best_run_file": str(best_run_path),
        "csv": str(csv_path),
        "heatmap": str(heatmap_path),
    }
    with open(output_dir / f"grid_summary_{metric}.json", "w") as f:
        json.dump(result, f, indent=2)

    log.info("Grid best: alpha=%.3g beta=%.3g  %s=%.4f  (original=%.4f, +%.4f)",
             best["alpha"], best["beta"], metric, best_value, original_value, best_value - original_value)
    log.info("Heatmap: %s", heatmap_path)
    log.info("Reproduce: main.py ... --contrastive-alpha %.4f --contrastive-beta %.4f%s",
             best["alpha"], best["beta"], _reproduce_gate_flags(s))
    return result


# ── 1-D sweeps (vary one weight, hold the other fixed) ───────────────────────

def run_sweeps(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
    beta_min: float = 0.0,
    beta_max: float = 1.0,
    grid_step: float = 0.02,
    fixed_alpha: float = 0.0,
    fixed_beta: float = 0.0,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    soft_gate_tau: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    device: Optional[str] = None,
    output_subdir: str = "tune_alpha_beta",
) -> Dict[str, Any]:
    """Sweep alpha (beta=fixed_beta) and beta (alpha=fixed_alpha); write line plots."""
    experiment_dir = Path(experiment_dir).resolve()
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    s = _resolve_settings(experiment_dir, metric, k, margin_gated, rel_level, qrels_name,
                          eval_python, soft_gate_tau)

    alphas = _grid_values(alpha_min, alpha_max, grid_step)
    betas = _grid_values(beta_min, beta_max, grid_step)

    log.info("Contrastive alpha/beta 1-D SWEEPS")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  metric     : %s (measure %s, maximize)", metric, s["measure"])
    log.info("  alpha sweep: %d values, beta fixed at %.3g", len(alphas), fixed_beta)
    log.info("  beta sweep : %d values, alpha fixed at %.3g", len(betas), fixed_alpha)

    loaded = _load_all_runs(s["runs"])
    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_run = output_dir / ".sweep_tmp_run.txt"

    def _sweep(values, fixed_val, vary="alpha"):
        curve = []
        for v in values:
            a, b = (v, fixed_val) if vary == "alpha" else (fixed_val, v)
            score = _score_loaded(
                loaded, a, b, k=s["k"], margin_gated=s["margin_gated"],
                soft_gate_tau=s["soft_gate_tau"],
                eval_python=s["eval_python"], qrels_name=s["qrels_name"],
                measure=s["measure"], metric=metric, rel_level=s["rel_level"], tmp_run=tmp_run,
            )
            curve.append((v, score))
        return curve

    alpha_curve = _sweep(alphas, fixed_beta, vary="alpha")
    beta_curve = _sweep(betas, fixed_alpha, vary="beta")
    tmp_run.unlink(missing_ok=True)

    original_value, _ = _score_run_file(
        s["runs"]["original"], s["eval_python"], s["qrels_name"], s["measure"], metric, s["rel_level"]
    )

    csv_path = output_dir / f"sweeps_{metric}.csv"
    with open(csv_path, "w") as f:
        f.write(f"sweep,varied_value,fixed_value,{metric}\n")
        for v, sc in alpha_curve:
            f.write(f"alpha,{v},{fixed_beta},{sc:.6f}\n")
        for v, sc in beta_curve:
            f.write(f"beta,{v},{fixed_alpha},{sc:.6f}\n")

    alpha_plot = output_dir / f"sweep_alpha_{metric}.png"
    beta_plot = output_dir / f"sweep_beta_{metric}.png"
    _plot_sweep(alpha_curve, "alpha", fixed_beta, "beta", metric,
                experiment_dir.name, original_value, alpha_plot)
    _plot_sweep(beta_curve, "beta", fixed_alpha, "alpha", metric,
                experiment_dir.name, original_value, beta_plot)

    best_a = max(alpha_curve, key=lambda x: x[1])
    best_b = max(beta_curve, key=lambda x: x[1])
    result = {
        "search": "sweeps",
        "experiment": experiment_dir.name,
        "metric": metric,
        "fixed_alpha": fixed_alpha,
        "fixed_beta": fixed_beta,
        "grid_step": grid_step,
        "baseline": {f"original_{metric}": original_value},
        "best_alpha_sweep": {"alpha": best_a[0], "beta": fixed_beta, metric: best_a[1]},
        "best_beta_sweep": {"alpha": fixed_alpha, "beta": best_b[0], metric: best_b[1]},
        "csv": str(csv_path),
        "alpha_plot": str(alpha_plot),
        "beta_plot": str(beta_plot),
    }
    with open(output_dir / f"sweeps_summary_{metric}.json", "w") as f:
        json.dump(result, f, indent=2)

    log.info("Alpha sweep best: alpha=%.3g (beta=%.3g)  %s=%.4f", best_a[0], fixed_beta, metric, best_a[1])
    log.info("Beta sweep best : beta=%.3g (alpha=%.3g)  %s=%.4f", best_b[0], fixed_alpha, metric, best_b[1])
    log.info("Plots: %s , %s", alpha_plot, beta_plot)
    return result


# ── Plotting ─────────────────────────────────────────────────────────────────

def _plot_heatmap(matrix, alphas, betas, metric, experiment, best_a, best_b, original, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(
        matrix, origin="lower", aspect="auto", cmap="viridis",
        extent=[min(alphas), max(alphas), min(betas), max(betas)],
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric)

    # Mark the best cell.
    ax.scatter([best_a], [best_b], marker="*", s=260, color="red",
               edgecolor="white", linewidth=0.8, zorder=5,
               label=f"best a={best_a:.3g}, b={best_b:.3g}")
    best_v = float(np.nanmax(matrix))
    ax.set_xlabel("alpha (negative-penalty weight)")
    ax.set_ylabel("beta (positive-boost weight)")
    ax.set_title(f"{experiment}: {metric} over alpha x beta\n"
                 f"best={best_v:.4f}  (original={original:.4f})")
    ax.legend(loc="upper right", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sweep(curve, vary_name, fixed_val, fixed_name, metric,
                experiment, original, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [x for x, _ in curve]
    ys = [y for _, y in curve]
    best_x, best_y = max(curve, key=lambda t: t[1])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, marker="o", ms=3, lw=1.4, color="#1f77b4", label=metric)
    ax.axhline(original, color="gray", ls="--", lw=1, label=f"original={original:.4f}")
    ax.scatter([best_x], [best_y], marker="*", s=220, color="red", zorder=5,
               label=f"best {vary_name}={best_x:.3g} -> {best_y:.4f}")
    ax.set_xlabel(f"{vary_name}  ({fixed_name} fixed at {fixed_val:.3g})")
    ax.set_ylabel(metric)
    ax.set_title(f"{experiment}: {metric} vs {vary_name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ── Tuning ────────────────────────────────────────────────────────────────────

def run_tuning(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    num_trials: int = 50,
    scheduler: str = "bore",
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
    beta_min: float = 0.0,
    beta_max: float = 1.0,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    soft_gate_tau: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    n_workers: int = 1,
    random_seed: int = 42,
    max_wallclock: Optional[int] = None,
    output_subdir: str = "tune_alpha_beta",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    from syne_tune import StoppingCriterion, Tuner
    from syne_tune.backend import LocalBackend
    from syne_tune.config_space import uniform
    from syne_tune.optimizer.baselines import BORE, TPE, RandomSearch

    experiment_dir = Path(experiment_dir).resolve()
    summary = _load_summary(experiment_dir)

    mode = summary.get("reformulation_mode") or summary.get("reformulation", {}).get("mode")
    if mode == "sparse":
        raise ValueError(
            "Experiment is sparse mode: contrastive alpha/beta reranking only "
            "applies to dense experiments (sparse uses a Boolean NOT clause)."
        )

    runs = _require_runs(experiment_dir)

    qrels_name = qrels_name or summary.get("qrels")
    if not qrels_name:
        raise ValueError("Cannot determine qrels; pass --qrels-name.")
    if rel_level is None:
        rel_level = int(summary.get("relevance_level", 1))
    if margin_gated is None:
        margin_gated = bool(summary.get("margin_gated_penalty", True))
    if soft_gate_tau is None:
        soft_gate_tau = summary.get("soft_gate_tau")
    soft_gate_tau = float(soft_gate_tau) if soft_gate_tau is not None else None
    if k is None:
        k = 1000
    eval_python = eval_python or _default_eval_python()
    measure = metric_to_measure(metric)

    # Pin the visible device for trials (inherited by the LocalBackend
    # subprocesses). Trials are CPU-only, but this stops any downstream CUDA
    # probing from spilling onto other GPUs.
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device

    log.info("Contrastive alpha/beta tuning")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  metric     : %s (measure %s, maximize)", metric, measure)
    log.info("  scheduler  : %s   trials: %d   workers: %d", scheduler, num_trials, n_workers)
    log.info("  alpha range: [%.3g, %.3g]   beta range: [%.3g, %.3g]",
             alpha_min, alpha_max, beta_min, beta_max)
    gate_str = f"soft(tau={soft_gate_tau:g})" if soft_gate_tau is not None else (
        "margin" if margin_gated else "none")
    log.info("  qrels      : %s   rel_level: %d   gate: %s   k: %d",
             qrels_name, rel_level, gate_str, k)
    log.info("  eval python: %s", eval_python)
    log.info("  gpu rotation: disabled   device: %s",
             device if device is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "inherit"))

    config_space: Dict[str, Any] = {
        # Tuned hyperparameters.
        "alpha": uniform(alpha_min, alpha_max),
        "beta": uniform(beta_min, beta_max),
        # Fixed constants forwarded to each trial (Syne Tune emits them as
        # ``--{key} {value}``; keep them space-free).
        "run_original": str(runs["original"]),
        "run_positive": str(runs["positive"]),
        "run_negative": str(runs["negative"]),
        "qrels_name": str(qrels_name),
        "metric": metric,
        "measure": measure,
        "rel_level": int(rel_level),
        "k": int(k),
        "margin_gated": int(bool(margin_gated)),
        # Syne Tune emits every config key as ``--key value``; a non-positive
        # sentinel (-1) -> no soft gate (trial falls back to margin_gated),
        # else the positive tau float.
        "soft_gate_tau": (-1.0 if soft_gate_tau is None else float(soft_gate_tau)),
        "eval_python": str(eval_python),
    }

    sched = scheduler.lower()
    if sched == "bore":
        scheduler_obj = BORE(config_space, metric=metric, do_minimize=False, random_seed=random_seed)
    elif sched == "tpe":
        scheduler_obj = TPE(config_space, metric=metric, do_minimize=False, random_seed=random_seed)
    elif sched == "random":
        scheduler_obj = RandomSearch(
            config_space, metrics=[metric], do_minimize=False, random_seed=random_seed
        )
    else:
        raise ValueError(f"Unknown scheduler '{scheduler}' (choose bore, tpe, or random)")

    stop_criterion = StoppingCriterion(
        max_num_trials_completed=num_trials,
        max_wallclock_time=max_wallclock,
    )
    # rotate_gpus defaults to True: LocalBackend then auto-detects every GPU and
    # schedules one trial per GPU, silently overriding n_workers (the "2 samples
    # on 2 GPUs" behaviour). Trials here are CPU-only, so disable GPU rotation
    # and let n_workers alone govern concurrency.
    trial_backend = LocalBackend(entry_point=_TRIAL_ENTRY_POINT, rotate_gpus=False)

    tuner = Tuner(
        trial_backend=trial_backend,
        scheduler=scheduler_obj,
        stop_criterion=stop_criterion,
        n_workers=n_workers,
        tuner_name=f"cqr-tune-{experiment_dir.name}",
        metadata={
            "experiment": experiment_dir.name,
            "metric": metric,
            "scheduler": sched,
        },
    )
    tuner.run()

    best_trial_id, best_config = tuner.best_config(metric=metric)
    best_alpha = float(best_config["alpha"])
    best_beta = float(best_config["beta"])

    # Materialize the winning run and (re)compute its metric authoritatively.
    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_value, best_run_path = _score_config(
        runs, best_alpha, best_beta, k=k, margin_gated=bool(margin_gated),
        soft_gate_tau=soft_gate_tau,
        eval_python=eval_python, qrels_name=qrels_name, measure=measure,
        metric=metric, rel_level=rel_level, out_run=output_dir / "run_contrastive_best.txt",
    )

    s = {
        "summary": summary,
        "runs": runs,
        "eval_python": eval_python,
        "qrels_name": qrels_name,
        "rel_level": rel_level,
    }
    metrics_report = _report_best_run_metrics(best_run_path, runs["original"], s)

    # Baselines for context (original run, and prior contrastive run if present).
    original_value, _ = _score_run_file(
        runs["original"], eval_python, qrels_name, measure, metric, rel_level
    )
    prior_contrastive = experiment_dir / "runs" / "run_contrastive.txt"
    prior_value = None
    if prior_contrastive.exists() and prior_contrastive.stat().st_size > 0:
        prior_value, _ = _score_run_file(
            prior_contrastive, eval_python, qrels_name, measure, metric, rel_level
        )

    leaderboard = _extract_leaderboard(tuner, metric)

    result = {
        "experiment": experiment_dir.name,
        "metric": metric,
        "measure": measure,
        "scheduler": sched,
        "num_trials": num_trials,
        "random_seed": random_seed,
        "alpha_range": [alpha_min, alpha_max],
        "beta_range": [beta_min, beta_max],
        "margin_gated": bool(margin_gated),
        "soft_gate_tau": soft_gate_tau,
        "rel_level": rel_level,
        "k": k,
        "qrels": qrels_name,
        "best": {
            "trial_id": int(best_trial_id),
            "alpha": best_alpha,
            "beta": best_beta,
            f"{metric}": best_value,
            "metrics": metrics_report["best_metrics"],
        },
        "baseline": {
            f"original_{metric}": original_value,
            f"prior_contrastive_{metric}": prior_value,
            "original_metrics": metrics_report["original_metrics"],
        },
        "best_run_file": str(best_run_path),
        "leaderboard": leaderboard,
    }

    _write_reports(output_dir, result)

    log.info("Best: alpha=%.4f beta=%.4f  %s=%.4f (trial %d)",
             best_alpha, best_beta, metric, best_value, best_trial_id)
    log.info("  original %s=%.4f%s", metric, original_value,
             f"  prior_contrastive={prior_value:.4f}" if prior_value is not None else "")
    reproduce_gate = (
        f" --soft-gate-tau {soft_gate_tau:g}" if soft_gate_tau is not None
        else ("" if margin_gated else " --no-margin-gated-penalty")
    )
    log.info("Reproduce: main.py ... --contrastive-alpha %.4f --contrastive-beta %.4f%s",
             best_alpha, best_beta, reproduce_gate)
    log.info("Report: %s", output_dir / "tune_summary.txt")
    return result


def _extract_leaderboard(tuner, metric: str, top_n: int = 15) -> List[Dict[str, Any]]:
    """Best-effort table of all trials sorted by the objective (descending)."""
    try:
        from syne_tune.experiments import load_experiment

        exp = load_experiment(tuner.name)
        df = exp.results
        if df is None or df.empty or metric not in df.columns:
            return []
        # Syne Tune stores tuned hyperparameters as ``config_<name>`` columns.
        colmap = {"trial_id": "trial_id", "config_alpha": "alpha",
                  "config_beta": "beta", metric: metric}
        present = {src: dst for src, dst in colmap.items() if src in df.columns}
        top = df.sort_values(metric, ascending=False).head(top_n)
        board = []
        for _, row in top.iterrows():
            entry = {}
            for src, dst in present.items():
                entry[dst] = int(row[src]) if dst == "trial_id" else float(row[src])
            board.append(entry)
        return board
    except Exception as exc:  # pragma: no cover - leaderboard is informational only
        log.warning("Could not build leaderboard: %s", exc)
        return []


def _write_reports(output_dir: Path, result: Dict[str, Any]) -> None:
    with open(output_dir / "tune_summary.json", "w") as f:
        json.dump(result, f, indent=2)

    metric = result["metric"]
    best = result["best"]
    base = result["baseline"]
    with open(output_dir / "tune_summary.txt", "w") as f:
        f.write("ContrastiveQR alpha/beta Tuning Summary\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Experiment   : {result['experiment']}\n")
        f.write(f"Metric       : {metric} (maximize)\n")
        f.write(f"Scheduler    : {result['scheduler']}   trials: {result['num_trials']}   "
                f"seed: {result['random_seed']}\n")
        f.write(f"alpha range  : {result['alpha_range']}\n")
        f.write(f"beta range   : {result['beta_range']}\n")
        tau = result.get("soft_gate_tau")
        gate_txt = f"soft(tau={tau:g})" if tau is not None else (
            "margin" if result["margin_gated"] else "none")
        f.write(f"gate         : {gate_txt}   rel_level: {result['rel_level']}   "
                f"k: {result['k']}\n")
        f.write(f"qrels        : {result['qrels']}\n\n")

        f.write("Best configuration:\n")
        f.write(f"  alpha        : {best['alpha']:.4f}\n")
        f.write(f"  beta         : {best['beta']:.4f}\n")
        f.write(f"  {metric:<12}: {best[metric]:.4f}  (trial {best['trial_id']})\n")
        all_metrics = best.get("metrics") or {}
        if all_metrics:
            f.write("\nAll metrics (best run):\n")
            orig_metrics = (base.get("original_metrics") or {})
            for key, value in sorted(all_metrics.items()):
                orig_v = orig_metrics.get(key)
                delta = f"  (original={orig_v:.4f}, {value - orig_v:+.4f})" if orig_v is not None else ""
                f.write(f"  {key:<20}: {value:.4f}{delta}\n")
        f.write("\n")

        orig_v = base.get(f"original_{metric}")
        prior_v = base.get(f"prior_contrastive_{metric}")
        f.write("Baselines:\n")
        if orig_v is not None:
            delta = best[metric] - orig_v
            f.write(f"  original {metric:<12}: {orig_v:.4f}  (best - original = {delta:+.4f})\n")
        if prior_v is not None:
            delta = best[metric] - prior_v
            f.write(f"  prior contrastive     : {prior_v:.4f}  (best - prior = {delta:+.4f})\n")
        f.write("\n")

        tau = result.get("soft_gate_tau")
        mg = (
            f" --soft-gate-tau {tau:g}" if tau is not None
            else ("" if result["margin_gated"] else " --no-margin-gated-penalty")
        )
        f.write("Reproduce with main.py:\n")
        f.write(f"  --contrastive-alpha {best['alpha']:.4f} "
                f"--contrastive-beta {best['beta']:.4f}{mg}\n\n")

        board = result.get("leaderboard") or []
        if board:
            f.write(f"Top {len(board)} trials by {metric}:\n")
            f.write(f"  {'trial':>5}  {'alpha':>8}  {'beta':>8}  {metric:>10}\n")
            f.write("  " + "-" * 36 + "\n")
            for row in board:
                f.write(f"  {row.get('trial_id', -1):>5}  {row.get('alpha', 0):>8.4f}  "
                        f"{row.get('beta', 0):>8.4f}  {row.get(metric, 0):>10.4f}\n")

    log.info("Best run file: %s", result["best_run_file"])


# ── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tune contrastive re-ranking alpha/beta for an experiment with Syne Tune",
    )
    p.add_argument("experiment_dir", type=Path, help="Experiment dir with runs/ and pipeline_summary.json")
    p.add_argument("--search", nargs="+", choices=("bayes", "grid", "sweeps"), default=["bayes"],
                   help="One or more searches to run: bayes (Syne Tune), grid (full "
                        "alpha x beta heatmap), sweeps (1-D alpha & beta line plots). "
                        "Example: --search grid sweeps")
    p.add_argument("--metric", default="ndcg_cut_10",
                   help="trec_eval metric to maximize (default: ndcg_cut_10). "
                        "Examples: map, recall_1000, recip_rank, P_10")
    p.add_argument("--num-trials", type=int, default=50, help="Number of trials for bayes search (default: 50)")
    p.add_argument("--scheduler", choices=("bore", "tpe", "random"), default="bore",
                   help="bayes search strategy: bore/tpe = Bayesian optimization, random (default: bore)")
    p.add_argument("--grid-step", type=float, default=0.02,
                   help="Step for grid/sweeps over [min, max], e.g. 0.02 -> 0.0,0.02,...,1.0 (default: 0.02)")
    p.add_argument("--fixed-alpha", type=float, default=0.4,
                   help="alpha value held fixed during the beta sweep (default: 0.4)")
    p.add_argument("--fixed-beta", type=float, default=0.1,
                   help="beta value held fixed during the alpha sweep (default: 0.1)")
    p.add_argument("--alpha-min", type=float, default=0.0)
    p.add_argument("--alpha-max", type=float, default=1.0)
    p.add_argument("--beta-min", type=float, default=0.0)
    p.add_argument("--beta-max", type=float, default=1.0)
    p.add_argument("--k", type=int, default=None, help="Rerank depth (default: 1000)")
    p.add_argument("--margin-gated", action=argparse.BooleanOptionalAction, default=None,
                   help="Override margin-gated penalty (default: from pipeline_summary.json)")
    p.add_argument("--soft-gate-tau", type=float, default=None, metavar="TAU",
                   help="Per-doc SOFT gate: scale the negative penalty by "
                        "sigmoid((neg-pos)/TAU) instead of the hard margin gate "
                        "(takes precedence over --margin-gated). Sweep TAU by "
                        "re-running with different values (default: from "
                        "pipeline_summary.json, else the hard margin gate).")
    p.add_argument("--rel-level", type=int, default=None,
                   help="trec_eval relevance level (default: from summary or 1)")
    p.add_argument("--qrels-name", default=None, help="Pyserini qrels name (default: from summary)")
    p.add_argument("--eval-python", default=None,
                   help="Python with pyserini for trec_eval (default: auto-detect pyserini env)")
    p.add_argument("--n-workers", type=int, default=1, help="Parallel trials (default: 1)")
    p.add_argument("--device", default='0',
                   help="Pin CUDA_VISIBLE_DEVICES for trials, e.g. '0' (default: inherit env). "
                        "GPU rotation is always disabled so n-workers governs concurrency.")
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--max-wallclock", type=int, default=None, help="Max tuning wall-clock seconds")
    p.add_argument("--output-subdir", default="tune_alpha_beta",
                   help="Subdir of experiment_dir for outputs (default: tune_alpha_beta)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main() -> None:
    # Dispatch: Syne Tune launches this file per trial with the forwarded
    # ``--run_original`` constant (never present in the tuner CLI), so its
    # presence selects trial mode.
    if any(a == "--run_original" or a.startswith("--run_original=") for a in sys.argv[1:]):
        _run_trial()
        return

    args = build_parser().parse_args()
    if args.soft_gate_tau is not None and args.soft_gate_tau <= 0:
        raise SystemExit("--soft-gate-tau must be > 0")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    # Preserve requested order while de-duplicating.
    searches = list(dict.fromkeys(args.search))
    for which in searches:
        if which == "bayes":
            run_tuning(
                experiment_dir=args.experiment_dir,
                metric=args.metric,
                num_trials=args.num_trials,
                scheduler=args.scheduler,
                alpha_min=args.alpha_min,
                alpha_max=args.alpha_max,
                beta_min=args.beta_min,
                beta_max=args.beta_max,
                k=args.k,
                margin_gated=args.margin_gated,
                soft_gate_tau=args.soft_gate_tau,
                rel_level=args.rel_level,
                qrels_name=args.qrels_name,
                eval_python=args.eval_python,
                n_workers=args.n_workers,
                random_seed=args.random_seed,
                max_wallclock=args.max_wallclock,
                output_subdir=args.output_subdir,
                device=args.device,
            )
        elif which == "grid":
            run_grid(
                experiment_dir=args.experiment_dir,
                metric=args.metric,
                alpha_min=args.alpha_min,
                alpha_max=args.alpha_max,
                beta_min=args.beta_min,
                beta_max=args.beta_max,
                grid_step=args.grid_step,
                k=args.k,
                margin_gated=args.margin_gated,
                soft_gate_tau=args.soft_gate_tau,
                rel_level=args.rel_level,
                qrels_name=args.qrels_name,
                eval_python=args.eval_python,
                device=args.device,
                output_subdir=args.output_subdir,
            )
        elif which == "sweeps":
            run_sweeps(
                experiment_dir=args.experiment_dir,
                metric=args.metric,
                alpha_min=args.alpha_min,
                alpha_max=args.alpha_max,
                beta_min=args.beta_min,
                beta_max=args.beta_max,
                grid_step=args.grid_step,
                fixed_alpha=args.fixed_alpha,
                fixed_beta=args.fixed_beta,
                k=args.k,
                margin_gated=args.margin_gated,
                soft_gate_tau=args.soft_gate_tau,
                rel_level=args.rel_level,
                qrels_name=args.qrels_name,
                eval_python=args.eval_python,
                device=args.device,
                output_subdir=args.output_subdir,
            )


if __name__ == "__main__":
    main()
