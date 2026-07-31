"""Tune the contrastive re-ranking weight λ with Syne Tune.

The contrastive re-ranker combines three precomputed retrieval runs via::

    score = orig + λ * (pos - penalty(doc))

(equivalent to the old two-weight form with α = β = λ). Searching over λ needs
NO re-retrieval and NO LLM calls — each trial reloads
``runs/run_{original,positive,negative}.txt``, reranks, and scores with
``trec_eval``.

python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense

python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense \\
    --metric map --num-trials 80 --scheduler tpe --lambda-max 2.0

Best λ and ``run_contrastive_best.txt`` land in
``<experiment_dir>/tune_lambda/``. Reproduce with
``main.py --contrastive-lambda <λ>``.
"""

from __future__ import annotations

import argparse
import json
import logging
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


def _neg_maps_by_parent(
    neg_scores: Dict[str, Dict[str, float]],
) -> Dict[str, List[Dict[str, float]]]:
    """Keep each ``{qid}_neg{i}`` map separate: {parent: [map_0, map_1, ...]}."""
    by_parent_idx: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    for neg_qid, docmap in neg_scores.items():
        m = _NEG_QID_RE.match(neg_qid)
        if m is None:
            continue
        parent = m.group(1)
        idx = int(neg_qid.rsplit("_neg", 1)[1])
        by_parent_idx[parent][idx] = docmap
    return {p: [idxs[i] for i in sorted(idxs)] for p, idxs in by_parent_idx.items()}


def _gate_negative(neg: float, pos: float, margin_gated: bool) -> float:
    """Gate the negative penalty (mirrors retrieval.gate_negative)."""
    if margin_gated and neg <= pos:
        return 0.0
    return neg


def _relative_penalty(neg: float, pos: float) -> float:
    """Relative penalty max(0, neg - pos) (mirrors retrieval.relative_penalty)."""
    return max(0.0, neg - pos)


def _rerank(
    orig: Dict[str, Dict[str, float]],
    pos: Dict[str, Dict[str, float]],
    neg_maps_by_parent: Dict[str, List[Dict[str, float]]],
    qids: List[str],
    lam: float,
    k: int,
    margin_gated: bool,
    penalty_mode: str = "max",
    fusion: str = "additive",
    interp_alpha: float = 1.0,
) -> Dict[str, List[Tuple[str, float]]]:
    """Rerank the orig ∪ pos pool (mirrors retrieval.contrastive_rerank).

    ``fusion`` is ``additive`` (score = orig + λ*(pos - penalty)) or
    ``interpolate`` (score = (1-λ)*orig + λ*pos - interp_alpha*penalty).
    ``penalty_mode`` is ``max`` (gated max-neg) or ``relative`` (max(0, neg-pos)).
    """
    mode = (penalty_mode or "max").lower()
    fusion = (fusion or "additive").lower()
    reranked: Dict[str, List[Tuple[str, float]]] = {}
    for qid in qids:
        orig_scores = orig.get(qid, {})
        pos_scores = pos.get(qid, {})
        neg_maps = neg_maps_by_parent.get(qid, [])

        scored: List[Tuple[str, float]] = []
        for docid in set(orig_scores) | set(pos_scores):
            orig_s = orig_scores.get(docid, 0.0)
            pos_s = pos_scores.get(docid, 0.0)
            neg_list = [m.get(docid, 0.0) for m in neg_maps]
            neg_s = max(neg_list) if neg_list else 0.0
            if mode == "relative":
                penalty = _relative_penalty(neg_s, pos_s)
            else:
                penalty = _gate_negative(neg_s, pos_s, margin_gated)
            if fusion == "interpolate":
                score = (1.0 - lam) * orig_s + lam * pos_s - interp_alpha * penalty
            else:
                score = orig_s + lam * (pos_s - penalty)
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
    lam: float,
    *,
    k: int,
    margin_gated: bool,
    penalty_mode: str,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
    out_run: Path,
    fusion: str = "additive",
    interp_alpha: float = 1.0,
) -> tuple:
    """Rerank with λ, write the run to ``out_run``, return (value, path)."""
    orig = _load_scores(str(runs["original"]))
    pos = _load_scores(str(runs["positive"]))
    neg = _neg_maps_by_parent(_load_scores(str(runs["negative"])))
    qids = list(orig.keys()) or list(pos.keys())
    reranked = _rerank(
        orig, pos, neg, qids, lam, k, margin_gated,
        penalty_mode=penalty_mode,
        fusion=fusion, interp_alpha=interp_alpha,
    )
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
    neg = _neg_maps_by_parent(_load_scores(str(runs["negative"])))
    qids = list(orig.keys()) or list(pos.keys())
    return orig, pos, neg, qids


def _score_loaded(
    loaded,
    lam: float,
    *,
    k: int,
    margin_gated: bool,
    penalty_mode: str,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
    tmp_run: Path,
    fusion: str = "additive",
    interp_alpha: float = 1.0,
) -> float:
    """Rerank preloaded runs with λ into ``tmp_run`` and score it.

    ``tmp_run`` is reused (overwritten) across calls so a large sweep does not
    spawn thousands of temp files.
    """
    orig, pos, neg, qids = loaded
    reranked = _rerank(
        orig, pos, neg, qids, lam, k, margin_gated,
        penalty_mode=penalty_mode,
        fusion=fusion, interp_alpha=interp_alpha,
    )
    _write_run(reranked, qids, str(tmp_run))
    return _trec_eval(eval_python, qrels_name, str(tmp_run), measure, metric, rel_level)


# ── Trial mode (launched per-trial by Syne Tune's LocalBackend) ──────────────

def _build_trial_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Hyperparameters (sampled by the scheduler).
    p.add_argument("--lam", type=float, required=True)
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
    p.add_argument("--penalty_mode", default="max")
    p.add_argument("--fusion", default="additive")
    p.add_argument("--interp_alpha", type=float, default=1.0)
    p.add_argument("--eval_python", required=True)
    return p


def _run_trial() -> None:
    from syne_tune import Reporter

    # Syne Tune injects extra args (e.g. --st_checkpoint_dir); ignore unknowns.
    args, _ = _build_trial_parser().parse_known_args()

    orig = _load_scores(args.run_original)
    pos = _load_scores(args.run_positive)
    neg_maps = _neg_maps_by_parent(_load_scores(args.run_negative))

    # Rerank over original qids; per-query pool = orig ∪ positive.
    qids = list(orig.keys()) or list(pos.keys())

    reranked = _rerank(
        orig, pos, neg_maps, qids,
        lam=args.lam, k=args.k,
        margin_gated=bool(args.margin_gated),
        penalty_mode=args.penalty_mode,
        fusion=args.fusion,
        interp_alpha=args.interp_alpha,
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
    """Resolve orig/pos/neg run files; prefer ``*_scored.txt`` when present.

    Full-pool ``--score-all-original`` writes ``run_{original,positive,negative}_scored.txt``
    covering the orig∪pos pool (including filled orig sims for pos-only docs).
    Tuning on those matches the pipeline's rerank features; falling back to the
    retrieval runs is correct for experiments that never scored the full pool.
    """
    runs_dir = experiment_dir / "runs"
    paths: Dict[str, Path] = {}
    for key, base, scored in (
        ("original", "run_original.txt", "run_original_scored.txt"),
        ("positive", "run_positive.txt", "run_positive_scored.txt"),
        ("negative", "run_negative.txt", "run_negative_scored.txt"),
    ):
        scored_p = runs_dir / scored
        base_p = runs_dir / base
        if scored_p.exists() and scored_p.stat().st_size > 0:
            paths[key] = scored_p
            log.info("  using scored run for %s: %s", key, scored_p.name)
        else:
            paths[key] = base_p
    missing = [str(p) for p in paths.values() if not (p.exists() and p.stat().st_size > 0)]
    if missing:
        raise FileNotFoundError(
            "Contrastive λ tuning needs the original, positive, and "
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
    penalty_mode: Optional[str] = None,
    fusion: Optional[str] = None,
    interp_alpha: Optional[float] = None,
) -> Dict[str, Any]:
    """Shared resolution of runs, qrels, eval settings from the experiment summary."""
    summary = _load_summary(experiment_dir)
    mode = summary.get("reformulation_mode") or summary.get("reformulation", {}).get("mode")
    if mode == "sparse":
        raise ValueError(
            "Experiment is sparse mode: contrastive λ reranking only "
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
    if penalty_mode is None:
        penalty_mode = str(summary.get("penalty_mode", "max"))
    if fusion is None:
        fusion = str(summary.get("fusion", "additive"))
    if interp_alpha is None:
        interp_alpha = float(summary.get("interp_alpha", 1.0))
    if k is None:
        k = 1000
    eval_python = eval_python or _default_eval_python()
    return {
        "summary": summary,
        "runs": runs,
        "qrels_name": str(qrels_name),
        "rel_level": int(rel_level),
        "margin_gated": bool(margin_gated),
        "penalty_mode": str(penalty_mode),
        "fusion": str(fusion),
        "interp_alpha": float(interp_alpha),
        "k": int(k),
        "eval_python": str(eval_python),
        "measure": metric_to_measure(metric),
    }


def _gate_desc(s: Dict[str, Any]) -> str:
    """Human-readable penalty-mode description for logs."""
    mode = s.get("penalty_mode", "max")
    if mode == "relative":
        return "relative(max(0,neg-pos))"
    return "margin" if s["margin_gated"] else "ungated-max"


def _reproduce_gate_flags(s: Dict[str, Any]) -> str:
    """The main.py flags that reproduce this run's penalty/fusion choice."""
    mode = s.get("penalty_mode", "max")
    parts = [f" --penalty-mode {mode}"]
    if mode == "max" and not s["margin_gated"]:
        parts.append(" --no-margin-gated-penalty")
    if s.get("fusion", "additive") == "interpolate":
        parts.append(f" --fusion interpolate --interp-alpha {s.get('interp_alpha', 1.0):g}")
    return "".join(parts)


def _grid_values(vmin: float, vmax: float, step: float) -> List[float]:
    """Inclusive grid ``[vmin, vmin+step, ..., vmax]`` with float-safe rounding."""
    if step <= 0:
        raise ValueError(f"grid step must be > 0 (got {step})")
    n = int(round((vmax - vmin) / step))
    ndigits = max(0, -int(round(__import__("math").log10(step)))) + 2
    return [round(vmin + i * step, ndigits) for i in range(n + 1)]


# ── Grid / sweep search (1-D over λ) ─────────────────────────────────────────

def run_grid(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    lam_min: float = 0.0,
    lam_max: float = 2.0,
    grid_step: float = 0.02,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    penalty_mode: Optional[str] = None,
    fusion: Optional[str] = None,
    interp_alpha: Optional[float] = None,
    interp_alpha_min: float = 0.0,
    interp_alpha_max: float = 2.0,
    interp_alpha_step: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    device: Optional[str] = None,
    output_subdir: str = "tune_lambda",
) -> Dict[str, Any]:
    """Exhaustively evaluate every λ on the grid; write a line plot.

    When ``fusion='interpolate'`` and ``interp_alpha_step`` is given, the search
    becomes a 2-D grid over (λ, interp_alpha) and writes a heatmap instead of a
    line plot. Otherwise interp_alpha is held fixed (1-D λ sweep, back-compat).
    """
    import time

    experiment_dir = Path(experiment_dir).resolve()
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    s = _resolve_settings(
        experiment_dir, metric, k, margin_gated, rel_level, qrels_name,
        eval_python, penalty_mode=penalty_mode,
        fusion=fusion, interp_alpha=interp_alpha,
    )

    lams = _grid_values(lam_min, lam_max, grid_step)
    # 2-D only makes sense for interpolate (additive ties penalty weight to λ).
    two_d = s["fusion"] == "interpolate" and interp_alpha_step is not None
    if two_d:
        alphas = _grid_values(interp_alpha_min, interp_alpha_max, interp_alpha_step)
    else:
        if interp_alpha_step is not None and s["fusion"] != "interpolate":
            log.warning(
                "--interp-alpha-step ignored: fusion=%s (2-D α sweep only "
                "applies to --fusion interpolate).", s["fusion"],
            )
        alphas = [s["interp_alpha"]]
    total = len(lams) * len(alphas)

    log.info("Contrastive GRID search")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  metric     : %s (measure %s, maximize)", metric, s["measure"])
    log.info("  lambda grid: %d values in [%.3g, %.3g] step %.3g",
             len(lams), lam_min, lam_max, grid_step)
    if two_d:
        log.info("  alpha grid : %d values in [%.3g, %.3g] step %.3g (2-D, %d evals)",
                 len(alphas), interp_alpha_min, interp_alpha_max, interp_alpha_step, total)
    log.info("  fusion     : %s   penalty: %s   k: %d", s["fusion"], _gate_desc(s), s["k"])

    loaded = _load_all_runs(s["runs"])
    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_run = output_dir / ".grid_tmp_run.txt"

    # grid[(lam, alpha)] = value; best tracks argmax
    grid_vals: List[Tuple[float, float, float]] = []  # (lam, alpha, value)
    best = {"lam": None, "alpha": s["interp_alpha"], "value": float("-inf")}

    t0 = time.time()
    done = 0
    for alpha in alphas:
        for lam in lams:
            v = _score_loaded(
                loaded, lam, k=s["k"], margin_gated=s["margin_gated"],
                penalty_mode=s["penalty_mode"],
                eval_python=s["eval_python"], qrels_name=s["qrels_name"],
                measure=s["measure"], metric=metric, rel_level=s["rel_level"],
                tmp_run=tmp_run,
                fusion=s["fusion"], interp_alpha=alpha,
            )
            grid_vals.append((lam, alpha, v))
            if v > best["value"]:
                best = {"lam": lam, "alpha": alpha, "value": v}
            done += 1
            if done % 50 == 0 or done == total:
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                log.info(
                    "  grid %d/%d  (%.0fs elapsed, ~%.0fs left)  best %s=%.4f @ λ=%.3g, α=%.3g",
                    done, total, elapsed, eta, metric, best["value"], best["lam"], best["alpha"],
                )

    tmp_run.unlink(missing_ok=True)

    # persist the resolved best α so the reproduce line / best-run use it
    s["interp_alpha"] = best["alpha"]

    csv_path = output_dir / f"grid_{metric}.csv"
    with open(csv_path, "w") as f:
        if two_d:
            f.write(f"lam,interp_alpha,{metric}\n")
            for lam, alpha, v in grid_vals:
                f.write(f"{lam},{alpha},{v:.6f}\n")
        else:
            f.write(f"lam,{metric}\n")
            for lam, _alpha, v in grid_vals:
                f.write(f"{lam},{v:.6f}\n")

    original_value, _ = _score_run_file(
        s["runs"]["original"], s["eval_python"], s["qrels_name"], s["measure"], metric, s["rel_level"]
    )

    best_value, best_run_path = _score_config(
        s["runs"], best["lam"], k=s["k"], margin_gated=s["margin_gated"],
        penalty_mode=s["penalty_mode"],
        eval_python=s["eval_python"], qrels_name=s["qrels_name"], measure=s["measure"],
        metric=metric, rel_level=s["rel_level"], out_run=output_dir / "run_contrastive_best.txt",
        fusion=s["fusion"], interp_alpha=best["alpha"],
    )

    metrics_report = _report_best_run_metrics(best_run_path, s["runs"]["original"], s)

    if two_d:
        plot_path = output_dir / f"grid_lambda_alpha_{metric}.png"
        _plot_interp_heatmap(
            grid_vals, lams, alphas, metric, experiment_dir.name,
            original_value, best["lam"], best["alpha"], plot_path,
        )
    else:
        plot_path = output_dir / f"sweep_lambda_{metric}.png"
        _plot_lambda_sweep(
            [(lam, v) for lam, _a, v in grid_vals],
            metric, experiment_dir.name, original_value, best["lam"], plot_path,
        )

    result = {
        "search": "grid",
        "experiment": experiment_dir.name,
        "metric": metric,
        "measure": s["measure"],
        "lambda_range": [lam_min, lam_max],
        "grid_step": grid_step,
        "two_d": two_d,
        "interp_alpha_range": [interp_alpha_min, interp_alpha_max] if two_d else None,
        "interp_alpha_step": interp_alpha_step if two_d else None,
        "num_evals": total,
        "margin_gated": s["margin_gated"],
        "penalty_mode": s["penalty_mode"],
        "fusion": s["fusion"],
        "interp_alpha": best["alpha"],
        "rel_level": s["rel_level"],
        "k": s["k"],
        "qrels": s["qrels_name"],
        "best": {
            "lam": best["lam"],
            "interp_alpha": best["alpha"],
            metric: best_value,
            "metrics": metrics_report["best_metrics"],
        },
        "baseline": {
            f"original_{metric}": original_value,
            "original_metrics": metrics_report["original_metrics"],
        },
        "best_run_file": str(best_run_path),
        "csv": str(csv_path),
        "plot": str(plot_path),
    }
    with open(output_dir / f"grid_summary_{metric}.json", "w") as f:
        json.dump(result, f, indent=2)

    if two_d:
        log.info(
            "Grid best: λ=%.3g  α=%.3g  %s=%.4f  (original=%.4f, +%.4f)",
            best["lam"], best["alpha"], metric, best_value, original_value,
            best_value - original_value,
        )
    else:
        log.info(
            "Grid best: λ=%.3g  %s=%.4f  (original=%.4f, +%.4f)",
            best["lam"], metric, best_value, original_value, best_value - original_value,
        )
    log.info("Plot: %s", plot_path)
    log.info(
        "Reproduce: main.py ... --contrastive-lambda %.4f%s",
        best["lam"], _reproduce_gate_flags(s),
    )
    return result


def run_sweeps(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    lam_min: float = 0.0,
    lam_max: float = 2.0,
    grid_step: float = 0.02,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    penalty_mode: Optional[str] = None,
    fusion: Optional[str] = None,
    interp_alpha: Optional[float] = None,
    interp_alpha_min: float = 0.0,
    interp_alpha_max: float = 2.0,
    interp_alpha_step: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    device: Optional[str] = None,
    output_subdir: str = "tune_lambda",
    **_ignored: Any,
) -> Dict[str, Any]:
    """Alias of ``run_grid`` (also does the 2-D λ × interp_alpha sweep)."""
    return run_grid(
        experiment_dir=experiment_dir,
        metric=metric,
        lam_min=lam_min,
        lam_max=lam_max,
        grid_step=grid_step,
        k=k,
        margin_gated=margin_gated,
        penalty_mode=penalty_mode,
        fusion=fusion,
        interp_alpha=interp_alpha,
        interp_alpha_min=interp_alpha_min,
        interp_alpha_max=interp_alpha_max,
        interp_alpha_step=interp_alpha_step,
        rel_level=rel_level,
        qrels_name=qrels_name,
        eval_python=eval_python,
        device=device,
        output_subdir=output_subdir,
    )


# ── Plotting ─────────────────────────────────────────────────────────────────

def _plot_heatmap(matrix, alphas, betas, metric, experiment, best_a, best_b, original, out_path) -> None:
    """Legacy 2-D heatmap (unused with single-λ scoring; kept for old notebooks)."""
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


def _plot_lambda_sweep(curve, metric, experiment, original, best_lam, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [c[0] for c in curve]
    ys = [c[1] for c in curve]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2)
    ax.axhline(original, color="gray", linestyle="--", linewidth=1, label=f"original={original:.4f}")
    if best_lam is not None:
        best_y = max(curve, key=lambda t: t[1])[1]
        ax.axvline(best_lam, color="red", linestyle=":", linewidth=1,
                   label=f"best λ={best_lam:.3g} ({metric}={best_y:.4f})")
    ax.set_xlabel("λ (contrastive weight)")
    ax.set_ylabel(metric)
    ax.set_title(f"{experiment}: {metric} vs λ")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_interp_heatmap(grid_vals, lams, alphas, metric, experiment,
                         original, best_lam, best_alpha, out_path) -> None:
    """Heatmap of ``metric`` over the (λ, interp_alpha) grid for interpolate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    lam_idx = {lv: i for i, lv in enumerate(lams)}
    a_idx = {a: i for i, a in enumerate(alphas)}
    matrix = np.full((len(alphas), len(lams)), np.nan)
    for lam, alpha, v in grid_vals:
        matrix[a_idx[alpha], lam_idx[lam]] = v

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(
        matrix, origin="lower", aspect="auto", cmap="viridis",
        extent=[min(lams), max(lams), min(alphas), max(alphas)],
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric)
    ax.scatter([best_lam], [best_alpha], marker="*", s=260, color="red",
               edgecolor="white", linewidth=0.8, zorder=5,
               label=f"best λ={best_lam:.3g}, α={best_alpha:.3g}")
    best_v = float(np.nanmax(matrix))
    ax.set_xlabel("λ (orig↔pos interpolation weight)")
    ax.set_ylabel("interp_alpha (penalty weight)")
    ax.set_title(f"{experiment}: {metric} over λ × interp_alpha\n"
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
    lam_min: float = 0.0,
    lam_max: float = 2.0,
    k: Optional[int] = None,
    margin_gated: Optional[bool] = None,
    penalty_mode: Optional[str] = None,
    fusion: Optional[str] = None,
    interp_alpha: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    n_workers: int = 1,
    random_seed: int = 42,
    max_wallclock: Optional[int] = None,
    output_subdir: str = "tune_lambda",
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
            "Experiment is sparse mode: contrastive λ reranking only "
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
    if penalty_mode is None:
        penalty_mode = str(summary.get("penalty_mode", "max"))
    if fusion is None:
        fusion = str(summary.get("fusion", "additive"))
    if interp_alpha is None:
        interp_alpha = float(summary.get("interp_alpha", 1.0))
    if k is None:
        k = 1000
    eval_python = eval_python or _default_eval_python()
    measure = metric_to_measure(metric)

    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device

    pen_desc = (
        "relative(max(0,neg-pos))" if penalty_mode == "relative"
        else ("margin" if margin_gated else "ungated-max")
    )
    log.info("Contrastive λ tuning")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  metric     : %s (measure %s, maximize)", metric, measure)
    log.info("  scheduler  : %s   trials: %d   workers: %d", scheduler, num_trials, n_workers)
    log.info("  lambda range: [%.3g, %.3g]", lam_min, lam_max)
    log.info("  qrels      : %s   rel_level: %d   penalty: %s   k: %d",
             qrels_name, rel_level, pen_desc, k)
    log.info("  eval python: %s", eval_python)
    log.info("  gpu rotation: disabled   device: %s",
             device if device is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "inherit"))

    config_space: Dict[str, Any] = {
        "lam": uniform(lam_min, lam_max),
        "run_original": str(runs["original"]),
        "run_positive": str(runs["positive"]),
        "run_negative": str(runs["negative"]),
        "qrels_name": str(qrels_name),
        "metric": metric,
        "measure": measure,
        "rel_level": int(rel_level),
        "k": int(k),
        "margin_gated": int(bool(margin_gated)),
        "penalty_mode": str(penalty_mode),
        "fusion": str(fusion),
        "interp_alpha": float(interp_alpha),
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
    best_lam = float(best_config["lam"])

    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_value, best_run_path = _score_config(
        runs, best_lam, k=k, margin_gated=bool(margin_gated),
        penalty_mode=str(penalty_mode),
        eval_python=eval_python, qrels_name=qrels_name, measure=measure,
        metric=metric, rel_level=rel_level, out_run=output_dir / "run_contrastive_best.txt",
        fusion=str(fusion), interp_alpha=float(interp_alpha),
    )

    s = {
        "summary": summary,
        "runs": runs,
        "eval_python": eval_python,
        "qrels_name": qrels_name,
        "rel_level": rel_level,
        "margin_gated": bool(margin_gated),
        "penalty_mode": str(penalty_mode),
        "fusion": str(fusion),
        "interp_alpha": float(interp_alpha),
    }
    metrics_report = _report_best_run_metrics(best_run_path, runs["original"], s)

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
        "lambda_range": [lam_min, lam_max],
        "margin_gated": bool(margin_gated),
        "penalty_mode": str(penalty_mode),
        "fusion": str(fusion),
        "interp_alpha": float(interp_alpha),
        "rel_level": rel_level,
        "k": k,
        "qrels": qrels_name,
        "best": {
            "trial_id": int(best_trial_id),
            "lam": best_lam,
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

    log.info("Best: λ=%.4f  %s=%.4f (trial %d)",
             best_lam, metric, best_value, best_trial_id)
    log.info("  original %s=%.4f%s", metric, original_value,
             f"  prior_contrastive={prior_value:.4f}" if prior_value is not None else "")
    log.info("Reproduce: main.py ... --contrastive-lambda %.4f%s",
             best_lam, _reproduce_gate_flags(s))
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
        colmap = {"trial_id": "trial_id", "config_lam": "lam", metric: metric}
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
        f.write("ContrastiveQR λ Tuning Summary\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Experiment   : {result['experiment']}\n")
        f.write(f"Metric       : {metric} (maximize)\n")
        f.write(f"Scheduler    : {result['scheduler']}   trials: {result['num_trials']}   "
                f"seed: {result['random_seed']}\n")
        f.write(f"lambda range : {result['lambda_range']}\n")
        gate_txt = _gate_desc({
            "penalty_mode": result.get("penalty_mode", "max"),
            "margin_gated": result["margin_gated"],
        })
        f.write(f"penalty      : {gate_txt}   rel_level: {result['rel_level']}   "
                f"k: {result['k']}\n")
        f.write(f"qrels        : {result['qrels']}\n\n")

        f.write("Best configuration:\n")
        f.write(f"  lambda       : {best['lam']:.4f}\n")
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

        f.write("Reproduce with main.py:\n")
        f.write(f"  --contrastive-lambda {best['lam']:.4f}"
                f"{_reproduce_gate_flags(result)}\n\n")

        board = result.get("leaderboard") or []
        if board:
            f.write(f"Top {len(board)} trials by {metric}:\n")
            f.write(f"  {'trial':>5}  {'lam':>8}  {metric:>10}\n")
            f.write("  " + "-" * 28 + "\n")
            for row in board:
                f.write(f"  {row.get('trial_id', -1):>5}  {row.get('lam', 0):>8.4f}  "
                        f"{row.get(metric, 0):>10.4f}\n")

    log.info("Best run file: %s", result["best_run_file"])


# ── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tune contrastive re-ranking λ for an experiment with Syne Tune",
    )
    p.add_argument("experiment_dir", type=Path, help="Experiment dir with runs/ and pipeline_summary.json")
    p.add_argument("--search", nargs="+", choices=("bayes", "grid", "sweeps"), default=["bayes"],
                   help="One or more searches: bayes (Syne Tune), grid/sweeps "
                        "(1-D λ line plot; sweeps is an alias of grid). "
                        "Example: --search grid")
    p.add_argument("--metric", default="ndcg_cut_10",
                   help="trec_eval metric to maximize (default: ndcg_cut_10). "
                        "Examples: map, recall_1000, recip_rank, P_10")
    p.add_argument("--num-trials", type=int, default=50, help="Number of trials for bayes search (default: 50)")
    p.add_argument("--scheduler", choices=("bore", "tpe", "random"), default="bore",
                   help="bayes search strategy: bore/tpe = Bayesian optimization, random (default: bore)")
    p.add_argument("--grid-step", type=float, default=0.02,
                   help="Step for grid/sweeps over [min, max], e.g. 0.02 -> 0.0,0.02,...,2.0 (default: 0.02)")
    p.add_argument("--lambda-min", type=float, default=0.0, dest="lam_min")
    p.add_argument("--lambda-max", type=float, default=2.0, dest="lam_max")
    p.add_argument("--k", type=int, default=None, help="Rerank depth (default: 1000)")
    p.add_argument("--margin-gated", action=argparse.BooleanOptionalAction, default=None,
                   help="Override margin-gated penalty (default: from pipeline_summary.json). "
                        "Only applies to --penalty-mode max.")
    p.add_argument("--penalty-mode", choices=("max", "relative"), default=None,
                   help="Negative penalty: 'max' (gated max-neg) or 'relative' "
                        "(max(0,neg-pos)). Default: from "
                        "pipeline_summary.json or 'max'.")
    p.add_argument("--fusion", choices=("additive", "interpolate"), default=None,
                   help="Signal fusion: 'additive' (orig + λ*(pos-penalty)) or "
                        "'interpolate' ((1-λ)*orig + λ*pos - interp_alpha*penalty). "
                        "Default: from pipeline_summary.json or 'additive'. For "
                        "interpolate, sweep λ in [0,1] (pass --lambda-max 1.0).")
    p.add_argument("--interp-alpha", type=float, default=None,
                   help="Penalty weight for --fusion interpolate (default: from "
                        "summary or 1.0). Fixed during the λ sweep unless "
                        "--interp-alpha-step is given (then it is swept).")
    p.add_argument("--interp-alpha-min", type=float, default=0.0,
                   help="Min interp_alpha for the 2-D λ × α grid (grid/sweeps "
                        "search, --fusion interpolate). Default: 0.0")
    p.add_argument("--interp-alpha-max", type=float, default=2.0,
                   help="Max interp_alpha for the 2-D λ × α grid. Default: 2.0")
    p.add_argument("--interp-alpha-step", type=float, default=None,
                   help="Step for interp_alpha; enables the 2-D λ × interp_alpha "
                        "grid (requires --fusion interpolate, grid/sweeps search). "
                        "Omit to hold interp_alpha fixed (1-D λ sweep).")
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
    p.add_argument("--output-subdir", default="tune_lambda",
                   help="Subdir of experiment_dir for outputs (default: tune_lambda)")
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
                lam_min=args.lam_min,
                lam_max=args.lam_max,
                k=args.k,
                margin_gated=args.margin_gated,
                penalty_mode=args.penalty_mode,
                fusion=args.fusion,
                interp_alpha=args.interp_alpha,
                rel_level=args.rel_level,
                qrels_name=args.qrels_name,
                eval_python=args.eval_python,
                n_workers=args.n_workers,
                random_seed=args.random_seed,
                max_wallclock=args.max_wallclock,
                output_subdir=args.output_subdir,
                device=args.device,
            )
        elif which in ("grid", "sweeps"):
            run_grid(
                experiment_dir=args.experiment_dir,
                metric=args.metric,
                lam_min=args.lam_min,
                lam_max=args.lam_max,
                grid_step=args.grid_step,
                k=args.k,
                margin_gated=args.margin_gated,
                penalty_mode=args.penalty_mode,
                fusion=args.fusion,
                interp_alpha=args.interp_alpha,
                interp_alpha_min=args.interp_alpha_min,
                interp_alpha_max=args.interp_alpha_max,
                interp_alpha_step=args.interp_alpha_step,
                rel_level=args.rel_level,
                qrels_name=args.qrels_name,
                eval_python=args.eval_python,
                device=args.device,
                output_subdir=args.output_subdir,
            )


if __name__ == "__main__":
    main()
