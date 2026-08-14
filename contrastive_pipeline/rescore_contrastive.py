"""Rescore an experiment with fixed (λ, α) contrastive reranking.

Reranks from precomputed original/positive/negative runs (no reformulation).

Example::

    python contrastive_pipeline/rescore_contrastive.py \
        experiments/conqr_dl19/ --lambda 0.5 --alpha 0.1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from .tune_contrastive import (
        _eval_metrics_for_summary,
        _eval_run_file,
        _load_summary,
        _resolve_settings,
        _score_config,
        _score_run_file,
    )
except ImportError:
    from tune_contrastive import (
        _eval_metrics_for_summary,
        _eval_run_file,
        _load_summary,
        _resolve_settings,
        _score_config,
        _score_run_file,
    )

log = logging.getLogger("rescore_contrastive")


def rescore_contrastive(
    experiment_dir: Path,
    lam: float,
    alpha: float,
    *,
    metric: str = "ndcg_cut_10",
    eval_python: Optional[str] = None,
    out_run: Optional[Path] = None,
    penalty_mode: Optional[str] = None,
    tune_subdir: Optional[str] = None,
) -> Dict[str, Any]:
    """Rescore with (λ, α) and return all pipeline eval metrics."""
    experiment_dir = Path(experiment_dir).resolve()
    summary = _load_summary(experiment_dir)

    if tune_subdir:
        tune_summary_path = (
            experiment_dir / tune_subdir / f"grid_summary_{metric}.json"
        )
        if tune_summary_path.exists():
            with open(tune_summary_path) as f:
                tune_data = json.load(f)
            if penalty_mode is None and tune_data.get("penalty_mode"):
                penalty_mode = str(tune_data["penalty_mode"])

    if out_run is None:
        out_run = experiment_dir / "runs" / "run_contrastive_rescore.txt"

    s = _resolve_settings(
        experiment_dir,
        metric,
        k=None,
        rel_level=None,
        qrels_name=None,
        eval_python=eval_python,
        penalty_mode=penalty_mode,
    )
    objective, run_path = _score_config(
        s["runs"],
        lam,
        k=s["k"],
        penalty_mode=s["penalty_mode"],
        eval_python=s["eval_python"],
        qrels_name=s["qrels_name"],
        measure=s["measure"],
        metric=metric,
        rel_level=s["rel_level"],
        out_run=out_run,
        alpha=alpha,
    )
    eval_metrics = _eval_metrics_for_summary(summary)
    all_metrics = _eval_run_file(
        s["eval_python"],
        s["qrels_name"],
        run_path,
        eval_metrics,
        s["rel_level"],
    )
    if metric not in all_metrics:
        all_metrics[metric] = float(objective)

    original_metrics = _eval_run_file(
        s["eval_python"],
        s["qrels_name"],
        s["runs"]["original"],
        eval_metrics,
        s["rel_level"],
    )

    return {
        "experiment": experiment_dir.name,
        "experiment_dir": str(experiment_dir),
        "dataset_cli": summary.get("dataset_cli"),
        "lam": lam,
        "alpha": alpha,
        "metric": metric,
        "objective": float(all_metrics[metric]),
        "metrics": all_metrics,
        "original_metrics": original_metrics,
        "run_file": str(run_path),
        "settings": {
            "penalty_mode": s["penalty_mode"],
            "k": s["k"],
            "rel_level": s["rel_level"],
            "qrels": s["qrels_name"],
        },
    }


def _format_text_report(result: Dict[str, Any]) -> str:
    metric = result["metric"]
    lines = [
        f"Experiment : {result['experiment']}",
        f"λ          : {result['lam']:.4f}",
        f"α          : {result['alpha']:.4f}",
        f"Penalty    : {result['settings']['penalty_mode']}",
        "",
        f"Metrics ({metric} objective):",
    ]
    orig = result["original_metrics"]
    for key, value in sorted(result["metrics"].items()):
        orig_v = orig.get(key)
        delta = f"  (original={orig_v:.4f}, {value - orig_v:+.4f})" if orig_v is not None else ""
        mark = " *" if key == metric else ""
        lines.append(f"  {key:<20}: {value:.4f}{delta}{mark}")
    lines.append("")
    lines.append(f"Run file: {result['run_file']}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rescore an experiment with fixed λ and α contrastive reranking.",
    )
    p.add_argument(
        "experiment_dir",
        type=Path,
        help="Experiment dir with runs/ and pipeline_summary.json",
    )
    p.add_argument(
        "--lambda", "--lam",
        dest="lam",
        type=float,
        required=True,
        help="Contrastive interpolation weight λ",
    )
    p.add_argument(
        "--alpha",
        dest="alpha",
        type=float,
        required=True,
        help="Penalty weight α",
    )
    p.add_argument(
        "--metric",
        default="ndcg_cut_10",
        help="Primary metric to highlight (default: ndcg_cut_10)",
    )
    p.add_argument(
        "--output-run",
        type=Path,
        default=None,
        help="Where to write the reranked run (default: runs/run_contrastive_rescore.txt)",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON results",
    )
    p.add_argument(
        "--penalty-mode",
        choices=("max", "relative"),
        default=None,
        help="Override penalty mode (default: pipeline_summary, or tune subdir if given)",
    )
    p.add_argument(
        "--from-tune-subdir",
        default=None,
        metavar="DIR",
        help="Read penalty settings from <experiment>/<DIR>/grid_summary_{metric}.json "
        "(e.g. tune_lambda_interp)",
    )
    p.add_argument(
        "--eval-python",
        default=None,
        help="Python with pyserini for trec_eval (default: auto-detect)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print results as JSON to stdout",
    )
    p.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    try:
        result = rescore_contrastive(
            args.experiment_dir,
            args.lam,
            args.alpha,
            metric=args.metric,
            eval_python=args.eval_python,
            out_run=args.output_run,
            penalty_mode=args.penalty_mode,
            tune_subdir=args.from_tune_subdir,
        )
    except Exception as exc:
        log.error("%s", exc)
        sys.exit(1)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_text_report(result), end="")


if __name__ == "__main__":
    main()
