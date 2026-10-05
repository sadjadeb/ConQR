"""Grid-search and rescore contrastive λ / α on saved retrieval runs.

Examples::

    python contrastive_pipeline/tune_contrastive.py grid experiments/dl19_dense

    python contrastive_pipeline/tune_contrastive.py rescore experiments/dl19_dense \\
        --lambda 0.34 --alpha 0.40
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .contrastive_rerank import (
        load_run_scores,
        neg_maps_by_parent,
        rerank_from_score_maps,
        write_contrastive_run,
    )
    from .trec_eval_util import (
        default_eval_python,
        eval_all_metrics,
        eval_single_metric,
        metric_to_measure,
    )
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from contrastive_rerank import (
        load_run_scores,
        neg_maps_by_parent,
        rerank_from_score_maps,
        write_contrastive_run,
    )
    from trec_eval_util import (
        default_eval_python,
        eval_all_metrics,
        eval_single_metric,
        metric_to_measure,
    )

log = logging.getLogger("tune_contrastive")

_DEFAULT_EVAL_METRICS = ["map", "ndcg_cut.10", "recall.1000"]


def summary_alpha(summary: Dict[str, Any]) -> float:
    return float(summary.get("alpha", 1.0))


def load_summary(experiment_dir: Path) -> Dict[str, Any]:
    summary_path = experiment_dir / "pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    with open(summary_path) as f:
        return json.load(f)


def require_runs(experiment_dir: Path) -> Dict[str, Path]:
    """Resolve orig/pos/neg run files; prefer ``*_scored.txt`` when present."""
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
            "Contrastive tuning needs original, positive, and negative runs. "
            "Missing/empty:\n  " + "\n  ".join(missing)
        )
    return paths


def resolve_settings(
    experiment_dir: Path,
    metric: str,
    *,
    k: Optional[int] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    penalty_mode: Optional[str] = None,
    alpha: Optional[float] = None,
) -> Dict[str, Any]:
    summary = load_summary(experiment_dir)
    runs = require_runs(experiment_dir)
    qrels_name = qrels_name or summary.get("qrels")
    if not qrels_name:
        raise ValueError("Cannot determine qrels; pass --qrels-name.")
    return {
        "summary": summary,
        "runs": runs,
        "qrels_name": str(qrels_name),
        "rel_level": int(rel_level if rel_level is not None else summary.get("relevance_level", 1)),
        "penalty_mode": str(penalty_mode or summary.get("penalty_mode", "max")),
        "alpha": float(alpha if alpha is not None else summary_alpha(summary)),
        "k": int(k or 1000),
        "eval_python": str(eval_python or default_eval_python()),
        "measure": metric_to_measure(metric),
    }


def load_all_runs(runs: Dict[str, Path]):
    orig = load_run_scores(runs["original"])
    pos = load_run_scores(runs["positive"])
    neg = neg_maps_by_parent(load_run_scores(runs["negative"]))
    qids = list(orig.keys()) or list(pos.keys())
    return orig, pos, neg, qids


def score_config(
    runs: Dict[str, Path],
    lambda_: float,
    *,
    k: int,
    penalty_mode: str,
    eval_python: str,
    qrels_name: str,
    measure: str,
    metric: str,
    rel_level: int,
    out_run: Path,
    alpha: float = 1.0,
) -> Tuple[float, Path]:
    """Rerank with (λ, α), write run file, return (objective metric, path)."""
    orig, pos, neg, qids = load_all_runs(runs)
    reranked = rerank_from_score_maps(
        orig, pos, neg, qids, lambda_, k, penalty_mode=penalty_mode, alpha=alpha
    )
    write_contrastive_run(reranked, qids, out_run, run_name="ContrastiveQR-tune")
    value = eval_single_metric(
        qrels_name, out_run, measure, metric, rel_level=rel_level, eval_python=eval_python
    )
    return value, out_run


def eval_metrics_for_summary(summary: Dict[str, Any]) -> List[str]:
    return list(summary.get("eval_metrics") or _DEFAULT_EVAL_METRICS)


def eval_run_file(
    eval_python: str,
    qrels_name: str,
    run_path: Path,
    eval_metrics: List[str],
    rel_level: int,
) -> Dict[str, float]:
    return eval_all_metrics(
        qrels_name, run_path, eval_metrics, rel_level=rel_level, eval_python=eval_python
    )


def _grid_values(vmin: float, vmax: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError(f"grid step must be > 0 (got {step})")
    n = int(round((vmax - vmin) / step))
    ndigits = max(0, -int(round(math.log10(step)))) + 2
    return [round(vmin + i * step, ndigits) for i in range(n + 1)]


def _gate_desc(penalty_mode: str) -> str:
    return "relative(max(0,neg-pos))" if penalty_mode == "relative" else "max"


def _reproduce_flags(penalty_mode: str, alpha: float) -> str:
    return f" --penalty-mode {penalty_mode} --alpha {alpha:g}"


def _plot_lambda_sweep(curve, metric, experiment, original, best_lambda, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [c[0] for c in curve]
    ys = [c[1] for c in curve]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2)
    ax.axhline(original, color="gray", linestyle="--", linewidth=1, label=f"original={original:.4f}")
    if best_lambda is not None:
        best_y = max(curve, key=lambda t: t[1])[1]
        ax.axvline(best_lambda, color="red", linestyle=":", linewidth=1,
                   label=f"best λ={best_lambda:.3g} ({metric}={best_y:.4f})")
    ax.set_xlabel("λ (contrastive weight)")
    ax.set_ylabel(metric)
    ax.set_title(f"{experiment}: {metric} vs λ")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_interp_heatmap(grid_vals, lambdas, alphas, metric, experiment,
                         original, best_lambda, best_alpha, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    lambda_idx = {lv: i for i, lv in enumerate(lambdas)}
    a_idx = {a: i for i, a in enumerate(alphas)}
    matrix = np.full((len(alphas), len(lambdas)), np.nan)
    for lambda_, alpha, v in grid_vals:
        matrix[a_idx[alpha], lambda_idx[lambda_]] = v

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(
        matrix, origin="lower", aspect="auto", cmap="viridis",
        extent=[min(lambdas), max(lambdas), min(alphas), max(alphas)],
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric)
    ax.scatter([best_lambda], [best_alpha], marker="*", s=260, color="red",
               edgecolor="white", linewidth=0.8, zorder=5,
               label=f"best λ={best_lambda:.3g}, α={best_alpha:.3g}")
    best_v = float(np.nanmax(matrix))
    ax.set_xlabel("λ (orig↔pos interpolation weight)")
    ax.set_ylabel("alpha (penalty weight)")
    ax.set_title(f"{experiment}: {metric} over λ × alpha\n"
                 f"best={best_v:.4f}  (original={original:.4f})")
    ax.legend(loc="upper right", framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_grid(
    experiment_dir: Path,
    metric: str = "ndcg_cut_10",
    lambda_min: float = 0.0,
    lambda_max: float = 2.0,
    grid_step: float = 0.02,
    lambda_step: Optional[float] = None,
    k: Optional[int] = None,
    penalty_mode: Optional[str] = None,
    alpha: Optional[float] = None,
    alpha_min: float = 0.0,
    alpha_max: Optional[float] = None,
    alpha_step: Optional[float] = None,
    rel_level: Optional[int] = None,
    qrels_name: Optional[str] = None,
    eval_python: Optional[str] = None,
    output_subdir: str = "tune_lambda",
) -> Dict[str, Any]:
    experiment_dir = Path(experiment_dir).resolve()
    s = resolve_settings(
        experiment_dir, metric, k=k, rel_level=rel_level, qrels_name=qrels_name,
        eval_python=eval_python, penalty_mode=penalty_mode, alpha=alpha,
    )

    step_lambda = lambda_step if lambda_step is not None else grid_step
    lambdas = _grid_values(lambda_min, lambda_max, step_lambda)
    two_d = alpha_max is not None or alpha_step is not None
    if two_d:
        a_max = alpha_max if alpha_max is not None else 2.0
        step_alpha = alpha_step if alpha_step is not None else grid_step
        alphas = _grid_values(alpha_min, a_max, step_alpha)
    else:
        a_max = None
        step_alpha = None
        alphas = [s["alpha"]]
    total = len(lambdas) * len(alphas)

    log.info("Contrastive grid search on %s", experiment_dir.name)
    log.info("  metric=%s  penalty=%s  k=%d", metric, _gate_desc(s["penalty_mode"]), s["k"])

    orig, pos, neg, qids = load_all_runs(s["runs"])
    output_dir = experiment_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_run = output_dir / ".grid_tmp_run.txt"

    grid_vals: List[Tuple[float, float, float]] = []
    best = {"lambda": None, "alpha": s["alpha"], "value": float("-inf")}

    t0 = time.time()
    done = 0
    for alpha_val in alphas:
        for lambda_ in lambdas:
            reranked = rerank_from_score_maps(
                orig, pos, neg, qids, lambda_, s["k"],
                penalty_mode=s["penalty_mode"], alpha=alpha_val,
            )
            write_contrastive_run(reranked, qids, tmp_run, run_name="ContrastiveQR-tune")
            v = eval_single_metric(
                s["qrels_name"], tmp_run, s["measure"], metric,
                rel_level=s["rel_level"], eval_python=s["eval_python"],
            )
            grid_vals.append((lambda_, alpha_val, v))
            if v > best["value"]:
                best = {"lambda": lambda_, "alpha": alpha_val, "value": v}
            done += 1
            if done % 50 == 0 or done == total:
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                log.info(
                    "  grid %d/%d  (~%.0fs left)  best %s=%.4f @ λ=%.3g α=%.3g",
                    done, total, eta, metric, best["value"], best["lambda"], best["alpha"],
                )

    tmp_run.unlink(missing_ok=True)
    s["alpha"] = best["alpha"]

    csv_path = output_dir / f"grid_{metric}.csv"
    with open(csv_path, "w") as f:
        if two_d:
            f.write(f"lambda,alpha,{metric}\n")
            for lambda_, alpha_val, v in grid_vals:
                f.write(f"{lambda_},{alpha_val},{v:.6f}\n")
        else:
            f.write(f"lambda,{metric}\n")
            for lambda_, _alpha, v in grid_vals:
                f.write(f"{lambda_},{v:.6f}\n")

    original_value = eval_single_metric(
        s["qrels_name"], s["runs"]["original"], s["measure"], metric,
        rel_level=s["rel_level"], eval_python=s["eval_python"],
    )
    best_value, best_run_path = score_config(
        s["runs"], best["lambda"], k=s["k"], penalty_mode=s["penalty_mode"],
        eval_python=s["eval_python"], qrels_name=s["qrels_name"],
        measure=s["measure"], metric=metric, rel_level=s["rel_level"],
        out_run=output_dir / "run_contrastive_best.txt", alpha=best["alpha"],
    )
    eval_metrics = eval_metrics_for_summary(s["summary"])
    best_metrics = eval_run_file(
        s["eval_python"], s["qrels_name"], best_run_path, eval_metrics, s["rel_level"]
    )
    original_metrics = eval_run_file(
        s["eval_python"], s["qrels_name"], s["runs"]["original"], eval_metrics, s["rel_level"]
    )

    if two_d:
        plot_path = output_dir / f"grid_lambda_alpha_{metric}.png"
        _plot_interp_heatmap(
            grid_vals, lambdas, alphas, metric, experiment_dir.name,
            original_value, best["lambda"], best["alpha"], plot_path,
        )
    else:
        plot_path = output_dir / f"sweep_lambda_{metric}.png"
        _plot_lambda_sweep(
            [(lambda_, v) for lambda_, _a, v in grid_vals],
            metric, experiment_dir.name, original_value, best["lambda"], plot_path,
        )

    result = {
        "search": "grid",
        "experiment": experiment_dir.name,
        "metric": metric,
        "measure": s["measure"],
        "lambda_range": [lambda_min, lambda_max],
        "grid_step": grid_step,
        "lambda_step": step_lambda,
        "two_d": two_d,
        "alpha_range": [alpha_min, a_max] if two_d else None,
        "alpha_step": step_alpha,
        "num_evals": total,
        "penalty_mode": s["penalty_mode"],
        "alpha": best["alpha"],
        "rel_level": s["rel_level"],
        "k": s["k"],
        "qrels": s["qrels_name"],
        "best": {
            "lambda": best["lambda"],
            "alpha": best["alpha"],
            metric: best_value,
            "metrics": best_metrics,
        },
        "baseline": {
            f"original_{metric}": original_value,
            "original_metrics": original_metrics,
        },
        "best_run_file": str(best_run_path),
        "csv": str(csv_path),
        "plot": str(plot_path),
    }
    with open(output_dir / f"grid_summary_{metric}.json", "w") as f:
        json.dump(result, f, indent=2)

    log.info(
        "Grid best: λ=%.3g α=%.3g %s=%.4f (original=%.4f)",
        best["lambda"], best["alpha"], metric, best_value, original_value,
    )
    log.info("Reproduce: main.py ... --lambda %.4f%s", best["lambda"], _reproduce_flags(s["penalty_mode"], s["alpha"]))
    return result


def rescore_contrastive(
    experiment_dir: Path,
    lambda_: float,
    alpha: float,
    *,
    metric: str = "ndcg_cut_10",
    eval_python: Optional[str] = None,
    out_run: Optional[Path] = None,
    penalty_mode: Optional[str] = None,
    tune_subdir: Optional[str] = None,
) -> Dict[str, Any]:
    experiment_dir = Path(experiment_dir).resolve()
    summary = load_summary(experiment_dir)

    if tune_subdir:
        tune_summary_path = experiment_dir / tune_subdir / f"grid_summary_{metric}.json"
        if tune_summary_path.exists():
            with open(tune_summary_path) as f:
                tune_data = json.load(f)
            if penalty_mode is None and tune_data.get("penalty_mode"):
                penalty_mode = str(tune_data["penalty_mode"])

    if out_run is None:
        out_run = experiment_dir / "runs" / "run_contrastive_rescore.txt"

    s = resolve_settings(
        experiment_dir, metric, eval_python=eval_python, penalty_mode=penalty_mode,
    )
    objective, run_path = score_config(
        s["runs"], lambda_, k=s["k"], penalty_mode=s["penalty_mode"],
        eval_python=s["eval_python"], qrels_name=s["qrels_name"],
        measure=s["measure"], metric=metric, rel_level=s["rel_level"],
        out_run=out_run, alpha=alpha,
    )
    eval_metrics = eval_metrics_for_summary(summary)
    all_metrics = eval_run_file(
        s["eval_python"], s["qrels_name"], run_path, eval_metrics, s["rel_level"]
    )
    if metric not in all_metrics:
        all_metrics[metric] = float(objective)
    original_metrics = eval_run_file(
        s["eval_python"], s["qrels_name"], s["runs"]["original"], eval_metrics, s["rel_level"]
    )
    return {
        "experiment": experiment_dir.name,
        "experiment_dir": str(experiment_dir),
        "dataset_cli": summary.get("dataset_cli"),
        "lambda": lambda_,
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


def _format_rescore_report(result: Dict[str, Any]) -> str:
    metric = result["metric"]
    lines = [
        f"Experiment : {result['experiment']}",
        f"λ          : {result['lambda']:.4f}",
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
    p = argparse.ArgumentParser(description="Grid-search or rescore contrastive λ and α")
    sub = p.add_subparsers(dest="command", required=True)

    grid = sub.add_parser("grid", help="Exhaustive λ (and optional α) grid search")
    grid.add_argument("experiment_dir", type=Path)
    grid.add_argument("--metric", default="ndcg_cut_10")
    grid.add_argument(
        "--grid-step",
        type=float,
        default=0.02,
        help="Default step for λ and α grids (overridable via --lambda-step / --alpha-step)",
    )
    grid.add_argument(
        "--lambda-step",
        type=float,
        default=None,
        help="λ grid step (default: --grid-step)",
    )
    grid.add_argument("--lambda-min", type=float, default=0.0, dest="lambda_min")
    grid.add_argument("--lambda-max", type=float, default=2.0, dest="lambda_max")
    grid.add_argument("--k", type=int, default=None)
    grid.add_argument("--penalty-mode", choices=("max", "relative"), default=None)
    grid.add_argument("--alpha", type=float, default=None)
    grid.add_argument("--alpha-min", type=float, default=0.0)
    grid.add_argument(
        "--alpha-max",
        type=float,
        default=None,
        help="Upper bound for α grid; passing this enables 2-D λ×α search "
        "(α step defaults to --grid-step)",
    )
    grid.add_argument(
        "--alpha-step",
        type=float,
        default=None,
        help="α grid step (default: --grid-step when --alpha-max is set)",
    )
    grid.add_argument("--rel-level", type=int, default=None)
    grid.add_argument("--qrels-name", default=None)
    grid.add_argument("--eval-python", default=None)
    grid.add_argument("--output-subdir", default="tune_lambda")

    rescore = sub.add_parser("rescore", help="Rescore with fixed λ and α")
    rescore.add_argument("experiment_dir", type=Path)
    rescore.add_argument("--lambda", dest="lambda_", type=float, required=True)
    rescore.add_argument("--alpha", type=float, required=True)
    rescore.add_argument("--metric", default="ndcg_cut_10")
    rescore.add_argument("--output-run", type=Path, default=None)
    rescore.add_argument("--output-json", type=Path, default=None)
    rescore.add_argument("--penalty-mode", choices=("max", "relative"), default=None)
    rescore.add_argument("--from-tune-subdir", default=None, metavar="DIR")
    rescore.add_argument("--eval-python", default=None)
    rescore.add_argument("--json", action="store_true")
    rescore.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main() -> None:
    import sys

    argv = sys.argv[1:]
    # Backward compat: ``tune_contrastive.py experiments/foo`` → grid
    if argv and not argv[0].startswith("-") and argv[0] not in ("grid", "rescore"):
        argv = ["grid"] + argv
        sys.argv = [sys.argv[0]] + argv

    args = build_parser().parse_args()
    log_level = getattr(args, "log_level", "INFO")
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    if args.command == "grid":
        run_grid(
            experiment_dir=args.experiment_dir,
            metric=args.metric,
            lambda_min=args.lambda_min,
            lambda_max=args.lambda_max,
            grid_step=args.grid_step,
            lambda_step=args.lambda_step,
            k=args.k,
            penalty_mode=args.penalty_mode,
            alpha=args.alpha,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
            alpha_step=args.alpha_step,
            rel_level=args.rel_level,
            qrels_name=args.qrels_name,
            eval_python=args.eval_python,
            output_subdir=args.output_subdir,
        )
    elif args.command == "rescore":
        result = rescore_contrastive(
            args.experiment_dir,
            args.lambda_,
            args.alpha,
            metric=args.metric,
            eval_python=args.eval_python,
            out_run=args.output_run,
            penalty_mode=args.penalty_mode,
            tune_subdir=args.from_tune_subdir,
        )
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output_json, "w") as f:
                json.dump(result, f, indent=2)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(_format_rescore_report(result), end="")


if __name__ == "__main__":
    main()
