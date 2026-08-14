"""Leave-one-out held-out validation for contrastive λ / α hyperparameters.

For each experiment group (same config suffix across datasets), read per-dataset
best (λ, α) from ``tune_lambda_alpha/`` (or another tune subdir), average over
all *other* datasets, rerank the held-out dataset with those values, and report
metrics.

Example::

    python -m contrastive_pipeline.held_out_validation \\
        --experiments-root final_experiments/ablation_studies \\
        --group-suffix dense_prf-grounded_prf-k-15_prf-positive-k-2_gpt-41_lambda-05_relative_prf-positive
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .tune_contrastive import rescore_contrastive
except ImportError:
    from tune_contrastive import rescore_contrastive

log = logging.getLogger("held_out_validation")


def _parse_dataset_name(dirname: str, group_suffix: str) -> str:
    """Extract dataset short name from ``{dataset}_{group_suffix}``."""
    suffix = group_suffix.lstrip("_")
    needle = f"_{suffix}"
    if not dirname.endswith(suffix):
        if dirname.endswith(needle):
            return dirname[: -len(needle)]
        raise ValueError(
            f"Directory {dirname!r} does not end with group suffix {suffix!r}"
        )
    prefix = dirname[: -len(suffix)]
    return prefix.rstrip("_")


def find_experiment_dirs(
    experiments_root: Path,
    group_suffix: str,
    *,
    recursive: bool = False,
) -> Dict[str, Path]:
    """Map dataset short name -> experiment dir for one config group."""
    root = Path(experiments_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Experiments root not found: {root}")

    suffix = group_suffix.lstrip("_")
    matches: Dict[str, Path] = {}

    candidates = root.rglob("*") if recursive else root.iterdir()
    for path in sorted(candidates):
        if not path.is_dir():
            continue
        name = path.name
        if not name.endswith(suffix):
            continue
        try:
            dataset = _parse_dataset_name(name, suffix)
        except ValueError:
            continue
        if not (path / "pipeline_summary.json").exists():
            log.warning("Skipping %s: missing pipeline_summary.json", path)
            continue
        if dataset in matches:
            log.warning(
                "Duplicate dataset %s: keeping %s, ignoring %s",
                dataset,
                matches[dataset],
                path,
            )
            continue
        matches[dataset] = path.resolve()

    if not matches:
        raise FileNotFoundError(
            f"No experiment dirs matching '*_{suffix}' under {root}"
        )
    return dict(sorted(matches.items()))


def load_tuned_best(
    experiment_dir: Path,
    *,
    tune_subdir: str = "tune_lambda_alpha",
    metric: str = "ndcg_cut_10",
) -> Dict[str, Any]:
    """Read best λ and α from a grid-search summary JSON."""
    summary_path = experiment_dir / tune_subdir / f"grid_summary_{metric}.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing tuning summary: {summary_path}")
    with open(summary_path) as f:
        data = json.load(f)
    best = data.get("best") or {}
    lambda_ = best.get("lambda", best.get("lam"))
    if lambda_ is None:
        raise KeyError(f"No best.lambda in {summary_path}")
    alpha = best.get("alpha", data.get("alpha", 1.0))
    return {
        "lambda": float(lambda_),
        "alpha": float(alpha),
        "metric_value": float(best.get(metric, float("nan"))),
        "metrics": best.get("metrics") or {},
        "baseline": data.get("baseline") or {},
        "penalty_mode": data.get("penalty_mode"),
        "summary_path": str(summary_path),
    }


def _average_params(
    tuned: Dict[str, Dict[str, Any]],
    held_out: str,
) -> Tuple[float, float, List[str]]:
    """Mean (λ, α) over all datasets except ``held_out``."""
    sources = [d for d in tuned if d != held_out]
    if not sources:
        raise ValueError(f"No training datasets left after holding out {held_out!r}")
    lambda_ = statistics.mean(tuned[d]["lambda"] for d in sources)
    alpha = statistics.mean(tuned[d]["alpha"] for d in sources)
    return lambda_, alpha, sources


def _evaluate_params(
    experiment_dir: Path,
    lambda_: float,
    alpha: float,
    *,
    metric: str,
    eval_python: Optional[str],
    out_run: Path,
    tune_subdir: str,
) -> Dict[str, Any]:
    """Rerank with (λ, α) and score all pipeline eval metrics."""
    result = rescore_contrastive(
        experiment_dir,
        lambda_,
        alpha,
        metric=metric,
        eval_python=eval_python,
        out_run=out_run,
        tune_subdir=tune_subdir,
    )
    return {
        "lambda": result["lambda"],
        "alpha": result["alpha"],
        "run_file": result["run_file"],
        "metrics": result["metrics"],
        "objective": result["objective"],
        "original_metrics": result["original_metrics"],
        "settings": result["settings"],
    }


def run_held_out_validation(
    experiments_root: Path,
    group_suffix: str,
    *,
    tune_subdir: str = "tune_lambda_alpha",
    metric: str = "ndcg_cut_10",
    eval_python: Optional[str] = None,
    output_dir: Optional[Path] = None,
    recursive: bool = False,
    skip_rerank: bool = False,
) -> Dict[str, Any]:
    """Run leave-one-out validation for one experiment config group."""
    experiments = find_experiment_dirs(
        experiments_root, group_suffix, recursive=recursive,
    )
    log.info(
        "Found %d datasets for group suffix %r: %s",
        len(experiments),
        group_suffix.lstrip("_"),
        ", ".join(experiments),
    )

    tuned: Dict[str, Dict[str, Any]] = {}
    for dataset, exp_dir in experiments.items():
        tuned[dataset] = load_tuned_best(
            exp_dir, tune_subdir=tune_subdir, metric=metric,
        )
        log.info(
            "  %s tuned best: λ=%.4f  α=%.4f  %s=%.4f",
            dataset,
            tuned[dataset]["lambda"],
            tuned[dataset]["alpha"],
            metric,
            tuned[dataset]["metric_value"],
        )

    suffix_clean = group_suffix.lstrip("_")
    if output_dir is None:
        output_dir = (
            Path(experiments_root).resolve()
            / "held_out_validation"
            / suffix_clean
        )
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_dataset: Dict[str, Any] = {}
    for dataset, exp_dir in experiments.items():
        lambda_, alpha, train_sources = _average_params(tuned, dataset)
        entry: Dict[str, Any] = {
            "experiment_dir": str(exp_dir),
            "train_datasets": train_sources,
            "train_best": {
                d: {
                    "lambda": tuned[d]["lambda"],
                    "alpha": tuned[d]["alpha"],
                    metric: tuned[d]["metric_value"],
                }
                for d in train_sources
            },
            "held_out_params": {"lambda": lambda_, "alpha": alpha},
            "oracle_params": {
                "lambda": tuned[dataset]["lambda"],
                "alpha": tuned[dataset]["alpha"],
            },
            "oracle_on_dataset": {
                metric: tuned[dataset]["metric_value"],
                "metrics": tuned[dataset]["metrics"],
            },
        }

        if not skip_rerank:
            out_run = output_dir / f"{dataset}_held_out_run.txt"
            eval_result = _evaluate_params(
                exp_dir,
                lambda_,
                alpha,
                metric=metric,
                eval_python=eval_python,
                out_run=out_run,
                tune_subdir=tune_subdir,
            )
            entry["held_out_eval"] = eval_result
            log.info(
                "  %s held-out: λ=%.4f  α=%.4f  %s=%.4f  (oracle=%.4f, original=%.4f)",
                dataset,
                lambda_,
                alpha,
                metric,
                eval_result["objective"],
                tuned[dataset]["metric_value"],
                eval_result["original_metrics"].get(metric, float("nan")),
            )

        per_dataset[dataset] = entry

    # Macro averages across datasets (held-out eval only).
    macro: Dict[str, float] = {}
    if not skip_rerank:
        held_vals = [
            per_dataset[d]["held_out_eval"]["objective"] for d in per_dataset
        ]
        oracle_vals = [tuned[d]["metric_value"] for d in per_dataset]
        orig_vals = [
            per_dataset[d]["held_out_eval"]["original_metrics"].get(metric, float("nan"))
            for d in per_dataset
        ]
        macro = {
            f"mean_{metric}_held_out": statistics.mean(held_vals),
            f"mean_{metric}_oracle": statistics.mean(oracle_vals),
            f"mean_{metric}_original": statistics.mean(orig_vals),
        }

    result = {
        "experiments_root": str(Path(experiments_root).resolve()),
        "group_suffix": suffix_clean,
        "tune_subdir": tune_subdir,
        "metric": metric,
        "datasets": list(experiments.keys()),
        "per_dataset_tuned_best": {
            d: {
                "lambda": tuned[d]["lambda"],
                "alpha": tuned[d]["alpha"],
                metric: tuned[d]["metric_value"],
            }
            for d in tuned
        },
        "per_dataset": per_dataset,
        "macro": macro,
        "output_dir": str(output_dir),
    }

    json_path = output_dir / f"held_out_summary_{metric}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    txt_path = output_dir / f"held_out_summary_{metric}.txt"
    _write_text_report(result, txt_path)

    log.info("Wrote %s", json_path)
    log.info("Wrote %s", txt_path)
    if macro:
        log.info(
            "Macro %s: held-out=%.4f  oracle=%.4f  original=%.4f",
            metric,
            macro[f"mean_{metric}_held_out"],
            macro[f"mean_{metric}_oracle"],
            macro[f"mean_{metric}_original"],
        )
    return result


def _write_text_report(result: Dict[str, Any], path: Path) -> None:
    metric = result["metric"]
    lines = [
        "Leave-one-out held-out validation",
        "=" * 72,
        f"Group suffix : {result['group_suffix']}",
        f"Root         : {result['experiments_root']}",
        f"Tune subdir  : {result['tune_subdir']}",
        f"Metric       : {metric}",
        f"Datasets     : {', '.join(result['datasets'])}",
        "",
    ]

    header = (
        f"{'dataset':<16} {'λ_loo':>7} {'α_loo':>7} "
        f"{metric+'_loo':>12} {metric+'_oracle':>14} {metric+'_orig':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for dataset in result["datasets"]:
        row = result["per_dataset"][dataset]
        params = row["held_out_params"]
        oracle = row["oracle_on_dataset"].get(metric, float("nan"))
        if "held_out_eval" in row:
            loo = row["held_out_eval"]["objective"]
            orig = row["held_out_eval"]["original_metrics"].get(metric, float("nan"))
        else:
            loo = float("nan")
            orig = float("nan")
        lines.append(
            f"{dataset:<16} {params['lambda']:>7.4f} {params['alpha']:>7.4f} "
            f"{loo:>12.4f} {oracle:>14.4f} {orig:>12.4f}"
        )

    macro = result.get("macro") or {}
    if macro:
        lines.extend([
            "",
            "Macro averages:",
            f"  held-out {metric}: {macro.get(f'mean_{metric}_held_out', float('nan')):.4f}",
            f"  oracle   {metric}: {macro.get(f'mean_{metric}_oracle', float('nan')):.4f}",
            f"  original {metric}: {macro.get(f'mean_{metric}_original', float('nan')):.4f}",
        ])

    lines.append("")
    lines.append("Per-dataset training sources (best λ, α on other datasets):")
    for dataset in result["datasets"]:
        row = result["per_dataset"][dataset]
        sources = ", ".join(
            f"{d}(λ={row['train_best'][d]['lambda']:.3g},"
            f"α={row['train_best'][d]['alpha']:.3g})"
            for d in row["train_datasets"]
        )
        lines.append(f"  {dataset}: avg over [{sources}]")

    path.write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Leave-one-out validation: average best (λ, α) from other datasets "
            "in the same experiment group, rerank each held-out dataset, report metrics."
        ),
    )
    p.add_argument(
        "--experiments-root",
        type=Path,
        required=True,
        help="Directory containing per-dataset experiment folders",
    )
    p.add_argument(
        "--group-suffix",
        required=True,
        help=(
            "Config suffix shared by the group, e.g. "
            "dense_prf-grounded_prf-k-15_prf-positive-k-2_gpt-41_lambda-05_"
            "relative_prf-positive. "
            "Matches dirs named {dataset}_{suffix}."
        ),
    )
    p.add_argument(
        "--tune-subdir",
        default="tune_lambda_alpha",
        help="Subdir with grid_summary_{metric}.json (default: tune_lambda_alpha)",
    )
    p.add_argument(
        "--metric",
        default="ndcg_cut_10",
        help="Objective metric from tuning summaries (default: ndcg_cut_10)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write runs and summaries (default: "
        "<experiments-root>/held_out_validation/<group-suffix>)",
    )
    p.add_argument(
        "--eval-python",
        default=None,
        help="Python with pyserini for trec_eval (default: auto-detect)",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Search experiments-root recursively for matching dirs",
    )
    p.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Only compute leave-one-out (λ, α); do not rerank/evaluate",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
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
        run_held_out_validation(
            experiments_root=args.experiments_root,
            group_suffix=args.group_suffix,
            tune_subdir=args.tune_subdir,
            metric=args.metric,
            eval_python=args.eval_python,
            output_dir=args.output_dir,
            recursive=args.recursive,
            skip_rerank=args.skip_rerank,
        )
    except Exception as exc:
        log.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
