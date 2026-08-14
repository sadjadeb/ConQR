"""Unified Pyserini trec_eval helpers."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    from .utils import parse_trec_eval_output
except ImportError:
    from utils import parse_trec_eval_output


def metric_to_measure(metric: str) -> str:
    """Convert a trec_eval metric key to a ``-m`` measure spec."""
    m = re.match(r"^(.*)_(\d+)$", metric)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    return metric


def default_eval_python() -> str:
    """Python with pyserini for trec_eval (prefers conda env ``pyserini``)."""
    candidate = Path(sys.executable).resolve().parents[1] / "envs" / "pyserini" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def trec_env(eval_python: str) -> Dict[str, str]:
    """Subprocess env with JAVA_HOME when using a conda pyserini Python."""
    env = dict(__import__("os").environ)
    jvm = Path(eval_python).resolve().parents[1] / "lib" / "jvm"
    if jvm.is_dir():
        env["JAVA_HOME"] = str(jvm)
        env["PATH"] = str(jvm / "bin") + __import__("os").pathsep + env.get("PATH", "")
    return env


def _trec_cmd(
    eval_python: str,
    qrels_source: str,
    run_path: str | Path,
    measure: str,
    rel_level: int,
) -> List[str]:
    cmd = [eval_python, "-m", "pyserini.eval.trec_eval", "-c", "-q"]
    if rel_level > 1 and ("map" in measure.lower() or "recall" in measure.lower()):
        cmd.extend(["-l", str(rel_level)])
    cmd.extend(["-m", measure, qrels_source, str(run_path)])
    return cmd


def run_trec_eval_measure(
    qrels_source: str,
    run_path: str | Path,
    measure: str,
    *,
    rel_level: int = 1,
    eval_python: Optional[str] = None,
) -> str:
    """Run trec_eval for one measure; return stdout."""
    eval_python = eval_python or default_eval_python()
    proc = subprocess.run(
        _trec_cmd(eval_python, qrels_source, run_path, measure, rel_level),
        capture_output=True,
        text=True,
        env=trec_env(eval_python),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"trec_eval failed for measure '{measure}' (exit {proc.returncode}):\n"
            f"{(proc.stderr or proc.stdout or '').strip()}"
        )
    return proc.stdout


def eval_single_metric(
    qrels_source: str,
    run_path: str | Path,
    measure: str,
    metric_key: str,
    *,
    rel_level: int = 1,
    eval_python: Optional[str] = None,
) -> float:
    """Return one aggregate metric value from trec_eval output."""
    stdout = run_trec_eval_measure(
        qrels_source, run_path, measure, rel_level=rel_level, eval_python=eval_python
    )
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == metric_key and parts[1] == "all":
            return float(parts[-1])
    raise RuntimeError(
        f"Metric '{metric_key}' not found in trec_eval output for measure "
        f"'{measure}'. Output head:\n{stdout[:500]}"
    )


def eval_all_metrics(
    qrels_source: str,
    run_path: str | Path,
    measures: List[str],
    *,
    rel_level: int = 1,
    eval_python: Optional[str] = None,
) -> Dict[str, float]:
    """Score a run on every measure; return merged aggregate metrics."""
    all_metrics: Dict[str, float] = {}
    for measure in measures:
        stdout = run_trec_eval_measure(
            qrels_source, run_path, measure, rel_level=rel_level, eval_python=eval_python
        )
        all_metrics.update(parse_trec_eval_output(stdout))
    return all_metrics
