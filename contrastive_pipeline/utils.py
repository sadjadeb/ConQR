"""Shared utilities for the ContrastiveQR pipeline.

Extracted from QueryGym's examples/querygym_pyserini/ to make
the package self-contained.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

try:
    from pyserini.search import get_topics, get_qrels
except ImportError:
    get_topics = None
    get_qrels = None


def get_dataset_config(
    dataset_name: str, registry_path: str = "dataset_registry.yaml"
) -> Dict[str, Any]:
    registry_file = Path(registry_path)
    if not registry_file.exists():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path}")

    with open(registry_file) as f:
        registry = yaml.safe_load(f)

    datasets = registry.get("datasets", {})
    if dataset_name not in datasets:
        available = sorted(datasets.keys())
        raise ValueError(
            f"Dataset '{dataset_name}' not found in registry.\n"
            f"Available: {available[:10]} ({len(available)} total)"
        )
    return datasets[dataset_name]


def setup_logging(
    log_dir: Optional[Path] = None,
    log_level: str = "INFO",
    log_to_file: bool = True,
) -> None:
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, log_level.upper()))
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_to_file and log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"pipeline_{ts}.log"
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logging.info("Logging to file: %s", log_file)


def create_output_dirs(output_base: Path) -> Dict[str, Path]:
    output_base = Path(output_base)
    dirs = {
        "base": output_base,
        "logs": output_base / "logs",
        "queries": output_base / "queries",
        "runs": output_base / "runs",
        "eval": output_base / "eval",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    logging.info("Created output directories in: %s", output_base)
    return dirs


def save_config(config: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    logging.info("Saved configuration to: %s", output_path)


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


# ── Dataset registry helpers ────────────────────────────────────────────────

def load_dataset_registry(registry_path: str = "dataset_registry.yaml") -> Dict[str, Any]:
    registry_file = Path(registry_path)
    if not registry_file.exists():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path}")
    with open(registry_file) as f:
        return yaml.safe_load(f)


def resolve_data_path(path: str, registry_path: str = "dataset_registry.yaml") -> Path:
    """Resolve a registry-relative data path to an absolute path."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(registry_path).resolve().parent / p).resolve()


def load_pyserini_topics(topic_name: str) -> Dict[str, Dict[str, str]]:
    if get_topics is None:
        raise ImportError("Pyserini is required for loading topics: pip install pyserini")
    logging.info("Loading Pyserini topics: %s", topic_name)
    topics = get_topics(topic_name)
    logging.info("Loaded %d topics", len(topics))
    return topics


# ── Pyserini trec_eval wrappers ─────────────────────────────────────────────

def parse_trec_eval_output(output: str) -> Dict[str, float]:
    """Parse aggregate metrics from trec_eval output.

    With ``-q`` the output contains one line per query (``metric qid value``)
    plus an aggregate summary line (``metric all value``) per metric. Only the
    ``all`` summary rows are aggregated here; the per-query rows are preserved
    in the raw output for downstream per-query analysis. This filter is also
    correct without ``-q`` (the sole line per metric is the ``all`` line).
    """
    metrics: Dict[str, float] = {}
    for line in output.split("\n"):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "all":
            try:
                metrics[parts[0]] = float(parts[-1])
            except ValueError:
                continue
    return metrics


def run_pyserini_eval(
    qrels_name: Optional[str] = None,
    run_file: Optional[Path] = None,
    metrics: Optional[List[str]] = None,
    qrels_file: Optional[Path] = None,
    rel_level: int = 1,
) -> Dict[str, Any]:
    if qrels_file:
        qrels_source = str(qrels_file)
        logging.info("Using qrels file: %s", qrels_file)
    elif qrels_name:
        qrels_source = qrels_name
        logging.info("Using Pyserini qrels: %s", qrels_name)
    else:
        raise ValueError("Either qrels_name or qrels_file must be provided")

    logging.info("Running Pyserini evaluation...")
    logging.info("Qrels: %s", qrels_source)
    logging.info("Run: %s", run_file)
    logging.info("Metrics: %s", ", ".join(metrics or []))

    all_outputs: List[str] = []
    all_metrics: Dict[str, float] = {}

    for metric in (metrics or []):
        cmd = ["python", "-m", "pyserini.eval.trec_eval", "-c", "-q"]
        # -l N tells trec_eval to count only judgments with rel >= N as relevant
        # for binary metrics (map/recall). rel_level=2 is correct for graded
        # MS MARCO/DL qrels; binary BEIR/BRIGHT qrels (rel==1) need rel_level=1
        # (no -l), otherwise every relevant doc is discarded and map/recall=0.
        if rel_level > 1 and ("map" in metric.lower() or "recall" in metric.lower()):
            cmd.extend(["-l", str(rel_level)])
        cmd.extend(["-m", metric, qrels_source, str(run_file)])

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            # CalledProcessError.__str__ omits stderr and capture_output hides it,
            # so surface trec_eval's actual error (bad qrels, malformed run, etc.).
            raise RuntimeError(
                f"trec_eval failed for metric '{metric}' (exit {exc.returncode}):\n"
                f"{(exc.stderr or exc.stdout or '').strip()}"
            ) from exc
        all_outputs.append(f"=== {metric} ===\n{result.stdout}\n")
        all_metrics.update(parse_trec_eval_output(result.stdout))

    logging.info("Pyserini evaluation completed successfully")
    return {"raw_output": "\n".join(all_outputs), "metrics": all_metrics}


# ── LLM provider config ─────────────────────────────────────────────────────

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
VLLM_DEFAULT_BASE_URL = "http://127.0.0.1:11436/v1"
VLLM_DEFAULT_API_KEY = "EMPTY"
LLM_PROVIDERS = ("openai", "openrouter", "vllm")


def normalize_llm_base_url(url: str) -> str:
    """Normalize an OpenAI-compatible API base URL (strip trailing ``/models``)."""
    normalized = url.rstrip("/")
    if normalized.endswith("/models"):
        normalized = normalized[: -len("/models")]
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def resolve_llm_config(
    *,
    provider: str = "openai",
    model: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Build querygym ``llm_config`` fields for an OpenAI-compatible backend.

    ``openai`` (default): uses ``OPENAI_API_KEY`` and optional ``OPENAI_BASE_URL``.
    ``openrouter``: uses ``OPENROUTER_API_KEY`` and OpenRouter's API base URL.
    ``vllm``: local OpenAI-compatible server (default ``http://127.0.0.1:11436/v1``,
    api key ``EMPTY``).

    Explicit ``base_url`` / ``api_key`` override env vars for any provider.
    """
    choice = (provider or "openai").lower()
    if choice not in LLM_PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{provider}'. Choose one of: {', '.join(LLM_PROVIDERS)}"
        )

    cfg: Dict[str, Any] = {"model": model, "provider": choice}

    if choice == "vllm":
        cfg["base_url"] = normalize_llm_base_url(
            base_url or os.getenv("VLLM_BASE_URL", VLLM_DEFAULT_BASE_URL)
        )
    elif base_url:
        cfg["base_url"] = base_url
    elif choice == "openrouter":
        cfg["base_url"] = OPENROUTER_BASE_URL

    if api_key:
        cfg["api_key"] = api_key
    elif choice == "openrouter":
        env_key = os.getenv("OPENROUTER_API_KEY")
        if not env_key:
            raise ValueError(
                "OpenRouter requires OPENROUTER_API_KEY in the environment "
                "(or pass --llm-api-key)."
            )
        cfg["api_key"] = env_key
    elif choice == "vllm":
        cfg["api_key"] = os.getenv("VLLM_API_KEY", VLLM_DEFAULT_API_KEY)

    return cfg


# ── LLM token-usage tracking ───────────────────────────────────────────────

_LLM_CHAT_MAX_RETRIES = 3
_LLM_CHAT_RETRY_DELAY_S = 1.5


def _normalize_chat_kwargs(kw: Dict[str, Any]) -> Dict[str, Any]:
    """Map OpenAI-only kwargs to the names most providers accept."""
    out = dict(kw)
    if "max_completion_tokens" in out and "max_tokens" not in out:
        out["max_tokens"] = out.pop("max_completion_tokens")
    return out


def _log_empty_chat_response(resp: Any, model: str) -> None:
    """Log provider-side errors when a completion has no usable choices."""
    err = getattr(resp, "error", None)
    if err is not None:
        logging.warning("LLM response error (model=%s): %s", model, err)
        return
    choices = getattr(resp, "choices", None)
    logging.warning(
        "LLM returned no choices (model=%s, choices=%r)",
        model,
        choices,
    )


def _extract_chat_content(resp: Any) -> str:
    """Return assistant text from an OpenAI-compatible chat completion."""
    choices = getattr(resp, "choices", None)
    if not choices:
        return ""

    choice = choices[0]
    if choice is None:
        return ""

    message = getattr(choice, "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", None)
    if content:
        return content

    for attr in ("reasoning", "refusal"):
        alt = getattr(message, attr, None)
        if alt:
            return str(alt)
    return ""


def _record_chat_usage(resp: Any, usage: TokenUsage) -> None:
    u = getattr(resp, "usage", None)
    if u is not None:
        usage.add(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            total_tokens=getattr(u, "total_tokens", None),
        )
    else:
        usage.num_calls += 1


@dataclass
class TokenUsage:
    """Accumulated prompt/completion tokens for a reformulation run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    num_calls: int = 0
    source: str = "api"  # "api" | "estimated"
    tokenizer: Optional[str] = None

    def add(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: Optional[int] = None,
    ) -> None:
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        if total_tokens is None:
            total_tokens = int(prompt_tokens or 0) + int(completion_tokens or 0)
        self.total_tokens += int(total_tokens or 0)
        self.num_calls += 1

    def merge(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.num_calls += other.num_calls

    def to_summary(self, num_queries: int, method: str = "ContrastiveQR") -> Dict[str, Any]:
        n = max(int(num_queries), 1)
        return {
            "method": method,
            "source": self.source,
            "tokenizer": self.tokenizer,
            "num_queries": int(num_queries),
            "num_llm_calls": self.num_calls,
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_input_per_query": round(self.prompt_tokens / n, 2),
            "avg_output_per_query": round(self.completion_tokens / n, 2),
            "avg_total_per_query": round(self.total_tokens / n, 2),
        }


class UsageTrackingLLM:
    """Wrap a querygym OpenAICompatibleClient and accumulate ``usage`` fields.

    Preserves ``.client`` / ``.model`` so methods that call the raw OpenAI
    client (e.g. CSQE) still work; those bypass tracking.
    """

    def __init__(self, inner: Any, usage: Optional[TokenUsage] = None):
        self._inner = inner
        self.client = inner.client
        self.model = inner.model
        self.usage = usage or TokenUsage(source="api")

    def chat(self, messages: List[Dict[str, str]], **kw: Any) -> str:
        req_kw = _normalize_chat_kwargs(kw)
        last_resp: Any = None
        last_error: Exception | None = None

        for attempt in range(_LLM_CHAT_MAX_RETRIES):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, **req_kw
                )
            except Exception as exc:
                last_error = exc
                logging.warning(
                    "LLM request failed (attempt %d/%d, model=%s): %s",
                    attempt + 1,
                    _LLM_CHAT_MAX_RETRIES,
                    self.model,
                    exc,
                )
                if attempt + 1 < _LLM_CHAT_MAX_RETRIES:
                    time.sleep(_LLM_CHAT_RETRY_DELAY_S * (attempt + 1))
                continue

            last_resp = resp
            text = _extract_chat_content(resp)
            if text:
                _record_chat_usage(resp, self.usage)
                return text

            _log_empty_chat_response(resp, self.model)
            logging.warning(
                "LLM returned empty completion (attempt %d/%d, model=%s)",
                attempt + 1,
                _LLM_CHAT_MAX_RETRIES,
                self.model,
            )
            if attempt + 1 < _LLM_CHAT_MAX_RETRIES:
                time.sleep(_LLM_CHAT_RETRY_DELAY_S * (attempt + 1))

        if last_resp is not None:
            _record_chat_usage(last_resp, self.usage)
            logging.error(
                "LLM empty response after %d attempts (model=%s, choices=%s)",
                _LLM_CHAT_MAX_RETRIES,
                self.model,
                getattr(last_resp, "choices", None),
            )
        else:
            self.usage.num_calls += 1
            if last_error is not None:
                logging.error(
                    "LLM request failed after %d attempts (model=%s): %s",
                    _LLM_CHAT_MAX_RETRIES,
                    self.model,
                    last_error,
                )
        return ""
