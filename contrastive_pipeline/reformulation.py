"""Query reformulation: run the LLM, split outputs, and reuse saved splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import querygym as qg

from .contrastive_qr import ContrastiveQR
from .utils import TokenUsage, UsageTrackingLLM, resolve_llm_config


def reformulate_queries(
    queries: List[qg.QueryItem],
    model: str,
    temperature: float,
    max_tokens: int,
    positive_method: str = "prf",
    prf_grounded: bool = False,
    ctx_map: Optional[Dict[str, List[str]]] = None,
    prf_positive_k: int = 2,
    llm_provider: str = "openai",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> Tuple[List[qg.ReformulationResult], TokenUsage]:
    params: Dict[str, Any] = {
        "positive_method": positive_method,
        "prf_grounded": prf_grounded,
        "prf_positive_k": prf_positive_k,
    }
    llm_cfg = resolve_llm_config(
        provider=llm_provider,
        model=model,
        base_url=llm_base_url,
        api_key=llm_api_key,
    )
    reformulator = qg.create_reformulator(
        "contrastive_qr",
        model=model,
        llm_config={
            "temperature": temperature,
            "max_tokens": max_tokens,
            **{k: v for k, v in llm_cfg.items() if k not in ("model", "provider")},
        },
        params=params,
    )
    usage = TokenUsage(source="api")
    reformulator.llm = UsageTrackingLLM(reformulator.llm, usage)
    results = reformulator.reformulate_batch(queries, ctx_map=ctx_map)
    return results, usage


def parse_contrastive_output(reformulated: str) -> Dict[str, Any]:
    """Parse JSON reformulation output from the LLM."""
    parsed = ContrastiveQR._safe_json_parse(reformulated)
    if parsed is None:
        raise json.JSONDecodeError("Invalid reformulation JSON", reformulated, 0)
    return parsed


def split_positive_negative(
    results: List[qg.ReformulationResult],
) -> Tuple[List[qg.QueryItem], List[qg.QueryItem], List[Dict[str, Any]]]:
    """Split reformulation outputs into positive and negative query lists."""
    positive: List[qg.QueryItem] = []
    negative: List[qg.QueryItem] = []
    records: List[Dict[str, Any]] = []

    for r in results:
        try:
            data = parse_contrastive_output(r.reformulated)
        except (json.JSONDecodeError, TypeError):
            data = {}
        if not isinstance(data, dict):
            data = {}

        pos_text = data.get("positive_query") or r.original
        neg_texts = data.get("negative_queries") or []
        if not isinstance(neg_texts, list):
            neg_texts = []

        positive.append(qg.QueryItem(r.qid, pos_text))
        for i, neg_text in enumerate(neg_texts):
            if neg_text and str(neg_text).strip():
                negative.append(qg.QueryItem(f"{r.qid}_neg{i}", str(neg_text).strip()))

        records.append(
            {
                "qid": r.qid,
                "original": r.original,
                "positive_query": pos_text,
                "negative_queries": neg_texts,
                "metadata": r.metadata,
            }
        )

    return positive, negative, records


def records_to_original_queries(records: List[Dict[str, Any]]) -> List[qg.QueryItem]:
    return [qg.QueryItem(r["qid"], r["original"]) for r in records]


def save_query_splits(
    queries_dir: Path,
    original: List[qg.QueryItem],
    positive: List[qg.QueryItem],
    negative: List[qg.QueryItem],
    records: List[Dict[str, Any]],
    raw_results: List[qg.ReformulationResult],
) -> None:
    """Persist reformulation outputs so retrieval/eval can be re-run later."""
    qg.DataLoader.save_queries(original, queries_dir / "original_queries.tsv")
    qg.DataLoader.save_queries(positive, queries_dir / "positive_queries.tsv")
    qg.DataLoader.save_queries(negative, queries_dir / "negative_queries.tsv")

    with open(queries_dir / "contrastive_records.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    qg.DataLoader.save_queries(
        [qg.QueryItem(r.qid, r.reformulated) for r in raw_results],
        queries_dir / "raw_reformulated.tsv",
    )


def resolve_reformulation_experiment_dir(reformulated_from: Path, output_dir: Path) -> Path:
    """Return the experiment dir that holds queries/ (source or output_dir)."""
    if reformulated_from is not None:
        source = reformulated_from.resolve()
        if not (source / "queries").is_dir():
            raise FileNotFoundError(
                f"Reformulation source has no queries/ directory: {source / 'queries'}"
            )
        return source
    return output_dir.resolve()


def load_source_pipeline_summary(source_dir: Path) -> Dict[str, Any]:
    summary_path = source_dir / "pipeline_summary.json"
    if not summary_path.exists():
        return {}
    with open(summary_path) as f:
        return json.load(f)


def load_saved_query_splits(
    queries_dir: Path,
    positive_dir: Optional[Path] = None,
    negative_dir: Optional[Path] = None,
) -> Tuple[List[qg.QueryItem], List[qg.QueryItem], List[qg.QueryItem], List[Dict[str, Any]]]:
    """Load positive/negative/original query splits and records from disk."""
    queries_dir = queries_dir.resolve()
    positive_dir = positive_dir.resolve() if positive_dir is not None else queries_dir
    negative_dir = negative_dir.resolve() if negative_dir is not None else queries_dir

    positive_path = positive_dir / "positive_queries.tsv"
    if not positive_path.exists():
        raise FileNotFoundError(f"Missing query file: {positive_path}")
    positive = qg.load_queries(str(positive_path))

    negative_path = negative_dir / "negative_queries.tsv"
    negative: List[qg.QueryItem] = []
    if negative_path.exists() and negative_path.stat().st_size > 0:
        negative = qg.load_queries(str(negative_path))

    original_path = queries_dir / "original_queries.tsv"
    original = qg.load_queries(str(original_path)) if original_path.exists() else []

    records: List[Dict[str, Any]] = []
    records_path = queries_dir / "contrastive_records.jsonl"
    if records_path.exists():
        with open(records_path) as f:
            records = [json.loads(line) for line in f if line.strip()]

    if not original and records:
        original = records_to_original_queries(records)

    return positive, negative, original, records
