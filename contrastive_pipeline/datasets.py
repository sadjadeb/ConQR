"""Dataset name resolution and query loading."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import querygym as qg
from .utils import get_dataset_config, load_dataset_registry, load_pyserini_topics, resolve_data_path

from .config import BEIR_DATASET_ALIASES


def resolve_dataset_name(name: str, registry_path: str) -> str:
    """Resolve a CLI dataset name to a dataset_registry.yaml key."""
    registry = load_dataset_registry(registry_path)
    datasets = registry.get("datasets", {})

    if name in datasets:
        return name

    key = name.lower().strip()
    if key in BEIR_DATASET_ALIASES and BEIR_DATASET_ALIASES[key] in datasets:
        return BEIR_DATASET_ALIASES[key]

    for candidate in (f"beir-v1.0.0-{key}", f"beir-v1.0.0-{key.replace('_', '-')}"):
        if candidate in datasets:
            return candidate

    available = sorted(datasets.keys())
    raise ValueError(
        f"Unknown dataset '{name}'.\n"
        f"Registered ({len(available)}): {', '.join(available[:8])}..."
    )


def is_beir_dataset(dataset_name: str) -> bool:
    return dataset_name.startswith("beir-v1.0.0-")


def topic_text(topic: Dict[str, str]) -> str:
    return (topic.get("title") or topic.get("text") or topic.get("query") or "").strip()


def judged_qids(cfg: Dict[str, Any], registry_path: str) -> Optional[Set[str]]:
    """Query ids that appear in this dataset's qrels, or None if qrels are unset."""
    qrels_cfg = cfg.get("qrels") or {}
    if "file" in qrels_cfg:
        source = str(resolve_data_path(qrels_cfg["file"], registry_path))
    elif "name" in qrels_cfg:
        source = qrels_cfg["name"]
    else:
        return None
    from .evaluation import load_qrels

    return set(load_qrels(source).keys())


def keep_judged_queries(
    queries: List[qg.QueryItem],
    judged: Optional[Set[str]],
) -> List[qg.QueryItem]:
    """Drop topics that have no relevance judgments.

    Pyserini's DL 2020 passage topics file has 200 queries, but only 54 were
    judged. Reformulating the rest spends LLM calls that cannot be scored.
    """
    if not judged:
        return queries
    kept = [q for q in queries if str(q.qid) in judged]
    dropped = len(queries) - len(kept)
    if dropped:
        logging.info(
            "Keeping %d/%d queries that appear in the qrels (%d unjudged topics dropped)",
            len(kept),
            len(queries),
            dropped,
        )
    if not kept:
        raise ValueError("No loaded queries overlap the qrels.")
    return kept


def load_queries(
    queries_file: Optional[Path],
    dataset_name: Optional[str],
    registry_path: str,
) -> Tuple[List[qg.QueryItem], Dict[str, Any]]:
    """Load queries from a TSV file or from Pyserini topics via the registry."""
    meta: Dict[str, Any] = {}

    if queries_file:
        queries = qg.load_queries(str(queries_file))
        meta["source"] = str(queries_file)
        return queries, meta

    if not dataset_name:
        raise ValueError("Provide --queries-file or --dataset")

    resolved = resolve_dataset_name(dataset_name, registry_path)
    cfg = get_dataset_config(resolved, registry_path)

    topics_cfg = cfg.get("topics", {})
    if "file" in topics_cfg:
        topics_file = resolve_data_path(topics_cfg["file"], registry_path)
        queries = qg.load_queries(str(topics_file))
        meta["source"] = str(topics_file)
    else:
        topic_name = topics_cfg["name"]
        topics = load_pyserini_topics(topic_name)
        queries = [qg.QueryItem(str(qid), topic_text(t)) for qid, t in topics.items()]
        meta["source"] = f"pyserini:{topic_name}"
    queries = keep_judged_queries(queries, judged_qids(cfg, registry_path))
    meta["dataset"] = resolved
    meta["dataset_config"] = cfg
    meta["is_beir"] = is_beir_dataset(resolved)
    meta["num_queries"] = len(queries)
    return queries, meta
