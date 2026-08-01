"""Dataset name resolution and query loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    meta["dataset"] = resolved
    meta["dataset_config"] = cfg
    meta["is_beir"] = is_beir_dataset(resolved)
    return queries, meta
