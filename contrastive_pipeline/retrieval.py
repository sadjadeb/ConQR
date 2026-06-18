"""Retriever setup, batch retrieval, run-file writing, and contrastive re-ranking."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import querygym as qg

from .config import DEFAULT_BGE_QUERY_PREFIX, DEFAULT_DENSE_ENCODER, RetrieverConfig


def _default_dense_index(lexical_index: str, encoder: str) -> str:
    if "bge-base-en-v1.5" not in encoder.lower():
        raise ValueError(
            f"No default dense index for encoder '{encoder}'. Pass --dense-index explicitly."
        )
    # BEIR lexical indices end with .flat -> beir-v1.0.0-scifact.bge-base-en-v1.5
    base = lexical_index[:-5] if lexical_index.endswith(".flat") else lexical_index
    return f"{base}.bge-base-en-v1.5"


def resolve_retriever_config(
    retriever: str,
    lexical_index: str,
    bm25_k1: float,
    bm25_b: float,
    dense_index: Optional[str],
    encoder: Optional[str],
    encoder_device: str,
    faiss_device: str,
    query_prefix: Optional[str],
    l2_norm: bool,
) -> RetrieverConfig:
    retriever = retriever.lower()
    if retriever == "bm25":
        return RetrieverConfig(
            retriever="bm25",
            index_name=lexical_index,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )

    if retriever != "dense":
        raise ValueError(f"Unsupported retriever '{retriever}'. Choose 'bm25' or 'dense'.")

    encoder = encoder or DEFAULT_DENSE_ENCODER
    index_name = dense_index or _default_dense_index(lexical_index, encoder)
    if query_prefix is None and "bge" in encoder.lower():
        query_prefix = DEFAULT_BGE_QUERY_PREFIX

    return RetrieverConfig(
        retriever="dense",
        index_name=index_name,
        encoder=encoder,
        encoder_device=encoder_device,
        faiss_device=faiss_device,
        query_prefix=query_prefix,
        l2_norm=l2_norm,
    )


def init_searcher(cfg: RetrieverConfig):
    if cfg.retriever == "bm25":
        try:
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as exc:
            raise ImportError("Pyserini required. Install with: pip install pyserini") from exc
        searcher = LuceneSearcher.from_prebuilt_index(cfg.index_name)
        searcher.set_bm25(k1=cfg.bm25_k1, b=cfg.bm25_b)
        return searcher

    try:
        from pyserini.encode import AutoQueryEncoder
        from pyserini.search.faiss import FaissSearcher
    except ImportError as exc:
        raise ImportError(
            "Dense retrieval requires pyserini with encoder deps. "
            "Install with: pip install pyserini"
        ) from exc

    logging.info("Loading dense encoder: %s (device=%s)", cfg.encoder, cfg.encoder_device)
    query_encoder = AutoQueryEncoder(
        encoder_dir=cfg.encoder,
        device=cfg.encoder_device,
        pooling="mean",
        l2_norm=cfg.l2_norm,
        prefix=cfg.query_prefix,
    )
    logging.info("Loading Faiss index: %s (device=%s)", cfg.index_name, cfg.faiss_device)
    return FaissSearcher.from_prebuilt_index(
        cfg.index_name,
        query_encoder,
        faiss_device=cfg.faiss_device,
    )


def batch_retrieve(
    searcher,
    queries: List[qg.QueryItem],
    k: int,
    threads: int,
) -> Dict[str, List[Any]]:
    if not queries:
        return {}
    texts = [q.text for q in queries]
    qids = [q.qid for q in queries]
    try:
        return searcher.batch_search(queries=texts, qids=qids, k=k, threads=threads)
    except TypeError:
        # Older Pyserini uses q_ids instead of qids.
        return searcher.batch_search(queries=texts, q_ids=qids, k=k, threads=threads)


def write_run_file(
    results: Dict[str, List[Any]],
    query_ids: List[str],
    run_path: Path,
    run_name: str = "ContrastiveQR",
) -> None:
    run_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_path, "w") as f:
        for qid in query_ids:
            for rank, hit in enumerate(results.get(qid, []), start=1):
                f.write(f"{qid} Q0 {hit.docid} {rank} {hit.score:.6f} {run_name}\n")


def contrastive_rerank(
    original_hits: Dict[str, List[Any]],
    positive_hits: Dict[str, List[Any]],
    negative_hits: Dict[str, List[Any]],
    original_qids: List[str],
    alpha: float,
    beta: float,
    k: int,
    margin_gated: bool = True,
) -> Dict[str, List[Tuple[str, float]]]:
    """Re-rank with the original retrieval as base.

    score = orig_score - alpha * penalty(doc) + beta * pos_score(doc)

    where ``penalty(doc) = max_neg_score(doc)``.

    The candidate pool is the union of docs in the original and positive runs, so
    docs present in the original run but absent from the positive run are kept
    (scored with pos_score = 0) instead of being silently dropped.

    When ``margin_gated`` is True (default), the negative penalty is only applied
    to docs where the negative signal dominates the positive signal
    (``max_neg_score(doc) > pos_score(doc)``) — i.e. the doc looks more like the
    distractor than the intent. Strongly relevant docs that merely happen to be
    topically adjacent to a distractor are left unpenalized.
    """
    reranked: Dict[str, List[Tuple[str, float]]] = {}

    for qid in original_qids:
        orig_scores: Dict[str, float] = {}
        for hit in original_hits.get(qid, []):
            orig_scores[hit.docid] = hit.score

        pos_scores: Dict[str, float] = {}
        for hit in positive_hits.get(qid, []):
            pos_scores[hit.docid] = hit.score

        neg_scores: Dict[str, float] = defaultdict(float)
        prefix = f"{qid}_neg"
        for neg_qid, hits in negative_hits.items():
            if not neg_qid.startswith(prefix):
                continue
            for hit in hits:
                neg_scores[hit.docid] = max(neg_scores[hit.docid], hit.score)

        candidates = set(orig_scores) | set(pos_scores)
        scored = []
        for docid in candidates:
            pos = pos_scores.get(docid, 0.0)
            neg = neg_scores.get(docid, 0.0)
            if margin_gated and neg <= pos:
                neg = 0.0
            score = orig_scores.get(docid, 0.0) - alpha * neg + beta * pos
            scored.append((docid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        reranked[qid] = scored[:k]

    return reranked


def write_contrastive_run(
    reranked: Dict[str, List[Tuple[str, float]]],
    query_ids: List[str],
    run_path: Path,
) -> None:
    run_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_path, "w") as f:
        for qid in query_ids:
            for rank, (docid, score) in enumerate(reranked.get(qid, []), start=1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} ContrastiveQR\n")
