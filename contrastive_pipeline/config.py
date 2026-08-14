"""Shared constants and the retriever configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

DEFAULT_DATASET = "msmarco-v1-passage.trecdl2019"
DEFAULT_DENSE_ENCODER = "BAAI/bge-base-en-v1.5"
DEFAULT_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages:"

DEFAULT_CONTriever_ENCODER = "facebook/contriever-msmarco"
# Local Pyserini Faiss index (index + docid) for MS MARCO v1 passage / TREC DL.
DEFAULT_CONTriever_MSMARCO_INDEX = "indexes/contriever_ft_msmarco_index"
DEFAULT_MSMARCO_PASSAGE_LEXICAL_INDEX = "msmarco-v1-passage"

# Short names -> dataset_registry.yaml keys (BEIR v1.0.0)
BEIR_DATASET_ALIASES: Dict[str, str] = {
    "scifact": "beir-v1.0.0-scifact",
    "arguana": "beir-v1.0.0-arguana",
    "nfcorpus": "beir-v1.0.0-nfcorpus",
    "nq": "beir-v1.0.0-nq",
    "hotpotqa": "beir-v1.0.0-hotpotqa",
    "fever": "beir-v1.0.0-fever",
    "scidocs": "beir-v1.0.0-scidocs",
    "quora": "beir-v1.0.0-quora",
    "bioasq": "beir-v1.0.0-bioasq",
    "fiqa": "beir-v1.0.0-fiqa",
    "trec-covid": "beir-v1.0.0-trec-covid",
    "trec-news": "beir-v1.0.0-trec-news",
    "dbpedia-entity": "beir-v1.0.0-dbpedia-entity",
    "dbpedia": "beir-v1.0.0-dbpedia-entity",
}


@dataclass
class RetrieverConfig:
    retriever: str
    index_name: str
    bm25_k1: Optional[float] = None
    bm25_b: Optional[float] = None
    encoder: Optional[str] = None
    encoder_device: str = "cpu"
    faiss_device: str = "cpu"
    query_prefix: Optional[str] = None
    l2_norm: bool = True
