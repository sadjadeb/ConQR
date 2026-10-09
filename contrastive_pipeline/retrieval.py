"""Retriever setup, batch retrieval, run-file writing, and contrastive re-ranking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import querygym as qg

from .config import (
    DEFAULT_BGE_QUERY_PREFIX,
    DEFAULT_CONTriever_MSMARCO_INDEX,
    DEFAULT_DENSE_ENCODER,
    DEFAULT_MSMARCO_PASSAGE_LEXICAL_INDEX,
    RetrieverConfig,
)

from .contrastive_rerank import NEG_QID_RE as _NEG_QID_RE


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _is_contriever_encoder(encoder: str) -> bool:
    return "contriever" in encoder.lower()


def _default_dense_index(lexical_index: str, encoder: str) -> str:
    enc = encoder.lower()
    if "bge-base-en-v1.5" in enc:
        # BEIR lexical indices end with .flat -> beir-v1.0.0-scifact.bge-base-en-v1.5
        base = lexical_index[:-5] if lexical_index.endswith(".flat") else lexical_index
        return f"{base}.bge-base-en-v1.5"
    if _is_contriever_encoder(encoder):
        if lexical_index == DEFAULT_MSMARCO_PASSAGE_LEXICAL_INDEX:
            return str(_repo_root() / DEFAULT_CONTriever_MSMARCO_INDEX)
        base = lexical_index[:-5] if lexical_index.endswith(".flat") else lexical_index
        return f"{base}.contriever-msmarco"
    raise ValueError(
        f"No default dense index for encoder '{encoder}'. Pass --dense-index explicitly."
    )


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
    if _is_contriever_encoder(encoder):
        l2_norm = False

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
        # Import torch before Pyserini's encoder package. That package pulls in
        # transformers, which imports FSDP while registering the "FRAGMENT"
        # dispatch key. If torch is not initialized yet, that registration
        # raises "could not parse FRAGMENT" and dense retrieval never starts.
        import torch  # noqa: F401
        from pyserini.encode import AutoQueryEncoder
        from pyserini.search.faiss import FaissSearcher
    except ImportError as exc:
        detail = exc
        parts = []
        seen: set[int] = set()
        while detail is not None and id(detail) not in seen:
            seen.add(id(detail))
            parts.append(f"{type(detail).__name__}: {detail}")
            detail = detail.__cause__ or detail.__context__
        raise ImportError(
            "Dense retrieval could not import Pyserini's encoder stack "
            "(torch/transformers): " + " | ".join(parts)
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
    index_path = Path(cfg.index_name)
    if index_path.is_dir() and (index_path / "index").is_file() and (index_path / "docid").is_file():
        return FaissSearcher(
            str(index_path),
            query_encoder,
            faiss_device=cfg.faiss_device,
        )
    searcher = FaissSearcher.from_prebuilt_index(
        cfg.index_name,
        query_encoder,
        faiss_device=cfg.faiss_device,
    )
    if searcher is None:
        raise FileNotFoundError(
            f"Dense index '{cfg.index_name}' is not a local Faiss directory "
            "(needs 'index' and 'docid' files) and is not a Pyserini prebuilt index."
        )
    return searcher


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
    except TypeError as exc:
        # Older Pyserini uses q_ids instead of qids. Only retry for that specific
        # unsupported-kwarg TypeError; re-raise anything else so genuine bugs in
        # batch_search aren't masked by a confusing second call.
        if "qids" not in str(exc) and "q_ids" not in str(exc):
            raise
        return searcher.batch_search(queries=texts, q_ids=qids, k=k, threads=threads)


# Corpus text fields to try, in order, when a document's raw JSON has no
# "contents" field (e.g. BEIR stores title/text separately).
_DOC_TEXT_KEYS = ("contents", "text", "passage", "body")


def build_doc_fetcher(searcher, lexical_index: str):
    """Return a Lucene searcher usable for docid -> raw-text lookups (PRF).

    Reuses ``searcher`` when it already is a Lucene searcher exposing ``doc``
    (BM25 mode). For dense retrieval the Faiss searcher stores no document text,
    so a lightweight ``LuceneSearcher`` is built on the lexical index (whose
    docid space matches the prebuilt BGE dense index for the same collection).
    """
    if hasattr(searcher, "doc"):
        return searcher
    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError as exc:
        raise ImportError(
            "PRF grounding needs Pyserini's LuceneSearcher to read document "
            "text. Install with: pip install pyserini"
        ) from exc
    logging.info("PRF: loading lexical index for doc text: %s", lexical_index)
    return LuceneSearcher.from_prebuilt_index(lexical_index)


def _doc_text(doc_fetcher, docid: str) -> str:
    """Fetch and normalize a document's text by docid; '' if unavailable."""
    try:
        doc = doc_fetcher.doc(docid)
    except Exception:
        return ""
    if doc is None:
        return ""

    raw = None
    try:
        raw = doc.raw()
    except Exception:
        raw = None

    if raw:
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return " ".join(str(raw).split())
        if isinstance(obj, dict):
            parts: List[str] = []
            # BEIR-style title + text, or a single contents/text field.
            title = obj.get("title")
            if isinstance(title, str) and title.strip():
                parts.append(title.strip())
            for key in _DOC_TEXT_KEYS:
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
                    break
            if parts:
                return " ".join(" ".join(parts).split())
        else:
            return " ".join(str(obj).split())

    try:
        contents = doc.contents()
    except Exception:
        contents = None
    return " ".join(str(contents).split()) if contents else ""


def fetch_top_doc_snippets(
    doc_fetcher,
    hits_by_qid: Dict[str, List[Any]],
    qids: List[str],
    k: int,
    max_chars: Optional[int] = None,
) -> Dict[str, List[str]]:
    """Build a qid -> [doc text, ...] map from each query's top-k original hits.

    Used to ground Phase I (intent/distractor identification) in the actual
    candidate pool. ``max_chars`` optionally truncates each snippet; the final
    prompt-side truncation still applies in the reformulator.
    """
    snippets: Dict[str, List[str]] = {}
    for qid in qids:
        texts: List[str] = []
        for hit in hits_by_qid.get(qid, [])[:k]:
            text = _doc_text(doc_fetcher, hit.docid)
            if not text:
                continue
            if max_chars is not None and len(text) > max_chars:
                text = text[:max_chars].rstrip()
            texts.append(text)
        snippets[qid] = texts
    return snippets


class _ScoredDoc:
    """Minimal hit stand-in (docid, score) so full-original scoring maps plug
    into the same code paths as Pyserini ``batch_search`` hits."""

    __slots__ = ("docid", "score")

    def __init__(self, docid: str, score: float) -> None:
        self.docid = docid
        self.score = score


def _load_lucene_index_reader():
    """Pyserini has renamed this class across versions."""
    errors: List[str] = []
    for mod, name in (
        ("pyserini.index.lucene", "LuceneIndexReader"),
        ("pyserini.index.lucene", "IndexReader"),
        ("pyserini.index", "IndexReader"),
    ):
        try:
            module = __import__(mod, fromlist=[name])
            return getattr(module, name)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{mod}.{name}: {exc}")
    raise ImportError(
        "BM25 full-pool scoring needs Pyserini's IndexReader. "
        "Install with: pip install pyserini. Tried: " + "; ".join(errors)
    )


class DenseDocScorer:
    """Score arbitrary documents against a query with a dense (Faiss) searcher.

    Reconstructs the stored document embeddings from the Faiss index and takes
    the inner product with the encoded query. Because the prebuilt BGE indices
    store L2-normalized vectors and the query encoder L2-normalizes too, this
    inner product equals the cosine score ``FaissSearcher.search`` would report
    for the same doc — so scores are directly comparable to the retrieval runs.

    Doc and query vectors are cached across calls so overlapping original
    candidate sets (and repeated queries) are only reconstructed/encoded once.
    """

    def __init__(self, searcher) -> None:
        import numpy as np

        self._np = np
        self.searcher = searcher
        self.index = getattr(searcher, "index", None)
        docids = getattr(searcher, "docids", None)
        if self.index is None or docids is None:
            raise AttributeError(
                "Full-original contrastive scoring requires a dense FaissSearcher "
                "exposing 'index' and 'docids'."
            )
        self.docid_to_idx: Dict[str, int] = {docid: i for i, docid in enumerate(docids)}
        # IVF/HNSW indices need a direct map before reconstruct() works; Flat
        # indices reconstruct without one and may not expose the method.
        try:
            self.index.make_direct_map()
        except Exception:
            pass
        self._vec_cache: Dict[int, Any] = {}
        self._q_cache: Dict[str, Any] = {}

    def _doc_matrix(self, docids: List[str]) -> Tuple[List[str], Any]:
        np = self._np
        valid: List[str] = []
        vecs: List[Any] = []
        for d in docids:
            idx = self.docid_to_idx.get(d)
            if idx is None:
                continue
            vec = self._vec_cache.get(idx)
            if vec is None:
                try:
                    vec = np.asarray(self.index.reconstruct(int(idx)), dtype=np.float32)
                except Exception as exc:
                    raise RuntimeError(
                        "Failed to reconstruct document vectors from the Faiss "
                        "index. Full-original scoring needs a CPU index that "
                        "supports reconstruct(); pass --faiss-device cpu."
                    ) from exc
                self._vec_cache[idx] = vec
            valid.append(d)
            vecs.append(vec)
        if not vecs:
            return valid, None
        return valid, np.stack(vecs)

    def _encode(self, text: str) -> Any:
        np = self._np
        vec = self._q_cache.get(text)
        if vec is None:
            vec = np.asarray(
                self.searcher.query_encoder.encode(text), dtype=np.float32
            ).reshape(-1)
            self._q_cache[text] = vec
        return vec

    def score(self, query_text: str, docids: List[str]) -> Dict[str, float]:
        valid, mat = self._doc_matrix(docids)
        if mat is None:
            return {}
        scores = mat @ self._encode(query_text)
        return {docid: float(s) for docid, s in zip(valid, scores)}


class BM25DocScorer:
    """Score arbitrary documents against a query with Lucene BM25.

    Pointwise analog of ``DenseDocScorer``: BM25(q, d) for every docid in the
    orig∪pos pool (analyzed query terms × cached per-term BM25 weights).
    ``k1`` / ``b`` match first-stage retrieval.
    """

    def __init__(self, searcher, index_name: str, k1: float, b: float) -> None:
        self.k1 = float(k1 if k1 is not None else 0.9)
        self.b = float(b if b is not None else 0.4)
        self.reader = self._open_reader(searcher, index_name)
        self._term_k1b_supported = True
        self._logged_k1b_fallback = False
        self._q_terms_cache: Dict[str, List[str]] = {}
        self._term_cache: Dict[Tuple[str, str], float] = {}
        self._similarity = self._make_bm25_similarity()
        logging.info(
            "BM25 full-pool scorer: index=%s k1=%s b=%s",
            index_name, self.k1, self.b,
        )

    @staticmethod
    def _open_reader(searcher, index_name: str):
        reader_cls = _load_lucene_index_reader()
        candidates: List[str] = []
        for attr in ("index_dir", "index_path"):
            path = getattr(searcher, attr, None)
            if path:
                candidates.append(str(path))
        obj = getattr(searcher, "object", None)
        if obj is not None:
            for method in ("getIndexDir", "getIndexPath"):
                getter = getattr(obj, method, None)
                if callable(getter):
                    try:
                        candidates.append(str(getter()))
                    except Exception:
                        pass
        candidates.append(str(index_name))

        seen = set()
        for path in candidates:
            if not path or path in seen:
                continue
            seen.add(path)
            p = Path(path)
            if p.is_dir():
                return reader_cls(str(p))

        if hasattr(reader_cls, "from_prebuilt_index"):
            return reader_cls.from_prebuilt_index(index_name)
        raise RuntimeError(
            f"Cannot open a Lucene IndexReader for BM25 full-pool scoring "
            f"(index={index_name!r})."
        )

    def _make_bm25_similarity(self):
        try:
            from pyserini.pyclass import autoclass
            return autoclass("org.apache.lucene.search.similarities.BM25Similarity")(
                self.k1, self.b
            )
        except Exception:
            return None

    def _analyze(self, query_text: str) -> List[str]:
        cached = self._q_terms_cache.get(query_text)
        if cached is not None:
            return cached
        if hasattr(self.reader, "analyze"):
            tokens = list(self.reader.analyze(query_text) or [])
        else:
            from pyserini.analysis import Analyzer, get_lucene_analyzer
            tokens = list(Analyzer(get_lucene_analyzer()).analyze(query_text) or [])
        # Unique terms, Lucene BooleanQuery-style (one clause per term).
        terms = list(dict.fromkeys(str(t) for t in tokens if t))
        self._q_terms_cache[query_text] = terms
        return terms

    def _term_weight(self, docid: str, term: str) -> float:
        key = (docid, term)
        cached = self._term_cache.get(key)
        if cached is not None:
            return cached
        kwargs: Dict[str, Any] = {"analyzer": None}
        if self._term_k1b_supported:
            kwargs["k1"] = self.k1
            kwargs["b"] = self.b
        try:
            weight = float(self.reader.compute_bm25_term_weight(docid, term, **kwargs))
        except TypeError:
            if not self._term_k1b_supported:
                raise
            self._term_k1b_supported = False
            if not self._logged_k1b_fallback:
                logging.warning(
                    "IndexReader.compute_bm25_term_weight does not accept k1/b; "
                    "using Pyserini defaults (typically k1=0.9, b=0.4)"
                )
                self._logged_k1b_fallback = True
            weight = float(
                self.reader.compute_bm25_term_weight(docid, term, analyzer=None)
            )
        except Exception:
            weight = 0.0
        self._term_cache[key] = weight
        return weight

    def _score_via_term_weights(self, query_text: str, docids: List[str]) -> Dict[str, float]:
        q_terms = self._analyze(query_text)
        if not q_terms:
            return {d: 0.0 for d in docids}
        return {
            docid: float(sum(self._term_weight(docid, t) for t in q_terms))
            for docid in docids
        }

    def _score_via_lucene(self, query_text: str, docids: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for docid in docids:
            try:
                if self._similarity is not None:
                    s = self.reader.compute_query_document_score(
                        docid, query_text, similarity=self._similarity
                    )
                else:
                    s = self.reader.compute_query_document_score(docid, query_text)
                out[docid] = float(s)
            except Exception:
                continue
        return out

    def score(self, query_text: str, docids: List[str]) -> Dict[str, float]:
        if not docids:
            return {}
        try:
            return self._score_via_term_weights(query_text, docids)
        except Exception as exc:
            logging.warning(
                "BM25 term-weight scoring failed (%s); falling back to "
                "compute_query_document_score",
                exc,
            )
            return self._score_via_lucene(query_text, docids)


def make_doc_scorer(searcher, cfg: RetrieverConfig):
    """Return the pointwise (query, docids) scorer for this retriever."""
    if cfg.retriever == "bm25":
        return BM25DocScorer(searcher, cfg.index_name, cfg.bm25_k1, cfg.bm25_b)
    return DenseDocScorer(searcher)


def _union_candidate_docids(
    original_hits: Dict[str, List[Any]],
    positive_hits: Optional[Dict[str, List[Any]]],
    qid: str,
) -> List[str]:
    """Docids in the contrastive candidate pool: orig ∪ pos (order: orig first)."""
    seen = set()
    docids: List[str] = []
    for hit in original_hits.get(qid, []):
        if hit.docid not in seen:
            seen.add(hit.docid)
            docids.append(hit.docid)
    if positive_hits:
        for hit in positive_hits.get(qid, []):
            if hit.docid not in seen:
                seen.add(hit.docid)
                docids.append(hit.docid)
    return docids


def score_candidate_pool(
    scorer,
    original_hits: Dict[str, List[Any]],
    positive: List[qg.QueryItem],
    negative: List[qg.QueryItem],
    positive_hits: Optional[Dict[str, List[Any]]] = None,
    original: Optional[List[qg.QueryItem]] = None,
    *,
    rescore_orig: bool = False,
) -> Tuple[Dict[str, List[Any]], Dict[str, List[Any]], Dict[str, List[Any]]]:
    """Score the contrastive candidate pool (orig ∪ pos) for all three signals.

    For each query:
      - **pos / neg**: every union doc is scored against the positive /
        negative reformulation (no top-k 0.0 fallback).
      - **orig**: by default, docs already in ``original_hits`` keep their
        retrieval score; pos-only docs are filled via ``scorer`` against the
        original query text. With ``rescore_orig=True`` (BM25), the whole
        union is rescored so fill-in and retrieval share one BM25 function.

    Returns ``(orig_hits, pos_hits, neg_hits)``. Negatives stay keyed by
    ``{qid}_neg{i}``.
    """
    orig_text: Dict[str, str] = {}
    if original:
        for q in original:
            orig_text[q.qid] = q.text

    filled_orig: Dict[str, List[Any]] = {}
    qids = set(original_hits.keys())
    if positive_hits:
        qids |= set(positive_hits.keys())
    if original:
        qids |= {q.qid for q in original}

    n_filled = 0
    n_rescored = 0
    for qid in qids:
        union = _union_candidate_docids(original_hits, positive_hits, qid)
        existing: Dict[str, float] = {
            hit.docid: hit.score for hit in original_hits.get(qid, [])
        }
        if rescore_orig and union and qid in orig_text:
            existing = scorer.score(orig_text[qid], union)
            n_rescored += len(existing)
        else:
            missing = [d for d in union if d not in existing]
            if missing and qid in orig_text:
                scored = scorer.score(orig_text[qid], missing)
                existing.update(scored)
                n_filled += len(scored)
            elif missing and qid not in orig_text:
                logging.warning(
                    "Cannot fill %d missing orig scores for qid=%s: no original "
                    "query text passed to score_candidate_pool",
                    len(missing), qid,
                )
        filled_orig[qid] = [_ScoredDoc(d, s) for d, s in existing.items()]

    if n_rescored:
        logging.info("  rescored orig union for %d docs via pointwise BM25", n_rescored)
    elif n_filled:
        logging.info(
            "  filled orig scores for %d pos-only (missing) docs via pointwise scoring",
            n_filled,
        )

    pos_hits: Dict[str, List[Any]] = {}
    for q in positive:
        docids = _union_candidate_docids(original_hits, positive_hits, q.qid)
        pos_hits[q.qid] = [_ScoredDoc(d, s) for d, s in scorer.score(q.text, docids).items()]

    neg_hits: Dict[str, List[Any]] = {}
    for q in negative:
        m = _NEG_QID_RE.match(q.qid)
        orig_qid = m.group(1) if m else q.qid
        docids = _union_candidate_docids(original_hits, positive_hits, orig_qid)
        neg_hits[q.qid] = [_ScoredDoc(d, s) for d, s in scorer.score(q.text, docids).items()]

    return filled_orig, pos_hits, neg_hits


def dense_score_original_set(
    searcher,
    original_hits: Dict[str, List[Any]],
    positive: List[qg.QueryItem],
    negative: List[qg.QueryItem],
    positive_hits: Optional[Dict[str, List[Any]]] = None,
    original: Optional[List[qg.QueryItem]] = None,
) -> Tuple[Dict[str, List[Any]], Dict[str, List[Any]], Dict[str, List[Any]]]:
    """Backward-compatible wrapper: Faiss full-pool scoring."""
    return score_candidate_pool(
        DenseDocScorer(searcher),
        original_hits,
        positive,
        negative,
        positive_hits=positive_hits,
        original=original,
    )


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

