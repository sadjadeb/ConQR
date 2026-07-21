"""Retriever setup, batch retrieval, run-file writing, and contrastive re-ranking."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import querygym as qg

from .config import DEFAULT_BGE_QUERY_PREFIX, DEFAULT_DENSE_ENCODER, RetrieverConfig

# Recovers the parent qid from a negative sub-query id of the form "{qid}_neg{i}".
# Matching the exact suffix (not a startswith prefix) avoids cross-query
# contamination when one qid is a string-prefix of another across the "_neg"
# boundary (e.g. non-numeric/underscore qids in some BEIR collections).
_NEG_QID_RE = re.compile(r"^(.+)_neg\d+$")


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


def bm25_boolean_search(
    searcher,
    queries: List[Tuple[str, List[str], List[str]]],
    k: int,
) -> Dict[str, List[Any]]:
    """BM25 search with true negative-term exclusion for sparse contrastive mode.

    Builds a Lucene BooleanQuery per query via Pyserini's ``querybuilder`` —
    positive tokens as SHOULD clauses, negative tokens as MUST_NOT clauses — and
    runs it against ``searcher``. This is required because ``searcher.search(str)``
    routes through Anserini's BagOfWordsQueryGenerator, which adds *every* token
    (including the negatives and the literal "not") as SHOULD, so a string like
    "(pos) NOT (neg)" does not negate — it pulls the distractor terms in.

    BM25 scoring of the SHOULD clauses uses whatever k1/b ``searcher`` was
    configured with (``set_bm25`` in ``init_searcher``), so hyperparameters are
    identical to the rest of the pipeline; MUST_NOT only filters, it does not score.

    queries: list of (qid, positive_terms, negative_terms). Multi-word terms are
    split into tokens because ``get_term_query`` keeps only the first analyzed token.
    """
    from pyserini.search.lucene import querybuilder as qb

    should = qb.JBooleanClauseOccur.should.value
    must_not = qb.JBooleanClauseOccur.must_not.value

    def _tokens(terms: List[str]) -> List[str]:
        out: List[str] = []
        for t in terms:
            out.extend(str(t).split())
        return out

    results: Dict[str, List[Any]] = {}
    for qid, pos_terms, neg_terms in queries:
        builder = qb.get_boolean_query_builder()
        n_pos = 0
        for tok in _tokens(pos_terms):
            try:
                builder.add(qb.get_term_query(tok), should)
                n_pos += 1
            except Exception:
                # get_term_query raises if the token analyzes to nothing (stopword);
                # skip it rather than abort the query.
                continue
        if n_pos == 0:
            # A BooleanQuery consisting only of MUST_NOT clauses matches nothing.
            results[qid] = []
            continue
        for tok in _tokens(neg_terms):
            try:
                builder.add(qb.get_term_query(tok), must_not)
            except Exception:
                continue
        results[qid] = searcher.search(builder.build(), k=k)
    return results


class _ScoredDoc:
    """Minimal hit stand-in (docid, score) so full-original scoring maps plug
    into the same code paths as Pyserini ``batch_search`` hits."""

    __slots__ = ("docid", "score")

    def __init__(self, docid: str, score: float) -> None:
        self.docid = docid
        self.score = score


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


def dense_score_original_set(
    searcher,
    original_hits: Dict[str, List[Any]],
    positive: List[qg.QueryItem],
    negative: List[qg.QueryItem],
) -> Tuple[Dict[str, List[Any]], Dict[str, List[Any]]]:
    """Score EVERY doc in each query's original candidate set against its
    positive and negative reformulations.

    Returns ``(pos_hits, neg_hits)`` shaped exactly like ``batch_retrieve``
    output (docid/score objects, negatives keyed by ``{qid}_neg{i}``), but
    covering the full original set rather than only the pos/neg top-k. Feeding
    these into ``contrastive_rerank`` means the ``.get(docid, 0.0)`` fallbacks
    never fire: instead of assuming 0.0 for original docs the pos/neg query did
    not retrieve, the reranker uses their true similarity to those queries.
    """
    scorer = DenseDocScorer(searcher)

    pos_hits: Dict[str, List[Any]] = {}
    for q in positive:
        docids = [h.docid for h in original_hits.get(q.qid, [])]
        pos_hits[q.qid] = [_ScoredDoc(d, s) for d, s in scorer.score(q.text, docids).items()]

    neg_hits: Dict[str, List[Any]] = {}
    for q in negative:
        m = _NEG_QID_RE.match(q.qid)
        orig_qid = m.group(1) if m else q.qid
        docids = [h.docid for h in original_hits.get(orig_qid, [])]
        neg_hits[q.qid] = [_ScoredDoc(d, s) for d, s in scorer.score(q.text, docids).items()]

    return pos_hits, neg_hits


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


def _minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """Per-query min-max scale a docid->score map onto [0, 1].

    Used so contrastive alpha/beta tuned on dense cosine similarities (roughly
    [0, 1]) transfer to BM25, whose raw scores are unbounded and much larger.
    A degenerate range (all scores equal, e.g. a single hit) maps every doc to
    0.0 so the signal contributes uniformly — i.e. it neither boosts nor
    penalizes and cannot reorder the candidates.
    """
    if not scores:
        return scores
    vals = scores.values()
    lo = min(vals)
    hi = max(vals)
    rng = hi - lo
    if rng <= 0:
        return {docid: 0.0 for docid in scores}
    return {docid: (score - lo) / rng for docid, score in scores.items()}


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid σ(x) = 1 / (1 + e^-x)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def gate_negative(neg: float, pos: float, margin_gated: bool, soft_gate_tau: Optional[float]) -> float:
    """Gate a doc's negative (penalty) score against its positive score.

    Three regimes, in precedence order:

    * ``soft_gate_tau`` is not None (> 0): per-doc SOFT gate — scale the penalty
      continuously by ``σ((neg - pos) / tau)`` (roadmap 2c). As ``neg`` pulls
      ahead of ``pos`` the multiplier → 1 (full penalty); as ``pos`` dominates it
      → 0 (no penalty); at the margin (``neg == pos``) it is 0.5. Small ``tau``
      recovers the hard step gate; large ``tau`` blends toward an ungated
      penalty. Unlike the hard gate this keeps borderline contrast information.
    * ``margin_gated`` True (and no soft gate): HARD gate — zero the penalty
      whenever ``neg <= pos``.
    * otherwise: ungated — return ``neg`` unchanged.
    """
    if margin_gated and neg <= pos:
        return 0.0
    return neg


def contrastive_rerank(
    original_hits: Dict[str, List[Any]],
    positive_hits: Dict[str, List[Any]],
    negative_hits: Dict[str, List[Any]],
    original_qids: List[str],
    alpha: float,
    beta: float,
    k: int,
    margin_gated: bool = True,
    normalize_scores: bool = False,
) -> Dict[str, List[Tuple[str, float]]]:
    """Re-rank with the original retrieval as base.

    score = orig_score - alpha * penalty(doc) + beta * pos_score(doc)

    where ``penalty(doc) = max_neg_score(doc)``.

    When ``normalize_scores`` is True, the original, positive and (aggregated)
    negative score maps are each min-max normalized to [0, 1] per query before
    combining. This makes alpha/beta scale-invariant to the retriever, so the
    same weights work for BM25 (large, unbounded scores) and dense cosine.

    The candidate pool is EXACTLY the original run's documents: this is a pure
    re-ranking of the original set, using the positive/negative retrieval scores
    only as re-scoring features. Positive-only docs (absent from the original
    run) are NOT injected — doing so would give them a fabricated orig_score of
    0 plus a beta*pos boost, letting them evict genuine original docs and
    collapse the ranking onto the positive run. Consequently the contrastive
    top-k is a permutation of the original top-k (identical document set).

    The negative penalty is gated per doc (see ``gate_negative``): when
    ``soft_gate_tau`` is set, a continuous sigmoid gate
    ``penalty *= σ((neg - pos) / tau)`` is applied (roadmap 2c) and takes
    precedence over ``margin_gated``. Otherwise, when ``margin_gated`` is True
    (default), the penalty is only applied to docs where the negative signal
    dominates the positive signal (``max_neg_score(doc) > pos_score(doc)``) —
    i.e. the doc looks more like the distractor than the intent. Strongly
    relevant docs that merely happen to be topically adjacent to a distractor
    are left unpenalized.
    """
    reranked: Dict[str, List[Tuple[str, float]]] = {}

    for qid in original_qids:
        orig_scores: Dict[str, float] = {}
        for hit in original_hits.get(qid, []):
            orig_scores[hit.docid] = hit.score

        pos_scores: Dict[str, float] = {}
        for hit in positive_hits.get(qid, []):
            pos_scores[hit.docid] = hit.score

        # Plain dict (not defaultdict(float)): a genuinely negative similarity
        # (valid for dense cosine/inner-product) must not be clamped to 0 by a
        # max against a 0.0 seed. Docs with no negative hit keep penalty 0 via
        # the .get(docid, 0.0) lookups below. Negatives are grouped by exact
        # "{qid}_neg{i}" suffix (regex), not a startswith prefix, to avoid
        # cross-query contamination for string/underscore qids.
        neg_scores: Dict[str, float] = {}
        for neg_qid, hits in negative_hits.items():
            m = _NEG_QID_RE.match(neg_qid)
            if m is None or m.group(1) != qid:
                continue
            for hit in hits:
                if hit.docid not in neg_scores or hit.score > neg_scores[hit.docid]:
                    neg_scores[hit.docid] = hit.score

        if normalize_scores:
            # Normalize each signal independently (negatives after the max
            # aggregation above). Docs absent from a run keep the .get default
            # of 0.0, which equals the normalized minimum, so lookups stay
            # consistent with the scaled distributions.
            orig_scores = _minmax_normalize(orig_scores)
            pos_scores = _minmax_normalize(pos_scores)
            neg_scores = _minmax_normalize(neg_scores)

        # Rerank the original candidate set only (see docstring): positive-only
        # docs are excluded so contrastive stays a permutation of original.
        scored = []
        for docid, orig in orig_scores.items():
            # The 0.0 fallbacks fire only in top-k mode, for original docs the
            # pos/neg query did not retrieve. In full-original mode (score maps
            # from dense_score_original_set) every original doc has a true
            # pos/neg score, so no defaulting occurs.
            pos = pos_scores.get(docid, 0.0)
            neg = neg_scores.get(docid, 0.0)
            neg = gate_negative(neg, pos, margin_gated)
            score = orig - alpha * neg + beta * pos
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
