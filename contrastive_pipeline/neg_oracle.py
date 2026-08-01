"""
Oracle negative-query experiment.

For each query, find the top-ranked non-relevant documents from the original
retrieval run, generate a synthetic query from each using docT5query or an LLM,
then retrieve with those oracle-negative queries using both BM25 and dense.

Pipeline:
  1. Load run_original.txt and qrels.
  2. For each query, pick top-k docs that are non-relevant under the
     "unjudged == non-relevant" convention: qrel==0 or absent from qrels.
  3. Fetch document text from the Pyserini Lucene index.
  4. Generate a query per document using docT5query (T5) or an LLM.
  5. Retrieve with BM25 and dense (Faiss) searchers.
  6. Save run files under <experiment_dir>/oracle_neg/.

Usage:
    python -m contrastive_pipeline.neg_oracle experiments/dl19_contrastive_qr_dense

    python -m contrastive_pipeline.neg_oracle experiments/dl19_contrastive_qr_dense \\
        --top-k 5 --num-queries-per-doc 3 --device cuda:0

    # LLM mode:
    python -m contrastive_pipeline.neg_oracle experiments/dl19_contrastive_qr_dense \\
        --generator llm --llm-model gpt-4o-mini --num-queries-per-doc 3
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import querygym as qg

from .analysis import RunEntries, load_qrels_from_pyserini, load_run
from .config import DEFAULT_BGE_QUERY_PREFIX, DEFAULT_DENSE_ENCODER
from .evaluation import evaluate_run_file
from .retrieval import batch_retrieve, init_searcher, resolve_retriever_config, write_run_file

log = logging.getLogger(__name__)

# Recovers the parent qid from an oracle-negative qid "{qid}_neg{i}" via
# exact suffix match, so grouping is not bounded by top_k (num-queries-per-doc>1
# pushes i past top_k).
_ORACLE_NEG_RE = re.compile(r"^(.+)_neg\d+$")

# ── Doc text fetching ───────────────────────────────────────────────────────

def fetch_doc_texts(
    docids: List[str],
    index_name: str,
) -> Dict[str, str]:
    """Fetch document text for each docid from a Pyserini Lucene index.

    The searcher is created locally and its reference dropped (``del``) before
    returning, ahead of long-running T5 inference. This only releases the Python
    reference — it does not shut down the process-global JVM (pyjnius has no
    clean shutdown).
    """
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher.from_prebuilt_index(index_name)
    texts: Dict[str, str] = {}
    for docid in docids:
        doc = searcher.doc(docid)
        if doc is None:
            log.warning("Doc %s not found in index %s", docid, index_name)
            continue
        raw = json.loads(doc.raw())
        texts[docid] = raw.get("contents", "")
    del searcher
    return texts


# ── Top non-relevant doc selection ──────────────────────────────────────────

def find_top_nonrelevant_docs(
    run: RunEntries,
    qrels: Dict[str, Dict[str, int]],
    qids: List[str],
    top_k: int = 3,
) -> Dict[str, List[Tuple[str, int, float]]]:
    """
    For each query, return the top-k highest-ranked non-relevant documents.

    A doc counts as non-relevant if it is absent from qrels (unjudged) OR has
    qrel == 0. Only docs with an explicit positive judgment (qrel > 0) are
    excluded. Returns {qid: [(docid, rank, score), ...]}.
    """
    result: Dict[str, List[Tuple[str, int, float]]] = {}
    short = 0
    n_unjudged = 0
    n_judged_zero = 0
    for qid in qids:
        entries = run.get(qid, [])
        qrel_map = qrels.get(qid, {})
        non_rel = []
        for docid, rank, score in entries:
            # Unjudged (missing) and judged-0 both qualify. Equivalent to
            # qrel_map.get(docid, 0) == 0, but spelled out for clarity.
            if docid not in qrel_map:
                non_rel.append((docid, rank, score))
                n_unjudged += 1
            elif qrel_map[docid] == 0:
                non_rel.append((docid, rank, score))
                n_judged_zero += 1
            else:
                continue
            if len(non_rel) >= top_k:
                break
        if len(non_rel) < top_k:
            short += 1
        result[qid] = non_rel
    log.info(
        "Oracle non-rel sources: %d unjudged + %d judged-qrel=0 "
        "(across selected top-k slots)",
        n_unjudged, n_judged_zero,
    )
    if short:
        log.warning(
            "%d/%d queries have < top_k=%d non-relevant docs in the run; "
            "fewer oracle negatives for those.", short, len(qids), top_k,
        )
    return result


# ── Doc2Query generation ───────────────────────────────────────────────────

def generate_queries_from_docs(
    doc_texts: Dict[str, str],
    num_queries: int = 1,
    model_name: str = "doc2query/msmarco-t5-base-v1",
    device: str = "cpu",
    seed: Optional[int] = None,
    max_input_length: int = 320,
    max_output_length: int = 64,
) -> Dict[str, List[str]]:
    """
    Generate queries for each document using docT5query.
    Returns {docid: [query1, query2, ...]}.
    """
    import torch
    from transformers import T5ForConditionalGeneration, T5Tokenizer, set_seed

    if seed is not None:
        set_seed(seed)  # reproducible sampling (do_sample=True) for the oracle probe

    log.info("Loading doc2query model: %s (device=%s, seed=%s)", model_name, device, seed)
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.to(device)
    model.eval()

    generated: Dict[str, List[str]] = {}
    total = len(doc_texts)
    for idx, (docid, text) in enumerate(doc_texts.items(), 1):
        if not text.strip():
            log.warning("Empty text for doc %s, skipping", docid)
            continue
        input_ids = tokenizer.encode(
            text, max_length=max_input_length, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_length=max_output_length,
                do_sample=True,
                top_p=0.95,
                num_return_sequences=num_queries,
            )
        queries = [tokenizer.decode(o, skip_special_tokens=True) for o in outputs]
        generated[docid] = queries
        if idx % 10 == 0 or idx == total:
            log.info("  doc2query progress: %d / %d", idx, total)
    return generated


# ── LLM-based Doc2Query generation ─────────────────────────────────────────

_LLM_DOC2QUERY_SYSTEM = (
    "You are a query generation expert. Given a document passage, generate "
    "realistic search queries that a user might issue to find this document. "
    "Respond ONLY with a JSON object — no markdown fences, no commentary."
)

_LLM_DOC2QUERY_TEMPLATE = (
    "Generate {num_queries} diverse, realistic search {query_word} that a user "
    "would type into a search engine to find the following document. Each query "
    "should be concise (5-15 words) and capture a different aspect or angle of "
    "the document content.\n\n"
    "Document:\n\"\"\"\n{document}\n\"\"\"\n\n"
    "Respond ONLY with a JSON object:\n"
    '{{\"queries\": [\"<query 1>\", \"<query 2>\", ...]}}'
)


def generate_queries_from_docs_llm(
    doc_texts: Dict[str, str],
    num_queries: int = 1,
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 256,
    max_doc_chars: int = 1500,
) -> Dict[str, List[str]]:
    """
    Generate queries for each document using an LLM (OpenAI-compatible API).
    Same calling convention as contrastive_qr.py's self.llm.chat().
    Returns {docid: [query1, query2, ...]}.
    """
    llm = qg.OpenAICompatibleClient(model=model, base_url=base_url, api_key=api_key)

    query_word = "query" if num_queries == 1 else "queries"
    generated: Dict[str, List[str]] = {}
    total = len(doc_texts)

    for idx, (docid, text) in enumerate(doc_texts.items(), 1):
        if not text.strip():
            log.warning("Empty text for doc %s, skipping", docid)
            continue

        truncated = " ".join(text.split())[:max_doc_chars]
        prompt = _LLM_DOC2QUERY_TEMPLATE.format(
            num_queries=num_queries,
            query_word=query_word,
            document=truncated,
        )
        msgs = [
            {"role": "system", "content": _LLM_DOC2QUERY_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        raw = llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)

        queries = _parse_llm_queries(raw, num_queries)
        if queries:
            generated[docid] = queries
        else:
            log.warning("Failed to parse LLM output for doc %s: %s", docid, raw[:200])

        if idx % 10 == 0 or idx == total:
            log.info("  llm doc2query progress: %d / %d", idx, total)

    return generated


def _parse_llm_queries(raw: str, expected: int) -> List[str]:
    """Parse LLM JSON response into list of query strings."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        obj = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        start = cleaned.find("{")
        if start == -1:
            return []
        try:
            obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except (json.JSONDecodeError, ValueError):
            return []

    if isinstance(obj, dict):
        queries = obj.get("queries", [])
        if isinstance(queries, list):
            return [str(q).strip() for q in queries if str(q).strip()]
    return []


# ── Build oracle negative QueryItems ────────────────────────────────────────

def build_oracle_neg_queries(
    top_nonrel: Dict[str, List[Tuple[str, int, float]]],
    doc_queries: Dict[str, List[str]],
) -> Tuple[List[qg.QueryItem], List[Dict[str, Any]]]:
    """
    Build QueryItem list from generated queries.
    Each item has qid = "{original_qid}_neg{i}" so it can be used directly by
    the main pipeline's contrastive_rerank (which expects _neg\\d+ suffix).
    Also returns metadata records for saving.
    """
    items: List[qg.QueryItem] = []
    records: List[Dict[str, Any]] = []

    for qid, docs in sorted(top_nonrel.items()):
        i = 0
        for docid, rank, score in docs:
            for query_text in doc_queries.get(docid, []):
                if not query_text or not query_text.strip():
                    continue
                neg_qid = f"{qid}_neg{i}"
                items.append(qg.QueryItem(neg_qid, query_text.strip()))
                records.append({
                    "qid": qid,
                    "neg_qid": neg_qid,
                    "source_docid": docid,
                    "source_rank": rank,
                    "source_score": score,
                    "generated_query": query_text.strip(),
                })
                i += 1

    return items, records


# ── Run-file remapping for evaluation ───────────────────────────────────

def _remap_oracle_neg_run(
    run_path: Path,
    output_path: Path,
    top_k: int,
) -> None:
    """
    Remap oracle neg qids back to original qids for trec_eval.

    Multiple oracle neg queries per original qid exist ({qid}_neg0, ...).
    We keep the best-scoring doc per (original_qid, docid) across all neg indices.
    """
    from collections import defaultdict

    hits_by_qid: Dict[str, Dict[str, Tuple[float, str]]] = defaultdict(dict)
    with open(run_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            neg_qid, _, docid, rank, score, run_name = parts[:6]
            m = _ORACLE_NEG_RE.match(neg_qid)
            if m is None:
                continue
            orig_qid = m.group(1)
            s = float(score)
            if docid not in hits_by_qid[orig_qid] or s > hits_by_qid[orig_qid][docid][0]:
                hits_by_qid[orig_qid][docid] = (s, run_name)

    # Write remapped run, sorted by score per qid
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for qid in sorted(hits_by_qid):
            scored = sorted(hits_by_qid[qid].items(), key=lambda x: x[1][0], reverse=True)
            for rank, (docid, (score, run_name)) in enumerate(scored, 1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {run_name}\n")


# ── Main pipeline ───────────────────────────────────────────────────────────

def run_oracle_neg(
    experiment_dir: Path,
    top_k: int = 3,
    num_queries_per_doc: int = 1,
    doc2query_model: str = "doc2query/msmarco-t5-base-v1",
    device: str = "cpu",
    dense_encoder: Optional[str] = None,
    encoder_device: str = "cpu",
    faiss_device: str = "cpu",
    retrieval_k: int = 1000,
    threads: int = 16,
    contrastive_alpha: float = 1.0,
    seed: Optional[int] = None,
    generator: str = "doc2query",
    llm_model: str = "gpt-4o-mini",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_temperature: float = 0.7,
    llm_max_tokens: int = 256,
) -> Path:
    """
    Run the oracle negative experiment for a ContrastiveQR experiment directory.

    Returns the output directory containing run files and metadata.
    """
    experiment_dir = Path(experiment_dir).resolve()
    summary_path = experiment_dir / "pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")

    with open(summary_path) as f:
        summary = json.load(f)

    qrels_name = summary["qrels"]
    lexical_index = summary["retrieval"]["lexical_index"]
    encoder = dense_encoder or summary["retrieval"].get("encoder") or DEFAULT_DENSE_ENCODER
    source_retriever = summary["retrieval"].get("retriever", "bm25")

    gen_model = llm_model if generator == "llm" else doc2query_model
    # Sanitize model name for filesystem (e.g. "doc2query/msmarco-t5-base-v1" -> "msmarco-t5-base-v1")
    gen_model_slug = gen_model.replace("/", "_").replace("\\", "_")
    output_dir = experiment_dir / f"oracle_neg_{generator}_{gen_model_slug}"
    output_dir.mkdir(parents=True, exist_ok=True)
    queries_dir = output_dir / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    log.info("Oracle negative experiment")
    log.info("  experiment : %s", experiment_dir.name)
    log.info("  top_k      : %d non-rel docs per query", top_k)
    log.info("  generator  : %s", generator)
    if generator == "llm":
        log.info("  llm_model  : %s", llm_model)
    else:
        log.info("  doc2query  : %s", doc2query_model)
    log.info("  qrels      : %s", qrels_name)

    # Step 1: Load original run and qrels
    run_original_path = experiment_dir / "runs" / "run_original.txt"
    if not run_original_path.exists():
        raise FileNotFoundError(f"Missing {run_original_path}")

    original_run = load_run(run_original_path)
    qrels = load_qrels_from_pyserini(qrels_name)
    qids = sorted(original_run.keys())
    log.info("  queries    : %d", len(qids))

    # Step 2: Find top non-relevant docs
    top_nonrel = find_top_nonrelevant_docs(original_run, qrels, qids, top_k=top_k)
    all_docids = list({docid for docs in top_nonrel.values() for docid, _, _ in docs})
    log.info("  unique non-rel docs: %d", len(all_docids))

    # Step 3: Fetch document texts
    log.info("  fetching doc texts from index: %s", lexical_index)
    doc_texts = fetch_doc_texts(all_docids, lexical_index)
    log.info("  fetched %d / %d docs", len(doc_texts), len(all_docids))

    # Step 4: Generate queries
    t0 = time.time()
    if generator == "llm":
        doc_queries = generate_queries_from_docs_llm(
            doc_texts,
            num_queries=num_queries_per_doc,
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key,
            temperature=llm_temperature,
            max_tokens=llm_max_tokens,
        )
        log.info("  LLM generated for %d docs in %.1fs", len(doc_queries), time.time() - t0)
    else:
        doc_queries = generate_queries_from_docs(
            doc_texts,
            num_queries=num_queries_per_doc,
            model_name=doc2query_model,
            device=device,
            seed=seed,
        )
        log.info("  doc2query generated for %d docs in %.1fs", len(doc_queries), time.time() - t0)

    # Build query items
    neg_items, neg_records = build_oracle_neg_queries(top_nonrel, doc_queries)
    log.info("  oracle negative queries: %d", len(neg_items))

    # Save queries in pipeline-compatible structure (queries/ directory)
    qg.DataLoader.save_queries(neg_items, queries_dir / "negative_queries.tsv")

    # Save original queries so the directory is self-contained
    original_items = [qg.QueryItem(qid, "") for qid in qids]
    orig_queries_path = experiment_dir / "queries" / "original_queries.tsv"
    if orig_queries_path.exists():
        original_items = qg.load_queries(str(orig_queries_path))
    qg.DataLoader.save_queries(original_items, queries_dir / "original_queries.tsv")

    # Write contrastive_records.jsonl (needed for mode detection by the pipeline)
    orig_text_map = {q.qid: q.text for q in original_items}
    neg_by_qid: Dict[str, List[str]] = {}
    for rec in neg_records:
        neg_by_qid.setdefault(rec["qid"], []).append(rec["generated_query"])
    with open(queries_dir / "contrastive_records.jsonl", "w") as f:
        for qid in qids:
            crec = {
                "qid": qid,
                "original": orig_text_map.get(qid, ""),
                "mode": "dense",
                "positive_query": "",
                "negative_queries": neg_by_qid.get(qid, []),
            }
            f.write(json.dumps(crec, ensure_ascii=False) + "\n")

    # Also save detailed oracle neg metadata
    with open(queries_dir / "oracle_neg_records.jsonl", "w") as f:
        for rec in neg_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Step 5: Retrieve with BM25
    log.info("  BM25 retrieval (index=%s)", lexical_index)
    bm25_cfg = resolve_retriever_config(
        retriever="bm25",
        lexical_index=lexical_index,
        bm25_k1=summary["retrieval"].get("bm25_k1") or 0.9,
        bm25_b=summary["retrieval"].get("bm25_b") or 0.4,
        dense_index=None, encoder=None,
        encoder_device="cpu", faiss_device="cpu",
        query_prefix=None, l2_norm=True,
    )
    bm25_searcher = init_searcher(bm25_cfg)
    bm25_hits = batch_retrieve(bm25_searcher, neg_items, retrieval_k, threads)
    bm25_run_path = runs_dir / "run_oracle_neg_bm25.txt"
    write_run_file(bm25_hits, [q.qid for q in neg_items], bm25_run_path, run_name="OracleNeg-BM25")
    log.info("  BM25 run saved: %s", bm25_run_path)

    # Step 6: Retrieve with dense
    log.info("  Dense retrieval (encoder=%s)", encoder)
    query_prefix = summary["retrieval"].get("query_prefix")
    if query_prefix is None and "bge" in encoder.lower():
        query_prefix = DEFAULT_BGE_QUERY_PREFIX

    # summary["retrieval"]["index"] is only a dense (Faiss) index when the source
    # experiment was dense; for a BM25-origin experiment it is the lexical index,
    # so derive the dense index instead of mis-loading the lexical one.
    dense_index = summary["retrieval"].get("index") if source_retriever == "dense" else None
    if not dense_index:
        base = lexical_index[:-5] if lexical_index.endswith(".flat") else lexical_index
        dense_index = f"{base}.bge-base-en-v1.5"

    dense_cfg = resolve_retriever_config(
        retriever="dense",
        lexical_index=lexical_index,
        bm25_k1=0.9, bm25_b=0.4,
        dense_index=dense_index,
        encoder=encoder,
        encoder_device=encoder_device,
        faiss_device=faiss_device,
        query_prefix=query_prefix,
        l2_norm=summary["retrieval"].get("l2_norm", True),
    )
    dense_searcher = init_searcher(dense_cfg)
    dense_hits = batch_retrieve(dense_searcher, neg_items, retrieval_k, threads)
    dense_run_path = runs_dir / "run_oracle_neg_dense.txt"
    write_run_file(dense_hits, [q.qid for q in neg_items], dense_run_path, run_name="OracleNeg-Dense")
    log.info("  Dense run saved: %s", dense_run_path)

    # Step 7: Evaluate (remap oracle neg qids back to original qids)
    # Use the metric set and relevance level the main pipeline recorded for this
    # experiment, so oracle metrics match the rest of the pipeline. The old
    # hardcoded list computed map on BEIR (which drops it) and omitted recall.100,
    # and the missing relevance level meant -l 2 zeroed map/recall on binary qrels.
    # Older summaries without these keys fall back to a binary default.
    metric_names = summary.get("eval_metrics") or ["ndcg_cut.10", "recall.1000"]
    rel_level = int(summary.get("relevance_level", 1))
    if "eval_metrics" not in summary:
        log.warning(
            "pipeline_summary.json has no eval_metrics; using fallback %s (rel_level=%d). "
            "Re-run the main pipeline to record the exact metric set/level.",
            metric_names, rel_level,
        )

    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_results: Dict[str, Dict[str, float]] = {}
    for label, run_path in [("bm25", bm25_run_path), ("dense", dense_run_path)]:
        remapped_path = eval_dir / f"run_oracle_neg_{label}_remapped.txt"
        _remap_oracle_neg_run(run_path, remapped_path, top_k)
        if remapped_path.stat().st_size > 0:
            metrics = evaluate_run_file(
                remapped_path, qrels_name, metric_names,
                eval_dir / label, f"oracle_neg_{label}",
                rel_level=rel_level,
            )
            eval_results[label] = metrics
            log.info("  oracle_neg (%s):", label)
            for k, v in sorted(metrics.items()):
                log.info("    %-20s: %.4f", k, v)

    # Step 8: Contrastive reranking (positive - alpha * oracle_negative)
    positive_run_path = experiment_dir / "runs" / "run_positive.txt"
    contrastive_eval: Dict[str, Dict[str, float]] = {}
    if positive_run_path.exists() and contrastive_alpha > 0:
        from .analysis import load_run as _load_run

        log.info("Step 8: Contrastive reranking (alpha=%.2f)", contrastive_alpha)
        pos_run = _load_run(positive_run_path)

        max_pool = max((len(v) for v in pos_run.values()), default=0)
        if max_pool < retrieval_k:
            log.warning(
                "Positive pool depth (max %d docs/query) < retrieval_k (%d): oracle "
                "contrastive recall is capped by run_positive.txt's depth.",
                max_pool, retrieval_k,
            )

        for label, neg_run_path in [("bm25", bm25_run_path), ("dense", dense_run_path)]:
            if label != source_retriever:
                # run_positive.txt is on the source retriever's score scale;
                # subtracting another retriever's scores mixes incomparable units
                # (BM25 ~5-40 vs cosine ~[0,1]). Skip the scale mismatch.
                log.info("  skipping %s oracle-contrastive (positive run is %s-scaled)",
                         label, source_retriever)
                continue
            neg_run = _load_run(neg_run_path)

            # Build max neg score per (original_qid, docid)
            neg_scores_by_qid: Dict[str, Dict[str, float]] = {}
            for neg_qid, entries in neg_run.items():
                m = _ORACLE_NEG_RE.match(neg_qid)
                if m is None:
                    continue
                orig_qid = m.group(1)
                qmap = neg_scores_by_qid.setdefault(orig_qid, {})
                for docid, _rank, score in entries:
                    qmap[docid] = max(qmap.get(docid, 0.0), score)

            # Rerank: pos_score - alpha * max_neg_score
            contrastive_run_path = runs_dir / f"run_oracle_contrastive_{label}.txt"
            with open(contrastive_run_path, "w") as f:
                for qid in sorted(pos_run):
                    neg_map = neg_scores_by_qid.get(qid, {})
                    scored = []
                    for docid, _rank, pos_score in pos_run[qid]:
                        penalty = contrastive_alpha * neg_map.get(docid, 0.0)
                        scored.append((docid, pos_score - penalty))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    for rank, (docid, score) in enumerate(scored[:retrieval_k], 1):
                        f.write(f"{qid} Q0 {docid} {rank} {score:.6f} OracleContrastive\n")

            log.info("  contrastive run saved (%s): %s", label, contrastive_run_path)

            # Evaluate contrastive run
            c_metrics = evaluate_run_file(
                contrastive_run_path, qrels_name, metric_names,
                eval_dir / f"contrastive_{label}", f"oracle_contrastive_{label}",
                rel_level=rel_level,
            )
            contrastive_eval[label] = c_metrics
            log.info("  oracle_contrastive (%s):", label)
            for k, v in sorted(c_metrics.items()):
                log.info("    %-20s: %.4f", k, v)
    else:
        if not positive_run_path.exists():
            log.warning("No run_positive.txt found; skipping contrastive reranking")

    # Save experiment metadata
    meta: Dict[str, Any] = {
        "experiment": experiment_dir.name,
        "qrels": qrels_name,
        "top_k_nonrel": top_k,
        "num_queries_per_doc": num_queries_per_doc,
        "generator": generator,
        "doc2query_model": doc2query_model if generator == "doc2query" else None,
        "llm_model": llm_model if generator == "llm" else None,
        "seed": seed,
        "num_queries": len(qids),
        "num_unique_nonrel_docs": len(all_docids),
        "num_oracle_neg_queries": len(neg_items),
        "retrieval_k": retrieval_k,
        "bm25_index": lexical_index,
        "dense_index": dense_index,
        "dense_encoder": encoder,
        "contrastive_alpha": contrastive_alpha,
        "runs": {
            "bm25": str(bm25_run_path),
            "dense": str(dense_run_path),
            # Only the source-retriever contrastive run is produced (same scale).
            "contrastive": str(runs_dir / f"run_oracle_contrastive_{source_retriever}.txt"),
        },
        "metrics": eval_results,
        "contrastive_metrics": contrastive_eval,
    }
    with open(output_dir / "oracle_neg_summary.json", "w") as f:
        json.dump(meta, f, indent=2)

    log.info("Oracle neg experiment complete: %s", output_dir)
    return output_dir


# ── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Oracle negative-query experiment: generate queries from top non-relevant docs, then retrieve",
    )
    p.add_argument("experiment_dir", type=Path, help="Experiment directory with runs/run_original.txt")
    p.add_argument("--top-k", type=int, default=3, help="Top-k non-relevant docs per query (default: 3)")
    p.add_argument(
        "--num-queries-per-doc", type=int, default=1,
        help="Number of queries to generate per document (default: 1)",
    )
    p.add_argument(
        "--generator", choices=["doc2query", "llm"], default="doc2query",
        help="Query generation method: 'doc2query' (T5) or 'llm' (OpenAI-compatible API)",
    )
    # doc2query options
    p.add_argument(
        "--doc2query-model", default="doc2query/msmarco-t5-base-v1",
        help="HuggingFace doc2query model (default: doc2query/msmarco-t5-base-v1)",
    )
    p.add_argument("--device", default=None, help="Device for doc2query inference (default: cuda:0 if available else cpu)")
    # LLM options
    p.add_argument("--llm-model", default="gpt-4o-mini", help="LLM model name for --generator llm (default: gpt-4o-mini)")
    p.add_argument("--llm-base-url", default=None, help="Base URL for LLM API (default: OPENAI_BASE_URL env)")
    p.add_argument("--llm-api-key", default=None, help="API key for LLM (default: OPENAI_API_KEY env)")
    p.add_argument("--llm-temperature", type=float, default=0.7, help="LLM temperature (default: 0.7)")
    p.add_argument("--llm-max-tokens", type=int, default=256, help="LLM max output tokens (default: 256)")
    # Retrieval options
    p.add_argument("--encoder", help=f"Dense query encoder (default: {DEFAULT_DENSE_ENCODER})")
    p.add_argument("--encoder-device", default=None, help="Device for dense query encoder (default: cuda:0 if available else cpu)")
    p.add_argument("--faiss-device", default="cpu", help="Device for Faiss search")
    p.add_argument("--alpha", type=float, default=1.0, help="Contrastive reranking weight (default: 1.0)")
    p.add_argument("--k", type=int, default=1000, help="Retrieval depth (default: 1000)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument(
        "--seed", type=int, default=42,
        help="Seed for docT5query sampling (reproducible by default; --seed -1 to disable)",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()

    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    # Default device: GPU if available, else CPU (avoids a hard crash on CPU-only nodes).
    if args.device is None or args.encoder_device is None:
        import torch
        default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        args.device = args.device or default_dev
        args.encoder_device = args.encoder_device or default_dev

    run_oracle_neg(
        experiment_dir=args.experiment_dir,
        top_k=args.top_k,
        num_queries_per_doc=args.num_queries_per_doc,
        doc2query_model=args.doc2query_model,
        device=args.device,
        dense_encoder=args.encoder,
        encoder_device=args.encoder_device,
        faiss_device=args.faiss_device,
        retrieval_k=args.k,
        threads=args.threads,
        contrastive_alpha=args.alpha,
        seed=(args.seed if args.seed is not None and args.seed >= 0 else None),
        generator=args.generator,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        llm_temperature=args.llm_temperature,
        llm_max_tokens=args.llm_max_tokens,
    )


if __name__ == "__main__":
    main()
