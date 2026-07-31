"""End-to-end ContrastiveQR pipeline: reformulate -> retrieve -> evaluate."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from .utils import create_output_dirs, format_time, get_dataset_config, save_config, setup_logging

from . import reformulation, retrieval
from .datasets import is_beir_dataset, load_queries, resolve_dataset_name
from .evaluation import evaluate_negative_queries, evaluate_run_file, print_metrics


def _resolve_dataset(
    args: argparse.Namespace,
    source_summary: Dict[str, Any],
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Resolve a registry config from CLI args or a prior experiment summary."""
    dataset_input = args.dataset
    if not dataset_input and source_summary:
        dataset_input = source_summary.get("dataset") or source_summary.get("dataset_cli")

    if dataset_input:
        resolved = resolve_dataset_name(dataset_input, args.registry_path)
        return resolved, get_dataset_config(resolved, args.registry_path)

    if args.index_name:
        return None, {}

    raise ValueError(
        "Provide --dataset (or --reformulated-from with a pipeline_summary.json "
        "recording the dataset), or pass --index-name and --qrels-name."
    )


def _resolve_eval_config(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
) -> Tuple[str, str, float, float, List[str], int]:
    """Return (lexical_index, qrels_name, bm25_k1, bm25_b, eval_metrics, rel_level)."""
    if cfg:
        rel_level = (
            args.relevance_level
            if args.relevance_level is not None
            else int(cfg.get("relevance_level", 1))
        )
        # An explicitly-set CLI BM25 weight overrides the registry default;
        # otherwise the registry value is used (CLI defaults are None).
        bm25_k1 = args.bm25_k1 if args.bm25_k1 is not None else cfg["bm25_weights"]["k1"]
        bm25_b = args.bm25_b if args.bm25_b is not None else cfg["bm25_weights"]["b"]
        if args.bm25_k1 is not None or args.bm25_b is not None:
            logging.info("Overriding registry BM25 weights with CLI: k1=%s b=%s", bm25_k1, bm25_b)
        qrels_cfg = cfg["qrels"]
        if "file" in qrels_cfg:
            from .utils import resolve_data_path
            qrels_source = str(resolve_data_path(qrels_cfg["file"], args.registry_path))
        else:
            qrels_source = qrels_cfg["name"]
        return (
            cfg["index"]["name"],
            qrels_source,
            bm25_k1,
            bm25_b,
            cfg["output"]["eval_metrics"],
            rel_level,
        )
    if not args.index_name:
        raise ValueError("--index-name required when --dataset is not set")
    if not args.qrels_name:
        raise ValueError(
            "--qrels-name is required with --index-name (and no --dataset): "
            "a raw index has no qrels to infer. Previously this silently "
            "defaulted to dl19-passage, mis-evaluating other corpora."
        )
    rel_level = args.relevance_level if args.relevance_level is not None else 1
    return (
        args.index_name,
        args.qrels_name,
        args.bm25_k1 if args.bm25_k1 is not None else 0.9,
        args.bm25_b if args.bm25_b is not None else 0.4,
        ["map", "ndcg_cut.10", "recall.1000"],
        rel_level,
    )


def _write_summary_json(
    base_dir: Path,
    args: argparse.Namespace,
    resolved_dataset: Optional[str],
    lexical_index: str,
    qrels_name: str,
    retriever_cfg,
    reformulation_mode: str,
    reformulation_source_dir: Optional[Path],
    source_summary: Dict[str, Any],
    positive,
    negative,
    original_qids: List[str],
    runs: Dict[str, Optional[str]],
    orig_metrics: Dict[str, float],
    pos_metrics: Dict[str, float],
    neg_summary: Dict[str, Any],
    contrastive_metrics: Dict[str, float],
    eval_metrics: List[str],
    rel_level: int,
    token_usage: Optional[Dict[str, Any]] = None,
) -> None:
    reformulation_meta: Dict[str, Any] = {
        "skipped": args.skip_reformulate,
        "mode": reformulation_mode,
    }
    if not args.skip_reformulate and reformulation_mode == "dense":
        reformulation_meta["positive_method"] = args.positive_method
        reformulation_meta["anchor_original"] = bool(
            getattr(args, "anchor_original", False)
        )
    if not args.skip_reformulate and (
        getattr(args, "prf_grounded", False)
        or getattr(args, "positive_method", "prompt") == "prf"
    ):
        if getattr(args, "prf_grounded", False):
            reformulation_meta["prf_grounded"] = True
        if getattr(args, "positive_method", "prompt") == "prf":
            reformulation_meta["prf_positive"] = True
            reformulation_meta["prf_positive_k"] = int(
                getattr(args, "prf_positive_k", 3)
            )
        reformulation_meta["prf_k"] = args.prf_k
    if args.skip_reformulate and reformulation_source_dir:
        reformulation_meta["source_dir"] = str(reformulation_source_dir)
        if source_summary.get("model"):
            reformulation_meta["source_model"] = source_summary["model"]
        if args.reformulated_from:
            reformulation_meta["copied_from"] = str(Path(args.reformulated_from).resolve())
        if getattr(args, "positive_reformulated_from", None):
            reformulation_meta["positive_source_dir"] = str(
                Path(args.positive_reformulated_from).resolve()
            )
        if getattr(args, "negative_reformulated_from", None):
            reformulation_meta["negative_source_dir"] = str(
                Path(args.negative_reformulated_from).resolve()
            )

    summary = {
        "dataset": resolved_dataset or args.dataset,
        "dataset_cli": args.dataset,
        "reformulation": reformulation_meta,
        "retrieval": {
            "retriever": retriever_cfg.retriever,
            "index": retriever_cfg.index_name,
            "lexical_index": lexical_index,
            "encoder": retriever_cfg.encoder,
            "encoder_device": retriever_cfg.encoder_device,
            "faiss_device": retriever_cfg.faiss_device,
            "query_prefix": retriever_cfg.query_prefix,
            "l2_norm": retriever_cfg.l2_norm,
            "bm25_k1": retriever_cfg.bm25_k1,
            "bm25_b": retriever_cfg.bm25_b,
        },
        "qrels": qrels_name,
        "eval_metrics": eval_metrics,
        "relevance_level": rel_level,
        "model": args.model,
        "num_queries": len(original_qids),
        "num_positive": len(positive),
        "num_negative": len(negative),
        "reformulation_mode": reformulation_mode,
        "contrastive_lambda": args.contrastive_lambda,
        "margin_gated_penalty": args.margin_gated_penalty,
        "penalty_mode": args.penalty_mode,
        "relative_pos_floor": getattr(args, "relative_pos_floor", None),
        "fusion": getattr(args, "fusion", "additive"),
        "interp_alpha": getattr(args, "interp_alpha", 1.0),
        "normalize_contrastive_scores": args.normalize_contrastive_scores,
        "score_all_original": args.score_all_original,
        "original_metrics": orig_metrics,
        "positive_metrics": pos_metrics,
        "boolean_metrics": pos_metrics if reformulation_mode == "sparse" else {},
        "negative_metrics": neg_summary,
        "contrastive_metrics": contrastive_metrics,
        "runs": runs,
    }
    if token_usage is not None:
        summary["token_usage"] = token_usage
    elif source_summary.get("token_usage"):
        # Preserve API/estimated usage when reusing a prior reformulation.
        summary["token_usage"] = source_summary["token_usage"]
    save_config(summary, base_dir / "pipeline_summary.json")


def _write_summary_txt(
    base_dir: Path,
    args: argparse.Namespace,
    resolved_dataset: Optional[str],
    retriever_cfg,
    reformulation_mode: str,
    original_qids: List[str],
    orig_metrics: Dict[str, float],
    pos_metrics: Dict[str, float],
    neg_summary: Dict[str, Any],
    contrastive_metrics: Dict[str, float],
) -> None:
    with open(base_dir / "pipeline_summary.txt", "w") as f:
        f.write("ContrastiveQR Pipeline Summary\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Queries      : {len(original_qids)}\n")
        if resolved_dataset:
            f.write(f"Dataset      : {resolved_dataset}\n")
        f.write(f"Model        : {args.model}\n")
        f.write(f"Reformulation: {reformulation_mode}\n")
        f.write(f"Retriever    : {retriever_cfg.retriever}\n")
        f.write(f"Index        : {retriever_cfg.index_name}\n")
        if retriever_cfg.encoder:
            f.write(f"Encoder      : {retriever_cfg.encoder}\n")

        f.write("\nOriginal metrics (baseline):\n")
        for k, v in sorted(orig_metrics.items()):
            f.write(f"  {k:25s}: {v:.4f}\n")

        label = "Boolean query metrics" if reformulation_mode == "sparse" else "Positive metrics"
        f.write(f"\n{label}:\n")
        for k, v in sorted(pos_metrics.items()):
            f.write(f"  {k:25s}: {v:.4f}\n")

        if neg_summary.get("averaged"):
            f.write("\nNegative metrics (averaged, remapped to original qids):\n")
            for k, v in sorted(neg_summary["averaged"].items()):
                f.write(f"  {k:25s}: {v:.4f}\n")

        if contrastive_metrics:
            mode = getattr(args, "penalty_mode", "max")
            if mode == "relative":
                floor = getattr(args, "relative_pos_floor", None)
                extra = ", relative(max(0,neg-pos))"
                if floor is not None:
                    extra += f", pos_floor={floor:g}"
            else:
                extra = ""
            f.write(
                f"\nContrastive metrics (lambda={args.contrastive_lambda}, "
                f"penalty={mode}{extra}):\n"
            )
            for k, v in sorted(contrastive_metrics.items()):
                f.write(f"  {k:25s}: {v:.4f}\n")


def run_pipeline(args: argparse.Namespace) -> None:
    load_dotenv()
    output_dir = Path(args.output_dir)
    dirs = create_output_dirs(output_dir)
    setup_logging(dirs["logs"], args.log_level, log_to_file=True)

    # Resolve where prior reformulations live (for --skip-reformulate).
    reformulation_source_dir: Optional[Path] = None
    positive_source_dir: Optional[Path] = None
    negative_source_dir: Optional[Path] = None
    source_summary: Dict[str, Any] = {}
    if args.skip_reformulate:
        reformulation_source_dir = reformulation.resolve_reformulation_experiment_dir(
            args.reformulated_from, output_dir
        )
        source_summary = reformulation.load_source_pipeline_summary(reformulation_source_dir)
        # Per-split overrides: fall back to the shared --reformulated-from source.
        positive_source_dir = (
            reformulation.resolve_reformulation_experiment_dir(
                args.positive_reformulated_from, output_dir
            )
            if getattr(args, "positive_reformulated_from", None)
            else reformulation_source_dir
        )
        negative_source_dir = (
            reformulation.resolve_reformulation_experiment_dir(
                args.negative_reformulated_from, output_dir
            )
            if getattr(args, "negative_reformulated_from", None)
            else reformulation_source_dir
        )

    resolved_dataset, cfg = _resolve_dataset(args, source_summary)
    lexical_index, qrels_name, bm25_k1, bm25_b, eval_metrics, rel_level = _resolve_eval_config(
        args, cfg
    )
    token_usage_summary: Optional[Dict[str, Any]] = None

    retriever_cfg = retrieval.resolve_retriever_config(
        retriever=args.retriever,
        lexical_index=lexical_index,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        dense_index=args.dense_index,
        encoder=args.encoder,
        encoder_device=args.encoder_device,
        faiss_device=args.faiss_device,
        query_prefix=args.query_prefix,
        l2_norm=not args.no_l2_normalize,
    )
    reformulation_mode = reformulation.resolve_reformulation_mode(
        args.reformulation_mode, retriever_cfg.retriever
    )

    if args.score_all_original and retriever_cfg.retriever != "dense":
        raise ValueError(
            "--score-all-original requires --retriever dense: it reconstructs "
            "document vectors from the Faiss index to score the full orig∪pos "
            "candidate set. BM25 has no such per-doc vectors."
        )

    pipeline_start = time.time()
    logging.info("ContrastiveQR pipeline")
    logging.info("  output   : %s", output_dir)
    if resolved_dataset:
        logging.info("  dataset  : %s%s", resolved_dataset,
                     " (BEIR)" if is_beir_dataset(resolved_dataset) else "")
    logging.info("  mode     : %s", reformulation_mode)
    logging.info("  retriever: %s", retriever_cfg.retriever)
    logging.info("  index    : %s", retriever_cfg.index_name)
    if retriever_cfg.encoder:
        logging.info("  encoder  : %s", retriever_cfg.encoder)
    logging.info("  qrels    : %s", qrels_name)

    # Searcher / original hits may be produced early for PRF grounding (below)
    # and are then reused by Step 2 instead of re-running retrieval.
    searcher = None
    orig_hits: Optional[Dict[str, Any]] = None

    # --- Step 1: Reformulate (or load saved splits) ---
    if args.skip_reformulate:
        queries_dir = reformulation_source_dir / "queries"
        logging.info("Step 1: Loading saved query splits from %s", queries_dir)
        if positive_source_dir != reformulation_source_dir:
            logging.info("  positive split from: %s", positive_source_dir / "queries")
        if negative_source_dir != reformulation_source_dir:
            logging.info("  negative split from: %s", negative_source_dir / "queries")
        positive, negative, original, records, reformulation_mode = (
            reformulation.load_saved_query_splits(
                queries_dir,
                positive_dir=positive_source_dir / "queries",
                negative_dir=negative_source_dir / "queries",
            )
        )
        if source_summary.get("reformulation", {}).get("mode"):
            reformulation_mode = source_summary["reformulation"]["mode"]
        original_qids = [r["qid"] for r in records] if records else [q.qid for q in positive]
        logging.info("  loaded mode: %s", reformulation_mode)
    else:
        logging.info("Step 1: Reformulating queries (mode=%s)", reformulation_mode)
        queries, load_meta = load_queries(args.queries_file, args.dataset, args.registry_path)
        logging.info("  loaded %d queries from %s", len(queries), load_meta.get("source"))
        if load_meta.get("dataset"):
            resolved_dataset = load_meta["dataset"]
        original = queries

        # PRF snippets: needed for Phase I (--prf-grounded) and/or Phase II
        # positive expansion (--positive-method prf). Orig hits reused by Step 2.
        prf_ctx_map = None
        need_prf_snippets = (
            getattr(args, "prf_grounded", False)
            or getattr(args, "positive_method", "prompt") == "prf"
        )
        if need_prf_snippets:
            why = []
            if getattr(args, "prf_grounded", False):
                why.append("Phase I")
            if getattr(args, "positive_method", "prompt") == "prf":
                why.append("positive=prf")
            logging.info(
                "  PRF snippets: retrieving original top-%d docs for %s",
                args.prf_k,
                "+".join(why),
            )
            searcher = retrieval.init_searcher(retriever_cfg)
            orig_hits = retrieval.batch_retrieve(searcher, original, args.k, args.threads)
            doc_fetcher = retrieval.build_doc_fetcher(searcher, lexical_index)
            prf_ctx_map = retrieval.fetch_top_doc_snippets(
                doc_fetcher,
                orig_hits,
                [q.qid for q in original],
                args.prf_k,
                max_chars=args.prf_max_chars,
            )
            grounded = sum(1 for v in prf_ctx_map.values() if v)
            logging.info("  PRF context ready for %d/%d queries", grounded, len(original))

        t0 = time.time()
        results, token_usage = reformulation.reformulate_queries(
            queries, args.model, args.temperature, args.max_tokens, mode=reformulation_mode,
            positive_method=args.positive_method,
            prf_grounded=getattr(args, "prf_grounded", False),
            ctx_map=prf_ctx_map,
            anchor_original=getattr(args, "anchor_original", False),
            prf_positive_k=getattr(args, "prf_positive_k", 3),
        )
        token_usage_summary = token_usage.to_summary(len(queries))
        logging.info(
            "  LLM tokens: input=%d output=%d total=%d (avg total/query=%.2f)",
            token_usage_summary["input_tokens"],
            token_usage_summary["output_tokens"],
            token_usage_summary["total_tokens"],
            token_usage_summary["avg_total_per_query"],
        )
        logging.info("  reformulation done in %s", format_time(time.time() - t0))

        positive, negative, records, reformulation_mode = reformulation.split_positive_negative(
            results, mode=reformulation_mode
        )
        original_qids = [r["qid"] for r in records]

        reformulation.save_query_splits(
            dirs["queries"], original, positive, negative, records, results, reformulation_mode
        )
        if reformulation_mode == "sparse":
            logging.info("  boolean queries : %d", len(positive))
        else:
            logging.info("  positive queries: %d", len(positive))
            logging.info("  negative queries: %d", len(negative))

    if not positive:
        raise RuntimeError("No positive queries to retrieve")
    if not original:
        raise RuntimeError("No original queries to retrieve")

    # --- Step 2: Retrieve ---
    logging.info("Step 2: Retrieval (k=%d, threads=%d)", args.k, args.threads)
    # Reuse the searcher/original hits from PRF grounding when available.
    if searcher is None:
        searcher = retrieval.init_searcher(retriever_cfg)

    t0 = time.time()
    if orig_hits is None:
        orig_hits = retrieval.batch_retrieve(searcher, original, args.k, args.threads)
    if reformulation_mode == "sparse":
        # Sparse contrastive retrieval: build a real BooleanQuery (positive terms
        # SHOULD, negative keywords MUST_NOT) per query. The saved "(pos) NOT (neg)"
        # string is inert under Pyserini's bag-of-words search, so we drive
        # retrieval from the keyword lists instead. Same searcher -> same k1/b.
        sparse_queries = [
            (
                rec["qid"],
                str(rec.get("original", "")).split() + list(rec.get("positive_keywords", [])),
                list(rec.get("negative_keywords", [])),
            )
            for rec in records
        ]
        pos_hits = retrieval.bm25_boolean_search(searcher, sparse_queries, args.k)
        neg_hits = {}
    else:
        pos_hits = retrieval.batch_retrieve(searcher, positive, args.k, args.threads)
        neg_hits = retrieval.batch_retrieve(searcher, negative, args.k, args.threads) if negative else {}
    logging.info("  retrieval done in %s", format_time(time.time() - t0))

    run_original = dirs["runs"] / "run_original.txt"
    run_positive = dirs["runs"] / "run_positive.txt"
    run_negative = dirs["runs"] / "run_negative.txt"
    retrieval.write_run_file(orig_hits, [q.qid for q in original], run_original)
    retrieval.write_run_file(pos_hits, [q.qid for q in positive], run_positive)
    if negative:
        retrieval.write_run_file(neg_hits, [q.qid for q in negative], run_negative)

    run_contrastive = dirs["runs"] / "run_contrastive.txt"
    do_rerank = (
        reformulation_mode == "dense"
        and args.contrastive_lambda > 0
        and bool(negative)
    )
    if do_rerank:
        # Choose the pos/neg(/orig) score source for re-ranking. Default: the
        # pos/neg top-k retrieval hits (docs outside the top-k default to 0.0);
        # orig uses the original retrieval run as-is. Full-pool mode: exact
        # dense similarity of every orig∪pos candidate to pos/neg queries, AND
        # fill missing orig scores (pos-only docs) via dense sim to the
        # original query. Retrieval run files are left untouched for eval.
        rr_orig_hits, rr_pos_hits, rr_neg_hits = orig_hits, pos_hits, neg_hits
        if args.score_all_original:
            logging.info(
                "  scoring full orig∪pos set against orig/pos/neg queries "
                "(fill missing orig scores)"
            )
            t_score = time.time()
            rr_orig_hits, rr_pos_hits, rr_neg_hits = retrieval.dense_score_original_set(
                searcher,
                orig_hits,
                positive,
                negative,
                positive_hits=pos_hits,
                original=original,
            )
            retrieval.write_run_file(
                rr_orig_hits, original_qids,
                dirs["runs"] / "run_original_scored.txt", run_name="ContrastiveQR-origfull",
            )
            retrieval.write_run_file(
                rr_pos_hits, [q.qid for q in positive],
                dirs["runs"] / "run_positive_scored.txt", run_name="ContrastiveQR-posfull",
            )
            retrieval.write_run_file(
                rr_neg_hits, [q.qid for q in negative],
                dirs["runs"] / "run_negative_scored.txt", run_name="ContrastiveQR-negfull",
            )
            logging.info("  full-pool scoring done in %s", format_time(time.time() - t_score))
        reranked = retrieval.contrastive_rerank(
            rr_orig_hits,
            rr_pos_hits,
            rr_neg_hits,
            original_qids,
            args.contrastive_lambda,
            args.k,
            margin_gated=args.margin_gated_penalty,
            normalize_scores=args.normalize_contrastive_scores,
            penalty_mode=args.penalty_mode,
            fusion=getattr(args, "fusion", "additive"),
            interp_alpha=getattr(args, "interp_alpha", 1.0),
            relative_pos_floor=getattr(args, "relative_pos_floor", None),
        )
        retrieval.write_contrastive_run(reranked, original_qids, run_contrastive)
        if args.penalty_mode == "relative":
            floor = getattr(args, "relative_pos_floor", None)
            pen_desc = "relative(max(0,neg-pos))"
            if floor is not None:
                pen_desc += f",pos_floor={floor:g}"
        else:
            pen_desc = "margin-gated" if args.margin_gated_penalty else "ungated-max"
        fusion_desc = getattr(args, "fusion", "additive")
        if fusion_desc == "interpolate":
            fusion_desc += f"(alpha={args.interp_alpha:g})"
        logging.info(
            "  contrastive run saved (lambda=%.2f, %s, fusion=%s, pool=orig∪pos)",
            args.contrastive_lambda,
            pen_desc,
            fusion_desc,
        )
    elif reformulation_mode == "sparse":
        retrieval.write_run_file(
            pos_hits, [q.qid for q in positive], dirs["runs"] / "run_boolean.txt",
            run_name="ContrastiveQR-boolean",
        )
        logging.info("  boolean run saved (NOT clause embedded; no reranking)")

    runs = {
        "original": str(run_original),
        "positive": str(run_positive),
        "negative": str(run_negative) if negative else None,
        "boolean": str(dirs["runs"] / "run_boolean.txt") if reformulation_mode == "sparse" else None,
        # Gate on do_rerank, not file existence: a reused output dir may hold a
        # stale run_contrastive.txt from a prior λ/mode that this run did not
        # produce, which would otherwise be mislabeled as the current result.
        "contrastive": str(run_contrastive) if do_rerank else None,
        "original_scored": (
            str(dirs["runs"] / "run_original_scored.txt")
            if do_rerank and args.score_all_original else None
        ),
        "positive_scored": (
            str(dirs["runs"] / "run_positive_scored.txt")
            if do_rerank and args.score_all_original else None
        ),
        "negative_scored": (
            str(dirs["runs"] / "run_negative_scored.txt")
            if do_rerank and args.score_all_original else None
        ),
    }

    # --- Step 3: Evaluate ---
    if args.skip_evaluate:
        # Still write the summary (empty metrics) so the experiment dir records
        # dataset/mode/eval_metrics/relevance_level — required for
        # --skip-reformulate reuse and the oracle module's metric resolution.
        logging.info("Skipping evaluation; writing summary with empty metrics")
        _write_summary_json(
            dirs["base"], args, resolved_dataset, lexical_index, qrels_name, retriever_cfg,
            reformulation_mode, reformulation_source_dir, source_summary, positive, negative,
            original_qids, runs, {}, {}, {}, {}, eval_metrics, rel_level,
            token_usage=token_usage_summary,
        )
        _write_summary_txt(
            dirs["base"], args, resolved_dataset, retriever_cfg, reformulation_mode,
            original_qids, {}, {}, {}, {},
        )
        logging.info("Summary: %s", dirs["base"] / "pipeline_summary.txt")
        return

    logging.info("Step 3: Evaluation")
    orig_metrics = evaluate_run_file(
        run_original, qrels_name, eval_metrics, dirs["eval"] / "original", "original",
        rel_level=rel_level,
    )
    print_metrics("original", orig_metrics)

    pos_label = "boolean" if reformulation_mode == "sparse" else "positive"
    pos_metrics = evaluate_run_file(
        run_positive, qrels_name, eval_metrics, dirs["eval"] / pos_label, pos_label,
        rel_level=rel_level,
    )
    print_metrics(pos_label, pos_metrics)

    neg_summary: Dict[str, Any] = {}
    if reformulation_mode == "dense" and negative:
        neg_summary = evaluate_negative_queries(
            run_negative, qrels_name, eval_metrics, dirs["eval"] / "negative",
            rel_level=rel_level,
        )
        if neg_summary.get("averaged"):
            print_metrics("negative (avg)", neg_summary["averaged"])

    contrastive_metrics: Dict[str, float] = {}
    if do_rerank and run_contrastive.exists():
        contrastive_metrics = evaluate_run_file(
            run_contrastive, qrels_name, eval_metrics, dirs["eval"] / "contrastive", "contrastive",
            rel_level=rel_level,
        )
        print_metrics("contrastive", contrastive_metrics)

    _write_summary_json(
        dirs["base"], args, resolved_dataset, lexical_index, qrels_name, retriever_cfg,
        reformulation_mode, reformulation_source_dir, source_summary, positive, negative,
        original_qids, runs, orig_metrics, pos_metrics, neg_summary, contrastive_metrics,
        eval_metrics, rel_level,
        token_usage=token_usage_summary,
    )
    _write_summary_txt(
        dirs["base"], args, resolved_dataset, retriever_cfg, reformulation_mode,
        original_qids, orig_metrics, pos_metrics, neg_summary, contrastive_metrics,
    )

    logging.info("Pipeline finished in %s", format_time(time.time() - pipeline_start))
    logging.info("Summary: %s", dirs["base"] / "pipeline_summary.txt")
