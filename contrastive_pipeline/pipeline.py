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
    if cfg:
        rel_level = (
            args.relevance_level
            if args.relevance_level is not None
            else int(cfg.get("relevance_level", 1))
        )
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
        raise ValueError("--qrels-name is required with --index-name (and no --dataset).")
    rel_level = args.relevance_level if args.relevance_level is not None else 1
    return (
        args.index_name,
        args.qrels_name,
        args.bm25_k1 if args.bm25_k1 is not None else 0.9,
        args.bm25_b if args.bm25_b is not None else 0.4,
        ["map", "ndcg_cut.10", "recall.1000"],
        rel_level,
    )


def _build_summary(
    args: argparse.Namespace,
    *,
    resolved_dataset: Optional[str],
    lexical_index: str,
    qrels_name: str,
    retriever_cfg,
    reformulation_source_dir: Optional[Path],
    source_summary: Dict[str, Any],
    positive,
    negative,
    original_qids: List[str],
    runs: Dict[str, Optional[str]],
    eval_metrics: List[str],
    rel_level: int,
    orig_metrics: Dict[str, float],
    pos_metrics: Dict[str, float],
    neg_summary: Dict[str, Any],
    contrastive_metrics: Dict[str, float],
    token_usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    reformulation_meta: Dict[str, Any] = {"skipped": args.skip_reformulate}
    if not args.skip_reformulate:
        reformulation_meta["positive_method"] = args.positive_method
        if args.prf_grounded or args.positive_method == "prf":
            if args.prf_grounded:
                reformulation_meta["prf_grounded"] = True
            if args.positive_method == "prf":
                reformulation_meta["prf_positive"] = True
                reformulation_meta["prf_positive_k"] = args.prf_positive_k
            reformulation_meta["prf_k"] = args.prf_k
    elif reformulation_source_dir:
        reformulation_meta["source_dir"] = str(reformulation_source_dir)
        if source_summary.get("model"):
            reformulation_meta["source_model"] = source_summary["model"]
        if args.reformulated_from:
            reformulation_meta["copied_from"] = str(Path(args.reformulated_from).resolve())
        if args.positive_reformulated_from:
            reformulation_meta["positive_source_dir"] = str(
                Path(args.positive_reformulated_from).resolve()
            )
        if args.negative_reformulated_from:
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
        "llm_provider": args.llm_provider,
        "llm_base_url": args.llm_base_url,
        "num_queries": len(original_qids),
        "num_positive": len(positive),
        "num_negative": len(negative),
        "lambda": args.lambda_,
        "penalty_mode": args.penalty_mode,
        "alpha": args.alpha,
        "normalize_contrastive_scores": args.normalize_contrastive_scores,
        "original_metrics": orig_metrics,
        "positive_metrics": pos_metrics,
        "negative_metrics": neg_summary,
        "contrastive_metrics": contrastive_metrics,
        "runs": runs,
    }
    if token_usage is not None:
        summary["token_usage"] = token_usage
    elif source_summary.get("token_usage"):
        summary["token_usage"] = source_summary["token_usage"]
    return summary


def _write_summaries(base_dir: Path, summary: Dict[str, Any], args: argparse.Namespace) -> None:
    save_config(summary, base_dir / "pipeline_summary.json")

    retrieval_cfg = summary["retrieval"]
    with open(base_dir / "pipeline_summary.txt", "w") as f:
        f.write("ContrastiveQR Pipeline Summary\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Queries      : {summary['num_queries']}\n")
        if summary.get("dataset"):
            f.write(f"Dataset      : {summary['dataset']}\n")
        f.write(f"Model        : {args.model}\n")
        f.write(f"LLM provider : {args.llm_provider}\n")
        f.write(f"Retriever    : {retrieval_cfg['retriever']}\n")
        f.write(f"Index        : {retrieval_cfg['index']}\n")
        if retrieval_cfg.get("encoder"):
            f.write(f"Encoder      : {retrieval_cfg['encoder']}\n")

        for label, key in (
            ("Original metrics (baseline)", "original_metrics"),
            ("Positive metrics", "positive_metrics"),
        ):
            metrics = summary.get(key) or {}
            if metrics:
                f.write(f"\n{label}:\n")
                for k, v in sorted(metrics.items()):
                    f.write(f"  {k:25s}: {v:.4f}\n")

        neg = summary.get("negative_metrics") or {}
        if neg.get("averaged"):
            f.write("\nNegative metrics (averaged, remapped to original qids):\n")
            for k, v in sorted(neg["averaged"].items()):
                f.write(f"  {k:25s}: {v:.4f}\n")

        contrastive = summary.get("contrastive_metrics") or {}
        if contrastive:
            extra = ", relative(max(0,neg-pos))" if args.penalty_mode == "relative" else ""
            f.write(
                f"\nContrastive metrics (lambda={args.lambda_}, "
                f"penalty={args.penalty_mode}{extra}):\n"
            )
            for k, v in sorted(contrastive.items()):
                f.write(f"  {k:25s}: {v:.4f}\n")


def run_pipeline(args: argparse.Namespace) -> None:
    load_dotenv()
    output_dir = Path(args.output_dir)
    dirs = create_output_dirs(output_dir)
    setup_logging(dirs["logs"], args.log_level, log_to_file=True)

    reformulation_source_dir: Optional[Path] = None
    positive_source_dir: Optional[Path] = None
    negative_source_dir: Optional[Path] = None
    source_summary: Dict[str, Any] = {}
    if args.skip_reformulate:
        reformulation_source_dir = reformulation.resolve_reformulation_experiment_dir(
            args.reformulated_from, output_dir
        )
        source_summary = reformulation.load_source_pipeline_summary(reformulation_source_dir)
        positive_source_dir = (
            reformulation.resolve_reformulation_experiment_dir(
                args.positive_reformulated_from, output_dir
            )
            if args.positive_reformulated_from
            else reformulation_source_dir
        )
        negative_source_dir = (
            reformulation.resolve_reformulation_experiment_dir(
                args.negative_reformulated_from, output_dir
            )
            if args.negative_reformulated_from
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

    pipeline_start = time.time()
    logging.info("ContrastiveQR pipeline")
    logging.info("  output   : %s", output_dir)
    if resolved_dataset:
        logging.info("  dataset  : %s%s", resolved_dataset,
                     " (BEIR)" if is_beir_dataset(resolved_dataset) else "")
    logging.info("  retriever: %s", retriever_cfg.retriever)
    logging.info("  index    : %s", retriever_cfg.index_name)
    if retriever_cfg.encoder:
        logging.info("  encoder  : %s", retriever_cfg.encoder)
    logging.info("  qrels    : %s", qrels_name)
    if not args.skip_reformulate:
        logging.info("  llm      : provider=%s model=%s", args.llm_provider, args.model)

    searcher = None
    orig_hits: Optional[Dict[str, Any]] = None

    if args.skip_reformulate:
        queries_dir = reformulation_source_dir / "queries"
        logging.info("Step 1: Loading saved query splits from %s", queries_dir)
        positive, negative, original, records = reformulation.load_saved_query_splits(
            queries_dir,
            positive_dir=positive_source_dir / "queries",
            negative_dir=negative_source_dir / "queries",
        )
        original_qids = [r["qid"] for r in records] if records else [q.qid for q in positive]
    else:
        logging.info("Step 1: Reformulating queries")
        queries, load_meta = load_queries(args.queries_file, args.dataset, args.registry_path)
        logging.info("  loaded %d queries from %s", len(queries), load_meta.get("source"))
        if load_meta.get("dataset"):
            resolved_dataset = load_meta["dataset"]
        original = queries

        prf_ctx_map = None
        need_prf_snippets = args.prf_grounded or args.positive_method == "prf"
        if need_prf_snippets:
            why = []
            if args.prf_grounded:
                why.append("Phase I")
            if args.positive_method == "prf":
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
            queries,
            args.model,
            args.temperature,
            args.max_tokens,
            positive_method=args.positive_method,
            prf_grounded=args.prf_grounded,
            ctx_map=prf_ctx_map,
            prf_positive_k=args.prf_positive_k,
            llm_provider=args.llm_provider,
            llm_base_url=args.llm_base_url,
            llm_api_key=args.llm_api_key,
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

        positive, negative, records = reformulation.split_positive_negative(results)
        original_qids = [r["qid"] for r in records]
        reformulation.save_query_splits(
            dirs["queries"], original, positive, negative, records, results
        )
        logging.info("  positive queries: %d", len(positive))
        logging.info("  negative queries: %d", len(negative))

    if not positive:
        raise RuntimeError("No positive queries to retrieve")
    if not original:
        raise RuntimeError("No original queries to retrieve")

    logging.info("Step 2: Retrieval (k=%d, threads=%d)", args.k, args.threads)
    if searcher is None:
        searcher = retrieval.init_searcher(retriever_cfg)

    t0 = time.time()
    if orig_hits is None:
        orig_hits = retrieval.batch_retrieve(searcher, original, args.k, args.threads)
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
    do_rerank = args.lambda_ > 0 and bool(negative)
    if do_rerank:
        if retriever_cfg.retriever == "bm25" and not args.normalize_contrastive_scores:
            logging.warning(
                "BM25 contrastive rerank without --normalize-contrastive-scores: "
                "orig/pos/neg BM25 magnitudes are query-dependent. Enabling "
                "normalization is recommended."
            )
        scorer = retrieval.make_doc_scorer(searcher, retriever_cfg)
        logging.info(
            "  scoring full orig∪pos set against orig/pos/neg queries (%s)",
            type(scorer).__name__,
        )
        t_score = time.time()
        rr_orig_hits, rr_pos_hits, rr_neg_hits = retrieval.score_candidate_pool(
            scorer,
            orig_hits,
            positive,
            negative,
            positive_hits=pos_hits,
            original=original,
            rescore_orig=retriever_cfg.retriever == "bm25",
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
            args.lambda_,
            args.k,
            normalize_scores=args.normalize_contrastive_scores,
            penalty_mode=args.penalty_mode,
            alpha=args.alpha,
        )
        retrieval.write_contrastive_run(reranked, original_qids, run_contrastive)
        pen_desc = "relative(max(0,neg-pos))" if args.penalty_mode == "relative" else "max"
        logging.info(
            "  contrastive run saved (lambda=%.2f, alpha=%.2g, %s, pool=orig∪pos)",
            args.lambda_, args.alpha, pen_desc,
        )

    runs = {
        "original": str(run_original),
        "positive": str(run_positive),
        "negative": str(run_negative) if negative else None,
        "contrastive": str(run_contrastive) if do_rerank else None,
        "original_scored": str(dirs["runs"] / "run_original_scored.txt") if do_rerank else None,
        "positive_scored": str(dirs["runs"] / "run_positive_scored.txt") if do_rerank else None,
        "negative_scored": str(dirs["runs"] / "run_negative_scored.txt") if do_rerank else None,
    }

    orig_metrics: Dict[str, float] = {}
    pos_metrics: Dict[str, float] = {}
    neg_summary: Dict[str, Any] = {}
    contrastive_metrics: Dict[str, float] = {}

    if args.skip_evaluate:
        logging.info("Skipping evaluation; writing summary with empty metrics")
    else:
        logging.info("Step 3: Evaluation")
        orig_metrics = evaluate_run_file(
            run_original, qrels_name, eval_metrics, dirs["eval"] / "original", "original",
            rel_level=rel_level,
        )
        print_metrics("original", orig_metrics)

        pos_metrics = evaluate_run_file(
            run_positive, qrels_name, eval_metrics, dirs["eval"] / "positive", "positive",
            rel_level=rel_level,
        )
        print_metrics("positive", pos_metrics)

        if negative:
            neg_summary = evaluate_negative_queries(
                run_negative, qrels_name, eval_metrics, dirs["eval"] / "negative",
                rel_level=rel_level,
            )
            if neg_summary.get("averaged"):
                print_metrics("negative (avg)", neg_summary["averaged"])

        if do_rerank and run_contrastive.exists():
            contrastive_metrics = evaluate_run_file(
                run_contrastive, qrels_name, eval_metrics, dirs["eval"] / "contrastive", "contrastive",
                rel_level=rel_level,
            )
            print_metrics("contrastive", contrastive_metrics)

    summary = _build_summary(
        args,
        resolved_dataset=resolved_dataset,
        lexical_index=lexical_index,
        qrels_name=qrels_name,
        retriever_cfg=retriever_cfg,
        reformulation_source_dir=reformulation_source_dir,
        source_summary=source_summary,
        positive=positive,
        negative=negative,
        original_qids=original_qids,
        runs=runs,
        eval_metrics=eval_metrics,
        rel_level=rel_level,
        orig_metrics=orig_metrics,
        pos_metrics=pos_metrics,
        neg_summary=neg_summary,
        contrastive_metrics=contrastive_metrics,
        token_usage=token_usage_summary,
    )
    _write_summaries(dirs["base"], summary, args)

    logging.info("Pipeline finished in %s", format_time(time.time() - pipeline_start))
    logging.info("Summary: %s", dirs["base"] / "pipeline_summary.txt")
