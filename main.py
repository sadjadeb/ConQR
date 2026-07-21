#!/usr/bin/env python3
"""
ContrastiveQR end-to-end pipeline: reformulate, retrieve, evaluate.

Usage:
    python main.py \
        --dataset msmarco-v1-passage.trecdl2019 \
        --model gpt-4o \
        --output-dir experiments/dl19_contrastive_qr

    python main.py \
        --dataset scifact \
        --reformulation-mode sparse \
        --output-dir experiments/scifact_contrastive_qr_sparse

    python main.py \
        --dataset arguana \
        --retriever dense \
        --output-dir experiments/arguana_contrastive_qr_dense

    # Re-use prior reformulations
    python main.py \
        --dataset arguana \
        --skip-reformulate \
        --reformulated-from experiments/arguana_contrastive_qr_bm25 \
        --retriever dense \
        --output-dir experiments/arguana_contrastive_qr_dense

See ``python main.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from contrastive_pipeline.config import DEFAULT_BGE_QUERY_PREFIX, DEFAULT_DATASET, DEFAULT_DENSE_ENCODER
from contrastive_pipeline.pipeline import run_pipeline

logging.getLogger("httpx").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ContrastiveQR: reformulate, retrieve, and evaluate positive/negative queries",
    )

    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--dataset",
        default=None,
        help="Dataset from dataset_registry.yaml (BEIR short names like scifact/arguana work)",
    )
    src.add_argument("--queries-file", type=Path, help="Custom queries TSV (qid\\tquery)")

    p.add_argument("--output-dir", type=Path, default=Path("experiments/contrastive_qr"))
    p.add_argument("--model", default="gpt-4.1", help="LLM model for contrastive_qr")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--k", type=int, default=1000, help="Top-k docs per query")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument(
        "--contrastive-alpha",
        type=float,
        default=0.1,
        help="Negative-penalty weight for contrastive re-ranking (dense mode only)",
    )
    p.add_argument(
        "--contrastive-beta",
        type=float,
        default=0.2,
        help="Positive-boost weight for contrastive re-ranking (dense mode only); "
        "score = orig - alpha*neg + beta*pos. alpha=beta=0 skips reranking",
    )
    p.add_argument(
        "--margin-gated-penalty",
        action="store_true",
        help="Only penalize a doc when the negative signal dominates the positive "
        "signal for that doc (max_neg > pos). Use --no-margin-gated-penalty to "
        "penalize every doc the negative retrieves",
    )
    p.add_argument(
        "--score-all-original",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Full-original scoring mode (dense retriever only). Instead of "
        "assuming a pos/neg score of 0.0 for original docs the positive/negative "
        "query did not retrieve in its top-k, compute the exact dense similarity "
        "of EVERY original candidate doc to the positive and negative queries "
        "(reconstructed from the Faiss index) before contrastive re-ranking.",
    )
    p.add_argument(
        "--normalize-contrastive-scores",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Per-query min-max normalize the original/positive/negative score "
        "maps to [0,1] before contrastive re-ranking. Makes alpha/beta "
        "scale-invariant to the retriever; recommended when using BM25 with "
        "dense-mode reformulations (BM25 scores are unbounded, so dense-tuned "
        "alpha/beta otherwise have negligible effect).",
    )
    p.add_argument(
        "--reformulation-mode",
        choices=("auto", "sparse", "dense"),
        default="auto",
        help="sparse=Boolean query for BM25, dense=JSON queries (auto: sparse if bm25 else dense)",
    )
    p.add_argument(
        "--positive-method",
        choices=("prompt", "mugi"),
        default="prompt",
        help="Dense-mode positive query generator: 'prompt' (intent-targeted "
        "expansion) or 'mugi' (QueryGym MuGI pseudo-document expansion). "
        "Ignored in sparse mode.",
    )
    p.add_argument(
        "--prf-grounded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="PRF-grounded Phase I: retrieve the ORIGINAL query first and feed "
        "its top --prf-k document snippets into the intent/distractor prompt, so "
        "distractors are topics actually present in the candidate pool rather "
        "than free-generated guesses. Requires a fresh reformulation (not "
        "--skip-reformulate); the original retrieval is reused for Step 2.",
    )
    p.add_argument(
        "--prf-k",
        type=int,
        default=10,
        help="Number of top original-retrieval documents fed into PRF-grounded "
        "Phase I (only used with --prf-grounded). Default: 10.",
    )
    p.add_argument(
        "--prf-max-chars",
        type=int,
        default=400,
        metavar="N",
        help="Truncate each PRF document snippet to N characters before "
        "prompting (only used with --prf-grounded). Default: 400.",
    )

    p.add_argument(
        "--retriever",
        choices=("bm25", "dense"),
        default="bm25",
        help="Retrieval backend: BM25 (Lucene) or dense (Faiss)",
    )
    p.add_argument("--index-name", help="Lexical/base Pyserini index (required if no --dataset)")
    p.add_argument(
        "--dense-index",
        help="Faiss prebuilt index (default: <index-name>.bge-base-en-v1.5 for BGE)",
    )
    p.add_argument("--encoder", help=f"Dense query encoder (default: {DEFAULT_DENSE_ENCODER})")
    p.add_argument("--encoder-device", default="cuda:0", help="Device for query encoder (cpu/cuda:0)")
    p.add_argument("--faiss-device", default="cpu", help="Device for Faiss search (cpu/cuda:0)")
    p.add_argument(
        "--query-prefix",
        help=f"BGE-style query prefix (default for BGE: {DEFAULT_BGE_QUERY_PREFIX!r})",
    )
    p.add_argument(
        "--no-l2-normalize",
        action="store_true",
        help="Disable L2 normalization for dense query embeddings",
    )

    p.add_argument("--qrels-name", help="Pyserini qrels name for eval")
    p.add_argument(
        "--relevance-level",
        type=int,
        default=None,
        help="Min qrel level counted as relevant for map/recall (trec_eval -l). "
        "Default: per-dataset from the registry (2 for graded MS MARCO/DL, "
        "1 for binary BEIR/BRIGHT). Set explicitly to override.",
    )
    p.add_argument(
        "--bm25-k1", type=float, default=None,
        help="BM25 k1 (overrides registry; default: registry value or 0.9)",
    )
    p.add_argument(
        "--bm25-b", type=float, default=None,
        help="BM25 b (overrides registry; default: registry value or 0.4)",
    )
    p.add_argument("--registry-path", default="dataset_registry.yaml")

    p.add_argument(
        "--skip-reformulate",
        action="store_true",
        help="Skip LLM reformulation; load query splits from disk",
    )
    p.add_argument(
        "--reformulated-from",
        type=Path,
        metavar="DIR",
        help="Prior experiment dir with queries/ (use with --skip-reformulate). "
        "Retrieval/eval are written to --output-dir.",
    )
    p.add_argument(
        "--positive-reformulated-from",
        type=Path,
        metavar="DIR",
        help="Prior experiment dir to load ONLY the positive query split from "
        "(use with --skip-reformulate). Overrides --reformulated-from for the "
        "positive queries when provided.",
    )
    p.add_argument(
        "--negative-reformulated-from",
        type=Path,
        metavar="DIR",
        help="Prior experiment dir to load ONLY the negative query split from "
        "(use with --skip-reformulate). Overrides --reformulated-from for the "
        "negative queries when provided.",
    )
    p.add_argument("--skip-evaluate", action="store_true", help="Retrieval only")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main() -> None:
    args = build_parser().parse_args()

    reformulation_sources = {
        "--reformulated-from": args.reformulated_from,
        "--positive-reformulated-from": args.positive_reformulated_from,
        "--negative-reformulated-from": args.negative_reformulated_from,
    }
    for flag, path in reformulation_sources.items():
        if path and not args.skip_reformulate:
            print(f"error: {flag} requires --skip-reformulate", file=sys.stderr)
            sys.exit(2)
        if path and not path.is_dir():
            print(f"error: reformulation source not found: {path}", file=sys.stderr)
            sys.exit(2)
    if args.prf_grounded and args.skip_reformulate:
        print(
            "error: --prf-grounded requires a fresh reformulation and cannot be "
            "combined with --skip-reformulate (saved queries are already "
            "reformulated).",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.prf_grounded and args.prf_k <= 0:
        print("error: --prf-k must be > 0", file=sys.stderr)
        sys.exit(2)
    if args.skip_reformulate and args.queries_file:
        print(
            "error: --queries-file is ignored with --skip-reformulate (queries are "
            "loaded from the reformulation source). Pass one or the other.",
            file=sys.stderr,
        )
        sys.exit(2)

    if (
        not args.queries_file
        and not args.dataset
        and not any(reformulation_sources.values())
    ):
        args.dataset = DEFAULT_DATASET

    try:
        run_pipeline(args)
    except Exception as exc:
        logging.error("Pipeline failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
