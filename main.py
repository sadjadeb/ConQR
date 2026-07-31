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
        "--contrastive-lambda",
        type=float,
        default=0.2,
        help="Shared contrastive weight λ (dense mode only): "
        "score = orig + λ*(pos - penalty). λ=0 skips reranking. "
        "Equivalent to the old form with α = β = λ.",
    )
    p.add_argument(
        "--margin-gated-penalty",
        action=argparse.BooleanOptionalAction,
        help="Only for --penalty-mode max: penalize a doc only when the negative "
        "signal dominates the positive (max_neg > pos). Still uses absolute "
        "max_neg as the penalty magnitude. Ignored for relative. "
        "Default: on. Use --no-margin-gated-penalty to disable.",
    )
    p.add_argument(
        "--fusion",
        choices=("additive", "interpolate"),
        default="additive",
        help="How orig/positive/penalty combine in dense re-ranking. "
        "'additive' (default): score = orig + λ*(pos - penalty); the original "
        "anchor keeps unit weight. 'interpolate': score = (1-λ)*orig + λ*pos - "
        "interp_alpha*penalty; a convex orig/pos mix (λ in [0,1]) with a "
        "decoupled penalty weight, letting the positive query dominate at high "
        "λ instead of only adding to orig (avoids the additive λ plateau).",
    )
    p.add_argument(
        "--interp-alpha",
        type=float,
        default=1.0,
        help="Penalty weight for --fusion interpolate (default: 1.0). Ignored "
        "for --fusion additive (which ties the penalty weight to λ).",
    )
    p.add_argument(
        "--penalty-mode",
        choices=("max", "relative"),
        default="max",
        help="How the negative signal becomes a penalty. 'max' (default): "
        "penalty = gate(max_i s_neg_i) — absolute cosine, optional margin gate. "
        "'relative': penalty = max(0, max_i s_neg_i - pos) — demote by the "
        "margin over the positive only.",
    )
    p.add_argument(
        "--relative-pos-floor",
        type=float,
        default=None,
        metavar="DELTA",
        help="Optional pos-floor δ for --penalty-mode relative. When set, the "
        "relative penalty max(0, neg−pos) is gated to zero unless the doc is "
        "weakly positive (pos < δ), so strong-positive docs that also match a "
        "negative rewrite are not penalized (collateral-damage guard). "
        "Ignored for max. Default: None (no floor, original relative behavior).",
    )
    p.add_argument(
        "--score-all-original",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Full-pool scoring mode (dense retriever only). For every doc in "
        "the orig∪pos candidate pool, compute exact dense similarity to the "
        "positive and negative queries (no top-k 0.0 fallback). Also fill "
        "missing orig scores for pos-only docs via dense similarity to the "
        "original query, so they compete on the same scale as retrieved docs.",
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
        choices=("prompt", "distractor_aware", "prf", "mugi"),
        default="prompt",
        help="Dense-mode positive query generator: 'prompt' (intent-targeted "
        "expansion), 'distractor_aware' (same + avoid Phase I distractor "
        "meanings/vocabulary), 'prf' (expand using terminology from up to "
        "--prf-positive-k on-intent docs selected from the original top "
        "--prf-k pool; auto-fetches snippets), or 'mugi' (QueryGym MuGI). "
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
        help="Number of top original-retrieval documents fetched as the PRF "
        "pool (Phase I with --prf-grounded; also the candidate pool for "
        "--positive-method prf). Default: 10.",
    )
    p.add_argument(
        "--prf-positive-k",
        type=int,
        default=3,
        metavar="N",
        help="For --positive-method prf: how many on-intent docs (selected "
        "from the --prf-k pool) to feed into the positive expansion prompt. "
        "Default: 3.",
    )
    p.add_argument(
        "--prf-max-chars",
        type=int,
        default=400,
        metavar="N",
        help="Truncate each PRF document snippet to N characters before "
        "prompting (used with --prf-grounded and/or --positive-method prf). "
        "Default: 400.",
    )
    p.add_argument(
        "--anchor-original",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ContrastiveQR dense prompt-mode: prepend the original query "
        "once to the LLM positive expansion so the embedding stays grounded "
        "(positive = orig + ' ' + expansion). Default: off. Use "
        "--anchor-original to enable. Only applies to "
        "--positive-method prompt / distractor_aware / prf (not mugi / sparse).",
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
    p.add_argument("--encoder-device", default="cuda:1", help="Device for query encoder (cpu/cuda:0)")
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
    needs_prf_snippets = args.prf_grounded or args.positive_method == "prf"
    if needs_prf_snippets and args.skip_reformulate:
        which = "--prf-grounded" if args.prf_grounded else "--positive-method prf"
        print(
            f"error: {which} requires a fresh reformulation and cannot be "
            "combined with --skip-reformulate (saved queries are already "
            "reformulated).",
            file=sys.stderr,
        )
        sys.exit(2)
    if needs_prf_snippets and args.prf_k <= 0:
        print("error: --prf-k must be > 0", file=sys.stderr)
        sys.exit(2)
    if args.positive_method == "prf" and args.prf_positive_k <= 0:
        print("error: --prf-positive-k must be > 0", file=sys.stderr)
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
