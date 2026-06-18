# ContrastiveQR

Document-space contrastive query reformulation for information retrieval. Uses an LLM to generate positive (intent-focused) and negative (distractor) queries, then applies contrastive reranking to improve retrieval precision.

## Overview

ContrastiveQR works in four stages:

1. **Intent Analysis**: LLM identifies the primary intent and distractors for each query
2. **Query Generation**: Produces a positive expanded query and negative distractor queries
3. **Retrieval**: Runs BM25 or dense retrieval for each query variant
4. **Contrastive Reranking**: Reranks using `score_positive - α × score_negative` to demote off-topic documents

Supports two retriever modes:
- **Sparse (BM25):** Generates Boolean keyword queries with positive/negative term sets
- **Dense:** Generates natural language queries for dense encoders (e.g., BGE)

## Setup

```bash
git clone https://github.com/sadjadeb/ContrastiveQR.git
cd ContrastiveQR

# Install QueryGym (from PyPI or GitHub)
pip install querygym
# or: pip install git+https://github.com/ls3-lab/QueryGym.git

# Install additional dependencies
pip install pyserini python-dotenv pyyaml transformers torch
```

Set your LLM API key (used for query reformulation):

```bash
cp .env.example .env
# Edit .env with your API key
```

Or export directly:

```bash
export OPENAI_API_KEY=sk-...
```

## Usage

### Main Pipeline

Run the full reformulate → retrieve → evaluate pipeline:

```bash
# BM25 retrieval on TREC DL 2019
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --model gpt-4o \
    --retriever bm25 \
    --output-dir experiments/dl19_bm25

# Dense retrieval with BGE encoder
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --model gpt-4o \
    --retriever dense \
    --contrastive-alpha 1.0 \
    --contrastive-beta 1.0 \
    --output-dir experiments/dl19_dense

# BEIR dataset (short name works)
python main.py \
    --dataset scifact \
    --model gpt-4o \
    --retriever bm25 \
    --reformulation-mode sparse \
    --output-dir experiments/scifact_sparse
```

Re-use prior reformulations with a different retriever:

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --skip-reformulate \
    --reformulated-from experiments/dl19_bm25 \
    --retriever dense \
    --output-dir experiments/dl19_dense
```

### Oracle Negative Experiment

Tests an oracle scenario: identifies top-ranked non-relevant documents, generates queries from them using doc2query (docT5query), retrieves with both BM25 and dense, then applies contrastive reranking.

```bash
# Run on an existing experiment
python -m contrastive_pipeline.neg_oracle experiments/dl19_dense \
    --top-k 3 \
    --alpha 1.0 \
    --device cuda:0

# Custom settings
python -m contrastive_pipeline.neg_oracle experiments/dl19_dense \
    --top-k 5 \
    --num-queries-per-doc 3 \
    --alpha 0.5 \
    --device cuda:0
```

This produces:
- `oracle_neg/runs/run_oracle_neg_bm25.txt`  --> BM25 retrieval with oracle negative queries
- `oracle_neg/runs/run_oracle_neg_dense.txt` --> Dense retrieval with oracle negative queries
- `oracle_neg/runs/run_oracle_contrastive_bm25.txt` --> Contrastive reranked (positive − α × neg_bm25)
- `oracle_neg/runs/run_oracle_contrastive_dense.txt` --> Contrastive reranked (positive − α × neg_dense)
- `oracle_neg/oracle_neg_summary.json` --> All metrics and experiment metadata

### Analysis

Compare retrieved documents across query variants:

```bash
python -m contrastive_pipeline.analysis experiments/dl19_dense
```

Produces analysis of:
- Document overlap (Jaccard) between runs
- Rank movement of relevant documents
- Score changes for relevant documents
- Contrastive penalty breakdown
- Per-query metric comparison

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--contrastive-alpha` | `1.0` | Weight for negative score penalty in reranking (`score = orig - alpha*neg + beta*pos`) |
| `--contrastive-beta` | `1.0` | Weight for positive score boost in reranking |
| `--margin-gated-penalty` / `--no-margin-gated-penalty` | `on` | Only penalize a doc when its negative score exceeds its positive score (distractor-dominant) |
| `--retriever` | `bm25` | `bm25` or `dense` |
| `--reformulation-mode` | `auto` | `sparse` (Boolean/BM25), `dense` (NL queries), or `auto` |
| `--model` | - | LLM model for reformulation (e.g., `gpt-4o`) |
| `--k` | `1000` | Retrieval depth |

## Output Structure

Each experiment produces:

```
experiments/<name>/
├── pipeline_summary.json       # Config + aggregated metrics
├── pipeline_summary.txt        # Human-readable summary
├── queries/
│   ├── original_queries.tsv    # Original queries
│   ├── positive_queries.tsv    # Generated positive queries (Boolean query in sparse mode)
│   ├── negative_queries.tsv    # Generated negative queries (dense mode only)
│   ├── contrastive_records.jsonl   # Per-query reformulation records
│   └── raw_reformulated.tsv    # Raw LLM reformulation output per query
├── runs/
│   ├── run_original.txt        # Original query retrieval
│   ├── run_positive.txt        # Positive query retrieval
│   ├── run_negative.txt        # Negative query retrieval (dense mode)
│   ├── run_contrastive.txt     # Contrastive reranked result (dense mode)
│   └── run_boolean.txt         # Boolean query retrieval (sparse mode)
├── eval/                       # trec_eval outputs per run
└── logs/
```
