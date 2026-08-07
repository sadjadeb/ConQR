# ConQR

**Con**trastive **Q**uery **R**eformulation: training-free framework that mitigates query drift by partitioning the pseudo-relevance feedback (PRF) pool into a *More-Likely-Intent* query and *Less-Likely-Intent* queries, then rescoring with contrastive interpolation.

> Pronounced like “conquer” (KON-ker).

## Overview

Standard generative expansion blends dominant and minority themes from the PRF pool into one string, pulling retrieval toward off-target regions. ConQR instead:

1. **PRF partition:** Retrieve top-\(k_{\mathrm{prf}}\) docs for the original query. An LLM separates the pool into a focused More-Likely-Intent query \(q_{\mathrm{more}}\) (grounded on a small on-intent subset) and Less-Likely-Intent queries \(Q_{\mathrm{less}}\) that verbalize minority / distractor themes.
2. **Retrieve:** Score the candidate pool (orig ∪ more) against \(q\), \(q_{\mathrm{more}}\), and each \(q_{\mathrm{less}}\).
3. **Interpolate:** Rank by

\[
\operatorname{ConQR}(d) = (1-\lambda)\, s_{\mathrm{orig}}(d) + \lambda\, s_{\mathrm{more}}(d) - \alpha\, \pi(d),
\]

where \(\pi(d)=\max_{q_{\mathrm{less}}} s(q_{\mathrm{less}}, d)\) (paper default; code also supports a relative penalty).

Supports **BM25** (Lucene) and **dense** (Faiss, e.g. BGE) backends via [QueryGym](https://github.com/ls3-lab/QueryGym) / Pyserini.

## Setup

```bash
git clone https://anonymous.4open.science/r/ConQR-78F4/
cd ConQR

# QueryGym (PyPI or local checkout)
pip install querygym
# or: pip install -e ./QueryGym

pip install pyserini python-dotenv pyyaml transformers torch
```

LLM API key:

```bash
cp .env.example .env
# Edit .env: OPENAI_API_KEY and/or OPENROUTER_API_KEY
```

Or:

```bash
export OPENAI_API_KEY=sk-...
export OPENROUTER_API_KEY=sk-or-...   # if using --llm-provider openrouter
```

### OpenRouter

Same OpenAI chat-completions client; pass `--llm-provider openrouter` and an OpenRouter model id:

```bash
python main.py \
    --dataset scifact \
    --llm-provider openrouter \
    --model anthropic/claude-sonnet-4 \
    --output-dir experiments/scifact_openrouter
```

Optional: `--llm-base-url`, `--llm-api-key`, or `LLM_PROVIDER=openrouter`.

## Usage

### Paper configuration (recommended)

PRF-grounded ConQR with interpolate fusion (matches \(\lambda, \alpha\) in the paper):

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --model gpt-4.1 \
    --retriever dense \
    --prf-grounded \
    --prf-k 10 \
    --positive-method prf \
    --prf-positive-k 2 \
    --fusion interpolate \
    --contrastive-lambda 0.5 \
    --interp-alpha 0.4 \
    --penalty-mode relative \
    --score-all-original \
    --encoder-device cuda:0 \
    --output-dir experiments/dl19_conqr
```

BEIR short names work (`scifact`, `fiqa`, `trec-covid`, `trec-news`, `dbpedia-entity`, …). See `dataset_registry.yaml`.

### Reuse reformulations

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --skip-reformulate \
    --reformulated-from experiments/dl19_conqr \
    --retriever dense \
    --fusion interpolate \
    --contrastive-lambda 0.34 \
    --interp-alpha 0.40 \
    --score-all-original \
    --output-dir experiments/dl19_conqr_retuned
```

Optional: `--positive-reformulated-from` / `--negative-reformulated-from` to mix splits from different runs.

### Tune \(\lambda\) / \(\alpha\)

After a run has `runs/run_{original,positive,negative}.txt`, grid-search without re-calling the LLM:

```bash
python contrastive_pipeline/tune_contrastive.py experiments/dl19_conqr \
    --search grid \
    --fusion interpolate \
    --penalty-mode relative \
    --lambda-max 1.0 \
    --grid-step 0.04 \
    --interp-alpha-max 1.0 \
    --interp-alpha-step 0.05 \
    --output-subdir tune_lambda_interp
```

Evaluate fixed \((\lambda, \alpha)\):

```bash
python -m contrastive_pipeline.eval_contrastive_params experiments/dl19_conqr \
    --lambda 0.34 --alpha 0.40
```

### Analysis

```bash
python -m contrastive_pipeline.analysis experiments/dl19_conqr
```

Overlap, rank movement, relevant-doc tracking vs baseline.

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--fusion` | `additive` | `interpolate` = paper score \((1-\lambda)s_{\mathrm{orig}}+\lambda s_{\mathrm{more}}-\alpha\pi\); `additive` = \(s_{\mathrm{orig}}+\lambda(s_{\mathrm{more}}-\pi)\) |
| `--contrastive-lambda` | `0.2` | \(\lambda\); `0` skips contrastive rerank |
| `--interp-alpha` | `1.0` | \(\alpha\) (penalty weight; interpolate fusion only) |
| `--penalty-mode` | `max` | `max`: \(\pi=\max_i s_{\mathrm{neg},i}\); `relative`: \(\max(0,\max_i s_{\mathrm{neg},i}-s_{\mathrm{more}})\) |
| `--prf-grounded` | off | Feed original top-`--prf-k` snippets into intent/distractor prompt |
| `--prf-k` | `10` | PRF pool size \(k_{\mathrm{prf}}\) |
| `--positive-method` | `prompt` | `prf` = expand \(q_{\mathrm{more}}\) from on-intent docs (paper) |
| `--prf-positive-k` | `3` | Docs for \(q_{\mathrm{more}}\) grounding (\(k_{\mathrm{prf}_{\mathrm{more}}}\); paper uses `2`) |
| `--score-all-original` | off | Exact dense scores for all orig∪pos candidates (paper setup) |
| `--retriever` | `bm25` | `bm25` or `dense` |
| `--model` | `gpt-4.1` | LLM for reformulation |
| `--llm-provider` | `openai` | `openai` or `openrouter` |
| `--k` | `1000` | Retrieval depth |

`python main.py --help` for the full list.

## Output Structure

```
experiments/<name>/
├── pipeline_summary.json       # Config + metrics
├── pipeline_summary.txt
├── queries/
│   ├── original_queries.tsv
│   ├── positive_queries.tsv    # q_more (More-Likely-Intent)
│   ├── negative_queries.tsv    # Q_less (Less-Likely-Intent)
│   ├── contrastive_records.jsonl
│   └── raw_reformulated.tsv
├── runs/
│   ├── run_original.txt
│   ├── run_positive.txt
│   ├── run_negative.txt
│   └── run_contrastive.txt
├── eval/
└── logs/
```

Tune runs write under e.g. `tune_lambda_interp/` (`grid_summary_*.json`, `run_contrastive_best.txt`).
