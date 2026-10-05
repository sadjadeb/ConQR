# ConQR

This repository contains the code for the "ConQR: Retrieving What Matters and Suppressing What Does Not" paper and the experiments presented in the paper. **Con**trastive **Q**uery **R**eformulation: training-free framework that mitigates query drift by partitioning the pseudo-relevance feedback (PRF) pool into a *More-Likely-Intent* query and *Less-Likely-Intent* queries, then rescoring with contrastive interpolation.


## Method

Standard generative expansion blends dominant and minority themes from the PRF pool into one string, pulling retrieval toward off-target regions. **ConQR** instead:

1. **PRF partition:** Retrieve top-$k_{\mathrm{prf}}$-ranked docs for the original query. An LLM separates the pool into a focused More-Likely-Intent query $q_{\mathrm{more}}$ (grounded on a small on-intent subset) and Less-Likely-Intent queries $Q_{\mathrm{less}}$ that verbalize minority / distractor themes.
2. **Retrieve & Score:** Score the candidate pool (orig ∪ more) against $q$, $q_{\mathrm{more}}$, and each $q_{\mathrm{less}}$.
3. **Interpolate:** Rank by

$$
\mathrm{ConQR}(d) = (1-\lambda) s_{\mathrm{orig}}(d) + \lambda s_{\mathrm{more}}(d) - \alpha \pi(d),
$$

where $\pi(d)=\max_{q_{\mathrm{less}}} s(q_{\mathrm{less}}, d)$ is the penalty score for document $d$.

![ConQR](ConQR_overview.jpg)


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

## Usage

### Workflow overview

Typical paper reproduction path:

1. **Run the pipeline** (`main.py`): LLM reformulation, dense retrieval, contrastive rerank, eval.
2. **Grid-search** $\lambda, \alpha$ per dataset (`tune_contrastive.py grid`): no extra LLM calls; uses saved `runs/`.
3. **Held-out validation** (`held_out_validation.py`): paper-style hyperparameter selection: for each dataset, average the best $(\lambda, \alpha)$ from *other* datasets and evaluate on the held-out one.
4. **Apply chosen weights**: rerun with `main.py --skip-reformulate` or `tune_contrastive.py rescore`.


### 1. Run ConQR (paper defaults)

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --model gpt-4.1 \
    --prf-k 10 \
    --prf-positive-k 2 \
    --lambda 0.5 \
    --alpha 0.5 \
    --encoder-device cuda:0 \
    --output-dir experiments/conqr_dl19
```

Only `--lambda` / `--alpha` need setting once you know them.

Zero-shot positive expansion ablation (`--positive-method prompt --no-prf-grounded`):

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --positive-method prompt \
    --no-prf-grounded \
    --output-dir experiments/conqr_dl19_prompt_ablation
```

BEIR short names work (`scifact`, `fiqa`, `trec-covid`, `trec-news`, `dbpedia-entity`, …). See `dataset_registry.yaml`.

### 2. Grid-search $\lambda$ and $\alpha$

Requires `runs/run_{original,positive,negative}.txt` (or `*_scored.txt` from a full-pool rerank run). No LLM calls.

**1-D sweep** (fixed $\alpha$ from `pipeline_summary.json`):

```bash
python contrastive_pipeline/tune_contrastive.py grid experiments/conqr_dl19 \
    --lambda-max 1.0 \
    --grid-step 0.04 \
    --output-subdir tune_lambda
```

**2-D grid** over $\lambda \times \alpha$:

```bash
python contrastive_pipeline/tune_contrastive.py grid experiments/conqr_dl19 \
    --lambda-max 1.0 \
    --grid-step 0.04 \
    --alpha-max 1.0 \
    --penalty-mode relative \
    --output-subdir tune_lambda_alpha
```

Outputs will be written to `<experiment>/tune_lambda_alpha/`.

### 3. Held-out validation (paper hyperparameter protocol)

The paper tunes $\lambda$ and $\alpha$ **per dataset** on a grid, then reports results without using each dataset's own optimum as its evaluation weights. `held_out_validation.py` automates **leave-one-out (LOO)** selection:

For dataset $D$:

1. Read each *other* dataset's grid best from `tune_lambda_alpha/grid_summary_{metric}.json`.
2. Set $\lambda_D = \operatorname{mean}_{d \ne D}(\lambda_d^{*})$, $\alpha_D = \operatorname{mean}_{d \ne D}(\alpha_d^{*})$.
3. Rerank $D$'s saved runs with those averaged weights and report metrics.

**Prerequisites**

- One experiment dir per dataset, same config, names `{dataset}_{group_suffix}` (e.g. `dl19_dense_prf_gpt41`, `scifact_dense_prf_gpt41`).
- Each dir has completed step 2 grid search in `tune_lambda_alpha/` (or `--tune-subdir`).

**Example:** run LOO across a multi-dataset batch:

```bash
python contrastive_pipeline/held_out_validation.py \
    --experiments-root experiments/ \
    --group-suffix dense_prf_gpt41 \
    --tune-subdir tune_lambda_alpha \
    --metric ndcg_cut_10
```

Use `--recursive` if experiment dirs live in nested folders.

**Outputs** (`<experiments-root>/held_out_validation/<group-suffix>/`):

- `held_out_summary_ndcg_cut_10.json`: per-dataset LOO params, oracle (in-dataset best), metrics
- `held_out_summary_ndcg_cut_10.txt`: table: `λ_loo`, `α_loo`, NDCG@10 vs oracle vs original
- `{dataset}_held_out_run.txt`: contrastive run file for each held-out eval

For **oracle** (in-dataset tuned) upper bound, use `best.lambda` / `best.alpha` from that dataset's `grid_summary_*.json`.

### 4. Apply chosen weights (reuse reformulations)

After steps 1–3, apply your chosen $\lambda$ and $\alpha$ without rerunning LLM reformulation.

**Full retrieval + rerank** (`main.py --skip-reformulate`):

```bash
python main.py \
    --dataset msmarco-v1-passage.trecdl2019 \
    --skip-reformulate \
    --reformulated-from experiments/conqr_dl19 \
    --lambda 0.34 \
    --alpha 0.40 \
    --output-dir experiments/conqr_dl19_retuned
```

Optional: `--positive-reformulated-from` / `--negative-reformulated-from` to mix splits from different runs.

**LOO weights from step 3** (take `held_out_params` from the JSON, or `λ_loo` / `α_loo` from the TXT report):

```bash
python main.py \
    --dataset scifact \
    --skip-reformulate \
    --reformulated-from experiments/scifact_dense_prf_gpt41 \
    --lambda <λ_loo> \
    --alpha <α_loo> \
    --output-dir experiments/scifact_final_eval
```

**Rescore only** (contrastive rerank on saved runs; no dense re-retrieval):

```bash
python contrastive_pipeline/tune_contrastive.py rescore experiments/conqr_dl19 \
    --lambda 0.34 --alpha 0.40
```

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--lambda` | `0.2` | $\lambda$; paper score $(1-\lambda)s_{\mathrm{orig}}+\lambda s_{\mathrm{more}}-\alpha\pi$; `0` skips contrastive rerank |
| `--alpha` | `1.0` | $\alpha$ (penalty weight) |
| `--penalty-mode` | `max` | `max`: $\pi=\max_i s_{\mathrm{neg},i}$; `relative`: $\max(0,\max_i s_{\mathrm{neg},i}-s_{\mathrm{more}})$ |
| `--prf-grounded` | on | Feed original top-`--prf-k` snippets into intent/distractor prompt |
| `--prf-k` | `10` | PRF pool size $k_{\mathrm{prf}}$ |
| `--positive-method` | `prf` | `prf` = paper on-intent expansion; `prompt` = ablation |
| `--prf-positive-k` | `2` | Docs for $q_{\mathrm{more}}$ grounding ($k_{\mathrm{prf}_{\mathrm{more}}}$) |
| `--retriever` | `dense` | `bm25` or `dense` (first-stage + orig∪pos full-pool scoring for λ > 0) |
| `--normalize-contrastive-scores` | off | Min-max orig/pos/neg maps per query before mixing; recommended for BM25 |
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
