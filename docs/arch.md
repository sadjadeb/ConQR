# ContrastiveQR — Architecture & Design

Document-space contrastive query reformulation for information retrieval.

This document reconciles three independent reviews of the codebase (conceptual,
technical, and implementation) into a single reference. It is grounded in the
source as of the `radin` branch; line numbers are indicative.

---

## 1. The Idea (Mission & Vision)

### The problem
Every retrieval system faces **intent drift**: a short query rarely pins down a
single information need. Words are polysemous, adjacent topics sit nearby, and
common misconceptions pull results toward popular-but-wrong interpretations. The
symptom is **distractor pollution** — off-topic, near-miss documents crowding out
the few truly relevant ones, especially at the top of the ranking where attention
concentrates. In one line: *search is good at finding documents that look like the
query, and weak at filtering out documents that only look like the query.*
ContrastiveQR targets **precision**, not recall.

### The core bet
Conventional query expansion says **more about what you want**. ContrastiveQR adds
the inverse: explicitly articulate **what you do *not* want**, and use the
*contrast*. An LLM separates a query's **primary intent** from its **distractor
meanings**, generates a *positive* query that sharpens the intent and one or more
*negative* queries that vividly describe the distractors, retrieves for both, and
demotes any document the negatives find attractive.

Why this is interesting:
- It treats *irrelevance* as a first-class, generatable signal — most systems only
  ever model relevance positively.
- The negatives are synthesized **proactively**, before any user feedback.
- It operates in **document space**: negatives are concrete pseudo-queries that
  actually retrieve distractor documents, so the contrast is grounded in the corpus.

### Vision & positioning
The project reframes the LLM from a **generator** into a **query-understanding
agent** that reasons about the *structure* of an information need. It is deliberately
retriever-agnostic (sparse + dense) and evaluated across an ambitious spread (TREC
DL / MS MARCO → BEIR → reasoning-heavy BRIGHT). Conceptually it recombines
relevance/negative feedback (here synthetic and proactive), query expansion (paired
with a symmetric *negative* expansion), contrastive learning (applied at
ranking/inference, **training-free**), and generative pseudo-queries (inverted to
produce *negative* pseudo-queries).

---

## 2. Technical Design

### 2.1 Contrastive reranking (the core)
"Contrastive" here is a **document-scoring** operation — not a contrastive-learning
loss. No gradients, no encoder training. Implemented in
`retrieval.py::contrastive_rerank`. For each original `qid`:

1. **Per-doc negative ceiling** by MAX-pooling over all negative sub-queries
   (`{qid}_neg0`, `{qid}_neg1`, …):

   ```
   neg_scores[docid] = max over neg sub-queries of hit.score
   ```

2. **Rescore every document in the positive run**:

   ```
   score_contrastive(d) = score_positive(d) − α · max_j score_negative_j(d)
   ```

3. **Re-sort** descending by the contrastive score and **truncate** to `k`.

Three load-bearing properties:
- **Candidate pool = the positive run only.** Negatives can push documents *down*
  within that pool; a document retrieved *only* by a negative is never surfaced.
  Final scores may go negative (valid for TREC ranking).
- **Negative aggregation is per-doc MAX** (not sum/mean) — the single strongest
  distractor dominates the penalty.
- **`α`** (CLI `--contrastive-alpha`, default `1.0`) is the sole scalar weighting the
  penalty. No score normalization is applied; raw positive and negative scores are
  subtracted directly.

Alignment between a negative sub-query and its parent relies entirely on the
**qid naming convention** `f"{qid}_neg{i}"` (`reformulation.py`), recovered downstream
via `prefix = f"{qid}_neg"` and `startswith(prefix)`.

The rerank is gated:
`do_rerank = (reformulation_mode == "dense") and (alpha > 0) and bool(negative)`.
So `α ≤ 0`, no negatives, or sparse mode all skip the contrastive run.

### 2.2 Generation: a multi-phase LLM cascade
`@register_method("contrastive_qr")` in `contrastive_qr.py`. A shared
`_SYSTEM_PROMPT` pins the model to intent disambiguation and forces raw JSON.
Each phase is an independent `self.llm.chat(...)` call at `temperature=0.7`,
`max_tokens=512` (defaults).

- **Phase I — Intent & distractors (shared):** `_INTENT_TEMPLATE` →
  `{primary_intent, distractors[…]}`. The prompt *requests* "two to three"
  distractors, but the code enforces no upper bound — it consumes whatever list the
  model returns and only checks for emptiness. Empty/unparseable →
  `_fallback_result` (degrades to the original query with no negatives).
- **Phase II — Positive:** dense → one rich expanded `positive_query`;
  sparse → 1–2-word `positive_keywords`.
- **Phase III — Negative:** dense → one standalone query *per distractor*;
  sparse → discriminative `negative_keywords` for a Boolean `NOT`.
- **Phase IV — Assembly:** dense serializes `{positive_query, negative_queries}` to
  JSON; sparse calls `_build_boolean_query`.

`_safe_json_parse` strips ```` ```json ```` fences and falls back to a greedy
`\{.*\}` extraction.

### 2.3 Sparse vs dense modes
`resolve_reformulation_mode`: `auto` → `sparse` for `bm25`, else `dense`; `sparse`
is rejected with any non-`bm25` retriever; `dense` reformulations **may** be paired
with BM25 (validation is one-directional).

- **Dense** is the true contrastive path: N+1 separate NL queries, a separate
  negative *run*, and post-hoc score subtraction → `run_contrastive.txt`.
- **Sparse** bakes the contrast into a *single Boolean string* and does **no**
  reranking and uses **no** `α`:

  ```
  (orig_term OR pos_kw …) NOT (neg_kw …)
  ```

  retrieved once → `run_boolean.txt`. The `NOT` clause performs hard lexical
  exclusion. (Note: `_build_boolean_query` emits a single flat `OR` group; the
  docstring's claim of AND-grouped concept clauses is **not** implemented.)

### 2.4 Retrieval
- **BM25:** `LuceneSearcher.from_prebuilt_index` + `set_bm25(k1, b)`. Every registry
  entry uses `k1=0.9, b=0.4`.
- **Dense:** `AutoQueryEncoder(pooling="mean", l2_norm=True, prefix=…)` +
  `FaissSearcher`. Default encoder `BAAI/bge-base-en-v1.5`; the BGE instruction
  prefix is auto-prepended when `"bge"` is in the encoder name; the dense index is
  derived by stripping `.flat` and appending `.bge-base-en-v1.5`.

Each query variant is retrieved independently and written in TREC format. Dense mode
produces `run_original`, `run_positive`, `run_negative`, plus the derived
`run_contrastive`.

### 2.5 Oracle-negative experiment (`neg_oracle.py`)
Isolates the question: *if the negatives were ideal, would contrastive subtraction
help?* Instead of LLM-imagined distractors, it grounds negatives in observed hard
negatives:
1. `find_top_nonrelevant_docs` — take the top-`k` judged-non-relevant docs from
   `run_original` (the literal hardest distractors the first stage surfaced).
2. `generate_queries_from_docs` — run docT5query (`doc2query/msmarco-t5-base-v1`,
   `do_sample=True, top_p=0.95`) to synthesize the query each confusing document
   would answer.
3. Retrieve those oracle-negatives with **both** BM25 and dense, then apply the
   identical `pos − α·max(neg)` formula.

This is an **upper-bound** probe. If even oracle negatives don't help, the
subtraction mechanism itself is suspect; if they help but LLM negatives don't, the
bottleneck is LLM distractor quality. Caveats baked in: "oracle" treats *unjudged*
docs as non-relevant (sparse-judgment sets like DL19 mislabel many), and generation
is stochastic (no fixed seed).

### 2.6 Evaluation
`trec_eval` via `pyserini.eval.trec_eval`, invoked once per metric with `-c -q`
(`-q` emits per-query rows consumed by the analysis module; `-l 2` is added for
`map`/`recall`). Metric sets come from the registry:

| Dataset family | Metrics |
|---|---|
| TREC DL19 / DL20 | `map`, `ndcg_cut.10`, `recall.1000` |
| DL-HARD | `ndcg_cut.10`, `recall.1000` (no `map`) |
| BEIR / BRIGHT | `ndcg_cut.10`, `recall.100`, `recall.1000` |

Negative runs are remapped (`{qid}_neg{j}` → `{qid}`), scored per index, and
macro-averaged — a sanity check that negatives retrieve genuinely non-relevant
material.

### 2.7 Datasets
Registry coverage (`dataset_registry.yaml`), **28 entries total**:
- **MS MARCO v1 passage (3):** DL19, DL20, DL-HARD.
- **BEIR v1.0.0 (13):** TREC-COVID, FiQA, TREC-NEWS, ArguAna, DBPedia-Entity,
  SciFact, NFCorpus, NQ, HotpotQA, FEVER, SciDocs, Quora, BioASQ.
- **BRIGHT (12):** Biology, Earth-Science, Economics, Psychology, Robotics,
  StackOverflow, Sustainable-Living, Pony, LeetCode, AoPS, TheoremQA-theorems,
  TheoremQA-questions.

---

## 3. Implementation

### 3.1 Package layout
A flat package `contrastive_pipeline/` (11 modules) plus a root `main.py`:

| Module | Responsibility |
|---|---|
| `main.py` | CLI entry point (`build_parser`, `main` → `run_pipeline`) |
| `__init__.py` | Side-effecting import fires `@register_method`; re-exports `run_pipeline` |
| `config.py` | Constants, `BEIR_DATASET_ALIASES`, `RetrieverConfig` |
| `datasets.py` | Dataset name resolution, topic/query loading |
| `reformulation.py` | LLM-call wiring, output parsing/splitting, save/load of query splits |
| `contrastive_qr.py` | The registered QueryGym method + all prompts |
| `retrieval.py` | BM25/dense wiring, batch retrieval, run writing, `contrastive_rerank` |
| `evaluation.py` | `trec_eval` wrappers, negative remap-and-average |
| `utils.py` | Registry I/O, logging, dir scaffolding, the `trec_eval` subprocess driver |
| `pipeline.py` | End-to-end orchestration (`run_pipeline`) |
| `neg_oracle.py` | Standalone oracle-negative experiment |
| `analysis.py` | Standalone post-hoc diagnostics |

### 3.2 Control flow (`python main.py`)
`main` parses/validates args → `pipeline.run_pipeline`:
1. **Setup** — `load_dotenv()`, `create_output_dirs`, `setup_logging`.
2. **Resolve reuse source** (if `--skip-reformulate`), read prior `pipeline_summary.json`.
3. **Resolve dataset + eval config** (registry or raw `--index-name`/`--qrels-name`).
4. **Build `RetrieverConfig`**; **resolve mode**.
5. **Step 1 — Reformulate or load**: `load_queries` → `reformulate_queries` (LLM) →
   `split_positive_negative` → `save_query_splits`; or `load_saved_query_splits`.
6. **Step 2 — Retrieve**: one searcher serves original/positive/negative; optional
   `contrastive_rerank` → `write_contrastive_run`.
7. **Step 3 — Evaluate** (unless `--skip-evaluate`) → `_write_summary_{json,txt}`.

### 3.3 Dependencies
- **QueryGym** (central): `register_method`, `create_reformulator`,
  `reformulate_batch`, `QueryItem`, `DataLoader`, `load_queries`. **The LLM client
  lives inside QueryGym** — the repo calls `self.llm.chat(...)` and never imports an
  LLM SDK directly. `--model` defaults to `gpt-4.1`; `load_dotenv()` is the only key
  handling.
- **Pyserini** (lazy imports): Lucene/Faiss searchers, `AutoQueryEncoder`,
  `get_topics`/`get_qrels`, and `trec_eval` as a subprocess.
- **doc2query / transformers / torch**: only in `neg_oracle.py`.

### 3.4 On-disk experiment layout
```
experiments/<name>/
├── pipeline_summary.json / .txt
├── queries/
│   ├── original_queries.tsv          # always
│   ├── positive_queries.tsv          # always (Boolean string in sparse mode)
│   ├── negative_queries.tsv          # dense mode only
│   ├── contrastive_records.jsonl     # per-query records
│   └── raw_reformulated.tsv          # raw LLM output per query
├── runs/
│   ├── run_original.txt
│   ├── run_positive.txt
│   ├── run_negative.txt              # dense
│   ├── run_contrastive.txt           # dense + α>0 + negatives
│   └── run_boolean.txt               # sparse
├── eval/<label>/<label>_{metrics.json,results.txt}
└── logs/
```
The oracle module writes under `oracle_neg/`; the analysis module writes
`analysis_report.txt`.

### 3.5 Configuration & reuse
Key flags: `--dataset` / `--queries-file` (mutually exclusive), `--output-dir`,
`--model` (`gpt-4.1`), `--temperature` (0.7), `--max-tokens` (512), `--k` (1000),
`--threads` (16), `--contrastive-alpha` (1.0), `--reformulation-mode` (auto),
`--retriever` (bm25), dense knobs (`--encoder`, `--encoder-device` cpu,
`--faiss-device` cpu, `--query-prefix`, `--no-l2-normalize`), eval/registry knobs,
and reuse flags (`--skip-reformulate`, `--reformulated-from`, `--skip-evaluate`).

**Reuse path:** reformulate once (e.g. with BM25), then re-retrieve with a different
retriever — queries are read from the source dir while retrieval/eval write to the
new `--output-dir`.

### 3.6 Dataset registry mechanism
`dataset_registry.yaml` is the single source of index/topic/qrels names, BM25
weights, and metric sets — overriding QueryGym's built-in dataset notion.
`resolve_dataset_name`: exact key → `BEIR_DATASET_ALIASES` (e.g. `scifact` →
`beir-v1.0.0-scifact`) → synthesized `beir-v1.0.0-<key>` → raise. Queries are pulled
via Pyserini `get_topics` and converted to `QueryItem`s (`topic_text` prefers
`title`, then `text`, then `query`).

### 3.7 Reproducibility & error handling
- Cached query splits make the expensive LLM stage re-runnable via
  `--skip-reformulate`; sparse mode is inferred only if *every* record is sparse.
- Default generation is **non-deterministic** (`temperature=0.7`) unless splits are
  reused; trec_eval is deterministic.
- Graceful degradation throughout: `_safe_json_parse` + `_fallback_result` degrade
  malformed LLM output to baseline; `batch_retrieve` has a `qids`/`q_ids` Pyserini
  compatibility shim.

---

## 4. Known Limitations & Risks

These are open design issues in the method (distinct from the bugs fixed on this
branch — per-query `-q` emission, the per-query metric-name transform, and the
documentation drift in `__init__.py` / README are resolved).

1. **No score normalization before subtraction.** `score_positive − α·score_negative`
   is only well-posed on a common scale. BM25 is unbounded and scales with query
   length/IDF mass, so positive and distractor scores are incommensurable;
   normalized dense (l2) is far better-behaved but `α` is still scale-uncalibrated.
   The method is most defensible in the **normalized-dense** regime.
2. **One-sided penalty.** Absent docs contribute a 0 penalty, never negative, and the
   candidate pool is the positive run — so the method can only **demote, never
   promote**. Recall is capped at the positive run's recall.
3. **MAX-pooling over negatives** lets a single overconfident distractor dominate; a
   bad distractor scoring high on a *relevant* doc penalizes it (this "collateral" is
   exactly what `analysis.negative_collateral` measures).
4. **`α` is a single uncalibrated CLI constant** with no per-query adaptation or search.
5. **Sparse ≠ contrastive in the same sense** — hard Boolean set-difference vs graded
   subtraction, conflated under one banner; sparse runs cannot be analyzed with the
   penalty/collateral diagnostics.
6. **Minor engineering items:** the contrastive formula is implemented twice
   (`retrieval.contrastive_rerank` and inline in `neg_oracle`); a dead
   `boolean_queries.tsv` fallback exists in `load_saved_query_splits`;
   `output.runfile_template` in the registry is never read; the `--index-name`-only
   path silently hardcodes MS-MARCO qrels/metrics defaults; `_default_dense_index`
   understands only `bge-base-en-v1.5`; `setup_logging` clears root handlers; the
   `_build_boolean_query` docstring overstates the implemented logic. There are no
   tests, no dependency pinning, and no `.env.example`.

---

## 5. File Map (quick reference)

- Core method + prompts: `contrastive_pipeline/contrastive_qr.py`
- Reranking math: `contrastive_pipeline/retrieval.py` (`contrastive_rerank`)
- Output parsing / qid `_neg{i}` keying: `contrastive_pipeline/reformulation.py`
- Orchestration: `contrastive_pipeline/pipeline.py`
- Oracle experiment: `contrastive_pipeline/neg_oracle.py`
- Diagnostics: `contrastive_pipeline/analysis.py`
- Eval + trec_eval driver: `contrastive_pipeline/evaluation.py`, `utils.py`
- Registry: `dataset_registry.yaml`
