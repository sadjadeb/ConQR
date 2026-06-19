# ContrastiveQR — Results & Experiment Tracker

This file is where we record the outcome of every experiment so we can compare
approaches over time. Fill in a row each time you run something. No results are
recorded yet — the tables below are templates with the columns explained.

---

## How to read this file (start here)

**What the project does, in one sentence.** Given a search query, the system asks
a language model to describe both the meaning the user *wants* and the misleading
meanings they *don't* want, then re-orders search results to favor the wanted
meaning and push down the unwanted ones.

**Some words used in the tables:**

- **Dataset** — a fixed collection of documents plus a list of test questions and,
  for each question, the documents a human judged to be correct answers. We use
  standard public datasets so results can be compared with other research.
- **Query** — one search question.
- **Relevant document** — a document a human marked as a correct answer for a query.
- **Retriever** — the engine that finds documents for a query. Two kinds are used:
  - **Word-matching retriever (BM25)** — finds documents that contain the same
    words as the query.
  - **Meaning-based retriever (dense)** — finds documents whose *meaning* is close
    to the query, even if they use different words.
- **Query variants** the system produces and compares:
  - **Original** — the query exactly as typed (the baseline to beat).
  - **Positive** — a rewritten query focused only on the intended meaning.
  - **Negative** — one or more queries describing the *wrong* / distracting meanings.
  - **Contrastive** — the final result list after rewarding documents that match
    the positive query and penalizing those that match the negative queries.
  - **Boolean (word-matching mode only)** — a single keyword query that requires the
    good words and excludes the bad words.
- **Penalty weight** — a dial (written as a number, default 1.0) controlling how
  strongly documents matching the unwanted meanings are pushed down. 0 means "don't
  push anything down" (no contrast); larger means "push down harder."

**The score columns (all scores run from 0 to 1; higher is always better):**

- **Top-10 quality** — how good the first 10 results are, giving more credit when the
  best documents sit highest. (Technical name: nDCG at 10.)
- **Overall precision** — how well *all* the correct documents are ranked across the
  whole result list, not just the top 10. (Technical name: mean average precision, MAP.)
- **Found-in-top-100** — of all the documents that should have been found, the
  fraction that appear anywhere in the top 100 results. (Technical name: recall at 100.)
- **Found-in-top-1000** — same idea, measured over the top 1000 results.
  (Technical name: recall at 1000.)

> Note on which scores apply: the TREC Deep Learning datasets report Overall
> precision, Top-10 quality, and Found-in-top-1000. The BEIR and BRIGHT datasets
> report Top-10 quality, Found-in-top-100, and Found-in-top-1000 (no Overall
> precision). Leave a cell blank ("—") when a score does not apply to that dataset.

---

## Table 1 — Did the method help? (headline comparison)

The most important question: does the **Contrastive** result beat the plain
**Original** query, and does it beat the **Positive** rewrite on its own? If
Contrastive does not beat Positive, the "negative" machinery added nothing.
One row per dataset + retriever. Numbers are **Top-10 quality** (0 to 1, higher better).

| Dataset | Retriever | Original | Positive | Contrastive | Best variant | Contrastive beats Positive? |
|---|---|---|---|---|---|---|
| NFCorpus | word-matching (BM25) | 0.3218 | _(pending — needs language-model key)_ | _(pending — needs language-model key)_ | — | _(pending)_ |

---

## Real results — TREC Deep Learning 2019, the NOT variation (word-matching / BM25)

43 test queries, word-matching retriever (BM25, k1 = 0.9, b = 0.4), graded relevance
judgments. The positive/negative keywords were produced once by a language model
(GPT-4.1) and reused — no new language-model calls. "Before fix" = the unwanted
keywords were mistakenly searched *for* (the operator bug). "After fix" = the
unwanted keywords are truly excluded.

| Variant | What it does | Top-10 quality | Overall precision | Found-in-top-1000 |
|---|---|---|---|---|
| Original query | plain query, no rewrite | 0.5058 | 0.3013 | 0.7501 |
| NOT variation — before fix | negatives wrongly added as positive words | 0.4953 | 0.3166 | 0.8301 |
| NOT variation — after fix | negatives truly excluded | 0.2679 | 0.1133 | 0.2971 |

Plain reading: correctly excluding the "unwanted" keywords makes results **much
worse**, not better — Top-10 quality nearly halves (0.51 → 0.27) and Found-in-top-1000
collapses (0.75 → 0.30). Reason: the language model's unwanted keywords are broad,
common words (for example "treatment", "adult", "removal", "outdoor", "repair") that
also appear in correct documents, so hard exclusion throws out correct documents
along with the unwanted ones. The earlier (buggy) version only looked fine because
the exclusion did nothing — it was really just adding more positive words.

Takeaway: on this dataset the hard-exclusion ("NOT") design hurts. A softer, graded
penalty (push unwanted documents down instead of deleting them) and/or much narrower
unwanted keywords would be needed for the idea to help here.

---

## Table 2 — Full scores for every run

One row per experiment, with all scores. This is the master record.

| Run ID | Date | Dataset | Retriever | Variant | Penalty weight | Top-10 quality | Overall precision | Found-in-top-100 | Found-in-top-1000 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| nfcorpus-bm25-orig | 2026-06-18 | NFCorpus | word-matching (BM25) | Original | n/a | 0.3218 | — | 0.2457 | 0.3704 | Real baseline; 323 test queries; no language model used. Overall precision not reported for this dataset. |
| dl19-sparse | 2026-06-18 | DL19 | word-matching (BM25) | Original | n/a | 0.5058 | 0.3013 | — | 0.7501 | 43 queries; baseline. |
| dl19-sparse | 2026-06-18 | DL19 | word-matching (BM25) | NOT, before fix | n/a | 0.4953 | 0.3166 | — | 0.8301 | Operator bug — negatives added as positive words. |
| dl19-sparse | 2026-06-18 | DL19 | word-matching (BM25) | NOT, after fix | n/a | 0.2679 | 0.1133 | — | 0.2971 | Real exclusion; hurts a lot (negatives are broad common words). |

How to fill a typical run: record the Original, Positive, and Contrastive variants
as separate rows sharing the same Run ID, so they can be compared side by side.

---

## Table 3 — Best-case test ("oracle" experiment)

This test answers: *if the system had perfect examples of the distracting documents,
would pushing them down help at all?* Instead of asking the language model to guess
the distractions, it takes the actual wrong documents that ranked high for each
query and builds the negative examples from those. If even this best case barely
helps, the whole idea has a low ceiling; if it helps a lot, the remaining challenge
is just making the language model's guesses as good as these ideal ones.

| Dataset | Retriever | Positive (Top-10 quality) | Best-case contrastive (Top-10 quality) | Change | Notes |
|---|---|---|---|---|---|
| _(none yet)_ | — | — | — | — | — |

---

## Table 4 — Penalty-weight sweep

Shows how the result changes as the penalty dial is turned up. Helps pick a good
default and see whether pushing harder helps or starts hurting (by accidentally
demoting correct documents). One row per penalty-weight value tried.

| Dataset | Retriever | Penalty weight | Top-10 quality | Found-in-top-1000 | Notes |
|---|---|---|---|---|---|
| _(none yet)_ | — | 0.0 (no contrast) | — | — | baseline = Positive only |
| _(none yet)_ | — | 0.5 | — | — | — |
| _(none yet)_ | — | 1.0 (default) | — | — | — |

---

## Table 5 — Experiment log (how each run was produced)

Provenance so any run can be reproduced exactly. The Run ID links back to Tables 1–4.

| Run ID | Date | Language model | Random seed | Command / settings | Output folder | Status |
|---|---|---|---|---|---|---|
| nfcorpus-bm25-orig | 2026-06-18 | none (original query, not rewritten) | n/a | beir-v1.0.0-nfcorpus.flat, BM25 k1=0.9 b=0.4, top 1000 | experiments/nfcorpus_bm25_original | done |
| dl19-sparse | 2026-06-18 | GPT-4.1 keywords reused (no new calls) | n/a (skip-reformulate) | msmarco-v1-passage, BM25 k1=0.9 b=0.4, sparse MUST_NOT; keywords from experiments/dl19_bm25 | experiments/dl19_sparse_fixed | done |

---

## Verification results — Boolean operator fix (mechanism check, not retrieval quality)

This is not a retrieval-quality score; it is a sanity check confirming a bug fix.
Background: in the word-matching (BM25) mode, the system used to hand the search
engine a text string like `(good words) NOT (bad words)`. The engine treated the
words `AND`/`NOT` as ordinary search words, so the operators did nothing — the "bad
words" were actually searched *for*. The fix builds the query in code instead, so
"require" and "exclude" are honored. Reproduced on a downloaded standard dataset
(NFCorpus), same word-matching settings as every experiment (k1 = 0.9, b = 0.4).

Example query: keep documents about "diabetes", exclude documents about "cancer".

| Operator | What it should do | Before the fix (text string) | After the fix (built in code) |
|---|---|---|---|
| Require both words ("AND") | return only documents containing both words | 1000 results, only 99 had both — same as a loose either-word search; "AND" ignored | 101 results, all genuinely contain both words |
| Exclude a word ("NOT") | return "diabetes" docs, drop every "cancer" doc | 1000 results, 738 still contained "cancer" — exclusion ignored | 263 results, 0 contained "cancer" |

**Original word-matching (BM25) vs the NOT variation, side by side** (same example
query, same downloaded NFCorpus index, k1 = 0.9, b = 0.4). Keep documents about
"diabetes"; the NOT variation additionally removes any document about "cancer":

| Condition | Terms used | Documents returned | Of those, also about "cancer" |
|---|---|---|---|
| Original (BM25) | keep: "diabetes" | 364 | 101 |
| NOT variation | keep: "diabetes"; exclude: "cancer" | 263 | 0 |

The "exclude" is applied as a Lucene MUST_NOT clause built in code — the words
"excluding"/"NOT" are never part of the search text (passing them as text is the
original bug). The NOT variation returns the same documents minus exactly the 101
that were about the excluded topic, and removes none of the others — which is what
the fix is meant to do.

How to reproduce: load the downloaded `beir-v1.0.0-nfcorpus.flat` index with
k1 = 0.9, b = 0.4; compare `searcher.search("diabetes NOT cancer")` (string) against
a query built with the code's `bm25_boolean_search` (positive word kept, negative
word excluded). The string version leaves most "cancer" documents in; the built
version removes them all. Note: the live system keeps positive words as an
either-word ("OR") group and only uses the exclude ("NOT") behavior — so the
"NOT" row reflects the shipped fix; the "AND" row just shows the capability exists.

---

## How to judge the numbers (plain-language cautions)

- **Always compare Contrastive to Positive, not just to Original.** Beating the
  untouched query is easy; the real test is whether the negative examples add
  anything on top of a good positive rewrite.
- **Small test sets are noisy.** Some datasets have only ~40–55 queries, so a tiny
  score change may be chance, not a real improvement. Note when a difference looks
  too small to trust.
- **A higher score on one dataset is not the whole story.** Report every dataset
  tried, not only the ones that look good.
- **Word-matching mode uses hard exclusion.** In the word-matching (BM25) retriever,
  an unwanted keyword that also appears in a correct document will drop that
  document entirely, which can lower the "found" scores. Watch those columns.
- **Record the random seed and language model.** Results can shift between runs if
  these change; Table 5 keeps them so comparisons stay fair.
