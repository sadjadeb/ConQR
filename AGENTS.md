# AGENTS.md

## Cursor Cloud specific instructions

ContrastiveQR is a Python information-retrieval research pipeline (no web/GUI service). The
entry point is `main.py`, which calls `contrastive_pipeline.run_pipeline` (reformulate →
retrieve → evaluate). Standard commands and parameters are documented in `README.md`.

### Environment notes (non-obvious)

- Dependencies (installed by the startup update script): `querygym`, `pyserini`,
  `python-dotenv`, `pyyaml`, `transformers`, `torch`, `faiss-cpu`. See `requirements.txt`.
- `pyserini` needs a JDK (Java 21 is preinstalled) and downloads prebuilt Lucene/Faiss
  indexes + qrels on first use into `~/.cache/pyserini` (the `msmarco-v1-passage` index is
  ~2.6 GB, so the first run of a dataset is slow; later runs reuse the cache).
- `contrastive_pipeline/utils.py` shells out to the `python` executable for
  `pyserini.eval.trec_eval`. This VM only ships `python3`, so a
  `/usr/local/bin/python -> /usr/bin/python3` symlink was created during setup. If
  evaluation fails with "python: command not found", recreate it:
  `sudo ln -sf /usr/bin/python3 /usr/local/bin/python`.
- `faiss` prints `swigfaiss_avx512*` "No module named" warnings on this CPU; they are
  harmless (it falls back to a supported build).
- No GPU here: use `--encoder-device cpu --faiss-device cpu` for dense retrieval.

### Running without an LLM API key

- The reformulation step (`--dataset ... --model gpt-4o`) requires `OPENAI_API_KEY`
  (querygym builds an OpenAI-compatible client). Without a key you can still run
  retrieval + evaluation end-to-end by reusing saved reformulations:
  `python main.py --dataset msmarco-v1-passage.trecdl2019 --skip-reformulate --reformulated-from experiments/dl19_bm25 --retriever bm25 --output-dir experiments/<name>`
  This reproduces the committed baseline (map=0.3013, ndcg@10=0.5058, recall@1000=0.7501).
- Outputs go under `experiments/` (git-ignored).

### Lint / test

- There is no configured linter or test suite in this repo. `python -m compileall main.py
  contrastive_pipeline` is a quick syntax sanity check.
