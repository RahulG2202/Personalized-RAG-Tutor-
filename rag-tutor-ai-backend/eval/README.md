# RAG evaluation harness

Offline evaluation for the tutor's retrieval and generation quality. Nothing
here is imported by the running application.

The pipeline has two failure surfaces, and a bad answer alone does not tell you
which one broke:

- **Retrieval** — `vector_db.hybrid_search()`, driven by `RETRIVAL_K` and `HYBRID_ALPHA`
- **Generation** — Gemini at `TEMPERATURE`, with the "answer only from context" prompt in `app/core/engine.py`

They are measured separately. Retrieval is cheap and deterministic; generation
needs an LLM judge.

## Phase 0 setup (this directory)

The backend targets Python 3.10; the pinned requirements do not install on
3.13. All commands run from `rag-tutor-ai-backend/`.

```bash
cd rag-tutor-ai-backend
python3.10 -m venv venv && source venv/bin/activate   # or: uv venv -p 3.10
pip install -r requirements-eval.txt

cp eval/.env.eval.example eval/.env.eval
# edit eval/.env.eval — PINECONE_INDEX_NAME must differ from the one in .env

python -m eval.check_env                 # offline: isolation, paths, run config
python -m eval.check_env --check-index   # also checks the Pinecone index (needs PINECONE_API_KEY)
```

Both exit non-zero on failure. The harness's own guard rails have offline tests
that need no keys and never touch your real `.env`:

```bash
python -m pytest tests/test_eval_harness.py tests/test_eval_retrieval.py
```

Create the eval index in Pinecone with **dimension 384** and **metric
dotproduct** before running with `--check-index`. Dimension must match
`EMBEDDING_DIMENSIONS`, and sparse vectors — the BM25 half of hybrid search —
are only supported on dotproduct indexes.

Then drop 3–5 PDFs into `eval/corpus/` and upload them to the S3 prefix named in
`eval/.env.eval`. This is the **frozen corpus**: it must not change between runs,
or scores are not comparable.

## Phase 1: golden set

These need `PINECONE_API_KEY`, `HUGGINGFACEHUB_API_TOKEN`, `GOOGLE_API_KEY` and
the S3 settings, from `.env` or the shell.

```bash
# 1. Wipe the eval index and ingest the frozen corpus
python -m eval.ingest_corpus --confirm-index rag-tutor-eval

# 2. Generate candidate questions with EVAL_JUDGE_MODEL
python -m eval.build_golden_set --count 80 --negatives 15

# 3. Accept, edit or reject each one (saves as you go)
python -m eval.review_golden_set
```

Only accepted questions reach `datasets/golden_set.jsonl`, which is tracked in
git. Candidates hold full chunk text, so they stay local. Out-of-scope
candidates are shown next to the closest chunks in the index, because the model
that wrote them only saw a sample of the corpus.

Each question is labelled with the one chunk it was written from. If another
chunk answers it just as well, add that chunk's ID to `relevant_chunk_ids` and
its `source_file#page` key to `relevant_pages`, otherwise a good result is
scored as a miss. Until then, recall equals hit rate.

## Phase 2: retrieval sweep

```bash
python -m eval.run_retrieval
python -m eval.run_retrieval --k 1,3,5 --alpha 0.3,0.5 --match page
```

Scores hit rate, recall, MRR and nDCG for every `k × alpha` pair. Each run
appends a table to `results/RESULTS.md` and saves every ranking to
`results/<run>.json`. Your configured `RETRIVAL_K` and `HYBRID_ALPHA` are always
included as the baseline.

- **Comparing alphas:** the last column is the nDCG change against the baseline
  alpha at the same `k`, with a 95% interval. If the interval includes 0, the
  golden set can't tell the two apart. A full grid makes many comparisons, so
  a narrow win may still be chance.
- **Comparing k:** hit rate and recall can only go up with `k`. Weigh the gain
  against the longer prompt.
- **Alpha 0 and 1** send Pinecone an all-zero dense or sparse vector. That is
  untested against a real index, so they are not in the default grid.
- **After a chunking change,** chunk IDs change and the run refuses to start.
  Use `--match page`, which counts any chunk from the right page.

## How isolation works

`eval/__init__.py` calls `load_eval_env()` on import, which writes
`eval/.env.eval` into `os.environ`. Because `app.core.config` uses
`load_dotenv()` — which never overwrites variables that are already set — the
eval values win over `.env`.

Precedence is **shell > `eval/.env.eval` > `.env`**. Variables you export in
the shell win, so a sweep can override one knob per run without editing files:

```bash
RETRIVAL_K=5 HYBRID_ALPHA=0.3 python -m eval.check_env
```

The production-index guard checks the effective value, so a shell-exported
`PINECONE_INDEX_NAME` that matches `.env` is refused too.

That ordering is load-bearing, so always run eval modules as
`python -m eval.<module>` from the backend directory. Executing a file directly
(`python eval/check_env.py`) skips the package `__init__` and would talk to
production. `bootstrap.py` raises if `app.core.config` was somehow imported
first, and hard-aborts if the eval and production index names match — eval runs
re-ingest with `reset_db=True`, which deletes every vector in the index.

## Knobs under test

All four are environment-driven in `app/core/config.py`, so a sweep sets them
per run rather than editing source. Baselines match the production defaults:

| Variable | Default | Phase |
|---|---|---|
| `RETRIVAL_K` | 3 | 2, 4 |
| `HYBRID_ALPHA` | 0.5 | 2, 4 |
| `TEMPERATURE` | 0.7 | 3, 4 |
| `LLM_MODEL` | `gemini-2.5-flash` | 4 |
| `EVAL_JUDGE_MODEL` | `gemini-2.5-pro` | 3 |

The judge must be a stronger model than `LLM_MODEL`. Judging `gemini-2.5-flash`
with `gemini-2.5-flash` produces self-preference bias, not a measurement.

## Layout

```
eval/
├── bootstrap.py        env loading + production-index guard
├── settings.py         judge model, paths, run-config snapshot
├── check_env.py        Phase 0 smoke test
├── ingest_corpus.py    Phase 1: wipe and ingest the frozen corpus
├── build_golden_set.py Phase 1: generate candidate questions
├── review_golden_set.py Phase 1: accept, edit or reject candidates
├── run_retrieval.py    Phase 2: k × alpha sweep
├── metrics.py          hit rate, recall, MRR, nDCG, bootstrap interval
├── golden_set.py       golden set format and validation
├── corpus_index.py     reads chunks back from the eval index
├── corpus/             frozen eval PDFs (gitignored; upload to eval S3 prefix)
├── datasets/           golden_set.jsonl (Phase 1, tracked)
└── results/            per-run scores + RESULTS.md (Phase 2+, tracked)
```

## Remaining phases

3. **Generation metrics** — Ragas faithfulness, answer relevancy, context
   precision, context recall, plus refusal correctness on the out-of-scope set.
4. **Ablations** — in payoff order: `RETRIVAL_K`, `TEMPERATURE`,
   `HYBRID_ALPHA`, then chunking and embedding model (both need a re-ingest).

## BM25 weights

BM25 statistics are fit over the whole corpus on every ingest (PR #3), so scores
no longer depend on how uploads were split. An index filled before that change
keeps its old weights until the next ingest that adds or deletes a document, or
one call to `vector_db.refresh_sparse_vectors()`. `eval.ingest_corpus` starts
from an empty index, so eval runs are not affected.
