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
python -m pytest tests/test_eval_harness.py
```

Create the eval index in Pinecone with **dimension 384** and **metric
dotproduct** before running with `--check-index`. Dimension must match
`EMBEDDING_DIMENSIONS`, and sparse vectors — the BM25 half of hybrid search —
are only supported on dotproduct indexes.

Then drop 3–5 PDFs into `eval/corpus/` and upload them to the S3 prefix named in
`eval/.env.eval`. This is the **frozen corpus**: it must not change between runs,
or scores are not comparable.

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
├── corpus/             frozen eval PDFs (gitignored; upload to eval S3 prefix)
├── datasets/           golden_set.jsonl (Phase 1, tracked)
└── results/            per-run scores + RESULTS.md (Phase 2+, tracked)
```

## Remaining phases

1. **Golden dataset** (~60–100 Q/A pairs) — generate candidates from ingested
   chunks, then human-review. `_document_id()` in `app/db/database.py` is a
   deterministic hash of source+page+content, so ground-truth chunk IDs come
   for free. Include out-of-scope negatives to test whether the refusal rule in
   `engine.py` actually fires.
2. **Retrieval metrics** — Hit Rate@k, Recall@k, MRR, nDCG@k over a
   `k × alpha` grid. No LLM, so run this often.
3. **Generation metrics** — Ragas faithfulness, answer relevancy, context
   precision, context recall, plus refusal correctness on the negative set.
4. **Ablations** — in payoff order: `RETRIVAL_K`, `TEMPERATURE`,
   `HYBRID_ALPHA`, then chunking and embedding model (both need a re-ingest).

## Known confound: BM25 weights are fit per ingestion run

> Being fixed in [PR #3](https://github.com/RahulG2202/Personalized-RAG-Tutor-/pull/3),
> which fits BM25 statistics over the whole corpus. Until it is merged, the
> note below applies.

`add_documents()` calls `encode_documents()` on only the current run's chunks,
and `encode_documents()` builds a fresh `bm25s.BM25` index over exactly those
texts — so IDF is computed relative to that batch, not the whole corpus.

Ingest three PDFs today and one more tomorrow, and the second run's sparse
values sit on a different scale while competing in the same index.

**Consequence for eval:** every run must ingest the full corpus in one
`reset_db=True` pass, or results are not reproducible. Whether the incremental
path is bad enough to need fixing (persisting global corpus statistics) is
itself worth measuring in Phase 2.
