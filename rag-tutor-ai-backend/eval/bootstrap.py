"""
Loads eval-only environment configuration and refuses to run an eval against
the production Pinecone index.

Ordering matters. `app.core.config` calls `load_dotenv(.env)` at import time,
and `load_dotenv` does not overwrite variables that are already present in
`os.environ`. So anything this module puts into the environment wins over
`.env`. `eval/__init__.py` calls `load_eval_env()` on package import, which
means every `eval.*` module is guaranteed to see the eval configuration no
matter what order it imports things in.

Precedence is: variables already exported in the shell > `eval/.env.eval` >
`.env`. Shell variables win so that a sweep can run
`RETRIVAL_K=5 python -m eval.<module>` without editing `.env.eval`. The index
guard checks the *effective* index name, so a shell override cannot point an
eval run at production either.

The index guard exists because eval runs re-ingest the frozen corpus with
`reset_db=True`, and `reset_db` deletes every vector in the configured index.
Pointing that at the production index would destroy real user data.
"""

import os
import sys
from pathlib import Path

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = BACKEND_DIR / "eval"

PROD_ENV_FILE = BACKEND_DIR / ".env"
EVAL_ENV_FILE = EVAL_DIR / ".env.eval"
EVAL_ENV_TEMPLATE = EVAL_DIR / ".env.eval.example"

CORPUS_DIR = EVAL_DIR / "corpus"
DATASETS_DIR = EVAL_DIR / "datasets"
RESULTS_DIR = EVAL_DIR / "results"

_loaded_index_name = None


class EvalConfigError(RuntimeError):
    """The eval environment is missing, incomplete, or unsafe to run against."""


def read_env_file(path):
    """Read a dotenv file into a dict without touching os.environ."""
    if not path.exists():
        return {}

    return {
        key: value.strip()
        for key, value in dotenv_values(path).items()
        if value is not None
    }


def load_eval_env(force: bool = False):
    """
    Push eval overrides into os.environ and return the eval index name.

    Idempotent: repeated calls are a no-op unless `force` is set.
    """
    global _loaded_index_name

    if _loaded_index_name is not None and not force:
        return _loaded_index_name

    if "app.core.config" in sys.modules:
        raise EvalConfigError(
            "app.core.config was imported before the eval environment was "
            "loaded, so it is already bound to the production .env. Import "
            "`eval` (or any eval.* module) before importing anything from "
            "`app`."
        )

    if not EVAL_ENV_FILE.exists():
        raise EvalConfigError(
            f"Missing {EVAL_ENV_FILE}.\n"
            f"Create it with:  cp {EVAL_ENV_TEMPLATE} {EVAL_ENV_FILE}\n"
            "then set PINECONE_INDEX_NAME to a dedicated eval index."
        )

    eval_values = read_env_file(EVAL_ENV_FILE)
    prod_values = read_env_file(PROD_ENV_FILE)

    # Shell-exported variables beat .env.eval, so sweeps can override knobs
    # per run. Everything below checks the values that will actually be used.
    effective_values = {
        key: os.environ.get(key, value) for key, value in eval_values.items()
    }

    eval_index = effective_values.get("PINECONE_INDEX_NAME", "")
    prod_index = prod_values.get("PINECONE_INDEX_NAME", "")

    if not eval_index:
        raise EvalConfigError(
            f"PINECONE_INDEX_NAME is not set in {EVAL_ENV_FILE}. Eval runs "
            "need their own index (dimension 384, metric dotproduct)."
        )

    if prod_index and eval_index == prod_index:
        raise EvalConfigError(
            f"Refusing to run: eval and production both point at Pinecone "
            f"index '{eval_index}'. Eval runs re-ingest with reset_db=True, "
            "which would delete every production vector. Set a different "
            f"PINECONE_INDEX_NAME in {EVAL_ENV_FILE}."
        )

    eval_prefix = effective_values.get("AWS_S3_PREFIX", "")
    prod_prefix = prod_values.get("AWS_S3_PREFIX", "")

    if eval_prefix and prod_prefix and eval_prefix == prod_prefix:
        print(
            f"⚠️  eval and production share S3 prefix '{eval_prefix}'. The "
            "eval corpus is no longer frozen — user uploads will drift into "
            "it and scores stop being comparable across runs."
        )

    for key, value in eval_values.items():
        os.environ.setdefault(key, value)

    for directory in (CORPUS_DIR, DATASETS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    _loaded_index_name = eval_index

    return eval_index
