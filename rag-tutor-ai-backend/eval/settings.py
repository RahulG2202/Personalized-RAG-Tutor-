"""
Settings that only exist for evaluation (judge model, dataset/result paths).

Knobs that the application itself uses — RETRIVAL_K, HYBRID_ALPHA, TEMPERATURE,
LLM_MODEL — are deliberately *not* redefined here. They are read from
`app.core.config` so an eval always measures the same code path production
runs, with `.env.eval` supplying the values.

Run eval modules as `python -m eval.<module>` from the backend directory. That
executes `eval/__init__.py` first, which loads `.env.eval`.
"""

from pathlib import Path

from pydantic_settings import BaseSettings

from eval.bootstrap import CORPUS_DIR, DATASETS_DIR, RESULTS_DIR
from app.core.config import env_float, env_value


class EvalSettings(BaseSettings):
    # Phase 3 uses an LLM as judge. It must be a stronger model than the one
    # under test — judging a model with itself produces self-preference bias
    # and inflated faithfulness scores.
    JUDGE_MODEL: str = env_value("EVAL_JUDGE_MODEL", "gemini-2.5-pro")
    JUDGE_TEMPERATURE: float = env_float("EVAL_JUDGE_TEMPERATURE", 0.0)

    CORPUS_DIR: Path = CORPUS_DIR
    DATASETS_DIR: Path = DATASETS_DIR
    RESULTS_DIR: Path = RESULTS_DIR

    @property
    def golden_set_path(self) -> Path:
        return self.DATASETS_DIR / "golden_set.jsonl"

    @property
    def candidates_path(self) -> Path:
        return self.DATASETS_DIR / "golden_candidates.jsonl"

    @property
    def results_summary_path(self) -> Path:
        return self.RESULTS_DIR / "RESULTS.md"


eval_settings = EvalSettings()


def active_run_config():
    """
    Snapshot of every knob that changes a score, for provenance in result files.

    Imported lazily so that reading settings does not pull in the Pinecone and
    embedding clients that app.core.config's consumers construct.
    """
    from app.core.config import chat_settings, ingestion_settings

    return {
        "llm_model": chat_settings.LLM_MODEL,
        "retrieval_k": chat_settings.RETRIVAL_K,
        "hybrid_alpha": chat_settings.HYBRID_ALPHA,
        "temperature": chat_settings.TEMPERATURE,
        "embedding_model": ingestion_settings.EMBEDDING_MODEL,
        "embedding_dimensions": ingestion_settings.EMBEDDING_DIMENSIONS,
        "pinecone_index": ingestion_settings.PINECONE_INDEX_NAME,
        "judge_model": eval_settings.JUDGE_MODEL,
    }
