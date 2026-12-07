"""
Offline tests for the eval harness's isolation and production-index guard.

Each test copies the backend into a temp directory and runs
`python -m eval.check_env` there in a subprocess, so the real `.env` and
`eval/.env.eval` are never read or modified and no Pinecone call is made.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
EXAMPLE = (BACKEND_DIR / "eval" / ".env.eval.example").read_text()


@pytest.fixture
def backend(tmp_path):
    target = tmp_path / "backend"
    shutil.copytree(
        BACKEND_DIR,
        target,
        ignore=shutil.ignore_patterns(
            ".env", ".env.eval", "venv", ".venv", "data", "__pycache__",
            "tests", "old_version", "*.pdf",
        ),
    )
    return target


def run_check_env(backend, **env_overrides):
    env = {
        key: value for key, value in os.environ.items()
        if key not in {"PINECONE_INDEX_NAME", "AWS_S3_PREFIX", "RETRIVAL_K"}
    }
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "eval.check_env"],
        cwd=backend, env=env, capture_output=True, text=True, timeout=120,
    )


def write_eval_env(backend, index="rag-tutor-eval"):
    text = EXAMPLE.replace(
        "PINECONE_INDEX_NAME=rag-tutor-eval", f"PINECONE_INDEX_NAME={index}"
    )
    (backend / "eval" / ".env.eval").write_text(text)


def test_missing_eval_env_is_refused(backend):
    result = run_check_env(backend)
    assert result.returncode != 0
    assert "Missing" in result.stderr and ".env.eval" in result.stderr


def test_example_config_passes_offline_checks(backend):
    write_eval_env(backend)
    (backend / ".env").write_text("PINECONE_INDEX_NAME=rag-tutor-prod\n")
    result = run_check_env(backend)
    assert result.returncode == 0, result.stderr
    assert "pinecone_index         rag-tutor-eval" in result.stdout
    assert "Phase 0 environment looks good" in result.stdout


def test_same_index_as_production_is_refused(backend):
    write_eval_env(backend, index="shared-index")
    (backend / ".env").write_text("PINECONE_INDEX_NAME=shared-index\n")
    result = run_check_env(backend)
    assert result.returncode != 0
    assert "Refusing to run" in result.stderr


def test_shell_cannot_point_eval_at_production(backend):
    write_eval_env(backend)
    (backend / ".env").write_text("PINECONE_INDEX_NAME=rag-tutor-prod\n")
    result = run_check_env(backend, PINECONE_INDEX_NAME="rag-tutor-prod")
    assert result.returncode != 0
    assert "Refusing to run" in result.stderr


def test_shell_variables_override_eval_env_for_sweeps(backend):
    write_eval_env(backend)
    result = run_check_env(backend, RETRIVAL_K="7")
    assert result.returncode == 0, result.stderr
    assert "retrieval_k            7" in result.stdout
