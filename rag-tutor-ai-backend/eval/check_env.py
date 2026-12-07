"""
Phase 0 smoke test: prove the eval harness is wired up and isolated.

    python -m eval.check_env                 # offline checks only
    python -m eval.check_env --check-index   # also verify the Pinecone index

Offline checks confirm .env.eval loads, that the eval index is not the
production index, and that the corpus/dataset directories exist. The index
check confirms the eval index actually exists with the dimension and metric
hybrid search needs — a 384/dotproduct mismatch fails silently at query time
and would quietly poison every score downstream.

Exits non-zero if any check fails.
"""

import argparse
import os

from eval.bootstrap import (
    EVAL_ENV_FILE,
    PROD_ENV_FILE,
    read_env_file,
)
from eval.settings import active_run_config, eval_settings


def report_isolation():
    """
    Report how the eval environment differs from production.

    Purely informational — bootstrap.load_eval_env() has already aborted the
    run if isolation was actually unsafe.
    """
    prod_values = read_env_file(PROD_ENV_FILE)
    eval_values = read_env_file(EVAL_ENV_FILE)

    print(f"eval env:  {EVAL_ENV_FILE}")
    print(f"prod env:  {PROD_ENV_FILE}"
          f"{'' if PROD_ENV_FILE.exists() else '  (missing)'}")
    print("\nOverrides applied:")

    for key in sorted(eval_values):
        value = os.environ.get(key, eval_values[key])
        prod_value = prod_values.get(key)
        marker = "=" if prod_value == value else "→"
        origin = f"{prod_value} {marker} " if prod_value is not None else ""
        shell = "  (from shell)" if value != eval_values[key] else ""
        print(f"  {key:<22} {origin}{value}{shell}")

    if not prod_values.get("PINECONE_INDEX_NAME"):
        print(
            "\n⚠️  .env has no PINECONE_INDEX_NAME, so the production-index "
            "guard has nothing to compare against. Confirm by hand that "
            f"'{os.environ.get('PINECONE_INDEX_NAME')}' is not your live index."
        )


def report_paths():
    """Report corpus and golden-set status. Both are empty until Phase 1."""
    pdfs = sorted(eval_settings.CORPUS_DIR.glob("*.pdf"))
    print(f"\nCorpus ({eval_settings.CORPUS_DIR}): {len(pdfs)} PDF(s)")

    for pdf in pdfs:
        print(f"  {pdf.name}  ({pdf.stat().st_size / 1024:.0f} KB)")

    if not pdfs:
        print(
            "  (empty) — drop 3-5 frozen PDFs here, then upload them to the "
            "eval S3 prefix. Phase 1 generates the golden set from them."
        )

    golden_set = eval_settings.golden_set_path
    if golden_set.exists():
        line_count = sum(1 for _ in golden_set.open())
        print(f"\nGolden set: {golden_set} ({line_count} questions)")
    else:
        print(f"\nGolden set: not built yet — Phase 1 writes {golden_set}")


def brief(exc):
    """
    Pinecone exceptions stringify to the whole HTTP response, headers and all.
    Keep the first couple of lines, which carry the status and reason.
    """
    lines = [line for line in str(exc).strip().splitlines() if line.strip()]
    summary = " ".join(lines[:2]) if lines else exc.__class__.__name__

    return summary[:200]


def check_index():
    """Verify the eval index exists with the geometry hybrid search requires."""
    from pinecone import Pinecone

    from app.core.config import global_settings, ingestion_settings

    failures = []
    index_name = ingestion_settings.PINECONE_INDEX_NAME
    expected_dimensions = ingestion_settings.EMBEDDING_DIMENSIONS

    print(f"\nPinecone index '{index_name}':")

    if not global_settings.PINECONE_API_KEY:
        failures.append("PINECONE_API_KEY is not set")
        print("  PINECONE_API_KEY is not set")
        return failures

    client = Pinecone(api_key=global_settings.PINECONE_API_KEY)

    try:
        description = client.describe_index(index_name)
    except Exception as exc:
        failures.append(f"cannot describe index '{index_name}': {brief(exc)}")
        print(f"  unreachable: {brief(exc)}")
        print(
            f"  Create it with dimension {expected_dimensions} and "
            "metric dotproduct."
        )
        return failures

    dimension = getattr(description, "dimension", None)
    metric = getattr(description, "metric", None)

    if dimension != expected_dimensions:
        failures.append(
            f"index dimension is {dimension}, but EMBEDDING_MODEL "
            f"'{ingestion_settings.EMBEDDING_MODEL}' produces "
            f"{expected_dimensions}"
        )

    if metric != "dotproduct":
        failures.append(
            f"index metric is '{metric}'; hybrid search requires 'dotproduct' "
            "because sparse vectors are only supported on dotproduct indexes"
        )

    print(f"  dimension: {dimension} (expected {expected_dimensions})")
    print(f"  metric:    {metric} (expected dotproduct)")

    try:
        stats = client.Index(index_name).describe_index_stats()
        total = stats.get("total_vector_count") if isinstance(stats, dict) else None
        print(f"  vectors:   {total if total is not None else 'unknown'}")
    except Exception as exc:
        print(f"  vectors:   unavailable ({brief(exc)})")

    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-index",
        action="store_true",
        help="also call Pinecone to verify the eval index geometry"
    )
    args = parser.parse_args()

    report_isolation()
    report_paths()

    print("\nActive run config:")
    for key, value in active_run_config().items():
        print(f"  {key:<22} {value}")

    failures = check_index() if args.check_index else []

    if failures:
        print(f"\n❌ {len(failures)} problem(s):")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("\n✅ Phase 0 environment looks good.")


if __name__ == "__main__":
    main()
