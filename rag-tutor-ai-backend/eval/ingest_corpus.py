"""
Wipe the eval index and ingest the frozen corpus from the eval S3 prefix.

    python -m eval.ingest_corpus --confirm-index rag-tutor-eval

Runs the app's own ingestion, so chunks match what production would store.
Every vector in the index is deleted first, so the index name has to be
typed out.

Unlike `run_ingestion(reset_db=True)`, this waits for the wipe to show up
before ingesting. Pinecone is eventually consistent, and ingesting while old
chunks are still listed can write them back or skip PDFs as "already there".
"""

import argparse
import asyncio
import time

from app.core.config import ingestion_settings, s3_settings
from eval.corpus_index import corpus_fingerprint, fetch_chunks


def wait_until(condition, description, timeout=180, interval=3):
    deadline = time.monotonic() + timeout

    while not condition():
        if time.monotonic() > deadline:
            raise SystemExit(f"Timed out after {timeout}s waiting for {description}.")

        time.sleep(interval)


def vector_count(db):
    return db.warm_up()["total_vector_count"]


def wipe_index(db):
    # delete_all on a serverless index that has never held a vector is a 404.
    if vector_count(db) == 0:
        return

    db.reset_db()
    wait_until(
        lambda: vector_count(db) == 0 and not db._list_all_ids(db.get_index()),
        "the wiped index to read as empty",
    )


def wait_for_chunks(db):
    """Wait until the listing and the stats agree twice in a row."""
    previous = None

    def settled():
        nonlocal previous
        count = len(db._list_all_ids(db.get_index()))
        stable = count > 0 and count == previous == vector_count(db)
        previous = count
        return stable

    wait_until(settled, "the new chunks to become visible")


def ingest_corpus(db, service, storage):
    filenames = [pdf.filename for pdf in storage.list_pdfs()]

    # Checked before wiping, so a wrong prefix does not cost the index.
    if not filenames:
        raise SystemExit(
            f"No PDFs under S3 prefix '{s3_settings.AWS_S3_PREFIX}'. "
            "Nothing was deleted."
        )

    wipe_index(db)
    processed, _ = asyncio.run(service.run_ingestion(reset_db=False))

    # run_ingestion logs a PDF it cannot read and carries on. For a frozen
    # corpus, a missing file makes every later score wrong.
    remaining = list(processed)
    skipped = []

    for filename in filenames:
        if filename in remaining:
            remaining.remove(filename)
        else:
            skipped.append(filename)

    if skipped:
        raise SystemExit(
            f"These PDFs yielded no text: {', '.join(skipped)}. Fix or remove "
            "them, then ingest again. The index now holds a partial corpus."
        )

    wait_for_chunks(db)

    return fetch_chunks(db)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--confirm-index",
        required=True,
        metavar="NAME",
        help="the eval index name, to confirm that it may be wiped",
    )
    args = parser.parse_args(argv)
    index_name = ingestion_settings.PINECONE_INDEX_NAME

    if args.confirm_index != index_name:
        raise SystemExit(
            f"--confirm-index is '{args.confirm_index}', but the configured "
            f"eval index is '{index_name}'. Nothing was deleted."
        )

    from app.db.database import vector_db
    from app.services.ingest import ingest_service
    from app.services.s3_storage import s3_storage_service

    chunks = ingest_corpus(vector_db, ingest_service, s3_storage_service)
    print(
        f"\n✅ {len(chunks)} chunks in '{index_name}', "
        f"corpus fingerprint {corpus_fingerprint(chunks)}."
    )


if __name__ == "__main__":
    main()
