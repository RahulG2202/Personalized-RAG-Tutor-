"""
Read-side helpers for the chunks stored in the eval Pinecone index.

Ground truth uses the IDs Pinecone stores. Do not recompute them with
`_document_id()` from fetched metadata: Pinecone returns numbers as floats, so
page 3 comes back as 3.0 and hashes to a different ID.
"""

import hashlib

MATCH_MODES = ("chunk", "page")


def page_key(metadata):
    """`source_file#page`, with the page as a 0-based integer."""
    page = metadata.get("page")
    page = int(page) if page is not None else ""

    return f"{metadata.get('source_file', '')}#{page}"


def fetch_chunks(db):
    """Every stored chunk as {id, text, page_key, metadata}, sorted by ID."""
    chunks = [
        {
            "id": record["id"],
            "text": record["text"],
            "page_key": page_key(record["metadata"]),
            "metadata": record["metadata"],
        }
        for record in db._fetch_all_records(db.get_index())
    ]

    return sorted(chunks, key=lambda chunk: chunk["id"])


def chunk_key(chunk, match):
    return chunk["id"] if match == "chunk" else chunk["page_key"]


def document_key(document, match):
    """The key of a Document returned by hybrid_search()."""
    return document.id if match == "chunk" else page_key(document.metadata)


def corpus_fingerprint(chunks):
    """
    Short hash of the chunk IDs. IDs are content hashes, so two runs with the
    same fingerprint were scored against the same chunks.
    """
    joined = "\n".join(sorted(chunk["id"] for chunk in chunks))

    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]
