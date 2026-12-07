"""
Regression check: hybrid retrieval must not depend on how the corpus was
ingested.

Ingesting the same documents in two separate uploads has to return the same
hybrid_search() results, same chunks in the same order with the same scores,
as ingesting them all in one upload. Before the fix, BM25 was fit on each
upload's chunks alone, so sparse weights from different uploads sat on
different scales and the ranking depended on upload history.

The index here is an in-memory stand-in that scores queries the way a
Pinecone dotproduct index does (dense dot product plus sparse dot product),
so no network or API keys are needed. The last test replays the old
per-batch behaviour to prove these queries would catch the bug coming back.
"""
import hashlib
import math
import re

import pytest
from langchain_core.documents import Document

from app.db.database import VectorDatabase


FIRST_UPLOAD = {
    "notes/cells.pdf": [
        "Mitochondria release energy from glucose during cellular respiration.",
        "Cellular respiration produces ATP, the energy currency of the cell.",
        "Glycolysis splits glucose in the cytoplasm before the Krebs cycle.",
    ],
    "notes/ecology.pdf": [
        "Energy flows through a food chain from producers to consumers.",
        "Only about ten percent of energy passes to the next trophic level.",
        "Decomposers recycle nutrients from dead organisms back into soil.",
    ],
}

SECOND_UPLOAD = {
    "notes/physics.pdf": [
        "Kinetic energy depends on mass and the square of velocity.",
        "Potential energy is stored because of an object's position.",
        "Momentum is conserved in an isolated system during collisions.",
    ],
    "notes/plants.pdf": [
        "Chlorophyll absorbs light energy for photosynthesis in chloroplasts.",
        "Photosynthesis turns carbon dioxide and water into glucose.",
    ],
}

QUERIES = [
    "where does a cell get energy from glucose",
    "how is light energy captured by plants",
    "energy lost between trophic levels",
    "momentum in collisions",
    "glucose",
]

TOP_K = 5
ALPHAS = [0.0, 0.5]


def chunks(upload):
    return [
        Document(
            page_content=text,
            metadata={
                "source_file": source_file,
                "source_name": source_file.split("/")[-1],
                "page": 0,
                "page_chunk_index": index,
            },
        )
        for source_file, texts in upload.items()
        for index, text in enumerate(texts)
    ]


class FakeDotproductIndex:
    """The Pinecone Index calls VectorDatabase makes, scored like dotproduct."""

    def __init__(self):
        self.records = {}

    def upsert(self, vectors):
        for vector in vectors:
            self.records[vector["id"]] = {
                "id": vector["id"],
                "values": list(vector["values"]),
                "sparse_values": vector.get("sparse_values"),
                "metadata": dict(vector["metadata"]),
            }

    def list(self):
        ids = list(self.records)
        for start in range(0, len(ids), 3):
            yield ids[start:start + 3]

    def fetch(self, ids):
        return {"vectors": {i: self.records[i] for i in ids if i in self.records}}

    def query(self, vector, top_k, include_metadata=True, sparse_vector=None):
        query_sparse = dict(zip(
            (sparse_vector or {}).get("indices", []),
            (sparse_vector or {}).get("values", []),
        ))
        scored = []

        for record in self.records.values():
            score = sum(q * d for q, d in zip(vector, record["values"]))
            sparse = record["sparse_values"] or {"indices": [], "values": []}
            score += sum(
                query_sparse.get(index, 0.0) * value
                for index, value in zip(sparse["indices"], sparse["values"])
            )
            scored.append((score, record["id"], record))

        # Ties break on id so the order is deterministic.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return {
            "matches": [
                {"id": vector_id, "score": score, "metadata": dict(record["metadata"])}
                for score, vector_id, record in scored[:top_k]
            ]
        }


class FakeVectorStore:
    def __init__(self, index):
        self._index = index


class HashedBagOfWordsEmbeddings:
    """Deterministic, normalized dense vectors with some lexical signal."""

    dimensions = 32

    def _embed(self, text):
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z]+", text.lower()):
            bucket = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
            vector[bucket % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)


def make_db(db_class=VectorDatabase):
    db = db_class()
    db.db = FakeVectorStore(FakeDotproductIndex())
    db.embeddings = HashedBagOfWordsEmbeddings()
    return db


def retrieval_results(db):
    return {
        (query, alpha): [
            (doc.page_content, doc.metadata["score"])
            for doc in db.hybrid_search(query, k=TOP_K, alpha=alpha)
        ]
        for query in QUERIES
        for alpha in ALPHAS
    }


def mismatches(actual, expected):
    """Queries whose ranked chunks or scores differ between the two runs."""
    different = []
    for key, expected_hits in expected.items():
        actual_hits = actual[key]
        same_order = [t for t, _ in actual_hits] == [t for t, _ in expected_hits]
        same_scores = same_order and all(
            a == pytest.approx(e) for (_, a), (_, e) in zip(actual_hits, expected_hits)
        )
        if not same_scores:
            different.append(key)
    return different


def ingest_in_one_upload(db):
    db.add_documents(chunks({**FIRST_UPLOAD, **SECOND_UPLOAD}))


def ingest_in_two_uploads(db):
    db.add_documents(chunks(FIRST_UPLOAD))
    db.add_documents(chunks(SECOND_UPLOAD))


class PerBatchBM25VectorDatabase(VectorDatabase):
    """The pre-fix add_documents: BM25 fit on the new chunks only."""

    def add_documents(self, chunks, batch_size: int = 100):
        texts = [chunk.page_content for chunk in chunks]
        sparse_vectors = self.sparse_encoder.encode_documents(texts)
        dense_vectors = self.get_embeddings().embed_documents(texts)
        vectors = []

        for chunk_index, chunk in enumerate(chunks):
            metadata = dict(chunk.metadata or {})
            metadata["text"] = chunk.page_content
            vector = {
                "id": self._document_id(chunk, chunk_index),
                "values": dense_vectors[chunk_index],
                "metadata": metadata,
            }
            if sparse_vectors[chunk_index]["indices"]:
                vector["sparse_values"] = sparse_vectors[chunk_index]
            vectors.append(vector)

        self.get_index().upsert(vectors=vectors)


def test_two_uploads_retrieve_same_as_one_upload():
    together, split = make_db(), make_db()
    ingest_in_one_upload(together)
    ingest_in_two_uploads(split)

    assert mismatches(retrieval_results(split), retrieval_results(together)) == []


def test_upload_order_does_not_change_retrieval():
    forward, backward = make_db(), make_db()
    ingest_in_two_uploads(forward)
    backward.add_documents(chunks(SECOND_UPLOAD))
    backward.add_documents(chunks(FIRST_UPLOAD))

    assert mismatches(retrieval_results(backward), retrieval_results(forward)) == []


def test_check_detects_per_batch_bm25():
    """Guard on the guard: these queries do expose the old per-batch fit."""
    together, split = make_db(PerBatchBM25VectorDatabase), make_db(PerBatchBM25VectorDatabase)
    ingest_in_one_upload(together)
    ingest_in_two_uploads(split)

    together_results = retrieval_results(together)
    split_results = retrieval_results(split)
    different = mismatches(split_results, together_results)

    assert different, "per-batch BM25 should change some hybrid results"
    assert any(
        [t for t, _ in split_results[key]] != [t for t, _ in together_results[key]]
        for key in different
    ), "per-batch BM25 should change the ranking, not just the scores"
