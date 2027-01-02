"""
BM25 sparse weights must reflect the whole corpus, not one ingestion batch.

These tests run VectorDatabase against an in-memory stand-in for the
Pinecone index, so they need no network or API keys.
"""
import pytest
from langchain_core.documents import Document

from app.db.bm25 import BM25SparseEncoder
from app.db.database import VectorDatabase


TEXTS_BY_FILE = {
    "materials/biology.pdf": [
        "Photosynthesis converts light energy into chemical energy in plants.",
        "Chlorophyll in the chloroplast absorbs light for photosynthesis.",
    ],
    "materials/physics.pdf": [
        "Newton's second law relates force, mass and acceleration.",
        "Kinetic energy depends on mass and the square of velocity.",
    ],
    "materials/chemistry.pdf": [
        "A covalent bond shares electrons between atoms.",
        "Energy is released when chemical bonds form between atoms.",
    ],
}


def chunks_for(source_file):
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
        for index, text in enumerate(TEXTS_BY_FILE[source_file])
    ]


class FakeIndex:
    """The parts of the Pinecone Index API that VectorDatabase uses."""

    def __init__(self, lag_deletes=False):
        self.records = {}
        # Deleted records that list() and fetch() still return, the way
        # Pinecone's eventually consistent deletes can.
        self.lag_deletes = lag_deletes
        self.ghosts = {}

    def upsert(self, vectors):
        for vector in vectors:
            self.records[vector["id"]] = {
                "id": vector["id"],
                "values": list(vector["values"]),
                "sparse_values": vector.get("sparse_values"),
                "metadata": dict(vector["metadata"]),
            }

    def list(self):
        ids = list(self.records) + [i for i in self.ghosts if i not in self.records]
        for start in range(0, len(ids), 3):
            yield ids[start:start + 3]

    def fetch(self, ids):
        visible = {**self.ghosts, **self.records}
        return {"vectors": {i: visible[i] for i in ids if i in visible}}

    def delete_where_source(self, source_file):
        if self.lag_deletes:
            self.ghosts.update({
                vector_id: record
                for vector_id, record in self.records.items()
                if record["metadata"].get("source_file") == source_file
            })
        self.records = {
            vector_id: record
            for vector_id, record in self.records.items()
            if record["metadata"].get("source_file") != source_file
        }


class FakeVectorStore:
    def __init__(self, index):
        self._index = index

    def delete(self, filter):
        self._index.delete_where_source(filter["source_file"])


class FakeEmbeddings:
    def __init__(self):
        self.embedded_texts = []

    def embed_documents(self, texts):
        self.embedded_texts.extend(texts)
        return [[float(len(text)), 1.0] for text in texts]


@pytest.fixture
def vdb():
    db = VectorDatabase()
    db.db = FakeVectorStore(FakeIndex())
    db.embeddings = FakeEmbeddings()
    return db


def stored_sparse_by_text(db):
    return {
        record["metadata"]["text"]: record["sparse_values"]
        for record in db.get_index().records.values()
    }


def expected_sparse_by_text(texts):
    vectors = BM25SparseEncoder().encode_documents(texts)
    return dict(zip(texts, vectors))


def assert_same_sparse(actual, expected):
    assert actual.keys() == expected.keys()
    for text, vector in expected.items():
        assert actual[text]["indices"] == vector["indices"], text
        assert actual[text]["values"] == pytest.approx(vector["values"]), text


def all_texts(*source_files):
    return [text for source in source_files for text in TEXTS_BY_FILE[source]]


def test_per_batch_fit_differs_from_corpus_fit():
    """The bug being fixed: fitting on one batch skews the weights."""
    corpus = all_texts(*TEXTS_BY_FILE)
    batch = TEXTS_BY_FILE["materials/chemistry.pdf"]

    batch_only = expected_sparse_by_text(batch)
    whole_corpus = expected_sparse_by_text(corpus)

    assert batch_only[batch[0]]["values"] != pytest.approx(
        whole_corpus[batch[0]]["values"]
    )


def test_incremental_batches_match_single_pass(vdb):
    for source_file in TEXTS_BY_FILE:
        vdb.add_documents(chunks_for(source_file))

    assert_same_sparse(
        stored_sparse_by_text(vdb),
        expected_sparse_by_text(all_texts(*TEXTS_BY_FILE)),
    )


def test_batch_order_does_not_change_weights(vdb):
    other = VectorDatabase()
    other.db = FakeVectorStore(FakeIndex())
    other.embeddings = FakeEmbeddings()

    for source_file in TEXTS_BY_FILE:
        vdb.add_documents(chunks_for(source_file))
    for source_file in reversed(list(TEXTS_BY_FILE)):
        other.add_documents(chunks_for(source_file))

    assert_same_sparse(stored_sparse_by_text(vdb), stored_sparse_by_text(other))


def test_query_scores_are_consistent_across_batches(vdb):
    """A query ranks chunks the same whether they arrived together or not."""
    single = VectorDatabase()
    single.db = FakeVectorStore(FakeIndex())
    single.embeddings = FakeEmbeddings()
    single.add_documents(
        [chunk for source in TEXTS_BY_FILE for chunk in chunks_for(source)]
    )
    for source_file in TEXTS_BY_FILE:
        vdb.add_documents(chunks_for(source_file))

    query = vdb.sparse_encoder.encode_query("chemical energy from light")
    query_weights = dict(zip(query["indices"], query["values"]))

    def scores(db):
        return {
            text: sum(
                query_weights.get(index, 0.0) * value
                for index, value in zip(sparse["indices"], sparse["values"])
            )
            for text, sparse in stored_sparse_by_text(db).items()
        }

    incremental, together = scores(vdb), scores(single)
    assert incremental.keys() == together.keys()
    for text in together:
        assert incremental[text] == pytest.approx(together[text])


def test_incremental_upload_only_embeds_new_chunks(vdb):
    vdb.add_documents(chunks_for("materials/biology.pdf"))
    vdb.embeddings.embedded_texts.clear()

    vdb.add_documents(chunks_for("materials/physics.pdf"))

    assert vdb.embeddings.embedded_texts == TEXTS_BY_FILE["materials/physics.pdf"]


def test_existing_dense_vectors_and_metadata_are_kept(vdb):
    vdb.add_documents(chunks_for("materials/biology.pdf"))
    before = {
        vector_id: (record["values"], record["metadata"])
        for vector_id, record in vdb.get_index().records.items()
    }

    vdb.add_documents(chunks_for("materials/physics.pdf"))

    for vector_id, (values, metadata) in before.items():
        record = vdb.get_index().records[vector_id]
        assert record["values"] == values
        assert record["metadata"] == metadata


def test_delete_refits_remaining_corpus(vdb):
    for source_file in TEXTS_BY_FILE:
        vdb.add_documents(chunks_for(source_file))

    vdb.delete_documents_by_source_files(["materials/physics.pdf"])

    assert_same_sparse(
        stored_sparse_by_text(vdb),
        expected_sparse_by_text(
            all_texts("materials/biology.pdf", "materials/chemistry.pdf")
        ),
    )


def test_delete_does_not_resurrect_lagging_deletes():
    """Pinecone may still list a just-deleted record; it must stay deleted."""
    db = VectorDatabase()
    db.db = FakeVectorStore(FakeIndex(lag_deletes=True))
    db.embeddings = FakeEmbeddings()
    for source_file in TEXTS_BY_FILE:
        db.add_documents(chunks_for(source_file))

    db.delete_documents_by_source_files(["materials/physics.pdf"])

    index = db.get_index()
    assert index.ghosts
    assert not set(index.ghosts) & set(index.records)
    assert_same_sparse(
        stored_sparse_by_text(db),
        expected_sparse_by_text(
            all_texts("materials/biology.pdf", "materials/chemistry.pdf")
        ),
    )
