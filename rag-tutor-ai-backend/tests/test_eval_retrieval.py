"""
Offline tests for the golden set tools and the retrieval sweep.

Importing the real `eval` package loads eval/.env.eval and refuses to run
without it. These tests use an in-memory index and a fake LLM, so a bare
package stands in for it and no environment file is read.
"""
import importlib
import json
import math
import sys
import types
from pathlib import Path

import pytest

from test_hybrid_retrieval_batches import (
    FIRST_UPLOAD,
    SECOND_UPLOAD,
    FakeDotproductIndex,
    chunks as make_chunks,
    make_db,
)

package = types.ModuleType("eval")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "eval")]
sys.modules["eval"] = package

build_golden_set = importlib.import_module("eval.build_golden_set")
corpus_index = importlib.import_module("eval.corpus_index")
golden_set = importlib.import_module("eval.golden_set")
ingest_corpus = importlib.import_module("eval.ingest_corpus")
metrics = importlib.import_module("eval.metrics")
review_golden_set = importlib.import_module("eval.review_golden_set")
run_retrieval = importlib.import_module("eval.run_retrieval")
eval_settings = importlib.import_module("eval.settings").eval_settings


class PineconeLikeIndex(FakeDotproductIndex):
    """Returns numeric metadata as floats, as Pinecone does."""

    def upsert(self, vectors):
        super().upsert(vectors)
        for record in self.records.values():
            record["metadata"] = {
                key: float(value) if isinstance(value, int) else value
                for key, value in record["metadata"].items()
            }

    def describe_index_stats(self):
        return {"total_vector_count": len(self.records)}


@pytest.fixture
def db():
    database = make_db()
    database.db._index = PineconeLikeIndex()
    database.add_documents(make_chunks({**FIRST_UPLOAD, **SECOND_UPLOAD}))
    return database


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_settings, "DATASETS_DIR", tmp_path)
    monkeypatch.setattr(eval_settings, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(build_golden_set, "MIN_CHUNK_CHARS", 1)
    return tmp_path


def golden_row(chunk, question, **changes):
    return {
        "id": golden_set.question_id(question),
        "question": question,
        "answer": "An answer.",
        "answerable": True,
        "relevant_chunk_ids": [chunk["id"]],
        "relevant_pages": [chunk["page_key"]],
        **changes,
    }


def find_chunk(db, text):
    return next(c for c in corpus_index.fetch_chunks(db) if text in c["text"])


# ---- metrics ----------------------------------------------------------------

def test_metrics_for_a_known_ranking():
    scores = metrics.score_question(["x", "a", "y", "b"], {"a", "b"}, k=3)

    assert scores["hit_rate"] == 1
    assert scores["recall"] == 0.5
    assert scores["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert scores["ndcg"] == pytest.approx((1 / math.log2(3)) / ideal)


def test_metrics_miss_and_perfect():
    assert set(metrics.score_question(["x"], {"a"}, 3).values()) == {0.0}
    assert set(metrics.score_question(["a", "b"], {"a", "b"}, 2).values()) == {1.0}


def test_repeated_page_is_credited_once():
    scores = metrics.score_question(["p1", "p1", "p2"], {"p1", "p2"}, k=2)

    assert scores["recall"] == 0.5
    assert scores["ndcg"] < 1


def test_bootstrap_interval_separates_signal_from_no_change():
    low, high = metrics.paired_bootstrap_interval([1.0] * 20, [0.0] * 20)
    assert (low, high) == (1, 1)

    low, high = metrics.paired_bootstrap_interval([1.0, 0.0] * 20, [0.0, 1.0] * 20)
    assert low < 0 < high


# ---- retrieval sweep --------------------------------------------------------

def test_hybrid_search_returns_stored_chunk_ids(db):
    """Recomputing IDs fails: Pinecone turns page 0 into 0.0."""
    stored = set(db.get_index().records)
    documents = db.hybrid_search("glucose", k=5)

    assert documents and all(document.id in stored for document in documents)
    assert db._document_id(documents[0], 0) not in stored


def test_sweep_scores_and_saves_results(db, workspace):
    target = find_chunk(db, "Momentum")
    golden_set.write_jsonl(eval_settings.golden_set_path, [
        golden_row(target, "momentum in collisions"),
        golden_row(target, "who won the cup?", answerable=False,
                   relevant_chunk_ids=[], relevant_pages=[]),
    ])
    result, table = run_retrieval.run(db, [1, 5], [0.1, 0.9], "chunk")
    path = run_retrieval.write_results(result, table)

    # The configured baseline (k=3, alpha=0.5) joins the requested grid.
    assert {(r["k"], r["alpha"]) for r in result["grid"]} == {
        (k, alpha) for k in (1, 3, 5) for alpha in (0.1, 0.5, 0.9)
    }
    assert result["question_count"] == 1
    assert all(row["mrr"] == 1 for row in result["grid"])
    assert json.loads(path.read_text())["grid"] == result["grid"]
    assert table in eval_settings.results_summary_path.read_text()


def test_sweep_embeds_each_question_once(db):
    target = find_chunk(db, "Momentum")
    golden_set.write_jsonl(
        eval_settings.golden_set_path, [golden_row(target, "momentum")]
    )
    calls = []
    original = db.embeddings.embed_query
    db.embeddings.embed_query = lambda text: calls.append(text) or original(text)
    run_retrieval.run(db, [1], [0.1, 0.5, 0.9], "chunk")

    assert calls == ["momentum"]


def test_stale_chunk_labels_are_refused_but_pages_still_match(db):
    target = find_chunk(db, "Momentum")
    golden_set.write_jsonl(eval_settings.golden_set_path, [
        golden_row(target, "momentum", relevant_chunk_ids=["old-chunking"]),
    ])

    with pytest.raises(golden_set.GoldenSetError, match="--match page"):
        run_retrieval.run(db, [3], [0.5], "chunk")

    result, _ = run_retrieval.run(db, [3], [0.5], "page")
    assert result["grid"][0]["hit_rate"] == 1


# ---- golden set -------------------------------------------------------------

class FakeLLM:
    def with_structured_output(self, schema):
        def invoke(prompt):
            if schema is build_golden_set.GeneratedNegatives:
                return schema(questions=["What is a quark?"])
            passage = prompt.split("<passage>\n")[1].split("\n</passage>")[0]
            if "Glycolysis" in passage:
                raise RuntimeError("rate limited")
            return schema(usable="Decomposers" not in passage,
                          question=f"Q about {passage}", answer="A")
        return types.SimpleNamespace(invoke=invoke)


def test_sampling_is_spread_across_pdfs_and_repeatable(db):
    stored = corpus_index.fetch_chunks(db)
    picked = build_golden_set.sample_chunks(stored, 4, seed=1)

    assert len({c["metadata"]["source_file"] for c in picked}) == 4
    assert picked == build_golden_set.sample_chunks(stored, 4, seed=1)


def test_build_review_and_rebuild(db):
    added, errors = build_golden_set.build(db, FakeLLM(), 50, 1, seed=0)

    # 11 chunks, one unusable and one failed, plus one negative.
    assert added == 10
    assert errors == ["rate limited"]

    answers = iter(["a", "r", "e", "An edited question?", "", "q"])
    golden, pending = review_golden_set.review(ask=lambda _: next(answers))

    assert pending == 7
    assert [row["question"] for row in golden][1] == "An edited question?"
    assert all(set(row) == set(golden_set.GOLDEN_FIELDS) for row in golden)
    assert golden_set.load_golden_set(eval_settings.golden_set_path) == golden

    # A rebuild keeps review decisions and does not repeat used chunks.
    added, _ = build_golden_set.build(db, FakeLLM(), 50, 1, seed=0)
    statuses = [r["status"] for r in golden_set.read_jsonl(eval_settings.candidates_path)]
    assert added == 0
    assert (statuses.count("accepted"), statuses.count("rejected")) == (2, 1)


def test_golden_set_rejects_unlabelled_question(db):
    row = golden_row(find_chunk(db, "Momentum"), "momentum", relevant_pages=[])
    golden_set.write_jsonl(eval_settings.golden_set_path, [row])

    with pytest.raises(golden_set.GoldenSetError, match="no relevant"):
        golden_set.load_golden_set(eval_settings.golden_set_path)


# ---- corpus ingest ----------------------------------------------------------

def storage(*filenames):
    pdfs = [types.SimpleNamespace(filename=name) for name in filenames]
    return types.SimpleNamespace(list_pdfs=lambda: pdfs)


def service(db, processed, seen):
    async def run_ingestion(reset_db):
        seen.append(len(db.get_index().records))
        db.add_documents(make_chunks(FIRST_UPLOAD))
        return processed, len(processed)
    return types.SimpleNamespace(run_ingestion=run_ingestion)


@pytest.fixture
def lagging_wipe(db, monkeypatch):
    """The wipe only becomes visible after the second wait."""
    sleeps = []

    def sleep(_):
        sleeps.append(1)
        if len(sleeps) == 2:
            db.get_index().records.clear()

    monkeypatch.setattr(ingest_corpus.time, "sleep", sleep)
    db.reset_db = lambda: None


def test_ingest_waits_for_the_wipe(db, lagging_wipe):
    seen = []
    chunks = ingest_corpus.ingest_corpus(
        db, service(db, ["a.pdf"], seen), storage("a.pdf")
    )

    assert seen == [0]
    assert len(chunks) == 6


def test_ingest_reports_unreadable_pdf(db, lagging_wipe):
    with pytest.raises(SystemExit, match="scan.pdf"):
        ingest_corpus.ingest_corpus(
            db, service(db, ["a.pdf"], []), storage("a.pdf", "scan.pdf")
        )


def test_ingest_keeps_index_when_there_is_nothing_to_ingest(db):
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        ingest_corpus.ingest_corpus(db, service(db, [], []), storage())

    assert len(db.get_index().records) == 11


def test_ingest_requires_the_configured_index_name(monkeypatch):
    monkeypatch.setattr(
        ingest_corpus.ingestion_settings, "PINECONE_INDEX_NAME", "rag-tutor-eval"
    )
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        ingest_corpus.main(["--confirm-index", "rag-tutor-prod"])
