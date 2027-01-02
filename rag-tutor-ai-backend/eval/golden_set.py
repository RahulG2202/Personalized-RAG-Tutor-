"""
Golden set and candidate files: one JSON object per line.

A golden question has:

    id                  short hash of the question
    question, answer    answer is "" for out-of-scope questions
    answerable          false for out-of-scope questions
    relevant_chunk_ids  chunks that answer it (chunk matching)
    relevant_pages      "source_file#page" keys (page matching, which survives
                        a change of chunking)

Candidates add a review `status` and a `context` list of chunk texts for the
reviewer. Neither is copied into the golden set.
"""

import hashlib
import json

GOLDEN_FIELDS = (
    "id",
    "question",
    "answer",
    "answerable",
    "relevant_chunk_ids",
    "relevant_pages",
)


class GoldenSetError(RuntimeError):
    """The golden set is missing or malformed."""


def question_id(question):
    normalized = " ".join(question.lower().split())

    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]


def read_jsonl(path):
    if not path.exists():
        return []

    rows = []

    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise GoldenSetError(f"{path}:{number} is not valid JSON: {exc}")

    return rows


def write_jsonl(path, rows):
    """Write through a temporary file so an interrupted save loses nothing."""
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    temporary.replace(path)


def load_golden_set(path):
    """Read and validate the golden set. It is hand-editable, so check it."""
    rows = read_jsonl(path)

    if not rows:
        raise GoldenSetError(
            f"{path} has no questions. Run `python -m eval.build_golden_set` "
            "and then `python -m eval.review_golden_set`."
        )

    seen = set()

    for number, row in enumerate(rows, start=1):
        missing = [field for field in GOLDEN_FIELDS if field not in row]

        if missing:
            raise GoldenSetError(f"question {number} lacks {', '.join(missing)}")

        if row["id"] in seen:
            raise GoldenSetError(f"duplicate question id {row['id']}")

        if row["answerable"] and not (
            row["relevant_chunk_ids"] and row["relevant_pages"]
        ):
            raise GoldenSetError(
                f"{row['id']} is answerable but lists no relevant chunks or pages"
            )

        seen.add(row["id"])

    return rows


def relevant_keys(row, match):
    return set(row["relevant_chunk_ids" if match == "chunk" else "relevant_pages"])
