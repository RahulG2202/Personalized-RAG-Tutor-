"""
Review candidate questions one at a time and build the golden set.

    python -m eval.review_golden_set

Accepted questions go to eval/datasets/golden_set.jsonl. Progress is saved
after every answer, so you can quit and pick up later.
"""

from eval.golden_set import GOLDEN_FIELDS, question_id, read_jsonl, write_jsonl
from eval.settings import eval_settings

CONTEXT_PREVIEW_CHARS = 1500


def show(candidate, position, total):
    print("\n" + "=" * 72)
    kind = "answerable" if candidate["answerable"] else "OUT OF SCOPE"
    print(f"[{position}/{total}] {kind}\n")

    if candidate["answerable"]:
        print("Check that the source answers the question.")
    else:
        print("Check that none of these, the closest chunks, answers the question.")

    for text in candidate["context"]:
        ellipsis = "..." if len(text) > CONTEXT_PREVIEW_CHARS else ""
        print(f"\n  | {text[:CONTEXT_PREVIEW_CHARS]}{ellipsis}")

    print(f"\nQ: {candidate['question']}")

    if candidate["answerable"]:
        print(f"A: {candidate['answer']}")


def edit(candidate, ask):
    """Return an edited copy. Enter keeps the current text."""
    edited = dict(candidate)
    edited["question"] = ask("New question: ").strip() or candidate["question"]

    if candidate["answerable"]:
        edited["answer"] = ask("New answer: ").strip() or candidate["answer"]

    edited["id"] = question_id(edited["question"])

    return edited


def accept(candidate, golden):
    """Add to golden in place. False if the question is already there."""
    if any(row["id"] == candidate["id"] for row in golden):
        return False

    golden.append({field: candidate[field] for field in GOLDEN_FIELDS})

    return True


def review(ask=input):
    candidates = read_jsonl(eval_settings.candidates_path)
    golden = read_jsonl(eval_settings.golden_set_path)
    pending = [
        index for index, row in enumerate(candidates)
        if row["status"] == "pending"
    ]

    for position, index in enumerate(pending, start=1):
        candidate = candidates[index]
        show(candidate, position, len(pending))
        choice = ""

        while choice not in {"a", "e", "r", "s", "q"}:
            choice = ask("[a]ccept [e]dit [r]eject [s]kip [q]uit: ").strip().lower()

        if choice == "q":
            break

        if choice == "s":
            continue

        if choice == "r":
            candidate["status"] = "rejected"
        else:
            final = edit(candidate, ask) if choice == "e" else candidate

            if not accept(final, golden):
                print("Already in the golden set, so not added again.")

            write_jsonl(eval_settings.golden_set_path, golden)
            # The candidate keeps its own id so a rebuild still sees it as used.
            candidate["status"] = "accepted"

        write_jsonl(eval_settings.candidates_path, candidates)

    return golden, sum(row["status"] == "pending" for row in candidates)


def main():
    if not eval_settings.candidates_path.exists():
        raise SystemExit("No candidates yet. Run `python -m eval.build_golden_set`.")

    golden, pending = review()
    negatives = sum(not row["answerable"] for row in golden)
    print(
        f"\nGolden set: {len(golden)} questions ({negatives} out of scope). "
        f"{pending} candidates still to review."
    )


if __name__ == "__main__":
    main()
