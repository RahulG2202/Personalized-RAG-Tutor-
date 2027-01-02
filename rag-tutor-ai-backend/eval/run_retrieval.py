"""
Score hybrid_search() against the golden set over a k × alpha grid. No LLM.

    python -m eval.run_retrieval
    python -m eval.run_retrieval --k 1,3,5 --alpha 0.3,0.5 --match page

RETRIVAL_K and HYBRID_ALPHA are always in the grid, as the baseline. Writes a
JSON file with every ranking to eval/results/ and appends a table to
RESULTS.md. Out-of-scope questions have no right chunk and are skipped here;
Phase 3 uses them.
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from eval.bootstrap import BACKEND_DIR
from eval.corpus_index import (
    MATCH_MODES,
    chunk_key,
    corpus_fingerprint,
    document_key,
    fetch_chunks,
)
from eval.golden_set import GoldenSetError, load_golden_set, relevant_keys
from eval.metrics import (
    METRIC_NAMES,
    mean,
    paired_bootstrap_interval,
    score_question,
)
from eval.settings import active_run_config, eval_settings

SMALL_SET = 30


class CachedQueryEmbeddings:
    """Embeds each question once instead of once per alpha."""

    def __init__(self, embeddings):
        self._embeddings = embeddings
        self._cache = {}

    def embed_query(self, text):
        if text not in self._cache:
            self._cache[text] = self._embeddings.embed_query(text)

        return self._cache[text]

    def __getattr__(self, name):
        return getattr(self._embeddings, name)


def check_labels(questions, chunks, match):
    """Refuse to score labels that point at chunks the index doesn't hold."""
    available = {chunk_key(chunk, match) for chunk in chunks}
    stale = [
        row["id"] for row in questions
        if not relevant_keys(row, match) <= available
    ]

    if stale:
        hint = (
            " If you changed chunking on purpose, use --match page."
            if match == "chunk" else ""
        )
        raise GoldenSetError(
            f"{len(stale)} of {len(questions)} questions point at a {match} "
            f"that is not in the index (first: {stale[0]}), so they would be "
            f"scored as misses. The corpus has changed since they were "
            f"written.{hint}"
        )


def retrieve(db, questions, alphas, max_k, match):
    """
    {alpha: [ranked keys per question]}. Each ranking is fetched once at the
    largest k and cut shorter for the smaller ones.
    """
    rankings = {}

    for alpha in alphas:
        print(f"  alpha={alpha:g}: {len(questions)} questions")
        rankings[alpha] = [
            [
                document_key(document, match)
                for document in db.hybrid_search(row["question"], k=max_k, alpha=alpha)
            ]
            for row in questions
        ]

    return rankings


def score_grid(rankings, questions, ks, baseline_alpha, match):
    """
    One row per (k, alpha). `ndcg_delta` compares with the baseline alpha at
    the same k. A larger k can only raise hit rate and recall, so comparing
    across k would reward it for free.
    """
    relevant = [relevant_keys(row, match) for row in questions]
    rows = []

    for k in ks:
        scores = {
            alpha: [
                score_question(ranking, keys, k)
                for ranking, keys in zip(rankings[alpha], relevant)
            ]
            for alpha in rankings
        }
        baseline = [score["ndcg"] for score in scores[baseline_alpha]]

        for alpha, question_scores in scores.items():
            row = {"k": k, "alpha": alpha}

            for name in METRIC_NAMES:
                row[name] = mean([score[name] for score in question_scores])

            if alpha != baseline_alpha:
                ndcg = [score["ndcg"] for score in question_scores]
                low, high = paired_bootstrap_interval(ndcg, baseline)
                row["ndcg_delta"] = mean(ndcg) - mean(baseline)
                row["ndcg_delta_low"] = low
                row["ndcg_delta_high"] = high

            rows.append(row)

    return rows


def format_table(rows, baseline):
    lines = [
        "| k | alpha | Hit rate | Recall | MRR | nDCG | nDCG vs baseline alpha (95% interval) |",
        "|---|---|---|---|---|---|---|",
    ]

    for row in rows:
        if "ndcg_delta" in row:
            comparison = (
                f"{row['ndcg_delta']:+.3f} "
                f"({row['ndcg_delta_low']:+.3f} to {row['ndcg_delta_high']:+.3f})"
            )
        else:
            comparison = "–"

        label = " (current)" if (row["k"], row["alpha"]) == baseline else ""
        metrics = " | ".join(f"{row[name]:.3f}" for name in METRIC_NAMES)
        lines.append(
            f"| {row['k']}{label} | {row['alpha']:g} | {metrics} | {comparison} |"
        )

    return "\n".join(lines)


def git_revision():
    """Current commit, marked when app or eval code has uncommitted changes."""
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=BACKEND_DIR, capture_output=True, text=True,
            check=True,
        ).stdout.strip()

    try:
        revision = git("rev-parse", "--short", "HEAD")
        changed = git("status", "--porcelain", "--", "app", "eval/*.py")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"

    return f"{revision}+uncommitted" if changed else revision


def write_results(result, table):
    results_dir = eval_settings.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{result['run_id']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    summary = eval_settings.results_summary_path
    heading = "" if summary.exists() else "# Evaluation results\n"

    with summary.open("a", encoding="utf-8") as output:
        output.write(
            f"{heading}\n## {result['run_id']}\n\n"
            f"{result['question_count']} questions, matched by {result['match']}. "
            f"Corpus `{result['corpus_fingerprint']}`, golden set "
            f"`{result['golden_set_hash']}`, code `{result['code']}`, embedding "
            f"model `{result['config']['embedding_model']}`.\n\n{table}\n"
        )

    return path


def run(db, ks, alphas, match):
    config = active_run_config()
    baseline = (config["retrieval_k"], config["hybrid_alpha"])
    ks = sorted({*ks, baseline[0]})
    alphas = sorted({*alphas, baseline[1]})

    questions = [
        row for row in load_golden_set(eval_settings.golden_set_path)
        if row["answerable"]
    ]

    if not questions:
        raise GoldenSetError("The golden set has no answerable questions.")

    chunks = fetch_chunks(db)
    check_labels(questions, chunks, match)
    print(f"Searching {len(chunks)} chunks:")
    db.embeddings = CachedQueryEmbeddings(db.get_embeddings())
    rankings = retrieve(db, questions, alphas, max(ks), match)
    rows = score_grid(rankings, questions, ks, baseline[1], match)
    table = format_table(rows, baseline)

    started = datetime.now(timezone.utc)
    golden_bytes = eval_settings.golden_set_path.read_bytes()
    result = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ-retrieval"),
        "code": git_revision(),
        "config": config,
        "match": match,
        "corpus_fingerprint": corpus_fingerprint(chunks),
        "chunk_count": len(chunks),
        "golden_set_hash": hashlib.sha256(golden_bytes).hexdigest()[:12],
        "question_count": len(questions),
        "grid": rows,
        "rankings": {
            f"{alpha:g}": {
                row["id"]: ranking
                for row, ranking in zip(questions, rankings[alpha])
            }
            for alpha in alphas
        },
    }

    return result, table


def number_list(convert, minimum, maximum):
    def parse(text):
        values = [convert(part) for part in text.split(",")]

        if not all(minimum <= value <= maximum for value in values):
            raise argparse.ArgumentTypeError(
                f"values must be between {minimum} and {maximum}"
            )

        return values

    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--k", type=number_list(int, 1, 100), default=[1, 3, 5, 10],
        help="comma-separated (default 1,3,5,10)",
    )
    # 0 and 1 send Pinecone an all-zero dense or sparse vector, which has not
    # been tried against a real index, so they are opt-in.
    parser.add_argument(
        "--alpha", type=number_list(float, 0, 1),
        default=[0.1, 0.3, 0.5, 0.7, 0.9],
        help="comma-separated, 0 = keywords only, 1 = dense only "
             "(default 0.1,0.3,0.5,0.7,0.9)",
    )
    parser.add_argument(
        "--match", choices=MATCH_MODES, default="chunk",
        help="what counts as found: the exact chunk, or any chunk of its page",
    )
    args = parser.parse_args(argv)

    from app.db.database import vector_db

    try:
        result, table = run(vector_db, args.k, args.alpha, args.match)
    except GoldenSetError as exc:
        raise SystemExit(f"❌ {exc}")

    path = write_results(result, table)
    print(f"\n{table}\n")

    if result["question_count"] < SMALL_SET:
        print(
            f"⚠️  Only {result['question_count']} questions. Treat differences "
            "between rows as noise unless the interval is well clear of 0."
        )

    print(f"Saved {path}")


if __name__ == "__main__":
    main()
