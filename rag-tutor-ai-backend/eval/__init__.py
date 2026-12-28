"""
Offline evaluation harness for the RAG tutor.

Nothing in here is imported by the running application — it exists to score
retrieval and generation quality against a frozen corpus and a golden dataset.

Importing this package loads `eval/.env.eval` into the environment before any
`app.*` module can read `.env`, so every eval module talks to the dedicated
eval Pinecone index rather than production. See `eval/bootstrap.py`.
"""

from eval.bootstrap import load_eval_env

load_eval_env()
