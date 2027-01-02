import hashlib
from threading import RLock
from typing import Any

import requests
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import ingestion_settings, global_settings
from app.db.bm25 import BM25SparseEncoder


class HuggingFaceRouterEmbeddings(Embeddings):
    def __init__(
        self,
        api_key: str,
        model_name: str,
        api_base_url: str,
        dimensions: int
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.dimensions = dimensions
        self.api_url = (
            f"{api_base_url.rstrip('/')}/models/"
            f"{model_name}/pipeline/feature-extraction"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = self._post({"inputs": [self._clean_text(text) for text in texts]})

        if self._is_vector(response):
            response = [response]

        return [self._normalize(self._coerce_vector(item)) for item in response]

    def embed_query(self, text: str) -> list[float]:
        response = self._post({"inputs": self._clean_text(text)})
        return self._normalize(self._coerce_vector(response))

    def _post(self, payload: dict[str, Any]):
        try:
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            response = exc.response
            status_code = response.status_code if response is not None else "unknown"
            response_text = response.text[:500] if response is not None else str(exc)
            permission_hint = (
                " The token was accepted, but it is not allowed to call "
                "Inference Providers. Create a Hugging Face fine-grained "
                "user access token with 'Make calls to Inference Providers' "
                "permission and set it as HUGGINGFACEHUB_API_TOKEN."
                if status_code == 403
                else ""
            )
            raise RuntimeError(
                "Hugging Face embedding request failed "
                f"with status {status_code}: {response_text}{permission_hint}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                "Hugging Face embedding request failed. "
                "Check HUGGINGFACEHUB_API_TOKEN, outbound network/DNS access, "
                f"and that {self.api_url} is reachable. Root cause: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Hugging Face returned a non-JSON embedding response: "
                f"{response.text[:500]}"
            ) from exc

        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"Hugging Face embedding error: {data['error']}")

        if isinstance(data, dict) and "embeddings" in data:
            return data["embeddings"]

        if isinstance(data, dict):
            raise RuntimeError(f"Unexpected Hugging Face embedding response: {data}")

        return data

    def _coerce_vector(self, value):
        if not isinstance(value, list) or not value:
            raise RuntimeError("Hugging Face returned an invalid embedding response.")

        if self._is_vector(value):
            return [float(item) for item in value]

        if all(isinstance(item, list) for item in value):
            token_vectors = [self._coerce_vector(item) for item in value]
            vector_length = len(token_vectors[0])
            return [
                sum(vector[index] for vector in token_vectors) / len(token_vectors)
                for index in range(vector_length)
            ]

        raise RuntimeError("Hugging Face returned an unsupported embedding shape.")

    def _is_vector(self, value):
        return (
            isinstance(value, list)
            and len(value) > 0
            and all(isinstance(item, (int, float)) for item in value)
        )

    def _normalize(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {self.dimensions}, "
                f"got {len(vector)}. Recreate the Pinecone index or update "
                "EMBEDDING_DIMENSIONS."
            )

        magnitude = sum(value * value for value in vector) ** 0.5

        if magnitude == 0:
            return vector

        return [value / magnitude for value in vector]

    def _clean_text(self, text: str) -> str:
        return text.replace("\n", " ")


class VectorDatabase:
    def __init__(self):
        self.embeddings = None
        self.db = None
        self.sparse_encoder = BM25SparseEncoder()
        self._lock = RLock()

    def get_embeddings(self):
        if self.embeddings is None:
            with self._lock:
                if self.embeddings is None:
                    if not global_settings.HUGGINGFACEHUB_API_TOKEN:
                        raise RuntimeError(
                            "HUGGINGFACEHUB_API_TOKEN is not configured."
                        )

                    self.embeddings = HuggingFaceRouterEmbeddings(
                        api_key=global_settings.HUGGINGFACEHUB_API_TOKEN,
                        model_name=ingestion_settings.EMBEDDING_MODEL,
                        api_base_url=ingestion_settings.HUGGINGFACE_EMBEDDING_API_URL,
                        dimensions=ingestion_settings.EMBEDDING_DIMENSIONS
                    )
        return self.embeddings

    def get_db(self):
        if self.db is None:
            with self._lock:
                if self.db is None:
                    self.db = PineconeVectorStore(
                        index_name=ingestion_settings.PINECONE_INDEX_NAME,
                        embedding=self.get_embeddings(),
                        pinecone_api_key=global_settings.PINECONE_API_KEY
                    )
        return self.db

    def get_index(self):
        index = getattr(self.get_db(), "_index", None)

        if index is None:
            raise RuntimeError("No underlying Pinecone index found.")

        return index

    def warm_up(self):
        db = self.get_db()
        index = getattr(db, "_index", None)

        if index is None:
            return {
                "total_vector_count": 0,
                "has_embeddings": False
            }

        stats = index.describe_index_stats()
        total_vector_count = self._extract_total_vector_count(stats)

        return {
            "total_vector_count": total_vector_count,
            "has_embeddings": total_vector_count > 0
        }

    def _extract_total_vector_count(self, stats):
        if isinstance(stats, dict):
            return self._extract_total_vector_count_from_dict(stats)

        to_dict = getattr(stats, "to_dict", None)
        if callable(to_dict):
            return self._extract_total_vector_count_from_dict(to_dict())

        return int(getattr(stats, "total_vector_count", 0) or 0)

    def _extract_total_vector_count_from_dict(self, stats):
        total = stats.get("total_vector_count")

        if total is not None:
            return int(total or 0)

        namespaces = stats.get("namespaces") or {}
        return sum(
            int(namespace_stats.get("vector_count", 0) or 0)
            for namespace_stats in namespaces.values()
        )
    
    def get_existing_files(self):
        try:
            index = self.get_index()

            dummy_vector = [0.0] * ingestion_settings.EMBEDDING_DIMENSIONS

            results = index.query(
                vector=dummy_vector,
                top_k=10000,
                include_metadata=True
            )

            matches = getattr(results, "matches", None)
            if matches is None and isinstance(results, dict):
                matches = results.get("matches", [])

            existing_files = set()
            for match in (matches or []):
                metadata = getattr(match, "metadata", None)
                if metadata is None and isinstance(match, dict):
                    metadata = match.get("metadata", {})

                source_file = metadata.get("source_file")
                if source_file:
                    existing_files.add(source_file)

            print(f"📁 Found {len(existing_files)} unique files already in Pinecone.")
            return existing_files

        except Exception as e:
            print(f"⚠️ Error fetching existing files from Pinecone: {e}")
            return set()

    def check_file_exists(self, filename: str) -> bool:
        """
        Pinecone check: Unlike Chroma, we can't 'get all'. 
        Query with a placeholder vector so this metadata check does not spend an
        embedding API call before ingestion.
        """
        index = self.get_index()

        results = index.query(
            vector=[1.0] + [0.0] * (ingestion_settings.EMBEDDING_DIMENSIONS - 1),
            top_k=1,
            filter={"source_file": filename},
            include_metadata=False
        )
        matches = getattr(results, "matches", None)

        if matches is None and isinstance(results, dict):
            matches = results.get("matches", [])

        return len(matches or []) > 0

    def add_documents(self, chunks, batch_size: int = 100):
        """
        Upload new chunks while keeping BM25 weights corpus-wide.

        BM25 document weights depend on corpus statistics (document count,
        document frequency per term, average document length). Encoding only
        the new chunks would fit those stats to this batch alone, so sparse
        values from different ingestion runs would sit on different scales.
        Instead, the sparse encoder is fit on every chunk already in the
        index plus the new ones. New chunks are dense-embedded and upserted;
        existing chunks keep their stored dense vectors and only get their
        sparse vectors rewritten.
        """
        if not chunks:
            return

        with self._lock:
            index = self.get_index()
            new_ids = [
                self._document_id(chunk, chunk_index)
                for chunk_index, chunk in enumerate(chunks)
            ]
            new_id_set = set(new_ids)
            existing_records = [
                record
                for record in self._fetch_all_records(index, batch_size)
                if record["id"] not in new_id_set
            ]

            texts = [chunk.page_content for chunk in chunks]
            corpus_texts = texts + [record["text"] for record in existing_records]
            sparse_vectors = self.sparse_encoder.encode_documents(corpus_texts)

            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start:start + batch_size]
                batch_texts = texts[start:start + batch_size]
                dense_vectors = self.get_embeddings().embed_documents(batch_texts)
                vectors = []

                for offset, chunk in enumerate(batch_chunks):
                    chunk_index = start + offset
                    metadata = dict(chunk.metadata or {})
                    metadata["text"] = chunk.page_content
                    metadata["retrieval_strategy"] = "hybrid_dense_bm25"

                    vector = {
                        "id": new_ids[chunk_index],
                        "values": dense_vectors[offset],
                        "metadata": metadata
                    }

                    if sparse_vectors[chunk_index]["indices"]:
                        vector["sparse_values"] = sparse_vectors[chunk_index]

                    vectors.append(vector)

                index.upsert(vectors=vectors)
                print(f"Uploaded hybrid batch {start // batch_size + 1}...")

            self._rewrite_sparse_vectors(
                index,
                existing_records,
                sparse_vectors[len(texts):],
                batch_size
            )

    def refresh_sparse_vectors(
        self,
        exclude_source_files=None,
        batch_size: int = 100
    ):
        """
        Refit BM25 on the chunks currently in the index and rewrite any
        sparse vector that changed. Called after deletes, since removing
        documents changes the corpus statistics too.

        exclude_source_files drops records that were just deleted but may
        still be listed, because Pinecone deletes are eventually consistent;
        without it a refresh could upsert them back.
        """
        excluded = set(exclude_source_files or [])

        with self._lock:
            index = self.get_index()
            records = [
                record
                for record in self._fetch_all_records(index, batch_size)
                if record["metadata"].get("source_file") not in excluded
            ]
            sparse_vectors = self.sparse_encoder.encode_documents(
                [record["text"] for record in records]
            )

            return self._rewrite_sparse_vectors(
                index,
                records,
                sparse_vectors,
                batch_size
            )

    def _rewrite_sparse_vectors(self, index, records, sparse_vectors, batch_size):
        changed = []

        for record, sparse_vector in zip(records, sparse_vectors):
            if self._same_sparse_vector(record["sparse_values"], sparse_vector):
                continue

            vector = {
                "id": record["id"],
                "values": record["values"],
                "metadata": record["metadata"]
            }

            if sparse_vector["indices"]:
                vector["sparse_values"] = sparse_vector

            changed.append(vector)

        for start in range(0, len(changed), batch_size):
            index.upsert(vectors=changed[start:start + batch_size])

        if changed:
            print(f"Re-encoded BM25 sparse vectors for {len(changed)} existing chunks.")

        return len(changed)

    def _same_sparse_vector(self, current, updated, tolerance: float = 1e-6):
        current = current or {"indices": [], "values": []}

        if list(current.get("indices") or []) != list(updated["indices"]):
            return False

        return all(
            abs(float(old) - float(new)) <= tolerance
            for old, new in zip(current.get("values") or [], updated["values"])
        )

    def _list_all_ids(self, index):
        try:
            return [
                vector_id
                for page in index.list()
                for vector_id in page
            ]
        except Exception as exc:
            # list() is only available on serverless indexes. Fall back to a
            # placeholder query, which caps at 10,000 ids.
            print(f"Pinecone list() unavailable ({exc}); falling back to query.")

        results = index.query(
            vector=[1.0] + [0.0] * (ingestion_settings.EMBEDDING_DIMENSIONS - 1),
            top_k=10000,
            include_metadata=False
        )
        matches = getattr(results, "matches", None)

        if matches is None and isinstance(results, dict):
            matches = results.get("matches", [])

        return [
            getattr(match, "id", None) or match["id"]
            for match in matches or []
        ]

    def _fetch_all_records(self, index, batch_size: int = 100):
        """
        Every stored chunk that carries its text, as plain dicts with id,
        values, sparse_values, metadata and text.
        """
        ids = self._list_all_ids(index)
        records = []

        for start in range(0, len(ids), batch_size):
            response = index.fetch(ids=ids[start:start + batch_size])
            vectors = getattr(response, "vectors", None)

            if vectors is None and isinstance(response, dict):
                vectors = response.get("vectors", {})

            for vector_id, vector in (vectors or {}).items():
                record = self._record_from_vector(vector_id, vector)

                if record["text"]:
                    records.append(record)

        return records

    def _record_from_vector(self, vector_id, vector):
        def field(name):
            if isinstance(vector, dict):
                return vector.get(name)
            return getattr(vector, name, None)

        metadata = dict(field("metadata") or {})
        sparse_values = field("sparse_values")

        if sparse_values is not None and not isinstance(sparse_values, dict):
            sparse_values = {
                "indices": list(getattr(sparse_values, "indices", []) or []),
                "values": list(getattr(sparse_values, "values", []) or [])
            }

        return {
            "id": field("id") or vector_id,
            "values": list(field("values") or []),
            "sparse_values": sparse_values,
            "metadata": metadata,
            "text": metadata.get("text") or ""
        }

    def hybrid_search(self, query: str, k: int, alpha: float = 0.5):
        dense_query = self.get_embeddings().embed_query(query)
        sparse_query = self.sparse_encoder.encode_query(query)
        alpha = min(max(alpha, 0), 1)
        query_kwargs = {
            "vector": [value * alpha for value in dense_query],
            "top_k": k,
            "include_metadata": True
        }

        if sparse_query["indices"]:
            query_kwargs["sparse_vector"] = {
                "indices": sparse_query["indices"],
                "values": [
                    value * (1 - alpha)
                    for value in sparse_query["values"]
                ]
            }

        results = self.get_index().query(**query_kwargs)
        matches = getattr(results, "matches", None)

        if matches is None and isinstance(results, dict):
            matches = results.get("matches", [])

        documents = []

        for match in matches or []:
            metadata = getattr(match, "metadata", None)
            score = getattr(match, "score", None)
            chunk_id = getattr(match, "id", None)

            if metadata is None and isinstance(match, dict):
                metadata = match.get("metadata", {})
                score = match.get("score")
                chunk_id = match.get("id")

            metadata = dict(metadata or {})
            page_content = (
                metadata.pop("text", None)
                or metadata.pop("page_content", None)
                or ""
            )

            if score is not None:
                metadata["score"] = float(score)

            documents.append(Document(
                id=chunk_id,
                page_content=page_content,
                metadata=metadata
            ))

        return documents

    def _document_id(self, document, fallback_index: int):
        metadata = document.metadata or {}
        raw_id = "|".join([
            str(metadata.get("source_file", "")),
            str(metadata.get("page", "")),
            str(metadata.get("page_chunk_index", fallback_index)),
            document.page_content
        ])
        return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()

    def delete_documents_by_source_files(self, source_files: list[str]):
        unique_source_files = [
            source_file
            for source_file in dict.fromkeys(source_files)
            if source_file
        ]

        if not unique_source_files:
            return []

        db = self.get_db()
        deleted_sources = []

        for source_file in unique_source_files:
            db.delete(filter={"source_file": source_file})
            deleted_sources.append(source_file)

        self.refresh_sparse_vectors(exclude_source_files=deleted_sources)

        return deleted_sources

    def reset_db(self):
        print("⚠️ Wiping Pinecone Index...")
        self.get_db().delete(delete_all=True)


vector_db = VectorDatabase()
