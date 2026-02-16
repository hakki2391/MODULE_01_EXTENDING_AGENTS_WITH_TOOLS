from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class SearchHit:
    id: str
    document: str
    metadata: Dict[str, Any]
    distance: Optional[float]


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return s[:80] if s else "item"


def _as_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


class VectorStoreManager:
    """Reusable ChromaDB vector store manager for game documents (RAG)."""

    def __init__(
        self,
        *,
        persist_dir: str = ".udaplay_chroma",
        collection_name: str = "udaplay_games",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Expose which embedding backend is active (useful for debugging notebooks).
        self.embedding_backend: str = "unknown"

        import chromadb

        # Ensure the persistence folder exists.
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)

        embedding_fn = self._select_embedding_function(default_model=embedding_model)
        try:
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                embedding_function=embedding_fn,
            )
        except ValueError as exc:
            # Common when a collection was previously persisted with a different embedding backend.
            # Example: persisted=openai but we now need hash fallback due to quota/model access.
            msg = str(exc)
            if "Embedding function conflict" in msg and os.getenv("UDAPLAY_RESET_ON_EMBED_MISMATCH", "1") == "1":
                try:
                    self._client.delete_collection(name=collection_name)
                except Exception:
                    raise
                self._collection = self._client.get_or_create_collection(
                    name=collection_name,
                    embedding_function=embedding_fn,
                )
            else:
                raise

    class _HashEmbeddingFunction:
        """Local, dependency-free embeddings.

        This is a fallback for environments where OpenAI embeddings are unavailable
        (quota, model access denied, missing key). It keeps the project runnable.
        """

        def __init__(self, dim: int = 256):
            self.dim = int(dim)

        @staticmethod
        def name() -> str:
            return "udaplay-hash"

        def default_space(self) -> str:
            return "cosine"

        def supported_spaces(self) -> List[str]:
            return ["cosine", "l2", "ip"]

        def __call__(self, input: List[str]):
            vectors: List[List[float]] = []
            for text in input:
                s = (text or "").casefold()
                vec = [0.0] * self.dim
                for tok in re.findall(r"[a-z0-9]+", s):
                    h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                    idx = h % self.dim
                    sign = 1.0 if ((h >> 8) & 1) else -1.0
                    vec[idx] += sign
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vectors.append([v / norm for v in vec])
            return vectors

        # Chroma's CollectionCommon may call embed_query() explicitly.
        # In the official EmbeddingFunction base class, embed_query() defaults to __call__.
        def embed_query(self, input: Any):
            if isinstance(input, str):
                return self([input])
            return self(input)

    def _select_embedding_function(self, *, default_model: str):
        """Pick an embedding function.

        Priority:
        - If UDAPLAY_EMBEDDINGS=hash => local hash embeddings
        - Else try OpenAI embeddings with one of the candidate models
        - If OpenAI fails (403/429/etc.) => local hash embeddings
        """

        mode = (os.getenv("UDAPLAY_EMBEDDINGS") or "openai").strip().casefold()
        if mode in {"hash", "local", "offline", "none"}:
            self.embedding_backend = "hash"
            return self._HashEmbeddingFunction(dim=int(os.getenv("UDAPLAY_HASH_DIM", "256")))

        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            # No key: fall back.
            self.embedding_backend = "hash (no OPENAI_API_KEY)"
            return self._HashEmbeddingFunction(dim=int(os.getenv("UDAPLAY_HASH_DIM", "256")))

        try:
            from chromadb.utils import embedding_functions
        except Exception:
            self.embedding_backend = "hash (no chromadb OpenAI embedding_functions)"
            return self._HashEmbeddingFunction(dim=int(os.getenv("UDAPLAY_HASH_DIM", "256")))

        # Candidate list:
        # - Prefer an explicit env override (keep backwards compat with UDA_EMBED_MODEL)
        # - Otherwise use the default model passed to the class
        #
        # Avoid trying multiple models by default: it can mask the *first* relevant error
        # and often ends up reporting the last model attempted.
        env_model = (os.getenv("UDAPLAY_OPENAI_EMBED_MODEL") or os.getenv("UDA_EMBED_MODEL") or "").strip()
        candidates = [m for m in [env_model, default_model] if m]

        # Deduplicate preserving order.
        seen: set[str] = set()
        models: List[str] = []
        for m in candidates:
            if m not in seen:
                seen.add(m)
                models.append(m)

        last_error: Optional[str] = None
        for model_name in models:
            try:
                fn = embedding_functions.OpenAIEmbeddingFunction(api_key=api_key, model_name=model_name)
                # Probe once so we can detect 403/429 early.
                fn(["probe"])
                self.embedding_backend = f"openai:{model_name}"
                return fn
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue

        # Fall back if all OpenAI candidates failed.
        tried = ",".join(models) if models else "(none)"
        self.embedding_backend = f"hash (OpenAI embeddings unavailable; tried={tried}; last_error={last_error})"
        return self._HashEmbeddingFunction(dim=int(os.getenv("UDAPLAY_HASH_DIM", "256")))

    def _build_document_text(self, game: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        title = str(game.get("title", "")).strip()
        description = str(game.get("description", "")).strip()
        genres = _as_str_list(game.get("genres"))
        developer = _as_str_list(game.get("developer"))
        publisher = game.get("publisher")
        release_date = game.get("release_date")
        platforms = _as_str_list(game.get("platforms"))

        doc = "\n".join(
            [
                f"Title: {title}",
                f"Description: {description}",
                f"Genres: {', '.join(genres)}" if genres else "Genres:",
                f"Developer: {', '.join(developer)}" if developer else "Developer:",
                f"Publisher: {publisher}" if publisher else "Publisher:",
                f"Release date: {release_date}" if release_date else "Release date:",
                f"Platforms: {', '.join(platforms)}" if platforms else "Platforms:",
            ]
        ).strip()

        # Chroma metadata must be flat primitive types.
        metadata: Dict[str, Any] = {
            "title": title,
            "release_date": str(release_date) if release_date else "",
            "publisher": json.dumps(publisher, ensure_ascii=False) if publisher is not None else "",
            "developer": json.dumps(developer, ensure_ascii=False),
            "platforms": json.dumps(platforms, ensure_ascii=False),
            "genres": json.dumps(genres, ensure_ascii=False),
            "source": "local_json",
        }

        return doc, metadata

    def ingest_game_json_files(self, json_paths: Iterable[Path]) -> Dict[str, Any]:
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for path in json_paths:
            game = json.loads(path.read_text(encoding="utf-8"))
            title = str(game.get("title") or path.stem)
            doc, metadata = self._build_document_text(game)
            doc_id = f"game:{_slug(title)}"

            ids.append(doc_id)
            documents.append(doc)
            metadatas.append(metadata)

        if not ids:
            return {"ingested": 0}

        # Upsert by deleting ids if they exist.
        try:
            self._collection.delete(ids=ids)
        except Exception:
            pass

        self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return {"ingested": len(ids), "collection": self.collection_name}

    def ingest_games_from_dir(self, games_dir: str = "data/games") -> Dict[str, Any]:
        path = Path(games_dir)
        if not path.exists():
            raise FileNotFoundError(f"Games directory not found: {path}")
        json_paths = sorted(path.glob("*.json"))
        return self.ingest_game_json_files(json_paths)

    def semantic_search(self, query: str, k: int = 5) -> Dict[str, Any]:
        res = self._collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: List[Dict[str, Any]] = []
        for i in range(len(ids)):
            hits.append(
                {
                    "id": ids[i],
                    "document": docs[i],
                    "metadata": metas[i],
                    "distance": dists[i] if i < len(dists) else None,
                }
            )

        return {"query": query, "hits": hits, "k": k}

    def upsert_document(self, *, doc_id: str, document: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Upsert an arbitrary document (e.g., parsed web facts) into the vector store."""
        try:
            self._collection.delete(ids=[doc_id])
        except Exception:
            pass
        self._collection.add(ids=[doc_id], documents=[document], metadatas=[metadata])
        return {"upserted": True, "id": doc_id}
