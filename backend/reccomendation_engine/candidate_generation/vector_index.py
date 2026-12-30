"""Vector database integration (Qdrant Cloud) with fallback/in-memory support."""

import os
import logging
import numpy as np
import torch
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from reccomendation_engine.candidate_generation.similarity import compute_similarity

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)


class VectorIndex:
    """Manages candidate retrieval across backends (in_memory vs qdrant).

    Qdrant is the default vector database backend. If Qdrant is not available
    (package not installed or connection refused), it transparently falls back
    to in-memory retrieval so the system keeps working.
    """

    def __init__(
        self,
        backend: str = "qdrant",
        similarity_metric: str = "cosine",
        product_embeddings: Optional[np.ndarray] = None,
        product_ids: Optional[List[str]] = None,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "game_embeddings",
    ):
        self.backend = backend.lower()
        self.similarity_metric = similarity_metric
        self.product_embeddings = product_embeddings
        self.product_ids = product_ids
        self.collection_name = collection_name

        self.qdrant_client = None
        if self.backend == "qdrant":
            self._init_qdrant(qdrant_url, qdrant_api_key)

    def _init_qdrant(self, url: Optional[str], api_key: Optional[str]):
        """Initialize Qdrant client from environment or parameters.

        Tests the connection by calling get_collections(). If the server is
        unreachable or the package is missing, transparently falls back to
        in-memory retrieval so the system keeps working.
        """
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models

            self._models = models

            url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = api_key or os.getenv("QDRANT_API_KEY")

            self.qdrant_client = QdrantClient(url=url, api_key=api_key)

            # Verify the server is reachable
            self.qdrant_client.get_collections()

            logger.info(f"Initialized Qdrant client connected to {url}")
        except ImportError:
            logger.warning(
                "qdrant-client package not installed. "
                "Run: pip install qdrant-client. Falling back to in_memory retrieval."
            )
            self.backend = "in_memory"
        except Exception as e:
            logger.warning(
                f"Failed to connect to Qdrant ({e}). "
                "Falling back to in_memory retrieval."
            )
            self.backend = "in_memory"

    def retrieve(
        self,
        user_vector: np.ndarray,
        top_k: int = 100,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K candidate items for a user vector."""
        if self.backend == "qdrant" and self.qdrant_client is not None:
            return self._retrieve_qdrant(user_vector, top_k, filters)
        else:
            return self._retrieve_in_memory(user_vector, top_k)

    def _retrieve_in_memory(self, user_vector: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
        """Exact vector similarity search using in-memory NumPy/PyTorch."""
        if self.product_embeddings is None or self.product_ids is None:
            raise RuntimeError("Product embeddings and IDs not loaded for in_memory vector index.")

        scores = compute_similarity(user_vector, self.product_embeddings, metric=self.similarity_metric)

        # Sort indices descending by score
        top_indices = np.argsort(scores)[::-1][:top_k]

        candidates = []
        for idx in top_indices:
            candidates.append({
                "game_id": self.product_ids[idx],
                "item_id": self.product_ids[idx],  # compatibility alias
                "gnn_similarity": float(scores[idx]),
                "distance": float(1.0 - scores[idx])  # distance proxy
            })
        return candidates

    def _retrieve_qdrant(self, user_vector: np.ndarray, top_k: int, filters: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Retrieve candidates from Qdrant."""
        from qdrant_client.http import models

        query_vector = user_vector.tolist() if isinstance(user_vector, np.ndarray) else user_vector

        # Convert simple filters to Qdrant filter condition if provided
        qdrant_filter = None
        if filters:
            conditions = []
            for key, val in filters.items():
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=val)
                    )
                )
            qdrant_filter = models.Filter(must=conditions)

        hits = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
        )

        candidates = []
        for hit in hits.points:
            game_id = hit.payload.get("game_id") or hit.payload.get("item_id")
            score = float(hit.score)
            candidates.append({
                "game_id": game_id,
                "item_id": game_id,
                "gnn_similarity": score,
                "distance": float(1.0 - score)
            })
        return candidates

    def upload_embeddings(self, product_embeddings: np.ndarray, product_ids: List[str]):
        """Upload game embeddings to Qdrant collection."""
        if self.backend != "qdrant" or self.qdrant_client is None:
            logger.info("Qdrant backend not active. Skipping upload.")
            return

        from qdrant_client.http import models
        from qdrant_client.models import PointStruct

        dim = product_embeddings.shape[1]
        if dim != 64:
            logger.warning(f"Vector dimension {dim} does not match expected 64.")

        # Create or recreate collection
        self.qdrant_client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE
            )
        )

        points = []
        for idx, (gid, emb) in enumerate(zip(product_ids, product_embeddings)):
            points.append(
                PointStruct(
                    id=idx,
                    vector=emb.tolist(),
                    payload={"game_id": gid, "item_id": gid}
                )
            )

        # Batch upsert
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
        logger.info(f"Successfully uploaded {len(points)} game vectors to Qdrant collection '{self.collection_name}'.")
