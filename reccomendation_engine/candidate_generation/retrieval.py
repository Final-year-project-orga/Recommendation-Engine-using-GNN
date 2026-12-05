"""High-level retrieval coordinator using ModelLoader and VectorIndex."""

import os
try:
    import yaml
except ImportError:
    yaml = None
import numpy as np
from typing import List, Dict, Any, Optional

from reccomendation_engine.inference.model_loader import ModelLoader, ModelArtifacts
from reccomendation_engine.candidate_generation.vector_index import VectorIndex


class CandidateRetriever:
    """Coordinates loading artifacts and retrieving candidate items for users."""

    def __init__(
        self,
        embedding_dir: str = "reccomendation_engine/embeddings/exported",
        config_path: str = "reccomendation_engine/config/recommendation_config.yaml"
    ):
        self.embedding_dir = embedding_dir
        self.config = self._load_config(config_path)

        # Load model artifacts (embeddings & ID mappings)
        loader = ModelLoader(embedding_dir=self.embedding_dir)
        self.artifacts: ModelArtifacts = loader.load()

        # Initialize vector index backend
        retrieval_cfg = self.config.get("retrieval", {})
        qdrant_cfg = self.config.get("qdrant", {})

        self.vector_index = VectorIndex(
            backend=retrieval_cfg.get("backend", "in_memory"),
            similarity_metric=retrieval_cfg.get("similarity_metric", "cosine"),
            product_embeddings=self.artifacts.product_embeddings,
            product_ids=self.artifacts.product_ids,
            qdrant_url=qdrant_cfg.get("url"),
            qdrant_api_key=qdrant_cfg.get("api_key"),
            collection_name=qdrant_cfg.get("collection_name", "game_embeddings"),
        )

    def _load_config(self, path: str) -> dict:
        if yaml is not None and os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        return {
            "retrieval": {"backend": "in_memory", "similarity_metric": "cosine", "candidate_pool_size": 100}
        }

    def get_user_vector(self, user_id: str) -> Optional[np.ndarray]:
        """Retrieve embedding vector for a given user ID using ID mappings."""
        if user_id not in self.artifacts.user_id_to_idx:
            return None
        user_idx = self.artifacts.user_id_to_idx[user_id]
        return self.artifacts.user_embeddings[user_idx]

    def retrieve_candidates(self, user_id: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve top candidate games for a user ID."""
        user_vector = self.get_user_vector(user_id)
        if user_vector is None:
            return []

        retrieval_cfg = self.config.get("retrieval", {})
        k = top_k or retrieval_cfg.get("candidate_pool_size", 100)

        candidates = self.vector_index.retrieve(user_vector, top_k=k)
        return candidates
