"""Master inference recommender interface for Person 4 integration.

Exposes a clean API:
    recommender = Recommender()
    recommendations = recommender.recommend(
        user_id="U0",
        top_k=10,
        user_preferences={"genres": ["Action", "RPG"]}
    )
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional

from reccomendation_engine.candidate_generation.retrieval import CandidateRetriever
from reccomendation_engine.candidate_generation.candidate_generator import get_candidates
from reccomendation_engine.filtering.game_filter import GameFilterPipeline
from reccomendation_engine.ranking.ranker import Ranker
from reccomendation_engine.database.inventory_service import get_available_items

logger = logging.getLogger(__name__)


class Recommender:
    """Master recommendation pipeline orchestrator (Person 3)."""

    def __init__(
        self,
        embedding_dir: str = "reccomendation_engine/embeddings/exported",
        config_path: str = "reccomendation_engine/config/recommendation_config.yaml"
    ):
        self.embedding_dir = embedding_dir
        self.config_path = config_path
        self.retriever = CandidateRetriever(embedding_dir=embedding_dir, config_path=config_path)
        self.artifacts = self.retriever.artifacts
        self.filter_pipeline = GameFilterPipeline(config_path=config_path)
        self.ranker = Ranker(config_path=config_path)

    def record_interaction(self, user_id: str, game_id: str, behavior: str):
        """Dynamically update user embedding in memory when they wishlist or buy a game."""
        if user_id not in self.artifacts.user_id_to_idx:
            return False
        if game_id not in self.artifacts.product_ids:
            return False

        u_idx = self.artifacts.user_id_to_idx[user_id]
        g_idx = self.artifacts.product_ids.index(game_id)

        user_vec = self.artifacts.user_embeddings[u_idx]
        game_vec = self.artifacts.product_embeddings[g_idx]

        # Weight adjustment based on behavior intent
        weights = {"wishlist": 1.5, "buy": 2.5, "play": 2.0, "view": 0.5}
        alpha = weights.get(behavior.lower(), 1.0)

        # Blend item embedding into user embedding and re-normalize
        updated_vec = user_vec + alpha * game_vec
        norm = np.linalg.norm(updated_vec)
        if norm > 0:
            updated_vec = updated_vec / norm

        self.artifacts.user_embeddings[u_idx] = updated_vec
        logger.info(f"Updated user embedding for {user_id} based on {behavior} on game {game_id}")
        return True

    def recommend(
        self,
        user_id: str,
        top_k: int = 10,
        user_preferences: Optional[Dict[str, Any]] = None,
        owned_game_ids: Optional[set] = None,
        completed_game_ids: Optional[set] = None,
        dismissed_game_ids: Optional[set] = None,
        user_platforms: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Generate top-K personalized game recommendations for a user.

        Pipeline:
            User ID -> Load User Embedding -> Retrieve Candidates ->
            Apply Filters -> Score & Rank -> Diversify -> Return Top-K
        """
        # 1. Retrieve initial candidate pool (larger than top_k to account for filtering)
        pool_size = max(top_k * 5, 50)
        candidates = self.retriever.retrieve_candidates(user_id=user_id, top_k=pool_size)

        if not candidates:
            logger.warning(f"No candidates found for user_id '{user_id}'. User may be unknown.")
            return []

        # 2. Enrich candidate metadata (genres, ratings, platforms, stock, price, etc.)
        item_ids = [c["game_id"] for c in candidates]
        try:
            available_items = get_available_items(item_ids)
        except Exception as e:
            logger.warning(f"Database inventory lookup failed ({e}). Proceeding with retrieval metadata only.")
            available_items = {}

        enriched_candidates = []
        for cand in candidates:
            gid = str(cand["game_id"])
            meta = available_items.get(gid, {})
            merged = {**cand, **meta}
            merged.setdefault("name", f"Game {gid}")
            merged.setdefault("genres", meta.get("category") or ["Action"])
            merged.setdefault("rating", meta.get("rating", 4.5))
            enriched_candidates.append(merged)

        # 3. Apply Filters (Owned, Platform, Business rules)
        filtered_candidates = self.filter_pipeline.apply_filters(
            candidates=enriched_candidates,
            owned_game_ids=owned_game_ids,
            completed_game_ids=completed_game_ids,
            dismissed_game_ids=dismissed_game_ids,
            user_platforms=user_platforms,
        )

        if not filtered_candidates:
            logger.info(f"All candidates filtered out for user_id '{user_id}'.")
            return []

        # 4. Score, Rank, and Optimize Diversity
        ranked_recommendations = self.ranker.rank_and_diversify(
            candidates=filtered_candidates,
            user_preferences=user_preferences,
            top_k=top_k
        )

        return ranked_recommendations


if __name__ == "__main__":
    rec = Recommender()
    print(rec.recommend(user_id="U0", top_k=5))
