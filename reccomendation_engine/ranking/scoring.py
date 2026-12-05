"""Computes personalized weighted ranking scores combining GNN similarity and auxiliary features."""

import os
try:
    import yaml
except ImportError:
    yaml = None
from typing import Dict, Any, List, Optional

from reccomendation_engine.ranking.features import (
    calculate_genre_similarity,
    normalize_rating,
    normalize_popularity,
    calculate_release_recency,
)


class ScoringEngine:
    """Computes final weighted score for each candidate."""

    def __init__(self, config_path: str = "reccomendation_engine/config/recommendation_config.yaml"):
        self.config = self._load_config(config_path)
        self.weights = self.config.get("ranking", {}).get("weights", {
            "gnn_similarity": 0.50,
            "genre_similarity": 0.20,
            "rating_score": 0.15,
            "popularity_score": 0.10,
            "release_recency": 0.05,
        })

    def _load_config(self, path: str) -> dict:
        if yaml is not None and os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        return {}

    def score_candidate(self, candidate: Dict[str, Any], user_preferences: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        user_preferences = user_preferences or {}
        preferred_genres = user_preferences.get("genres") or user_preferences.get("preferred_genres")

        gnn_sim = float(candidate.get("gnn_similarity", 0.5))
        genres = candidate.get("genres", [])
        if isinstance(genres, str):
            genres = [g.strip() for g in genres.split(",")]

        genre_score = calculate_genre_similarity(genres, preferred_genres)
        rating_score = normalize_rating(candidate.get("rating"))
        popularity_score = normalize_popularity(candidate.get("popularity") or candidate.get("stock"))
        recency_score = calculate_release_recency(candidate.get("release_date"))

        w = self.weights
        final_score = (
            w.get("gnn_similarity", 0.5) * gnn_sim
            + w.get("genre_similarity", 0.2) * genre_score
            + w.get("rating_score", 0.15) * rating_score
            + w.get("popularity_score", 0.1) * popularity_score
            + w.get("release_recency", 0.05) * recency_score
        )

        candidate["gnn_similarity"] = round(gnn_sim, 4)
        candidate["genre_score"] = round(genre_score, 4)
        candidate["rating_score"] = round(rating_score, 4)
        candidate["popularity_score"] = round(popularity_score, 4)
        candidate["release_recency"] = round(recency_score, 4)
        candidate["score"] = round(final_score, 4)
        candidate["final_score"] = candidate["score"]
        candidate["genres"] = genres

        return candidate
