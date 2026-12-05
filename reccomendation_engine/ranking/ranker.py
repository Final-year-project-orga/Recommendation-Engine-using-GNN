"""Master ranking and diversity coordinator for Person 3."""

import os
try:
    import yaml
except ImportError:
    yaml = None
from typing import List, Dict, Any, Optional

from reccomendation_engine.ranking.scoring import ScoringEngine
from reccomendation_engine.ranking.diversity import DiversityOptimizer


class Ranker:
    """Coordinates scoring features and diversity optimization."""

    def __init__(self, config_path: str = "reccomendation_engine/config/recommendation_config.yaml"):
        self.config = self._load_config(config_path)
        self.scoring_engine = ScoringEngine(config_path=config_path)

        div_cfg = self.config.get("diversity", {})
        self.diversity_optimizer = DiversityOptimizer(
            method=div_cfg.get("method", "mmr"),
            lambda_param=div_cfg.get("lambda_param", 0.7),
            max_per_genre=div_cfg.get("max_per_genre", 3),
        )
        self.default_top_k = self.config.get("recommendations", {}).get("default_top_k", 10)

    def _load_config(self, path: str) -> dict:
        if yaml is not None and os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        return {}

    def rank_and_diversify(
        self,
        candidates: List[Dict[str, Any]],
        user_preferences: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Score all candidates, sort, and apply diversity optimization."""
        if not candidates:
            return []

        k = top_k or self.default_top_k

        # 1. Score candidates
        scored = [self.scoring_engine.score_candidate(c, user_preferences) for c in candidates]

        # 2. Sort descending by score
        scored.sort(key=lambda x: x["score"], reverse=True)

        # 3. Apply diversity optimization
        diversified = self.diversity_optimizer.diversify(scored, top_k=k)

        return diversified

    def get_top_n(self, candidates: List[Dict[str, Any]], n: int = 10) -> List[Dict[str, Any]]:
        """Backward compatible helper method."""
        return self.rank_and_diversify(candidates, top_k=n)
