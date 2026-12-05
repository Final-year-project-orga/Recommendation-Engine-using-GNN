"""Master filtering coordinator for Person 3 pipeline."""

import os
try:
    import yaml
except ImportError:
    yaml = None
from typing import List, Dict, Any, Optional, Set

from reccomendation_engine.filtering.owned_game_filter import OwnedGameFilter
from reccomendation_engine.filtering.platform_filter import PlatformFilter
from reccomendation_engine.filtering.business_rules import BusinessRulesFilter


class GameFilterPipeline:
    """Coordinates owned-game, platform, and business rule filters."""

    def __init__(self, config_path: str = "reccomendation_engine/config/recommendation_config.yaml"):
        self.config = self._load_config(config_path)
        filtering_cfg = self.config.get("filtering", {})

        self.owned_filter_config = filtering_cfg

    def _load_config(self, path: str) -> dict:
        if yaml is not None and os.path.exists(path):
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        return {}

    def apply_filters(
        self,
        candidates: List[Dict[str, Any]],
        owned_game_ids: Optional[Set[str]] = None,
        completed_game_ids: Optional[Set[str]] = None,
        dismissed_game_ids: Optional[Set[str]] = None,
        user_platforms: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Run all filters sequentially."""
        cfg = self.owned_filter_config

        # 1. Owned / completed / dismissed filter
        owned_filter = OwnedGameFilter(
            owned_game_ids=owned_game_ids,
            completed_game_ids=completed_game_ids,
            dismissed_game_ids=dismissed_game_ids,
            exclude_owned=cfg.get("exclude_owned", True),
            exclude_completed=cfg.get("exclude_completed", True),
            exclude_dismissed=cfg.get("exclude_dismissed", True),
        )
        candidates = owned_filter.filter(candidates)

        # 2. Platform filter
        platform_filter = PlatformFilter(
            user_platforms=user_platforms,
            enabled=cfg.get("platform_filtering_enabled", True)
        )
        candidates = platform_filter.filter(candidates)

        # 3. Business rules filter
        business_filter = BusinessRulesFilter(
            min_rating=cfg.get("min_rating", 0.0),
            max_price=cfg.get("max_price"),
            exclude_unavailable=True,
        )
        candidates = business_filter.filter(candidates)

        return candidates
