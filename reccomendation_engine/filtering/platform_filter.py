"""Filters games based on user supported platforms (e.g. PC, PlayStation, Xbox, Switch)."""

from typing import List, Dict, Any, Optional


class PlatformFilter:
    """Ensures games match the user's available gaming platforms."""

    def __init__(self, user_platforms: Optional[List[str]] = None, enabled: bool = True):
        self.user_platforms = {p.lower() for p in (user_platforms or [])}
        self.enabled = enabled

    def filter(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter out games that do not support any of the user's platforms."""
        if not self.enabled or not self.user_platforms:
            return candidates

        filtered = []
        for candidate in candidates:
            game_platforms = candidate.get("platforms") or candidate.get("supported_platforms")
            if not game_platforms:
                # If no platform metadata is specified, keep by default (don't over-filter)
                filtered.append(candidate)
                continue

            if isinstance(game_platforms, str):
                game_platforms = [p.strip() for p in game_platforms.split(",")]

            game_plats_lower = {p.lower() for p in game_platforms}
            # Check intersection
            if game_plats_lower.intersection(self.user_platforms):
                filtered.append(candidate)

        return filtered
