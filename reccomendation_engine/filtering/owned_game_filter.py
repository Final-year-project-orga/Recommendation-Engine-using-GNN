"""Filters out games that the user already owns, completed, or explicitly dismissed."""

from typing import List, Dict, Any, Set


class OwnedGameFilter:
    """Removes games based on user interaction history (owned, completed, dismissed)."""

    def __init__(
        self,
        owned_game_ids: Set[str] = None,
        completed_game_ids: Set[str] = None,
        dismissed_game_ids: Set[str] = None,
        exclude_owned: bool = True,
        exclude_completed: bool = True,
        exclude_dismissed: bool = True,
    ):
        self.owned_game_ids = owned_game_ids or set()
        self.completed_game_ids = completed_game_ids or set()
        self.dismissed_game_ids = dismissed_game_ids or set()
        self.exclude_owned = exclude_owned
        self.exclude_completed = exclude_completed
        self.exclude_dismissed = exclude_dismissed

    def filter(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter candidate items."""
        filtered = []
        for candidate in candidates:
            gid = candidate.get("game_id") or candidate.get("item_id")

            if self.exclude_owned and gid in self.owned_game_ids:
                continue
            if self.exclude_completed and gid in self.completed_game_ids:
                continue
            if self.exclude_dismissed and gid in self.dismissed_game_ids:
                continue

            filtered.append(candidate)
        return filtered
