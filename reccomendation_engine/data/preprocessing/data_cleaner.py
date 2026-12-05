"""Data cleaning module: handles duplicates, missing values, and behavior validation."""

import logging
import pandas as pd
from typing import Dict, Any

logger = logging.getLogger(__name__)


class DataCleaner:
    """Cleans raw interactions, games, and users data."""

    def __init__(self, valid_behaviors=None):
        self.valid_behaviors = valid_behaviors or ["view", "click", "wishlist", "play", "complete"]

    def clean(
        self,
        games_df: pd.DataFrame,
        users_df: pd.DataFrame,
        interactions_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Clean dataframes and produce a cleaning report."""
        initial_counts = {
            "games": len(games_df),
            "users": len(users_df),
            "interactions": len(interactions_df),
        }

        # 1. Clean games
        games_df = games_df.drop_duplicates(subset=["game_id"]).copy()

        # 2. Clean users
        users_df = users_df.drop_duplicates(subset=["user_id"]).copy()

        # 3. Clean interactions
        interactions_df = interactions_df.dropna(subset=["user_id", "game_id", "behavior"]).copy()
        interactions_df["behavior"] = interactions_df["behavior"].str.lower().str.strip()

        # Filter valid behaviors
        interactions_df = interactions_df[interactions_df["behavior"].isin(self.valid_behaviors)].copy()

        # Drop interactions referencing non-existent users or games
        valid_users = set(users_df["user_id"])
        valid_games = set(games_df["game_id"])

        before_ref_filter = len(interactions_df)
        interactions_df = interactions_df[
            interactions_df["user_id"].isin(valid_users) & interactions_df["game_id"].isin(valid_games)
        ].copy()
        orphaned_removed = before_ref_filter - len(interactions_df)

        # Handle exact duplicate event rows
        before_dup = len(interactions_df)
        interactions_df = interactions_df.drop_duplicates(subset=["user_id", "game_id", "behavior"]).copy()
        duplicates_removed = before_dup - len(interactions_df)

        final_counts = {
            "games": len(games_df),
            "users": len(users_df),
            "interactions": len(interactions_df),
        }

        report = {
            "initial_counts": initial_counts,
            "final_counts": final_counts,
            "orphaned_interactions_removed": orphaned_removed,
            "duplicate_interactions_removed": duplicates_removed,
        }
        logger.info(f"Data cleaning report: {report}")

        return {
            "games_df": games_df,
            "users_df": users_df,
            "interactions_df": interactions_df,
            "report": report
        }
