"""Deterministic user and game ID mapping module for Person 1 & Person 2 contract."""

import os
import json
import logging
import pandas as pd
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class IDMapper:
    """Generates and saves deterministic mappings between original IDs and internal integers."""

    def __init__(self, processed_data_dir: str = "reccomendation_engine/data/processed"):
        self.mappings_dir = os.path.join(processed_data_dir, "mappings")
        os.makedirs(self.mappings_dir, exist_ok=True)

    def fit_transform(
        self,
        users_df: pd.DataFrame,
        games_df: pd.DataFrame,
        interactions_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
        """Map original user and game IDs to contiguous integer indices 0..U-1 and 0..G-1."""
        # Ensure deterministic ordering by sorting original IDs
        unique_users = sorted(users_df["user_id"].astype(str).unique())
        unique_games = sorted(games_df["game_id"].astype(str).unique())

        user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        game_to_idx = {gid: idx for idx, gid in enumerate(unique_games)}

        # Map IDs in dataframes and interactions
        users_df = users_df.copy()
        users_df["internal_user_id"] = users_df["user_id"].astype(str).map(user_to_idx)

        games_df = games_df.copy()
        games_df["internal_game_id"] = games_df["game_id"].astype(str).map(game_to_idx)

        interactions_df = interactions_df.copy()
        interactions_df["internal_user_id"] = interactions_df["user_id"].astype(str).map(user_to_idx)
        interactions_df["internal_game_id"] = interactions_df["game_id"].astype(str).map(game_to_idx)

        # Drop any rows that failed mapping
        interactions_df = interactions_df.dropna(subset=["internal_user_id", "internal_game_id"])
        interactions_df["internal_user_id"] = interactions_df["internal_user_id"].astype(int)
        interactions_df["internal_game_id"] = interactions_df["internal_game_id"].astype(int)

        # Save mappings to disk
        self.save_mappings(user_to_idx, game_to_idx)

        return interactions_df, user_to_idx, game_to_idx

    def save_mappings(self, user_to_idx: Dict[str, int], game_to_idx: Dict[str, int]):
        """Save user and game ID mappings as JSON files."""
        user_map_path = os.path.join(self.mappings_dir, "user_id_mapping.json")
        game_map_path = os.path.join(self.mappings_dir, "game_id_mapping.json")

        with open(user_map_path, "w") as f:
            json.dump(user_to_idx, f, indent=2)

        with open(game_map_path, "w") as f:
            json.dump(game_to_idx, f, indent=2)
        logger.info(f"Saved ID mappings to {self.mappings_dir}")

    def load_mappings(self) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Load ID mappings from disk."""
        user_map_path = os.path.join(self.mappings_dir, "user_id_mapping.json")
        game_map_path = os.path.join(self.mappings_dir, "game_id_mapping.json")

        with open(user_map_path, "r") as f:
            user_to_idx = json.load(f)
        with open(game_map_path, "r") as f:
            game_to_idx = json.load(f)

        return user_to_idx, game_to_idx
