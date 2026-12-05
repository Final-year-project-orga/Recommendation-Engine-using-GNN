"""Data loading module for Person 1. Loads raw games, users, and interaction CSVs."""

import os
import logging
import pandas as pd
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads raw dataset files with validation and synthetic fallback for testing."""

    def __init__(self, raw_data_dir: str = "reccomendation_engine/data/raw"):
        self.raw_data_dir = raw_data_dir
        os.makedirs(raw_data_dir, exist_ok=True)

    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load games.csv, users.csv, and interactions.csv from raw directory.

        If raw files do not exist, generates a clean synthetic benchmark dataset
        for initial pipeline verification.
        """
        games_path = os.path.join(self.raw_data_dir, "games.csv")
        users_path = os.path.join(self.raw_data_dir, "users.csv")
        interactions_path = os.path.join(self.raw_data_dir, "interactions.csv")

        if not (os.path.exists(games_path) and os.path.exists(users_path) and os.path.exists(interactions_path)):
            logger.info("Raw dataset files not found. Generating sample game interaction dataset for pipeline bootstrapping.")
            self._generate_sample_dataset()

        games_df = pd.read_csv(games_path)
        users_df = pd.read_csv(users_path)
        interactions_df = pd.read_csv(interactions_path)

        self._validate_schemas(games_df, users_df, interactions_df)
        return games_df, users_df, interactions_df

    def _validate_schemas(self, games_df: pd.DataFrame, users_df: pd.DataFrame, interactions_df: pd.DataFrame):
        """Validate presence of required columns."""
        required_games = ["game_id", "name"]
        required_users = ["user_id"]
        required_interactions = ["user_id", "game_id", "behavior"]

        for col in required_games:
            if col not in games_df.columns:
                raise ValueError(f"Games dataset missing required column: {col}")
        for col in required_users:
            if col not in users_df.columns:
                raise ValueError(f"Users dataset missing required column: {col}")
        for col in required_interactions:
            if col not in interactions_df.columns:
                raise ValueError(f"Interactions dataset missing required column: {col}")

    def _generate_sample_dataset(self):
        """Generate a realistic sample game dataset for testing and bootstrap."""
        import random
        os.makedirs(self.raw_data_dir, exist_ok=True)

        num_users = 50
        num_games = 100
        behaviors = ["view", "click", "wishlist", "play", "complete"]

        games = []
        genres_pool = ["Action", "RPG", "Strategy", "Adventure", "Simulation", "Sports", "Indie"]
        for g_idx in range(1, num_games + 1):
            gid = f"G{g_idx:03d}"
            games.append({
                "game_id": gid,
                "name": f"Game Title {g_idx}",
                "genres": random.choice(genres_pool) + "," + random.choice(genres_pool),
                "platforms": "PC,PlayStation,Xbox",
                "rating": round(random.uniform(3.0, 5.0), 2),
                "price": round(random.uniform(0.0, 60.0), 2),
                "source": "synthetic_benchmark"
            })
        games_df = pd.DataFrame(games)
        games_df.to_csv(os.path.join(self.raw_data_dir, "games.csv"), index=False)

        users = []
        for u_idx in range(1, num_users + 1):
            uid = f"U{u_idx:03d}"
            users.append({
                "user_id": uid,
                "source": "synthetic_benchmark"
            })
        users_df = pd.DataFrame(users)
        users_df.to_csv(os.path.join(self.raw_data_dir, "users.csv"), index=False)

        interactions = []
        start_date = pd.Timestamp("2025-01-01")
        for u_idx in range(1, num_users + 1):
            uid = f"U{u_idx:03d}"
            # Each user interacts with 10-25 random games across behaviors
            user_games = random.sample(range(1, num_games + 1), k=random.randint(10, 25))
            for g_num in user_games:
                gid = f"G{g_num:03d}"
                # Behavioral funnel: view -> click -> wishlist -> play -> complete
                user_behaviors = ["view"]
                if random.random() > 0.3:
                    user_behaviors.append("click")
                if random.random() > 0.5:
                    user_behaviors.append("wishlist")
                if random.random() > 0.6:
                    user_behaviors.append("play")
                if "play" in user_behaviors and random.random() > 0.7:
                    user_behaviors.append("complete")

                for b in user_behaviors:
                    ts = start_date + pd.Timedelta(days=random.randint(0, 300), hours=random.randint(0, 23))
                    interactions.append({
                        "user_id": uid,
                        "game_id": gid,
                        "behavior": b,
                        "timestamp": ts.isoformat(),
                        "source": "synthetic_benchmark"
                    })

        interactions_df = pd.DataFrame(interactions)
        interactions_df.to_csv(os.path.join(self.raw_data_dir, "interactions.csv"), index=False)
        logger.info(f"Generated sample dataset: {num_users} users, {num_games} games, {len(interactions_df)} interactions.")
