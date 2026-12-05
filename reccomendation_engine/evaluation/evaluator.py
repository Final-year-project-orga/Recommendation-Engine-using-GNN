"""Leak-free evaluation runner for Person 4."""

import os
import json
import logging
import pandas as pd
from typing import Dict, List, Set, Any

from reccomendation_engine.inference.recommender import Recommender
from reccomendation_engine.evaluation.precision import precision_at_k
from reccomendation_engine.evaluation.recall import recall_at_k
from reccomendation_engine.evaluation.ndcg import ndcg_at_k

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates recommendation models against held-out validation or test interactions."""

    def __init__(
        self,
        test_interactions_path: str = "reccomendation_engine/data/processed/test_interactions.csv",
        embedding_dir: str = "reccomendation_engine/embeddings/exported",
    ):
        self.test_interactions_path = test_interactions_path
        self.recommender = Recommender(embedding_dir=embedding_dir)
        self.ground_truth = self._load_ground_truth()

    def _load_ground_truth(self) -> Dict[str, Set[str]]:
        """Load ground truth positive interactions from test split, mapped back to original game IDs if needed."""
        if not os.path.exists(self.test_interactions_path):
            logger.warning(f"Test interactions file not found at {self.test_interactions_path}. Returning empty ground truth.")
            return {}

        df = pd.read_csv(self.test_interactions_path)
        gt = {}
        # Load game mapping to map internal_game_id back to original game_id if necessary
        mapping_path = os.path.join("reccomendation_engine", "data", "processed", "mappings", "game_id_mapping.json")
        idx_to_game = {}
        if os.path.exists(mapping_path):
            with open(mapping_path, "r") as f:
                g_map = json.load(f)
                idx_to_game = {v: k for k, v in g_map.items()}

        mapping_u_path = os.path.join("reccomendation_engine", "data", "processed", "mappings", "user_id_mapping.json")
        idx_to_user = {}
        if os.path.exists(mapping_u_path):
            with open(mapping_u_path, "r") as f:
                u_map = json.load(f)
                idx_to_user = {v: k for k, v in u_map.items()}

        for _, row in df.iterrows():
            u_int = int(row["internal_user_id"])
            g_int = int(row["internal_game_id"])
            user_id = idx_to_user.get(u_int, f"U{u_int}")
            game_id = idx_to_game.get(g_int, f"G{g_int}")

            gt.setdefault(user_id, set()).add(game_id)

        return gt

    def evaluate(self, top_k: int = 10) -> Dict[str, Any]:
        """Evaluate recommendations across all users in ground truth."""
        if not self.ground_truth:
            return {"average": {"precision": 0.0, "recall": 0.0, "ndcg": 0.0}, "k": top_k, "evaluated_users": 0}

        per_user_results = {}
        precisions, recalls, ndcgs = [], [], []

        for user_id, relevant in self.ground_truth.items():
            if user_id not in self.recommender.artifacts.user_id_to_idx:
                continue

            recs = self.recommender.recommend(user_id=user_id, top_k=top_k)
            rec_ids = [item["game_id"] for item in recs]

            p = precision_at_k(rec_ids, relevant, k=top_k)
            r = recall_at_k(rec_ids, relevant, k=top_k)
            n = ndcg_at_k(rec_ids, relevant, k=top_k)

            precisions.append(p)
            recalls.append(r)
            ndcgs.append(n)
            per_user_results[user_id] = {"precision": p, "recall": r, "ndcg": n}

        num_users = len(precisions)
        if num_users == 0:
            return {"average": {"precision": 0.0, "recall": 0.0, "ndcg": 0.0}, "k": top_k, "evaluated_users": 0}

        averages = {
            "precision": sum(precisions) / num_users,
            "recall": sum(recalls) / num_users,
            "ndcg": sum(ndcgs) / num_users,
        }

        return {
            "per_user": per_user_results,
            "average": averages,
            "k": top_k,
            "evaluated_users": num_users,
        }
