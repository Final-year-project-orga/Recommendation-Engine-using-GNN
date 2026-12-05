"""Comprehensive unit and integration tests for Person 3's candidate retrieval, filtering, and ranking pipeline."""

import os
import shutil
import tempfile
import unittest
import numpy as np
import torch

from reccomendation_engine.embeddings.generate_embeddings import generate_and_save_embeddings
from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.candidate_generation.similarity import compute_similarity
from reccomendation_engine.candidate_generation.vector_index import VectorIndex
from reccomendation_engine.filtering.owned_game_filter import OwnedGameFilter
from reccomendation_engine.filtering.platform_filter import PlatformFilter
from reccomendation_engine.filtering.business_rules import BusinessRulesFilter
from reccomendation_engine.ranking.features import calculate_genre_similarity, normalize_rating
from reccomendation_engine.ranking.scoring import ScoringEngine
from reccomendation_engine.ranking.diversity import DiversityOptimizer
from reccomendation_engine.ranking.ranker import Ranker
from reccomendation_engine.inference.model_loader import ModelLoader


class TestRecommendationPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        num_users = 5
        num_games = 15
        dim = 64
        behavior_names = ["view", "click", "wishlist", "play", "complete"]

        model = MultiBehaviorGNN(
            num_users=num_users,
            num_games=num_games,
            embedding_dim=dim,
            num_layers=2,
            behavior_names=behavior_names,
        )
        self.user_ids = [f"U{i}" for i in range(num_users)]
        self.game_ids = [f"G{i}" for i in range(num_games)]

        adjs = {
            b: torch.eye(num_users + num_games, dtype=torch.float32)
            for b in behavior_names
        }

        generate_and_save_embeddings(
            model=model,
            save_dir=self.test_dir,
            behavior_norm_adjs=adjs,
            user_ids=self.user_ids,
            game_ids=self.game_ids,
            model_type="multibehavior",
            embedding_dim=dim,
            behavior_names=behavior_names,
            device="cpu",
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_model_loader_and_embeddings(self):
        loader = ModelLoader(embedding_dir=self.test_dir)
        artifacts = loader.load()
        self.assertEqual(artifacts.user_embeddings.shape[0], 5)
        self.assertEqual(artifacts.product_embeddings.shape[0], 15)
        self.assertEqual(artifacts.user_embeddings.shape[1], 64)
        self.assertIn("U0", artifacts.user_id_to_idx)

    def test_similarity_computation(self):
        user_vec = np.ones(64, dtype=np.float32)
        item_mat = np.ones((10, 64), dtype=np.float32)
        scores = compute_similarity(user_vec, item_mat, metric="cosine")
        self.assertEqual(scores.shape, (10,))
        self.assertTrue(np.allclose(scores, 1.0, atol=1e-4))

    def test_vector_index_in_memory(self):
        loader = ModelLoader(embedding_dir=self.test_dir)
        artifacts = loader.load()

        index = VectorIndex(
            backend="in_memory",
            similarity_metric="cosine",
            product_embeddings=artifacts.product_embeddings,
            product_ids=artifacts.product_ids,
        )
        user_vec = artifacts.user_embeddings[0]
        candidates = index.retrieve(user_vec, top_k=5)
        self.assertEqual(len(candidates), 5)
        self.assertIn("game_id", candidates[0])
        self.assertIn("gnn_similarity", candidates[0])

    def test_owned_game_filter(self):
        candidates = [
            {"game_id": "G1", "name": "Game 1"},
            {"game_id": "G2", "name": "Game 2"},
            {"game_id": "G3", "name": "Game 3"},
        ]
        filt = OwnedGameFilter(owned_game_ids={"G1"}, completed_game_ids={"G2"})
        filtered = filt.filter(candidates)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["game_id"], "G3")

    def test_platform_filter(self):
        candidates = [
            {"game_id": "G1", "platforms": ["PC", "PS5"]},
            {"game_id": "G2", "platforms": ["Switch"]},
            {"game_id": "G3", "platforms": ["Xbox Series X"]},
        ]
        filt = PlatformFilter(user_platforms=["PC"])
        filtered = filt.filter(candidates)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["game_id"], "G1")

    def test_business_rules_filter(self):
        candidates = [
            {"game_id": "G1", "rating": 4.8, "price": 10.0, "stock": 5},
            {"game_id": "G2", "rating": 2.0, "price": 5.0, "stock": 5},
            {"game_id": "G3", "rating": 4.5, "price": 100.0, "stock": 0},
        ]
        filt = BusinessRulesFilter(min_rating=4.0, max_price=50.0)
        filtered = filt.filter(candidates)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["game_id"], "G1")

    def test_ranking_features(self):
        self.assertGreater(calculate_genre_similarity(["Action", "RPG"], ["Action", "Strategy"]), 0.0)
        self.assertEqual(normalize_rating(4.5), 0.9)

    def test_scoring_and_ranking(self):
        candidates = [
            {"game_id": "G1", "gnn_similarity": 0.9, "rating": 4.5, "genres": ["Action"]},
            {"game_id": "G2", "gnn_similarity": 0.6, "rating": 4.0, "genres": ["RPG"]},
        ]
        ranker = Ranker()
        scored = ranker.rank_and_diversify(candidates, user_preferences={"genres": ["Action"]}, top_k=2)
        self.assertEqual(len(scored), 2)
        self.assertEqual(scored[0]["game_id"], "G1")
        self.assertIn("score", scored[0])

    def test_diversity_optimizer(self):
        candidates = [
            {"game_id": "G1", "score": 0.9, "genres": ["Action"]},
            {"game_id": "G2", "score": 0.85, "genres": ["Action"]},
            {"game_id": "G3", "score": 0.8, "genres": ["Action"]},
            {"game_id": "G4", "score": 0.75, "genres": ["RPG"]},
        ]
        optimizer = DiversityOptimizer(method="genre_diversification", max_per_genre=2)
        diversified = optimizer.diversify(candidates, top_k=3)
        self.assertEqual(len(diversified), 3)
        genre_counts = {}
        for c in diversified:
            g = c["genres"][0]
            genre_counts[g] = genre_counts.get(g, 0) + 1
        self.assertLessEqual(genre_counts.get("Action", 0), 2)
        self.assertIn("G4", [c["game_id"] for c in diversified])

    def test_missing_user_handling(self):
        from reccomendation_engine.inference.recommender import Recommender
        rec = Recommender(embedding_dir=self.test_dir)
        results = rec.recommend(user_id="NONEXISTENT_USER", top_k=5)
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
