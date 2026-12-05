"""Unit tests for FastAPI backend endpoints (Person 4)."""

import os
import shutil
import tempfile
import unittest
import torch
import numpy as np

from fastapi.testclient import TestClient
from api.main import app
from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.embeddings.generate_embeddings import generate_and_save_embeddings


class TestAPIServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp()
        num_users = 5
        num_games = 10
        dim = 64
        behavior_names = ["view", "click", "wishlist", "play", "complete"]

        model = MultiBehaviorGNN(
            num_users=num_users,
            num_games=num_games,
            embedding_dim=dim,
            num_layers=2,
            behavior_names=behavior_names,
        )
        user_ids = [f"U{i}" for i in range(num_users)]
        game_ids = [f"G{i}" for i in range(num_games)]
        adjs = {b: torch.eye(num_users + num_games, dtype=torch.float32) for b in behavior_names}

        # Export to default exported path or custom
        cls.export_dir = "reccomendation_engine/embeddings/exported"
        generate_and_save_embeddings(
            model=model,
            save_dir=cls.export_dir,
            behavior_norm_adjs=adjs,
            user_ids=user_ids,
            game_ids=game_ids,
            model_type="multibehavior",
            embedding_dim=dim,
            behavior_names=behavior_names,
            device="cpu",
        )

        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])

    def test_model_info_endpoint(self):
        response = self.client.get("/api/model/info")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["embedding_dim"], 64)

    def test_filters_endpoint(self):
        response = self.client.get("/api/filters")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("genres", data)
        self.assertIn("platforms", data)

    def test_recommendations_endpoint(self):
        response = self.client.get("/api/recommendations/U0?top_k=3")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["user_id"], "U0")
        self.assertEqual(len(data["recommendations"]), 3)

    def test_recommendations_unknown_user(self):
        response = self.client.get("/api/recommendations/UNKNOWN_USER?top_k=3")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
