"""Unit tests for Person 1's data preprocessing and graph construction pipeline."""

import os
import shutil
import tempfile
import unittest
import pandas as pd
import numpy as np

from reccomendation_engine.data.preprocessing.data_loader import DataLoader
from reccomendation_engine.data.preprocessing.data_cleaner import DataCleaner
from reccomendation_engine.data.preprocessing.id_mapper import IDMapper
from reccomendation_engine.data.preprocessing.dataset_splitter import DatasetSplitter
from reccomendation_engine.data.preprocessing.graph_builder import GraphBuilder
from reccomendation_engine.data.preprocessing.graph_exporter import GraphExporter


class TestPreprocessingPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.raw_dir = os.path.join(self.test_dir, "raw")
        self.processed_dir = os.path.join(self.test_dir, "processed")
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        # Create dummy raw CSVs
        games_data = pd.DataFrame([
            {"game_id": "G1", "name": "Game One"},
            {"game_id": "G2", "name": "Game Two"},
            {"game_id": "G3", "name": "Game Three"},
        ])
        users_data = pd.DataFrame([
            {"user_id": "U1"},
            {"user_id": "U2"},
        ])
        interactions_data = pd.DataFrame([
            {"user_id": "U1", "game_id": "G1", "behavior": "view", "timestamp": "2025-01-01T10:00:00"},
            {"user_id": "U1", "game_id": "G1", "behavior": "click", "timestamp": "2025-01-01T10:05:00"},
            {"user_id": "U1", "game_id": "G2", "behavior": "wishlist", "timestamp": "2025-01-02T11:00:00"},
            {"user_id": "U2", "game_id": "G2", "behavior": "play", "timestamp": "2025-01-03T12:00:00"},
            {"user_id": "U2", "game_id": "G3", "behavior": "complete", "timestamp": "2025-01-04T13:00:00"},
        ])

        games_data.to_csv(os.path.join(self.raw_dir, "games.csv"), index=False)
        users_data.to_csv(os.path.join(self.raw_dir, "users.csv"), index=False)
        interactions_data.to_csv(os.path.join(self.raw_dir, "interactions.csv"), index=False)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_data_loader(self):
        loader = DataLoader(raw_data_dir=self.raw_dir)
        games, users, interactions = loader.load_raw_data()
        self.assertEqual(len(games), 3)
        self.assertEqual(len(users), 2)
        self.assertEqual(len(interactions), 5)

    def test_data_cleaner(self):
        loader = DataLoader(raw_data_dir=self.raw_dir)
        games, users, interactions = loader.load_raw_data()
        cleaner = DataCleaner()
        cleaned = cleaner.clean(games, users, interactions)
        self.assertEqual(len(cleaned["games_df"]), 3)
        self.assertEqual(len(cleaned["users_df"]), 2)

    def test_id_mapper(self):
        loader = DataLoader(raw_data_dir=self.raw_dir)
        games, users, interactions = loader.load_raw_data()
        mapper = IDMapper(processed_data_dir=self.processed_dir)
        interactions_mapped, u_map, g_map = mapper.fit_transform(users, games, interactions)
        self.assertEqual(len(u_map), 2)
        self.assertEqual(len(g_map), 3)
        self.assertIn("internal_user_id", interactions_mapped.columns)
        self.assertIn("internal_game_id", interactions_mapped.columns)

    def test_dataset_splitter(self):
        loader = DataLoader(raw_data_dir=self.raw_dir)
        games, users, interactions = loader.load_raw_data()
        mapper = IDMapper(processed_data_dir=self.processed_dir)
        interactions_mapped, _, _ = mapper.fit_transform(users, games, interactions)
        splitter = DatasetSplitter(method="chronological", train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
        train_df, val_df, test_df = splitter.split(interactions_mapped)
        self.assertGreaterEqual(len(train_df), 1)

    def test_graph_builder_and_exporter(self):
        loader = DataLoader(raw_data_dir=self.raw_dir)
        games, users, interactions = loader.load_raw_data()
        cleaner = DataCleaner()
        cleaned = cleaner.clean(games, users, interactions)
        mapper = IDMapper(processed_data_dir=self.processed_dir)
        interactions_mapped, u_map, g_map = mapper.fit_transform(cleaned["users_df"], cleaned["games_df"], cleaned["interactions_df"])

        num_users = len(u_map)
        num_games = len(g_map)
        behaviors = ["view", "click", "wishlist", "play", "complete"]

        builder = GraphBuilder(num_users=num_users, num_games=num_games, behavior_names=behaviors)
        adjs = builder.build_graphs(interactions_mapped)

        self.assertEqual(len(adjs), 5)
        for b, adj in adjs.items():
            self.assertEqual(adj.shape, (num_users + num_games, num_users + num_games))

        exporter = GraphExporter(processed_data_dir=self.processed_dir)
        exporter.export(
            games_df=cleaned["games_df"],
            users_df=cleaned["users_df"],
            train_df=interactions_mapped,
            val_df=interactions_mapped.head(0),
            test_df=interactions_mapped.head(0),
            adjs=adjs,
            num_users=num_users,
            num_games=num_games,
            behavior_names=behaviors,
        )
        self.assertTrue(os.path.exists(os.path.join(self.processed_dir, "graphs", "view_adjacency.npz")))


if __name__ == "__main__":
    unittest.main()
