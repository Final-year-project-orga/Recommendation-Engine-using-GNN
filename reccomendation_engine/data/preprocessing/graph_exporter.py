"""Exports processed datasets, ID mappings, sparse adjacency matrices, and graph metadata."""

import os
import json
import logging
import numpy as np
import scipy.sparse as sp
import pandas as pd
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class GraphExporter:
    """Exports processed data and graphs in a stable format for Person 2."""

    def __init__(self, processed_data_dir: str = "reccomendation_engine/data/processed"):
        self.processed_data_dir = processed_data_dir
        self.graphs_dir = os.path.join(processed_data_dir, "graphs")
        self.reports_dir = os.path.join(processed_data_dir, "reports")
        os.makedirs(self.graphs_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

    def export(
        self,
        games_df: pd.DataFrame,
        users_df: pd.DataFrame,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        adjs: Dict[str, sp.csr_matrix],
        num_users: int,
        num_games: int,
        behavior_names: List[str],
        metadata_extra: Dict[str, Any] = None
    ):
        """Export all processed data artifacts."""
        # 1. Save dataframes
        games_df.to_csv(os.path.join(self.processed_data_dir, "games.csv"), index=False)
        users_df.to_csv(os.path.join(self.processed_data_dir, "users.csv"), index=False)
        train_df.to_csv(os.path.join(self.processed_data_dir, "train_interactions.csv"), index=False)
        val_df.to_csv(os.path.join(self.processed_data_dir, "validation_interactions.csv"), index=False)
        test_df.to_csv(os.path.join(self.processed_data_dir, "test_interactions.csv"), index=False)

        # 2. Save sparse adjacency matrices (.npz)
        for behavior, adj in adjs.items():
            npz_path = os.path.join(self.graphs_dir, f"{behavior}_adjacency.npz")
            sp.save_npz(npz_path, adj)

        # 3. Save graph metadata
        metadata = {
            "num_users": num_users,
            "num_games": num_games,
            "total_nodes": num_users + num_games,
            "behavior_names": behavior_names,
            "matrix_dimensions": [num_users + num_games, num_users + num_games],
            "graph_type": "bipartite",
            "directed": False,
            "binary_edges": True,
            "sparse_format": "csr",
            "normalized": False,  # Person 2 normalizes at runtime
        }
        if metadata_extra:
            metadata.update(metadata_extra)

        meta_path = os.path.join(self.graphs_dir, "graph_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Successfully exported processed data and graphs to {self.processed_data_dir}")
