"""Calculates dataset statistics and behavior overlap analysis for Person 1."""

import os
import json
import logging
import pandas as pd
import scipy.sparse as sp
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class StatisticsCalculator:
    """Computes dataset statistics, graph degree stats, and behavior overlap."""

    def __init__(self, processed_data_dir: str = "reccomendation_engine/data/processed"):
        self.reports_dir = os.path.join(processed_data_dir, "reports")
        os.makedirs(self.reports_dir, exist_ok=True)

    def calculate_and_save(
        self,
        users_df: pd.DataFrame,
        games_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        train_df: pd.DataFrame,
        adjs: Dict[str, sp.csr_matrix],
        behavior_names: List[str]
    ):
        """Compute statistics and save JSON report files."""
        stats = {
            "num_users": len(users_df),
            "num_games": len(games_df),
            "total_raw_interactions": len(interactions_df),
            "total_train_interactions": len(train_df),
            "behavior_counts": interactions_df["behavior"].value_to_dict() if hasattr(interactions_df["behavior"], "value_to_dict") else interactions_df["behavior"].value_counts().to_dict(),
        }

        # Graph statistics per behavior
        graph_stats = {}
        for b in behavior_names:
            adj = adjs.get(b)
            if adj is not None:
                edges = int(adj.nnz // 2)  # undirected edges
                graph_stats[b] = {
                    "num_edges": edges,
                    "density": float(adj.nnz / (adj.shape[0] * adj.shape[1])),
                }

        stats["graph_statistics"] = graph_stats

        report_path = os.path.join(self.reports_dir, "dataset_statistics.json")
        with open(report_path, "w") as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Saved dataset statistics report to {report_path}")
        return stats
