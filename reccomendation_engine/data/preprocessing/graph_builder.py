"""Behavior-specific graph constructor for Person 1 (LightGCN bipartite graph contract)."""

import logging
import numpy as np
import scipy.sparse as sp
import pandas as pd
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Constructs sparse bipartite adjacency matrices per behavior."""

    def __init__(self, num_users: int, num_games: int, behavior_names: List[str]):
        self.num_users = num_users
        self.num_games = num_games
        self.total_nodes = num_users + num_games
        self.behavior_names = behavior_names

    def build_graphs(self, train_interactions_df: pd.DataFrame) -> Dict[str, sp.csr_matrix]:
        """Construct training-only adjacency matrices for each behavior.

        Global node indexing contract:
            - Users: 0 to U-1
            - Games: U to U+G-1
            - global_game_id = internal_game_id + num_users
        """
        adjs = {}

        for behavior in self.behavior_names:
            b_df = train_interactions_df[train_interactions_df["behavior"] == behavior]

            if len(b_df) == 0:
                logger.warning(f"No training interactions found for behavior '{behavior}'. Creating empty adjacency.")
                adjs[behavior] = sp.csr_matrix((self.total_nodes, self.total_nodes), dtype=np.float32)
                continue

            user_indices = b_df["internal_user_id"].values
            game_indices = b_df["internal_game_id"].values + self.num_users  # Offset by num_users

            # Bipartite edges (u -> g and g -> u)
            row_indices = np.concatenate([user_indices, game_indices])
            col_indices = np.concatenate([game_indices, user_indices])
            data = np.ones(len(row_indices), dtype=np.float32)

            # Build sparse adjacency matrix
            adj = sp.coo_matrix(
                (data, (row_indices, col_indices)),
                shape=(self.total_nodes, self.total_nodes),
                dtype=np.float32
            )

            # Deduplicate edges if multiple events exist between same user-game pair
            adj = adj.tocsr()
            adj.data = np.ones_like(adj.data)  # binary edges

            adjs[behavior] = adj
            logger.info(f"Built adjacency for behavior '{behavior}': shape {adj.shape}, nonzeros {adj.nnz}")

        return adjs
