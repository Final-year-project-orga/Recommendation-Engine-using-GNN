import torch
import torch.nn as nn

from reccomendation_engine.models.lightgcn import LightGCN
from reccomendation_engine.models.behavior_aggregator import BehaviorAggregator


class MultiBehaviorGNN(nn.Module):
    """Multi-behavior LightGCN recommendation model.

    Architecture:

        Initial User and Game Embeddings
        |
        |---> View Graph  --> LightGCN Propagation --> E_view
        |---> Click Graph --> LightGCN Propagation --> E_click
        |---> Wishlist Graph --> LightGCN Propagation --> E_wishlist
        |---> Play Graph --> LightGCN Propagation --> E_play
        |---> Complete Graph --> LightGCN Propagation --> E_complete
        |
        Behavior Aggregation Module (learnable weights / attention)
        |
        Final User and Game Embeddings

    Each behavior has its own normalized bipartite adjacency matrix, but
    all branches share the SAME initial user and game ID embeddings. This
    lets the model learn how each behavior refines the same underlying
    representations, rather than learning disjoint embeddings per behavior.

    Behavior-specific LightGCN propagation reuses a single LightGCN
    instance per behavior (or one instance applied with different
    adjacency matrices) - we do NOT duplicate the LightGCN implementation
    for every behavior.

    Notes:
    - All behavioral graphs must use the same global node indexing:
      users 0..U-1, games U..U+G-1.
    - The model does NOT construct graphs; it receives pre-built normalized
      adjacency matrices from Person 1's pipeline.
    """

    def __init__(
        self,
        num_users,
        num_games,
        embedding_dim,
        num_layers,
        behavior_names,
        aggregation_method="learnable_weights",
    ):
        super().__init__()
        self.num_users = num_users
        self.num_games = num_games
        self.total_nodes = num_users + num_games
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.behavior_names = list(behavior_names)
        self.num_behaviors = len(self.behavior_names)

        # Shared initial embeddings across all behavior branches.
        # Every behavior branch starts from the same user/game ID embeddings
        # and refines them through its own behavior-specific graph.
        self.user_embeddings = nn.Embedding(
            num_embeddings=self.num_users, embedding_dim=self.embedding_dim
        )
        self.game_embeddings = nn.Embedding(
            num_embeddings=self.num_games, embedding_dim=self.embedding_dim
        )

        nn.init.xavier_uniform_(self.user_embeddings.weight)
        nn.init.xavier_uniform_(self.game_embeddings.weight)

        # One LightGCN propagation stack per behavior. We reuse the same
        # LightGCN class (not a duplicated implementation) - each branch
        # is instantiated with identical architecture but operates on its
        # own normalized adjacency at forward time.
        self.behavior_encoders = nn.ModuleDict()
        for behavior in self.behavior_names:
            self.behavior_encoders[behavior] = LightGCN(
                num_users=self.num_users,
                num_items=self.num_games,
                embedding_dim=self.embedding_dim,
                num_layers=self.num_layers,
            )

        # Behavior aggregation module
        self.aggregator = BehaviorAggregator(
            behavior_names=self.behavior_names,
            embedding_dim=self.embedding_dim,
            method=aggregation_method,
        )

    def forward(self, behavior_norm_adjs):
        """Run multi-behavior propagation and aggregation.

        Args:
            behavior_norm_adjs: dict {behavior_name: normalized adjacency
                Tensor (dense or sparse) of shape (total_nodes, total_nodes)}.
                Must contain an entry for every behavior in behavior_names.

        Returns:
            final_user_embeddings: Tensor (num_users, embedding_dim)
            final_game_embeddings: Tensor (num_games, embedding_dim)
            behavior_weights: Tensor (num_behaviors,) - aggregation weights
            behavior_user_embeddings: dict {behavior: Tensor (U, D)}
            behavior_game_embeddings: dict {behavior: Tensor (G, D)}
        """
        # Initial shared embeddings
        E0_user = self.user_embeddings.weight   # (U, D)
        E0_game = self.game_embeddings.weight   # (G, D)

        behavior_user_embeddings = {}
        behavior_game_embeddings = {}

        # Propagate over each behavior's graph independently
        for behavior in self.behavior_names:
            norm_adj = behavior_norm_adjs[behavior]
            # LightGCN.forward returns (user, item, layer_embeddings)
            u_emb, g_emb, _ = self.behavior_encoders[behavior](norm_adj)
            behavior_user_embeddings[behavior] = u_emb
            behavior_game_embeddings[behavior] = g_emb

        # Aggregate behavior-specific representations
        final_user, final_game, behavior_weights = self.aggregator(
            behavior_user_embeddings, behavior_game_embeddings
        )

        return (
            final_user,
            final_game,
            behavior_weights,
            behavior_user_embeddings,
            behavior_game_embeddings,
        )

    def get_initial_embeddings(self):
        """Return the initial (layer 0) shared user and game embeddings."""
        return self.user_embeddings.weight, self.game_embeddings.weight

    def get_behavior_weights(self):
        """Return the learned behavior aggregation weights."""
        return self.aggregator.get_behavior_weights()
