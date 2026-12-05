import torch
import torch.nn as nn

from reccomendation_engine.models.layers import LightGCNLayer


class LightGCN(nn.Module):
    """Standard LightGCN model (single-behavior baseline).

    Propagates initial user/item embeddings over one normalized bipartite
    adjacency matrix and averages the embeddings across all propagation
    layers (layer 0 through layer K).

    The model does NOT import any global adjacency matrix. The normalized
    adjacency is passed explicitly to ``forward`` so the same class can be
    reused for each behavior branch in the multi-behavior model.
    """

    def __init__(self, num_users, num_items, embedding_dim, num_layers):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.total_nodes = self.num_users + self.num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        self.user_embeddings = nn.Embedding(
            num_embeddings=self.num_users, embedding_dim=self.embedding_dim
        )
        self.item_embeddings = nn.Embedding(
            num_embeddings=self.num_items, embedding_dim=self.embedding_dim
        )

        self.layers = nn.ModuleList(
            [LightGCNLayer() for _ in range(self.num_layers)]
        )

        # Xavier initialization of the ID embeddings
        nn.init.xavier_uniform_(self.user_embeddings.weight)
        nn.init.xavier_uniform_(self.item_embeddings.weight)

    def forward(self, norm_adj):
        """Compute final user and item embeddings.

        Args:
            norm_adj: Normalized adjacency matrix (dense or sparse Tensor)
                of shape (total_nodes, total_nodes).

        Returns:
            user_embeddings: Tensor of shape (num_users, embedding_dim).
            item_embeddings: Tensor of shape (num_items, embedding_dim).
            all_layer_embeddings: list of Tensors, one per propagation layer
                (including layer 0), each of shape (total_nodes, embedding_dim).
        """
        E0_item = self.item_embeddings.weight
        E0_user = self.user_embeddings.weight
        E0_combined = torch.cat((E0_user, E0_item), dim=0)

        embeddings_list = [E0_combined]

        current_embeddings = E0_combined
        for layer in self.layers:
            current_embeddings = layer(current_embeddings, norm_adj)
            embeddings_list.append(current_embeddings)

        # Average across layers 0..K (LightGCN layer aggregation)
        embedding_sum = torch.zeros_like(E0_combined)
        for emb in embeddings_list:
            embedding_sum = embedding_sum + emb

        E_final = embedding_sum / (self.num_layers + 1)

        user_embeddings = E_final[: self.num_users]
        item_embeddings = E_final[self.num_users :]

        return user_embeddings, item_embeddings, embeddings_list

    def get_initial_embeddings(self):
        """Return the initial (layer 0) user and item embeddings."""
        return self.user_embeddings.weight, self.item_embeddings.weight
