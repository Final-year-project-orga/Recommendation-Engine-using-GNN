import torch
import torch.nn as nn


class LightGCNLayer(nn.Module):
    """Single LightGCN propagation layer.

    LightGCN propagation is purely linear neighborhood aggregation:

        E^(k+1) = A_hat @ E^(k)

    There are no trainable weights and no non-linearities inside this
    component, following the original LightGCN design (He et al., 2020).

    The layer accepts either a dense or a sparse normalized adjacency
    matrix and performs sparse-aware multiplication when possible.
    """

    def __init__(self):
        super().__init__()

    def forward(self, embeddings, norm_adj):
        """Propagate embeddings one hop over the normalized adjacency.

        Args:
            embeddings: Tensor of shape (num_nodes, embedding_dim).
            norm_adj: Normalized adjacency matrix (dense Tensor or sparse
                Tensor) of shape (num_nodes, num_nodes).

        Returns:
            Propagated embeddings of shape (num_nodes, embedding_dim).
        """
        if norm_adj.is_sparse:
            propagated_embeddings = torch.spmm(norm_adj, embeddings)
        else:
            propagated_embeddings = torch.matmul(norm_adj, embeddings)

        return propagated_embeddings
