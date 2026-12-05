"""Vectorized similarity computations (Cosine and Dot-Product) using PyTorch / NumPy."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Union


def compute_similarity(
    user_vector: Union[torch.Tensor, np.ndarray],
    item_matrix: Union[torch.Tensor, np.ndarray],
    metric: str = "cosine"
) -> np.ndarray:
    """Compute similarity scores between a single user vector and an item embedding matrix.

    Args:
        user_vector: Tensor or ndarray of shape (embedding_dim,)
        item_matrix: Tensor or ndarray of shape (num_items, embedding_dim)
        metric: "cosine" or "dot_product"

    Returns:
        1D numpy array of shape (num_items,) containing similarity scores.
    """
    if isinstance(user_vector, np.ndarray):
        user_vector = torch.from_numpy(user_vector).float()
    if isinstance(item_matrix, np.ndarray):
        item_matrix = torch.from_numpy(item_matrix).float()

    if user_vector.dim() == 1:
        user_vector = user_vector.unsqueeze(0)  # (1, D)

    metric = metric.lower()

    with torch.no_grad():
        if metric == "cosine":
            user_norm = F.normalize(user_vector, p=2, dim=1)
            item_norm = F.normalize(item_matrix, p=2, dim=1)
            scores = torch.mm(user_norm, item_norm.t()).squeeze(0)
        elif metric == "dot_product":
            scores = torch.mm(user_vector, item_matrix.t()).squeeze(0)
        else:
            raise ValueError(f"Unknown similarity metric: {metric}. Use 'cosine' or 'dot_product'.")

    return scores.cpu().numpy()
