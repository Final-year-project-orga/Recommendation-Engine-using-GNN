import torch
import torch.nn as nn


def BPR_loss(user_embedding, positive_item_embedding, negative_item_embedding):
    """Standard Bayesian Personalized Ranking loss.

    L_BPR = -log(sigmoid(s(u, i+) - s(u, i-)))

    where s(u, i) = <e_u, e_i> is the dot-product preference score.

    This function-based API is kept for backward compatibility with the
    existing single-behavior trainer.

    Args:
        user_embedding: Tensor (batch, embedding_dim)
        positive_item_embedding: Tensor (batch, embedding_dim)
        negative_item_embedding: Tensor (batch, embedding_dim)

    Returns:
        Scalar Tensor - mean BPR loss over the batch.
    """
    s_pos = torch.sum(user_embedding * positive_item_embedding, dim=1)
    s_neg = torch.sum(user_embedding * negative_item_embedding, dim=1)

    mid_sigmoid_value = torch.sigmoid(s_pos - s_neg)
    loss_value = (-1) * torch.log(mid_sigmoid_value + 1e-12)

    return loss_value.mean()


class BPRLoss(nn.Module):
    """Class-based BPR loss with optional L2 regularization.

    L = -log(sigmoid(s_pos - s_neg)) + lambda_reg * L2

    The regularization term is applied to the initial (layer 0) embeddings
    of the users, positive items and negative items in the batch, matching
    the original LightGCN formulation.
    """

    def __init__(self, reg_weight=1e-4):
        super().__init__()
        self.reg_weight = reg_weight

    def forward(
        self,
        user_embedding,
        positive_item_embedding,
        negative_item_embedding,
        reg_embeddings=None,
    ):
        """Compute BPR loss with optional regularization.

        Args:
            user_embedding: Tensor (batch, embedding_dim) - propagated user embs
            positive_item_embedding: Tensor (batch, embedding_dim)
            negative_item_embedding: Tensor (batch, embedding_dim)
            reg_embeddings: optional list of Tensors to regularize (typically
                the initial embeddings of users/pos/neg in the batch). If
                None, the three input embeddings are regularized.

        Returns:
            total_loss: Scalar Tensor
            bpr_loss: Scalar Tensor (the ranking term only)
            reg_loss: Scalar Tensor (the L2 term only)
        """
        s_pos = torch.sum(user_embedding * positive_item_embedding, dim=1)
        s_neg = torch.sum(user_embedding * negative_item_embedding, dim=1)

        bpr_loss = (-torch.log(torch.sigmoid(s_pos - s_neg) + 1e-12)).mean()

        if reg_embeddings is None:
            reg_embeddings = [
                user_embedding,
                positive_item_embedding,
                negative_item_embedding,
            ]

        reg_loss = 0.0
        for emb in reg_embeddings:
            reg_loss = reg_loss + torch.sum(emb.pow(2))
        reg_loss = self.reg_weight * reg_loss / user_embedding.size(0)

        total_loss = bpr_loss + reg_loss
        return total_loss, bpr_loss, reg_loss
