import torch
import torch.nn as nn

from reccomendation_engine.training.losses import BPRLoss


class BehaviorLoss(nn.Module):
    """Combines per-behavior BPR losses into a single total objective.

    L_total = sum_b lambda_b * L_b + lambda_reg * L_regularization

    Each behavior's loss is computed independently over that behavior's
    training triplets, using that behavior's user/game embeddings. This
    keeps every behavior's training objective distinguishable and logs
    each one individually.

    The behavior loss weights lambda_b are configurable and do NOT assume
    that the strongest behavior must carry the largest coefficient.
    """

    def __init__(self, behavior_names, behavior_loss_weights=None, reg_weight=1e-4):
        super().__init__()
        self.behavior_names = list(behavior_names)
        self.num_behaviors = len(self.behavior_names)

        if behavior_loss_weights is None:
            behavior_loss_weights = {b: 1.0 for b in self.behavior_names}

        # Validate that every behavior has a weight
        for b in self.behavior_names:
            if b not in behavior_loss_weights:
                raise ValueError(
                    f"Missing loss weight for behavior '{b}'. "
                    f"Provide weights for all behaviors: {self.behavior_names}"
                )

        self.behavior_loss_weights = behavior_loss_weights
        self.reg_weight = reg_weight

        # One BPR loss module per behavior (same reg weight)
        self.bpr_losses = nn.ModuleDict(
            {b: BPRLoss(reg_weight=reg_weight) for b in self.behavior_names}
        )

    def forward(
        self,
        behavior_user_embeddings,
        behavior_game_embeddings,
        behavior_triplets,
        initial_user_embedding,
        initial_game_embedding,
    ):
        """Compute the total multi-behavior objective.

        Args:
            behavior_user_embeddings: dict {behavior: Tensor (U, D)}
                propagated user embeddings per behavior.
            behavior_game_embeddings: dict {behavior: Tensor (G, D)}
                propagated game embeddings per behavior.
            behavior_triplets: dict {behavior: (user_ids, pos_ids, neg_ids)}
                LongTensors of shape (batch,) each.
            initial_user_embedding: Tensor (U, D) - layer 0 user embs (for reg)
            initial_game_embedding: Tensor (G, D) - layer 0 game embs (for reg)

        Returns:
            total_loss: Scalar Tensor
            loss_dict: dict with keys:
                - "total": scalar total loss
                - one entry per behavior: scalar bpr loss for that behavior
                - "reg": scalar regularization loss
        """
        behavior_losses = {}
        total_loss = 0.0

        for behavior in self.behavior_names:
            user_ids, pos_ids, neg_ids = behavior_triplets[behavior]

            # Look up propagated embeddings for the users/games in this batch
            u_emb = behavior_user_embeddings[behavior][user_ids]      # (batch, D)
            pos_emb = behavior_game_embeddings[behavior][pos_ids]     # (batch, D)
            neg_emb = behavior_game_embeddings[behavior][neg_ids]     # (batch, D)

            # Regularize the initial embeddings of the involved nodes
            reg_embs = [
                initial_user_embedding[user_ids],
                initial_game_embedding[pos_ids],
                initial_game_embedding[neg_ids],
            ]

            loss_b, bpr_b, reg_b = self.bpr_losses[behavior](
                u_emb, pos_emb, neg_emb, reg_embeddings=reg_embs
            )

            # Weight the behavior's loss
            weight = self.behavior_loss_weights[behavior]
            weighted_b = weight * bpr_b

            behavior_losses[behavior] = bpr_b
            total_loss = total_loss + weighted_b

        # Add regularization once (the per-behavior BPRLoss already adds reg
        # internally; to avoid double counting we only use the ranking term
        # from each behavior and add a single global reg term below).
        # Recompute a single global reg term from initial embeddings of all
        # nodes involved across behaviors.
        all_user_ids = torch.cat(
            [behavior_triplets[b][0] for b in self.behavior_names]
        ).unique()
        all_pos_ids = torch.cat(
            [behavior_triplets[b][1] for b in self.behavior_names]
        ).unique()
        all_neg_ids = torch.cat(
            [behavior_triplets[b][2] for b in self.behavior_names]
        ).unique()

        reg_user = initial_user_embedding[all_user_ids]
        reg_pos = initial_game_embedding[all_pos_ids]
        reg_neg = initial_game_embedding[all_neg_ids]

        reg_loss = (
            torch.sum(reg_user.pow(2))
            + torch.sum(reg_pos.pow(2))
            + torch.sum(reg_neg.pow(2))
        )
        reg_loss = self.reg_weight * reg_loss / max(all_user_ids.size(0), 1)

        total_loss = total_loss + reg_loss

        loss_dict = {"total": total_loss, "reg": reg_loss}
        loss_dict.update(behavior_losses)

        return total_loss, loss_dict
