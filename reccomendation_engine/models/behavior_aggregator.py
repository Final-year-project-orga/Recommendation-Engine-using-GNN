import torch
import torch.nn as nn
import torch.nn.functional as F


class BehaviorAggregator(nn.Module):
    """Combines behavior-specific user and game embeddings into final
    representations.

    Supports two aggregation strategies:

    1. ``learnable_weights`` (baseline): a single softmax-normalized
       weight per behavior, shared across all users and games::

           E_final = sum_b alpha_b * E_b,   alpha = softmax(logits)

       The weights are learnable and differentiable, so the model can
       discover how much each behavior contributes to the final
       representation. The softmax makes the contributions interpretable
       (they sum to 1).

    2. ``attention`` (extensible): computes a small attention network over
       the behavior-specific embeddings. This is a placeholder extension
       point; the baseline uses learnable_weights.

    The module keeps access to the behavior-specific embeddings for
    debugging and research experiments via ``get_behavior_embeddings()``.
    """

    def __init__(self, behavior_names, embedding_dim, method="learnable_weights"):
        super().__init__()
        self.behavior_names = list(behavior_names)
        self.num_behaviors = len(self.behavior_names)
        self.embedding_dim = embedding_dim
        self.method = method

        if method == "learnable_weights":
            # One raw logit per behavior; softmax turns them into weights.
            self.behavior_logits = nn.Parameter(torch.zeros(self.num_behaviors))
        elif method == "attention":
            # Simple attention: score each behavior embedding, softmax over
            # behaviors. Kept small so it can be swapped in later.
            self.attention_net = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.ReLU(),
                nn.Linear(embedding_dim, 1),
            )
        else:
            raise ValueError(
                f"Unknown aggregation method: {method}. "
                f"Use 'learnable_weights' or 'attention'."
            )

        # Xavier-init the attention net if used
        if method == "attention":
            for m in self.attention_net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, behavior_user_embeddings, behavior_game_embeddings):
        """Aggregate behavior-specific embeddings.

        Args:
            behavior_user_embeddings: dict {behavior_name: Tensor (U, D)}
            behavior_game_embeddings: dict {behavior_name: Tensor (G, D)}

        Returns:
            final_user_embeddings: Tensor (U, D)
            final_game_embeddings: Tensor (G, D)
            behavior_weights: Tensor (num_behaviors,) - the alpha_b values
        """
        # Stack behavior embeddings -> (num_behaviors, U, D) / (num_behaviors, G, D)
        user_stack = torch.stack(
            [behavior_user_embeddings[b] for b in self.behavior_names], dim=0
        )
        game_stack = torch.stack(
            [behavior_game_embeddings[b] for b in self.behavior_names], dim=0
        )

        if self.method == "learnable_weights":
            behavior_weights = F.softmax(self.behavior_logits, dim=0)
            # (B, 1, 1) * (B, U, D) -> (B, U, D) -> sum over B -> (U, D)
            weights = behavior_weights.view(-1, 1, 1)
            final_user = (weights * user_stack).sum(dim=0)
            final_game = (weights * game_stack).sum(dim=0)
        elif self.method == "attention":
            # Compute attention scores per behavior from the user-side
            # representation (could also use game side or both).
            # user_stack: (B, U, D) -> scores: (B, U, 1)
            user_scores = self.attention_net(user_stack)  # (B, U, 1)
            # game_stack: (B, G, D) -> scores: (B, G, 1)
            game_scores = self.attention_net(game_stack)  # (B, G, 1)

            user_weights = F.softmax(user_scores, dim=0)  # (B, U, 1)
            game_weights = F.softmax(game_scores, dim=0)  # (B, G, 1)

            final_user = (user_weights * user_stack).sum(dim=0)  # (U, D)
            final_game = (game_weights * game_stack).sum(dim=0)  # (G, D)

            # For reporting, average the attention weights across nodes
            behavior_weights = user_weights.mean(dim=(1, 2))  # (B,)
        else:
            raise RuntimeError(f"Unsupported aggregation method: {self.method}")

        return final_user, final_game, behavior_weights

    def get_behavior_weights(self):
        """Return the current behavior weights (softmax of logits).

        Only meaningful for the ``learnable_weights`` method.
        """
        if self.method == "learnable_weights":
            return F.softmax(self.behavior_logits, dim=0).detach()
        return None

    def get_behavior_embeddings(self):
        """Placeholder hook - behavior embeddings are passed in at forward
        time, not stored here. This method exists for interface symmetry
        with future stateful aggregators."""
        return None
