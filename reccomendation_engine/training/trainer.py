import math

import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

from reccomendation_engine.training.losses import BPR_loss, BPRLoss


class TripletsDataset(Dataset):
    """Dataset wrapping user/pos/neg triplet tensors."""

    def __init__(self, user_ids, pos_ids, neg_ids):
        self.user_ids = user_ids
        self.pos_ids = pos_ids
        self.neg_ids = neg_ids

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, index):
        return (
            self.user_ids[index],
            self.pos_ids[index],
            self.neg_ids[index],
        )


class Trainer:
    """Class-based trainer for LightGCN and MultiBehaviorGNN models.

    Supports:
    - Single-behavior LightGCN training (baseline) with BPR loss.
    - Multi-behavior GNN training with behavior-aware BPR loss.
    - Configurable learning rate, batch size, regularization, epochs.
    - Checkpointing and early stopping based on a validation metric.
    - Reproducible training via random seeds.
    - CPU and GPU execution.

    The trainer is intentionally lightweight: it runs the training loop,
    computes loss, and delegates checkpointing to CheckpointManager.
    """

    def __init__(
        self,
        model,
        optimizer=None,
        lr=0.001,
        reg_weight=1e-4,
        device=None,
        seed=42,
    ):
        """Initialize the trainer.

        Args:
            model: nn.Module (LightGCN or MultiBehaviorGNN)
            optimizer: optional pre-built optimizer; if None, an Adam
                optimizer is created with the given lr.
            lr: float - learning rate
            reg_weight: float - L2 regularization weight
            device: torch device or None (auto-selects cuda if available)
            seed: int - random seed for reproducibility
        """
        self.model = model
        self.seed = seed
        torch.manual_seed(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)

        if optimizer is None:
            self.optimizer = optim.Adam(model.parameters(), lr=lr)
        else:
            self.optimizer = optimizer

        self.reg_weight = reg_weight
        self.history = {
            "total_loss": [],
            "epoch": [],
        }

    def _move_to_device(self, norm_adj):
        """Move a normalized adjacency matrix to the training device."""
        if norm_adj.is_sparse:
            return norm_adj.to(self.device)
        return norm_adj.to(self.device)

    def fit_single_behavior(
        self,
        norm_adj,
        user_ids,
        pos_ids,
        neg_ids,
        epochs=100,
        batch_size=1024,
        print_every=10,
        checkpoint_manager=None,
        model_name="lightgcn_model.pt",
        save_best=True,
        val_metric=None,
        early_stopping_patience=None,
    ):
        """Train a single-behavior LightGCN model with BPR loss.

        Args:
            norm_adj: normalized adjacency matrix (dense or sparse Tensor)
            user_ids, pos_ids, neg_ids: LongTensors of training triplets
            epochs: number of training epochs
            batch_size: mini-batch size
            print_every: log every N epochs
            checkpoint_manager: optional CheckpointManager
            model_name: checkpoint filename
            save_best: whether to save only the best checkpoint
            val_metric: optional validation metric callback for early stopping
            early_stopping_patience: epochs to wait before early stopping

        Returns:
            history dict with total_loss per epoch
        """
        norm_adj = self._move_to_device(norm_adj)

        user_ids = user_ids.to(self.device)
        pos_ids = pos_ids.to(self.device)
        neg_ids = neg_ids.to(self.device)

        dataset = TripletsDataset(user_ids, pos_ids, neg_ids)
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        loss_fn = BPRLoss(reg_weight=self.reg_weight)

        best_metric = None
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0
            num_batches = 0

            for batch_u, batch_p, batch_n in dataloader:
                batch_u = batch_u.to(self.device)
                batch_p = batch_p.to(self.device)
                batch_n = batch_n.to(self.device)

                self.optimizer.zero_grad()

                user_emb, item_emb, _ = self.model(norm_adj)

                batch_u_emb = user_emb[batch_u]
                batch_p_emb = item_emb[batch_p]
                batch_n_emb = item_emb[batch_n]

                loss, bpr_loss, reg_loss = loss_fn(
                    batch_u_emb, batch_p_emb, batch_n_emb
                )

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            mean_loss = total_loss / max(num_batches, 1)
            self.history["total_loss"].append(mean_loss)
            self.history["epoch"].append(epoch)

            if print_every and epoch % print_every == 0:
                print(f"Epoch {epoch}/{epochs} - loss: {mean_loss:.6f}")

            # Validation / best checkpoint
            current_metric = None
            if val_metric is not None:
                current_metric = val_metric(self.model)
            else:
                # Default metric when no validation metric is provided: negative loss (higher is better)
                current_metric = -mean_loss

            if checkpoint_manager is not None and save_best:
                if val_metric is not None:
                    is_better = checkpoint_manager.is_better(current_metric)
                else:
                    is_better = True  # save every epoch or latest as best when no val metric

                if is_better:
                    checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        metric=current_metric,
                        filename=model_name,
                        is_best=True,
                    )
                    best_metric = current_metric
                    patience_counter = 0
                elif val_metric is not None:
                    patience_counter += 1
                    if (
                        early_stopping_patience is not None
                        and patience_counter >= early_stopping_patience
                    ):
                        if print_every:
                            print(
                                f"Early stopping at epoch {epoch} "
                                f"(no improvement for {patience_counter} epochs)"
                            )
                        break

        return self.history

    def fit_multi_behavior(
        self,
        behavior_norm_adjs,
        behavior_triplets,
        epochs=100,
        batch_size=1024,
        behavior_loss_weights=None,
        print_every=10,
        checkpoint_manager=None,
        model_name="multibehavior_model.pt",
        save_best=True,
        val_metric=None,
        early_stopping_patience=None,
    ):
        """Train the MultiBehaviorGNN model.

        Each behavior's loss is computed independently over that behavior's
        triplets and combined with configurable weights.

        Args:
            behavior_norm_adjs: dict {behavior: normalized adjacency Tensor}
            behavior_triplets: dict {behavior: (user_ids, pos_ids, neg_ids)}
            epochs: number of training epochs
            batch_size: mini-batch size
            behavior_loss_weights: dict {behavior: weight} or None (equal)
            print_every: log every N epochs
            checkpoint_manager: optional CheckpointManager
            model_name: checkpoint filename
            save_best: whether to save only the best checkpoint
            val_metric: optional validation metric callback
            early_stopping_patience: epochs to wait before early stopping

        Returns:
            history dict with total_loss and per-behavior losses per epoch
        """
        # Move adjacency matrices to device
        behavior_norm_adjs = {
            b: self._move_to_device(adj) for b, adj in behavior_norm_adjs.items()
        }

        # Move triplets to device
        behavior_triplets = {
            b: tuple(t.to(self.device) for t in triplets)
            for b, triplets in behavior_triplets.items()
        }

        # Build per-behavior dataloaders
        dataloaders = {}
        for behavior in self.model.behavior_names:
            u, p, n = behavior_triplets[behavior]
            dataset = TripletsDataset(u, p, n)
            dataloaders[behavior] = DataLoader(
                dataset, batch_size=batch_size, shuffle=True
            )

        # Behavior loss module
        from reccomendation_engine.training.behavior_loss import BehaviorLoss

        loss_fn = BehaviorLoss(
            behavior_names=self.model.behavior_names,
            behavior_loss_weights=behavior_loss_weights,
            reg_weight=self.reg_weight,
        ).to(self.device)

        # Initial embeddings for regularization
        initial_user_emb, initial_game_emb = self.model.get_initial_embeddings()
        initial_user_emb = initial_user_emb.to(self.device)
        initial_game_emb = initial_game_emb.to(self.device)

        self.history = {
            "total_loss": [],
            "epoch": [],
        }
        for b in self.model.behavior_names:
            self.history[b + "_loss"] = []

        best_metric = None
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0.0
            num_batches = 0
            behavior_loss_sums = {b: 0.0 for b in self.model.behavior_names}

            # Iterate over the behavior with the most batches to drive the loop
            max_batches = max(len(dl) for dl in dataloaders.values())

            # Create iterators per behavior
            iterators = {b: iter(dl) for b, dl in dataloaders.items()}

            for _ in range(max_batches):
                self.optimizer.zero_grad()

                # Forward pass: get propagated embeddings per behavior
                (
                    final_user,
                    final_game,
                    behavior_weights,
                    behavior_user_embeddings,
                    behavior_game_embeddings,
                ) = self.model(behavior_norm_adjs)

                # Sample one batch per behavior
                batch_triplets = {}
                for behavior in self.model.behavior_names:
                    try:
                        batch_u, batch_p, batch_n = next(iterators[behavior])
                    except StopIteration:
                        # Restart iterator for this behavior
                        iterators[behavior] = iter(dataloaders[behavior])
                        batch_u, batch_p, batch_n = next(iterators[behavior])
                    batch_triplets[behavior] = (
                        batch_u.to(self.device),
                        batch_p.to(self.device),
                        batch_n.to(self.device),
                    )

                loss, loss_dict = loss_fn(
                    behavior_user_embeddings,
                    behavior_game_embeddings,
                    batch_triplets,
                    initial_user_emb,
                    initial_game_emb,
                )

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1
                for b in self.model.behavior_names:
                    behavior_loss_sums[b] += loss_dict[b].item()

            mean_total = total_loss / max(num_batches, 1)
            self.history["total_loss"].append(mean_total)
            self.history["epoch"].append(epoch)
            for b in self.model.behavior_names:
                self.history[b + "_loss"].append(
                    behavior_loss_sums[b] / max(num_batches, 1)
                )

            if print_every and epoch % print_every == 0:
                loss_str = " - ".join(
                    f"{b}: {self.history[b+'_loss'][-1]:.6f}"
                    for b in self.model.behavior_names
                )
                print(f"Epoch {epoch}/{epochs} - total: {mean_total:.6f} | {loss_str}")

            # Validation / best checkpoint
            current_metric = None
            if val_metric is not None:
                current_metric = val_metric(self.model)
            else:
                current_metric = -mean_total

            if checkpoint_manager is not None and save_best:
                is_better = checkpoint_manager.is_better(current_metric)

                if is_better:
                    checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        metric=current_metric,
                        filename=model_name,
                        is_best=True,
                    )
                    best_metric = current_metric
                    patience_counter = 0
                elif val_metric is not None:
                    patience_counter += 1
                    if (
                        early_stopping_patience is not None
                        and patience_counter >= early_stopping_patience
                    ):
                        if print_every:
                            print(
                                f"Early stopping at epoch {epoch} "
                                f"(no improvement for {patience_counter} epochs)"
                            )
                        break

        return self.history

    def evaluate_embeddings(self, norm_adj=None, behavior_norm_adjs=None):
        """Run a forward pass in eval mode and return embeddings.

        For single-behavior: pass norm_adj.
        For multi-behavior: pass behavior_norm_adjs.

        Returns:
            user_embeddings, game_embeddings (detached, on CPU)
        """
        self.model.eval()
        with torch.no_grad():
            if behavior_norm_adjs is not None:
                behavior_norm_adjs = {
                    b: self._move_to_device(adj) for b, adj in behavior_norm_adjs.items()
                }
                (
                    final_user,
                    final_game,
                    _,
                    _,
                    _,
                ) = self.model(behavior_norm_adjs)
            else:
                norm_adj = self._move_to_device(norm_adj)
                final_user, final_game, _ = self.model(norm_adj)

        return (
            final_user.detach().cpu(),
            final_game.detach().cpu(),
        )


# ---------------------------------------------------------------------------
# Legacy compatibility: the old trainer.py was a module-level script that
# ran training on import. We keep a lightweight backward-compatible entry
# so existing code that imported values from trainer.py keeps working.
# ---------------------------------------------------------------------------

def build_model_from_convertor(embedding_dim=4, num_layers=3):
    """Build a LightGCN model using the hardcoded convertor data (legacy).

    Deprecated: prefer constructing models from Person 1's graph pipeline.
    """
    from reccomendation_engine.convertor import num_users, num_items
    from reccomendation_engine.models.matrix_create import n_adj

    model = LightGCN(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
    )
    return model, n_adj
