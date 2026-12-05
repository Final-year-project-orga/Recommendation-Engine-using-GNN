import os
import shutil
import torch

from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.models.lightgcn import LightGCN


class CheckpointManager:
    """Handles saving and loading of model checkpoints.

    A checkpoint contains everything needed to resume training or to
    regenerate embeddings:

        - model state_dict
        - optimizer state_dict (for resuming)
        - current epoch
        - best validation metric
        - model configuration
        - behavior names
        - ID mapping / version information

    By default only the best checkpoint is retained, avoiding unnecessary
    duplicate files.
    """

    def __init__(self, save_dir="models/checkpoints", save_best_only=True):
        self.save_dir = save_dir
        self.save_best_only = save_best_only
        os.makedirs(self.save_dir, exist_ok=True)

        self.best_metric = None
        self.best_path = None

    def _checkpoint_path(self, filename):
        return os.path.join(self.save_dir, filename)

    def save_checkpoint(
        self,
        model,
        optimizer=None,
        epoch=0,
        metric=None,
        config=None,
        behavior_names=None,
        id_mapping=None,
        filename="checkpoint.pt",
        is_best=False,
    ):
        """Save a checkpoint to disk.

        Args:
            model: nn.Module (LightGCN or MultiBehaviorGNN)
            optimizer: optional optimizer (saved for resuming)
            epoch: int - current epoch
            metric: float - current validation metric (higher is better)
            config: dict - model/training configuration
            behavior_names: list of behavior names
            id_mapping: dict - user/game ID mappings (Person 1 contract)
            filename: str - name of the checkpoint file
            is_best: bool - whether this is the best checkpoint so far

        Returns:
            path to the saved checkpoint file
        """
        path = self._checkpoint_path(filename)

        # Determine model type and config
        if isinstance(model, MultiBehaviorGNN):
            model_type = "multibehavior_gnn"
            model_config = {
                "num_users": model.num_users,
                "num_games": model.num_games,
                "embedding_dim": model.embedding_dim,
                "num_layers": model.num_layers,
                "behavior_names": model.behavior_names,
                "aggregation_method": model.aggregator.method,
            }
        elif isinstance(model, LightGCN):
            model_type = "lightgcn"
            model_config = {
                "num_users": model.num_users,
                "num_items": model.num_items,
                "embedding_dim": model.embedding_dim,
                "num_layers": model.num_layers,
            }
        else:
            model_type = model.__class__.__name__
            model_config = {}

        checkpoint = {
            "model_type": model_type,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
            if optimizer is not None
            else None,
            "epoch": epoch,
            "metric": metric,
            "config": config or {},
            "model_config": model_config,
            "behavior_names": behavior_names or [],
            "id_mapping": id_mapping or {},
        }

        torch.save(checkpoint, path)

        # Track the best checkpoint
        if is_best:
            self.best_metric = metric
            self.best_path = path
            if self.save_best_only:
                # Copy best to a stable filename
                best_path = self._checkpoint_path("best_model.pt")
                if os.path.abspath(path) != os.path.abspath(best_path):
                    shutil.copyfile(path, best_path)
                self.best_path = best_path

        return path

    def load_checkpoint(self, path, model, optimizer=None, map_location="cpu"):
        """Load a checkpoint into a model.

        Args:
            path: path to the checkpoint file
            model: nn.Module to load state into (must match architecture)
            optimizer: optional optimizer to load state into
            map_location: device to load tensors to

        Returns:
            dict with the checkpoint metadata (epoch, metric, config, etc.)
        """
        checkpoint = torch.load(path, map_location=map_location)

        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return {
            "epoch": checkpoint.get("epoch", 0),
            "metric": checkpoint.get("metric"),
            "config": checkpoint.get("config", {}),
            "model_config": checkpoint.get("model_config", {}),
            "behavior_names": checkpoint.get("behavior_names", []),
            "id_mapping": checkpoint.get("id_mapping", {}),
            "model_type": checkpoint.get("model_type"),
        }

    def load_best_checkpoint(self, model, optimizer=None, map_location="cpu"):
        """Load the best checkpoint (best_model.pt).

        Returns:
            dict with checkpoint metadata
        """
        best_path = self._checkpoint_path("best_model.pt")
        if not os.path.exists(best_path):
            raise FileNotFoundError(
                f"Best checkpoint not found at {best_path}. "
                f"Has training been run yet?"
            )
        return self.load_checkpoint(best_path, model, optimizer, map_location)

    def is_better(self, metric):
        """Return True if the given metric is better than the current best."""
        if self.best_metric is None:
            return True
        return metric > self.best_metric
