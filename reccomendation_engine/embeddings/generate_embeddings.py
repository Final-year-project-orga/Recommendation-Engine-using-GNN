"""Embedding generation and export for Person 3.

This module takes a trained model (loaded from the best checkpoint), runs a
single forward pass over the graph(s), and exports the final user and game
embeddings to disk in a format Person 3 can consume without importing the
training pipeline.

Expected output files (in reccomendation_engine/embeddings/exported/):
    - user_embeddings.pt   : Tensor of shape (num_users, embedding_dim)
    - game_embeddings.pt   : Tensor of shape (num_games, embedding_dim)
    - metadata.json        : ID mappings, model version, dim, behavior names, etc.
    - model_config.json    : model configuration used for training

The export process MUST use the best trained checkpoint, not arbitrary
final-epoch weights.

Person 3 integration:
    from reccomendation_engine.embeddings import load_embeddings
    user_emb, game_emb, metadata = load_embeddings(
        "reccomendation_engine/embeddings/exported", as_numpy=True
    )
"""

import json
import os

import numpy as np
import torch

from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.models.lightgcn import LightGCN
from reccomendation_engine.training.checkpoint import CheckpointManager


def generate_embeddings(
    model,
    norm_adj=None,
    behavior_norm_adjs=None,
    device="cpu",
):
    """Run a forward pass in eval mode to obtain final embeddings.

    Exactly one of ``norm_adj`` (single-behavior) or
    ``behavior_norm_adjs`` (multi-behavior) must be provided.

    Args:
        model: trained nn.Module (LightGCN or MultiBehaviorGNN)
        norm_adj: normalized adjacency for single-behavior LightGCN
        behavior_norm_adjs: dict {behavior: normalized adjacency} for
            MultiBehaviorGNN
        device: device to run the forward pass on

    Returns:
        user_embeddings: Tensor (num_users, embedding_dim) on CPU
        game_embeddings: Tensor (num_games, embedding_dim) on CPU
    """
    model.eval()
    model.to(device)
    with torch.no_grad():
        if behavior_norm_adjs is not None:
            behavior_norm_adjs = {
                b: adj.to(device) for b, adj in behavior_norm_adjs.items()
            }
            (user_emb, game_emb, _, _, _) = model(behavior_norm_adjs)
        elif norm_adj is not None:
            norm_adj = norm_adj.to(device)
            user_emb, game_emb, _ = model(norm_adj)
        else:
            raise ValueError(
                "Provide either norm_adj (single-behavior) or "
                "behavior_norm_adjs (multi-behavior)."
            )

    return user_emb.detach().cpu(), game_emb.detach().cpu()


def generate_and_save_embeddings(
    model,
    save_dir,
    norm_adj=None,
    behavior_norm_adjs=None,
    user_ids=None,
    game_ids=None,
    model_type="lightgcn",
    model_version="v1",
    embedding_dim=None,
    behavior_names=None,
    checkpoint_path=None,
    metadata_extra=None,
    save_numpy=False,
    device="cpu",
):
    """Generate embeddings from a trained model and save them to disk.

    This is the main export entrypoint. It loads the best checkpoint (if
    ``checkpoint_path`` is given), runs a forward pass, and writes the
    embeddings + metadata to ``save_dir`` (default
    ``reccomendation_engine/embeddings/exported``).

    Args:
        model: trained nn.Module (weights should already be loaded)
        save_dir: directory to write exported files
        norm_adj: normalized adjacency for single-behavior model
        behavior_norm_adjs: dict {behavior: adjacency} for multi-behavior
        user_ids: list of original user ID strings (length num_users)
        game_ids: list of original game ID strings (length num_games)
        model_type: "lightgcn" or "multibehavior"
        model_version: version string for the exported model bundle
        embedding_dim: embedding dimension (inferred from model if None)
        behavior_names: list of behavior names
        checkpoint_path: path to the best checkpoint (recorded in metadata)
        metadata_extra: extra metadata fields to include
        save_numpy: also save .npy copies (for compatibility)
        device: device to run the forward pass on

    Returns:
        user_embeddings: Tensor (num_users, embedding_dim)
        game_embeddings: Tensor (num_games, embedding_dim)
        metadata: dict written to metadata.json
    """
    os.makedirs(save_dir, exist_ok=True)

    # Determine embedding dim
    if embedding_dim is None:
        if hasattr(model, "embedding_dim"):
            embedding_dim = model.embedding_dim
        else:
            embedding_dim = model.user_embeddings.weight.shape[1]

    num_users = model.user_embeddings.weight.shape[0]
    if isinstance(model, MultiBehaviorGNN):
        num_games = model.game_embeddings.weight.shape[0]
    else:
        num_games = model.item_embeddings.weight.shape[0]

    # Default ID mappings (placeholders replaced by Person 1's real IDs)
    if user_ids is None:
        user_ids = [f"U{i}" for i in range(num_users)]
    if game_ids is None:
        game_ids = [f"G{i}" for i in range(num_games)]

    if behavior_names is None:
        behavior_names = (
            model.behavior_names if isinstance(model, MultiBehaviorGNN)
            else ["view"]
        )

    # Generate embeddings
    user_emb, game_emb = generate_embeddings(
        model=model,
        norm_adj=norm_adj,
        behavior_norm_adjs=behavior_norm_adjs,
        device=device,
    )

    # Save embeddings
    torch.save(user_emb, os.path.join(save_dir, "user_embeddings.pt"))
    torch.save(game_emb, os.path.join(save_dir, "game_embeddings.pt"))

    if save_numpy:
        np_user = user_emb.numpy()
        np_game = game_emb.numpy()
        np.save(os.path.join(save_dir, "user_embeddings.npy"), np_user)
        np.save(os.path.join(save_dir, "game_embeddings.npy"), np_game)

    # Metadata for Person 3
    metadata = {
        "model_type": model_type,
        "model_version": model_version,
        "embedding_dim": embedding_dim,
        "num_users": num_users,
        "num_games": num_games,
        "user_ids": list(user_ids),
        "game_ids": list(game_ids),
        "behavior_names": list(behavior_names),
        "checkpoint": checkpoint_path,
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    with open(os.path.join(save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Also save model_config.json if config can be inferred or default
    model_config = {
        "embedding_dim": embedding_dim,
        "num_layers": getattr(model, "num_layers", 3),
        "behavior_names": list(behavior_names),
    }
    if isinstance(model, MultiBehaviorGNN):
        model_config["aggregation_method"] = model.aggregator.method
    save_model_config(save_dir, model_config)

    return user_emb, game_emb, metadata


def save_model_config(save_dir, model_config):
    """Save the model configuration used for training.

    Args:
        save_dir: directory to write model_config.json
        model_config: dict of model configuration
    """
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "model_config.json"), "w") as f:
        json.dump(model_config, f, indent=2)


def load_model_from_checkpoint(
    checkpoint_path,
    model_type,
    num_users,
    num_games,
    model_config,
    behavior_names=None,
    device="cpu",
):
    """Load a model from the best checkpoint and return it ready for export.

    Args:
        checkpoint_path: path to the checkpoint file
        model_type: "lightgcn" or "multibehavior"
        num_users: number of users
        num_games: number of games
        model_config: dict with model hyperparameters
        behavior_names: list of behavior names (multi-behavior only)
        device: device to load the model to

    Returns:
        model: nn.Module with weights loaded from checkpoint
    """
    if model_type == "multibehavior":
        model = MultiBehaviorGNN(
            num_users=num_users,
            num_games=num_games,
            embedding_dim=model_config["embedding_dim"],
            num_layers=model_config["num_layers"],
            behavior_names=behavior_names or ["view"],
            aggregation_method=model_config.get(
                "aggregation_method", "learnable_weights"
            ),
        )
    else:
        model = LightGCN(
            num_users=num_users,
            num_items=num_games,
            embedding_dim=model_config["embedding_dim"],
            num_layers=model_config["num_layers"],
        )

    ckpt_mgr = CheckpointManager()
    ckpt_mgr.load_checkpoint(checkpoint_path, model, map_location=device)
    model.to(device)
    return model
