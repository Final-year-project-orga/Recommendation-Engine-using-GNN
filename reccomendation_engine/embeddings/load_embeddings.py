"""Loading interface for exported embeddings (Person 3 consumer).

Person 3 can consume the model outputs without understanding the internal
GNN implementation or importing the training pipeline:

    from reccomendation_engine.embeddings import load_embeddings

    user_embeddings, game_embeddings, metadata = load_embeddings(
        "reccomendation_engine/embeddings/exported", as_numpy=True
    )

Expected files in the embedding directory:
    - user_embeddings.pt : Tensor (num_users, embedding_dim)
    - game_embeddings.pt : Tensor (num_games, embedding_dim)
    - metadata.json      : ID mappings, model version, dim, behavior names, etc.
    - model_config.json  : model configuration used for training

Row ordering matches Person 1's user/game mappings (preserved in metadata).
"""

import json
import os

import numpy as np
import torch


def load_embeddings(embedding_dir, as_numpy=False, map_location="cpu"):
    """Load exported user and game embeddings plus metadata.

    Args:
        embedding_dir: directory containing the exported files
        as_numpy: if True, return embeddings as numpy arrays; otherwise
            return torch tensors.
        map_location: device to map the loaded tensors to.

    Returns:
        user_embeddings: np.ndarray or Tensor of shape (num_users, embedding_dim)
        game_embeddings: np.ndarray or Tensor of shape (num_games, embedding_dim)
        metadata: dict from metadata.json (user_ids, game_ids, embedding_dim,
            behavior_names, model_version, checkpoint, etc.)

    Raises:
        FileNotFoundError: if the embedding files are missing.
    """
    user_path = os.path.join(embedding_dir, "user_embeddings.pt")
    game_path = os.path.join(embedding_dir, "game_embeddings.pt")
    metadata_path = os.path.join(embedding_dir, "metadata.json")

    if not os.path.exists(user_path):
        raise FileNotFoundError(
            f"User embeddings not found at {user_path}. "
            f"Has generate_embeddings.py been run yet?"
        )
    if not os.path.exists(game_path):
        raise FileNotFoundError(
            f"Game embeddings not found at {game_path}. "
            f"Has generate_embeddings.py been run yet?"
        )
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Metadata not found at {metadata_path}."
        )

    user_embeddings = torch.load(user_path, map_location=map_location)
    game_embeddings = torch.load(game_path, map_location=map_location)

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    if as_numpy:
        user_embeddings = user_embeddings.numpy()
        game_embeddings = game_embeddings.numpy()

    return user_embeddings, game_embeddings, metadata


def load_metadata(embedding_dir):
    """Load only the metadata.json file.

    Useful for inspecting ID mappings, embedding dimension, behavior names,
    etc. without loading the full embedding matrices.
    """
    metadata_path = os.path.join(embedding_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found at {metadata_path}.")
    with open(metadata_path, "r") as f:
        return json.load(f)


def get_id_mappings(embedding_dir):
    """Return (user_ids, game_ids, user_id_to_idx, game_id_to_idx).

    Convenience helper for Person 3 to map between original IDs and row
    indices in the embedding matrices.
    """
    metadata = load_metadata(embedding_dir)
    user_ids = metadata.get("user_ids", [])
    game_ids = metadata.get("game_ids", [])
    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    game_id_to_idx = {gid: i for i, gid in enumerate(game_ids)}
    return user_ids, game_ids, user_id_to_idx, game_id_to_idx
