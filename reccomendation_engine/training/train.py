"""Training entrypoint for the multi-behavioral game recommendation model.

Reads configuration from YAML files, builds the model (standard LightGCN
baseline or MultiBehaviorGNN), trains it, saves the best checkpoint, and
optionally generates embeddings.

Usage:
    python -m reccomendation_engine.training.train \
        --model multibehavior \
        --config model_config.yaml \
        --training-config training_config.yaml

Configuration files live in reccomendation_engine/config/.

Person 1 integration: this script expects behavioral graph data to be
injected (currently a synthetic adapter is provided for isolated testing
when Person 1's pipeline is not yet available).
"""

import argparse
import os
import sys
import random
import numpy as np
import torch

# Allow running both as a module and as a standalone script
try:
    import yaml
except ImportError:
    yaml = None

from reccomendation_engine.models.lightgcn import LightGCN
from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.training.trainer import Trainer
from reccomendation_engine.training.checkpoint import CheckpointManager
from reccomendation_engine.training.negative_sampling import BehaviorNegativeSampler
from reccomendation_engine.embeddings.generate_embeddings import generate_and_save_embeddings


BEHAVIOR_NAMES = ["view", "click", "wishlist", "play", "complete"]


def load_yaml(path):
    if yaml is not None:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    # Fallback default configs if PyYAML is not installed
    if "model_config" in path:
        return {
            "model": {
                "embedding_dim": 32,
                "num_layers": 3,
                "behavior_names": BEHAVIOR_NAMES,
                "aggregation_method": "learnable_weights",
            }
        }
    else:
        return {
            "training": {
                "epochs": 50,
                "learning_rate": 0.005,
                "batch_size": 256,
                "regularization_weight": 1e-4,
                "behavior_loss_weights": {b: 1.0 for b in BEHAVIOR_NAMES},
                "early_stopping_patience": 10,
                "random_seed": 42,
                "num_users": 20,
                "num_games": 50,
            },
            "export": {"embedding_dir": "reccomendation_engine/embeddings/exported"},
            "checkpoint": {"save_dir": "models/checkpoints", "best_filename": "best_model.pt"},
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_synthetic_graph(num_users, num_games, behavior_names, seed=42):
    """Temporary synthetic graph adapter for isolated testing.

    This is ONLY used when Person 1's graph pipeline is not yet available.
    It generates random bipartite interactions per behavior so the training
    pipeline can be executed and validated end-to-end. It does NOT represent
    real game data and must be replaced with Person 1's output.

    Returns:
        behavior_norm_adjs: dict {behavior: normalized adjacency Tensor}
        behavior_positives: dict {behavior: set of (user, game)}
    """
    rng = random.Random(seed)
    total_nodes = num_users + num_games

    behavior_norm_adjs = {}
    behavior_positives = {}

    for behavior in behavior_names:
        edges = set()
        # Each user interacts with a small random subset of games per behavior
        for u in range(num_users):
            n_interactions = rng.randint(1, max(1, num_games // 4))
            for _ in range(n_interactions):
                g = rng.randint(0, num_games - 1)
                edges.add((u, g))

        behavior_positives[behavior] = edges

        # Build adjacency (users 0..U-1, games U..U+G-1 globally)
        adj = np.zeros((total_nodes, total_nodes), dtype=np.float32)
        for u, g in edges:
            gi = u  # user global index
            gj = num_users + g  # game global index
            adj[gi][gj] = 1.0
            adj[gj][gi] = 1.0

        # Symmetric normalization D^-1/2 A D^-1/2
        deg = np.sum(adj, axis=1)
        deg_inv_sqrt = np.zeros_like(deg)
        nonzero = deg > 0
        deg_inv_sqrt[nonzero] = 1.0 / np.sqrt(deg[nonzero])
        deg_mat = np.diag(deg_inv_sqrt)
        n_adj = deg_mat @ adj @ deg_mat

        behavior_norm_adjs[behavior] = torch.tensor(n_adj, dtype=torch.float32)

    return behavior_norm_adjs, behavior_positives


def build_model(model_type, num_users, num_games, model_cfg):
    if model_type == "lightgcn":
        model = LightGCN(
            num_users=num_users,
            num_items=num_games,
            embedding_dim=model_cfg["embedding_dim"],
            num_layers=model_cfg["num_layers"],
        )
    elif model_type == "multibehavior":
        model = MultiBehaviorGNN(
            num_users=num_users,
            num_games=num_games,
            embedding_dim=model_cfg["embedding_dim"],
            num_layers=model_cfg["num_layers"],
            behavior_names=model_cfg["behavior_names"],
            aggregation_method=model_cfg.get("aggregation_method", "learnable_weights"),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-behavioral game recommendation model"
    )
    parser.add_argument(
        "--model",
        choices=["lightgcn", "multibehavior"],
        default="multibehavior",
        help="Model architecture to train",
    )
    parser.add_argument(
        "--config",
        default="reccomendation_engine/config/model_config.yaml",
        help="Path to model_config.yaml",
    )
    parser.add_argument(
        "--training-config",
        default="reccomendation_engine/config/training_config.yaml",
        help="Path to training_config.yaml",
    )
    parser.add_argument(
        "--use-synthetic-graph",
        action="store_true",
        help="Use a synthetic graph adapter (for isolated testing only)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs from config",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device: cpu, cuda, or auto",
    )
    args = parser.parse_args()

    # Load configs
    model_cfg = load_yaml(args.config)["model"]
    train_cfg = load_yaml(args.training_config)

    train_cfg_data = train_cfg["training"]
    export_cfg = train_cfg.get("export", {})
    ckpt_cfg = train_cfg.get("checkpoint", {})

    # Device selection
    device = args.device
    if device is None:
        device = train_cfg.get("device", {}).get("auto_select", True)
        device = "cuda" if (device and torch.cuda.is_available()) else "cpu"

    # Reproducibility
    seed = train_cfg_data.get("random_seed", 42)
    set_seed(seed)

    num_epochs = args.epochs if args.epochs is not None else train_cfg_data["epochs"]
    lr = train_cfg_data["learning_rate"]
    batch_size = train_cfg_data["batch_size"]
    reg_weight = train_cfg_data["regularization_weight"]
    patience = train_cfg_data.get("early_stopping_patience", 10)

    # Graph data
    num_users = train_cfg_data.get("num_users")
    num_games = train_cfg_data.get("num_games")

    if args.use_synthetic_graph or (num_users is None or num_games is None):
        # Temporary adapter: Person 1's pipeline not yet available.
        print("[WARNING] Using synthetic graph adapter. "
              "Replace with Person 1's real graph pipeline before production.")
        # Default small synthetic size
        num_users = num_users or 20
        num_games = num_games or 50
        behavior_norm_adjs, behavior_positives = build_synthetic_graph(
            num_users, num_games, BEHAVIOR_NAMES, seed=seed
        )
    else:
        # Person 1 integration point: load real graphs here.
        raise NotImplementedError(
            "Person 1's graph pipeline is not yet wired. "
            "Use --use-synthetic-graph for isolated testing, or implement "
            "graph loading from Person 1's output."
        )

    total_nodes = num_users + num_games

    # Build model
    model = build_model(args.model, num_users, num_games, model_cfg)
    print(f"Model: {args.model}")
    print(f"Users: {num_users}, Games: {num_games}, Total nodes: {total_nodes}")
    print(f"Embedding dim: {model_cfg['embedding_dim']}, Layers: {model_cfg['num_layers']}")
    if args.model == "multibehavior":
        print(f"Behaviors: {model_cfg['behavior_names']}")
        print(f"Aggregation: {model_cfg.get('aggregation_method', 'learnable_weights')}")

    # Negative sampling
    sampler = BehaviorNegativeSampler(
        num_users=num_users,
        num_games=num_games,
        behavior_positives=behavior_positives,
        seed=seed,
        share_negatives=False,
    )
    behavior_triplets = sampler.sample_epoch_triplets()

    # Trainer
    trainer = Trainer(
        model=model,
        lr=lr,
        reg_weight=reg_weight,
        device=device,
        seed=seed,
    )

    # Checkpoint manager
    ckpt_dir = ckpt_cfg.get("save_dir", "models/checkpoints")
    ckpt_mgr = CheckpointManager(save_dir=ckpt_dir, save_best_only=True)
    best_filename = ckpt_cfg.get("best_filename", "best_model.pt")

    # Train
    if args.model == "multibehavior":
        history = trainer.fit_multi_behavior(
            behavior_norm_adjs=behavior_norm_adjs,
            behavior_triplets=behavior_triplets,
            epochs=num_epochs,
            batch_size=batch_size,
            behavior_loss_weights=train_cfg_data.get("behavior_loss_weights"),
            print_every=max(1, num_epochs // 10),
            checkpoint_manager=ckpt_mgr,
            model_name=best_filename,
            save_best=True,
            early_stopping_patience=patience,
        )
    else:
        # For single-behavior baseline, merge all behavior graphs into one
        # (or use only the "view" graph) - here we use the view graph as the
        # standard LightGCN baseline graph.
        view_adj = behavior_norm_adjs["view"]
        u, p, n = behavior_triplets["view"]
        history = trainer.fit_single_behavior(
            norm_adj=view_adj,
            user_ids=u,
            pos_ids=p,
            neg_ids=n,
            epochs=num_epochs,
            batch_size=batch_size,
            print_every=max(1, num_epochs // 10),
            checkpoint_manager=ckpt_mgr,
            model_name=best_filename,
            save_best=True,
            early_stopping_patience=patience,
        )

    print(f"\nTraining complete. Best checkpoint saved to {ckpt_dir}/{best_filename}")

    # Generate embeddings from the best checkpoint
    export_dir = export_cfg.get("embedding_dir", "reccomendation_engine/embeddings/exported")
    os.makedirs(export_dir, exist_ok=True)

    # Load best checkpoint into a fresh model for export
    if args.model == "multibehavior":
        export_model = MultiBehaviorGNN(
            num_users=num_users,
            num_games=num_games,
            embedding_dim=model_cfg["embedding_dim"],
            num_layers=model_cfg["num_layers"],
            behavior_names=model_cfg["behavior_names"],
            aggregation_method=model_cfg.get("aggregation_method", "learnable_weights"),
        )
    else:
        export_model = LightGCN(
            num_users=num_users,
            num_items=num_games,
            embedding_dim=model_cfg["embedding_dim"],
            num_layers=model_cfg["num_layers"],
        )

    ckpt_mgr.load_best_checkpoint(export_model, map_location="cpu")
    export_model.to("cpu")

    if args.model == "multibehavior":
        cpu_adjs = {b: adj.cpu() for b, adj in behavior_norm_adjs.items()}
        user_emb, game_emb = trainer.evaluate_embeddings(
            behavior_norm_adjs=cpu_adjs
        )
    else:
        user_emb, game_emb = trainer.evaluate_embeddings(norm_adj=view_adj.cpu())

    # ID mappings (Person 1 contract) - placeholder until Person 1 supplies real IDs
    user_ids = [f"U{i}" for i in range(num_users)]
    game_ids = [f"G{i}" for i in range(num_games)]

    metadata = {
        "model_type": args.model,
        "model_version": "v1",
        "embedding_dim": model_cfg["embedding_dim"],
        "num_users": num_users,
        "num_games": num_games,
        "behavior_names": BEHAVIOR_NAMES if args.model == "multibehavior" else ["view"],
        "user_ids": user_ids,
        "game_ids": game_ids,
        "checkpoint": best_filename,
        "training_config": train_cfg_data,
        "model_config": model_cfg,
    }

    import json
    with open(os.path.join(export_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(export_dir, "model_config.json"), "w") as f:
        json.dump(model_cfg, f, indent=2)

    torch.save(user_emb, os.path.join(export_dir, "user_embeddings.pt"))
    torch.save(game_emb, os.path.join(export_dir, "game_embeddings.pt"))

    print(f"Embeddings exported to {export_dir}/")
    print(f"  user_embeddings.pt: {tuple(user_emb.shape)}")
    print(f"  game_embeddings.pt: {tuple(game_emb.shape)}")
    print(f"  metadata.json, model_config.json written")


if __name__ == "__main__":
    main()
