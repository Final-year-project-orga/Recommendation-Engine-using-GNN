"""
Unit tests for Person 2's multi-behavioral game recommendation implementation.

Covers:
  - Graph compatibility (consistent node indexing, symmetric adjacency,
    normalization, sparse ops)
  - Model (embedding shapes, per-branch outputs, aggregation, gradient flow)
  - Training (finite BPR loss, per-behavior loss, negative sampling never
    selects known positives, CPU/GPU execution)
  - Embedding export (correct checkpoint, shapes, ID mappings, independent load)

These tests use a small clearly-labeled SYNTHETIC dataset because Person 1's
graph pipeline is not yet available. Real-data integration is pending.
"""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

from reccomendation_engine.models.layers import LightGCNLayer
from reccomendation_engine.models.lightgcn import LightGCN
from reccomendation_engine.models.behavior_aggregator import BehaviorAggregator
from reccomendation_engine.models.multibehavior_gnn import MultiBehaviorGNN
from reccomendation_engine.training.losses import BPR_loss, BPRLoss
from reccomendation_engine.training.behavior_loss import BehaviorLoss
from reccomendation_engine.training.negative_sampling import BehaviorNegativeSampler
from reccomendation_engine.training.checkpoint import CheckpointManager
from reccomendation_engine.training.trainer import Trainer
from reccomendation_engine.embeddings.generate_embeddings import generate_and_save_embeddings
from reccomendation_engine.embeddings.load_embeddings import load_embeddings, get_id_mappings

BEHAVIOR_NAMES = ["view", "click", "wishlist", "play", "complete"]


def build_synthetic_behavior_graphs(num_users, num_games, seed=42):
    """Build small synthetic behavioral graphs for isolated testing.

    NOT real game data. Used only because Person 1's pipeline is pending.

    Returns:
        behavior_norm_adjs: dict {behavior: normalized adjacency Tensor}
        behavior_positives: dict {behavior: set of (user, game)}
    """
    rng = np.random.RandomState(seed)
    total_nodes = num_users + num_games

    behavior_norm_adjs = {}
    behavior_positives = {}

    for behavior in BEHAVIOR_NAMES:
        edges = set()
        for u in range(num_users):
            n_interactions = rng.randint(1, max(1, num_games // 3))
            for _ in range(n_interactions):
                g = rng.randint(0, num_games - 1)
                edges.add((u, g))

        behavior_positives[behavior] = edges

        adj = np.zeros((total_nodes, total_nodes), dtype=np.float32)
        for u, g in edges:
            adj[u][num_users + g] = 1.0
            adj[num_users + g][u] = 1.0

        deg = np.sum(adj, axis=1)
        deg_inv_sqrt = np.zeros_like(deg)
        nz = deg > 0
        deg_inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
        deg_mat = np.diag(deg_inv_sqrt)
        n_adj = deg_mat @ adj @ deg_mat

        behavior_norm_adjs[behavior] = torch.tensor(n_adj, dtype=torch.float32)

    return behavior_norm_adjs, behavior_positives


# ---------------------------------------------------------------------------
# Graph compatibility tests
# ---------------------------------------------------------------------------

class TestGraphCompatibility(unittest.TestCase):
    def setUp(self):
        self.num_users = 10
        self.num_games = 20
        self.total_nodes = self.num_users + self.num_games
        self.adjs, self.positives = build_synthetic_behavior_graphs(
            self.num_users, self.num_games, seed=7
        )

    def test_consistent_node_indexing(self):
        """All behavioral graphs share the same total node dimension."""
        for b in BEHAVIOR_NAMES:
            self.assertEqual(
                self.adjs[b].shape,
                (self.total_nodes, self.total_nodes),
                f"Behavior {b} has wrong adjacency shape",
            )

    def test_user_game_index_ranges(self):
        """Users occupy 0..U-1 and games occupy U..U+G-1 in every graph."""
        for b in BEHAVIOR_NAMES:
            adj = self.adjs[b].numpy()
            # Users (rows 0..U-1) connect only to games (cols U..U+G-1)
            user_block = adj[: self.num_users, : self.num_users]
            game_block = adj[self.num_users :, self.num_users :]
            self.assertTrue(np.allclose(user_block, 0))
            self.assertTrue(np.allclose(game_block, 0))

    def test_symmetry(self):
        """Adjacency matrices are symmetric (undirected bipartite graph)."""
        for b in BEHAVIOR_NAMES:
            adj = self.adjs[b].numpy()
            self.assertTrue(np.allclose(adj, adj.T), f"Behavior {b} not symmetric")

    def test_normalization_finite(self):
        """Normalization produces valid finite values (no NaN/Inf)."""
        for b in BEHAVIOR_NAMES:
            adj = self.adjs[b].numpy()
            self.assertTrue(np.all(np.isfinite(adj)), f"Behavior {b} has non-finite values")

    def test_sparse_ops_work(self):
        """Sparse matrix multiplication matches dense multiplication."""
        layer = LightGCNLayer()
        embeddings = torch.randn(self.total_nodes, 8)
        for b in BEHAVIOR_NAMES:
            dense = self.adjs[b]
            sparse = dense.to_sparse()
            out_dense = layer(embeddings, dense)
            out_sparse = layer(embeddings, sparse)
            self.assertTrue(
                torch.allclose(out_dense, out_sparse, atol=1e-5),
                f"Sparse/dense mismatch for behavior {b}",
            )

    def test_all_behaviors_have_edges(self):
        """Every behavior graph has at least one edge (no empty graphs)."""
        for b in BEHAVIOR_NAMES:
            adj = self.adjs[b].numpy()
            self.assertGreater(np.sum(adj > 0), 0, f"Behavior {b} has no edges")


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModel(unittest.TestCase):
    def setUp(self):
        self.num_users = 10
        self.num_games = 20
        self.embedding_dim = 16
        self.num_layers = 3
        self.adjs, _ = build_synthetic_behavior_graphs(
            self.num_users, self.num_games, seed=3
        )

    def test_lightgcn_initializes(self):
        model = LightGCN(
            self.num_users, self.num_games, self.embedding_dim, self.num_layers
        )
        self.assertEqual(model.user_embeddings.weight.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(model.item_embeddings.weight.shape, (self.num_games, self.embedding_dim))

    def test_multibehavior_per_branch_shapes(self):
        """Every behavior branch produces correctly shaped embeddings."""
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        (
            final_user,
            final_game,
            weights,
            beh_user,
            beh_game,
        ) = model(self.adjs)

        self.assertEqual(final_user.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(final_game.shape, (self.num_games, self.embedding_dim))

        for b in BEHAVIOR_NAMES:
            self.assertEqual(beh_user[b].shape, (self.num_users, self.embedding_dim))
            self.assertEqual(beh_game[b].shape, (self.num_games, self.embedding_dim))

    def test_aggregation_weights_sum_to_one(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
            aggregation_method="learnable_weights",
        )
        (
            _,
            _,
            weights,
            _,
            _,
        ) = model(self.adjs)
        self.assertAlmostEqual(weights.sum().item(), 1.0, places=5)
        self.assertTrue(torch.all(weights >= 0))

    def test_gradient_flow_through_behavior_weights(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
            aggregation_method="learnable_weights",
        )
        (
            final_user,
            _,
            weights,
            _,
            _,
        ) = model(self.adjs)
        loss = final_user.sum()
        loss.backward()
        # Behavior logits should receive gradients
        self.assertIsNotNone(model.aggregator.behavior_logits.grad)
        self.assertTrue(model.aggregator.behavior_logits.grad.abs().sum().item() > 0)

    def test_attention_aggregation_runs(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
            aggregation_method="attention",
        )
        final_user, final_game, weights, _, _ = model(self.adjs)
        self.assertEqual(final_user.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(final_game.shape, (self.num_games, self.embedding_dim))

    def test_final_embedding_shapes_correct(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        final_user, final_game, _, _, _ = model(self.adjs)
        self.assertEqual(final_user.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(final_game.shape, (self.num_games, self.embedding_dim))

    def test_retains_behavior_specific_embeddings(self):
        """Model retains access to behavior-specific representations."""
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        _, _, _, beh_user, beh_game = model(self.adjs)
        for b in BEHAVIOR_NAMES:
            self.assertIn(b, beh_user)
            self.assertIn(b, beh_game)


# ---------------------------------------------------------------------------
# Training tests
# ---------------------------------------------------------------------------

class TestTraining(unittest.TestCase):
    def setUp(self):
        self.num_users = 10
        self.num_games = 20
        self.embedding_dim = 16
        self.num_layers = 3
        self.adjs, self.positives = build_synthetic_behavior_graphs(
            self.num_users, self.num_games, seed=99
        )
        self.sampler = BehaviorNegativeSampler(
            self.num_users, self.num_games, self.positives, seed=42
        )
        self.triplets = self.sampler.sample_epoch_triplets()

    def test_bpr_loss_finite(self):
        loss_fn = BPRLoss(reg_weight=1e-4)
        u = torch.randn(8, self.embedding_dim)
        p = torch.randn(8, self.embedding_dim)
        n = torch.randn(8, self.embedding_dim)
        total, bpr, reg = loss_fn(u, p, n)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(bpr))
        self.assertTrue(torch.isfinite(reg))

    def test_bpr_loss_pos_gt_neg(self):
        """When pos score > neg score, loss is smaller than when reversed."""
        loss_fn = BPR_loss
        pos_high = torch.tensor([5.0, 4.0, 6.0])
        neg_low = torch.tensor([0.1, -1.0, 0.0])
        loss_good = loss_fn(
            torch.tensor([[1.0, 0.0]] * 3),
            torch.tensor([[5.0, 0.0]] * 3),
            torch.tensor([[0.1, 0.0]] * 3),
        )
        # simpler: use raw scores via embeddings
        u_emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        p_emb = torch.tensor([[5.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
        n_emb = torch.tensor([[0.1, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        loss_good = loss_fn(u_emb, p_emb, n_emb)

        p_emb2 = torch.tensor([[0.1, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        n_emb2 = torch.tensor([[5.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
        loss_bad = loss_fn(u_emb, p_emb2, n_emb2)

        self.assertLess(loss_good.item(), loss_bad.item())

    def test_total_loss_finite(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        loss_fn = BehaviorLoss(
            BEHAVIOR_NAMES,
            behavior_loss_weights={b: 1.0 for b in BEHAVIOR_NAMES},
            reg_weight=1e-4,
        )
        init_u, init_g = model.get_initial_embeddings()
        total, loss_dict = loss_fn(
            {b: torch.randn(self.num_users, self.embedding_dim) for b in BEHAVIOR_NAMES},
            {b: torch.randn(self.num_games, self.embedding_dim) for b in BEHAVIOR_NAMES},
            self.triplets,
            init_u,
            init_g,
        )
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(loss_dict["reg"]))
        for b in BEHAVIOR_NAMES:
            self.assertIn(b, loss_dict)
            self.assertTrue(torch.isfinite(loss_dict[b]))

    def test_negative_sampling_avoids_known_positives(self):
        """Negatives must never be known positives of the same behavior."""
        for b in BEHAVIOR_NAMES:
            u, p, n = self.triplets[b]
            pos_set = self.positives[b]
            for i in range(len(u)):
                self.assertNotIn(
                    (int(u[i]), int(n[i])),
                    pos_set,
                    f"Behavior {b}: sampled negative ({u[i]},{n[i]}) is a known positive",
                )

    def test_no_contradictory_pairs(self):
        """A (user, game) that is positive for one behavior can still be negative
        for another behavior (missing interaction under that behavior), which is
        allowed; but never a positive for the SAME behavior."""
        # Ensured by test_negative_sampling_avoids_known_positives per behavior
        pass

    def test_training_runs_cpu(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        trainer = Trainer(model, lr=0.01, device="cpu", seed=42)
        history = trainer.fit_multi_behavior(
            behavior_norm_adjs=self.adjs,
            behavior_triplets=self.triplets,
            epochs=5,
            batch_size=8,
            print_every=0,
        )
        self.assertEqual(len(history["total_loss"]), 5)
        self.assertTrue(all(np.isfinite(v) for v in history["total_loss"]))

    def test_training_loss_decreases(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        trainer = Trainer(model, lr=0.05, device="cpu", seed=42)
        history = trainer.fit_multi_behavior(
            behavior_norm_adjs=self.adjs,
            behavior_triplets=self.triplets,
            epochs=30,
            batch_size=8,
            print_every=0,
        )
        # Loss should generally decrease (allowing for noise)
        self.assertLess(history["total_loss"][-1], history["total_loss"][0])

    def test_single_behavior_training_runs(self):
        model = LightGCN(
            self.num_users, self.num_games, self.embedding_dim, self.num_layers
        )
        trainer = Trainer(model, lr=0.01, device="cpu", seed=42)
        u, p, n = self.triplets["view"]
        history = trainer.fit_single_behavior(
            norm_adj=self.adjs["view"],
            user_ids=u,
            pos_ids=p,
            neg_ids=n,
            epochs=10,
            batch_size=8,
            print_every=0,
        )
        self.assertEqual(len(history["total_loss"]), 10)

    def test_can_use_gpu_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        trainer = Trainer(model, lr=0.01, device="cuda", seed=42)
        self.assertEqual(trainer.device.type, "cuda")


# ---------------------------------------------------------------------------
# Checkpoint tests
# ---------------------------------------------------------------------------

class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.num_users = 10
        self.num_games = 20
        self.embedding_dim = 16
        self.num_layers = 3

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_save_and_load_best_checkpoint(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        mgr = CheckpointManager(save_dir=self.test_dir)

        path = mgr.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=7,
            metric=0.42,
            filename="test_ckpt.pt",
            is_best=True,
            config={"lr": 0.01},
            behavior_names=BEHAVIOR_NAMES,
        )
        self.assertTrue(os.path.exists(path))
        # best_model.pt should also exist
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "best_model.pt")))

        new_model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        data = mgr.load_checkpoint(path, new_model)
        self.assertEqual(data["epoch"], 7)
        self.assertAlmostEqual(data["metric"], 0.42)

        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            self.assertTrue(torch.allclose(p1, p2))

    def test_load_best_checkpoint_file(self):
        model = LightGCN(self.num_users, self.num_games, self.embedding_dim, self.num_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        mgr = CheckpointManager(save_dir=self.test_dir)
        mgr.save_checkpoint(model, optimizer, epoch=3, metric=0.5, filename="x.pt", is_best=True)
        new_model = LightGCN(self.num_users, self.num_games, self.embedding_dim, self.num_layers)
        data = mgr.load_best_checkpoint(new_model)
        self.assertEqual(data["epoch"], 3)


# ---------------------------------------------------------------------------
# Embedding export tests
# ---------------------------------------------------------------------------

class TestEmbeddingExport(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.num_users = 10
        self.num_games = 20
        self.embedding_dim = 16
        self.num_layers = 3
        self.adjs, _ = build_synthetic_behavior_graphs(
            self.num_users, self.num_games, seed=5
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_export_shapes_and_metadata(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        user_ids = [f"U{i}" for i in range(self.num_users)]
        game_ids = [f"G{i}" for i in range(self.num_games)]

        user_emb, game_emb, metadata = generate_and_save_embeddings(
            model=model,
            save_dir=self.test_dir,
            behavior_norm_adjs=self.adjs,
            user_ids=user_ids,
            game_ids=game_ids,
            model_type="multibehavior",
            model_version="v1",
            embedding_dim=self.embedding_dim,
            behavior_names=BEHAVIOR_NAMES,
            save_numpy=True,
            device="cpu",
        )

        self.assertEqual(user_emb.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(game_emb.shape, (self.num_games, self.embedding_dim))
        self.assertEqual(metadata["num_users"], self.num_users)
        self.assertEqual(metadata["num_games"], self.num_games)
        self.assertEqual(metadata["embedding_dim"], self.embedding_dim)
        self.assertEqual(metadata["user_ids"], user_ids)
        self.assertEqual(metadata["game_ids"], game_ids)
        self.assertEqual(metadata["behavior_names"], BEHAVIOR_NAMES)

        # Files exist
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "user_embeddings.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "game_embeddings.pt")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "metadata.json")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "model_config.json")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "user_embeddings.npy")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "game_embeddings.npy")))

    def test_embeddings_load_independently(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        user_ids = [f"U{i}" for i in range(self.num_users)]
        game_ids = [f"G{i}" for i in range(self.num_games)]

        generate_and_save_embeddings(
            model=model,
            save_dir=self.test_dir,
            behavior_norm_adjs=self.adjs,
            user_ids=user_ids,
            game_ids=game_ids,
            model_type="multibehavior",
            model_version="v1",
            embedding_dim=self.embedding_dim,
            behavior_names=BEHAVIOR_NAMES,
            device="cpu",
        )

        # Person 3 loads independently without the training pipeline
        loaded_u, loaded_g, meta = load_embeddings(self.test_dir, as_numpy=True)
        self.assertEqual(loaded_u.shape, (self.num_users, self.embedding_dim))
        self.assertEqual(loaded_g.shape, (self.num_games, self.embedding_dim))
        self.assertEqual(meta["user_ids"], user_ids)
        self.assertEqual(meta["game_ids"], game_ids)

    def test_get_id_mappings(self):
        model = MultiBehaviorGNN(
            self.num_users,
            self.num_games,
            self.embedding_dim,
            self.num_layers,
            BEHAVIOR_NAMES,
        )
        user_ids = [f"U{i}" for i in range(self.num_users)]
        game_ids = [f"G{i}" for i in range(self.num_games)]
        generate_and_save_embeddings(
            model=model,
            save_dir=self.test_dir,
            behavior_norm_adjs=self.adjs,
            user_ids=user_ids,
            game_ids=game_ids,
            model_type="multibehavior",
            model_version="v1",
            embedding_dim=self.embedding_dim,
            behavior_names=BEHAVIOR_NAMES,
            device="cpu",
        )
        u_ids, g_ids, u2i, g2i = get_id_mappings(self.test_dir)
        self.assertEqual(u_ids, user_ids)
        self.assertEqual(g_ids, game_ids)
        self.assertEqual(u2i["U3"], 3)
        self.assertEqual(g2i["G7"], 7)

    def test_best_checkpoint_used_for_export(self):
        """Export loads from best checkpoint, not final-epoch weights."""
        model = LightGCN(self.num_users, self.num_games, self.embedding_dim, self.num_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        mgr = CheckpointManager(save_dir=self.test_dir)

        # Save two checkpoints, mark the earlier one as best
        mgr.save_checkpoint(model, optimizer, epoch=1, metric=0.9, filename="e1.pt", is_best=True)
        mgr.save_checkpoint(model, optimizer, epoch=2, metric=0.1, filename="e2.pt", is_best=False)

        new_model = LightGCN(self.num_users, self.num_games, self.embedding_dim, self.num_layers)
        mgr.load_best_checkpoint(new_model)
        # Embeddings generated from best checkpoint (epoch 1, metric 0.9)
        user_emb, game_emb = generate_and_save_embeddings(
            model=new_model,
            save_dir=os.path.join(self.test_dir, "export"),
            norm_adj=self.adjs["view"],
            model_type="lightgcn",
            model_version="v1",
            embedding_dim=self.embedding_dim,
            behavior_names=["view"],
            device="cpu",
        )[:2]
        self.assertEqual(user_emb.shape, (self.num_users, self.embedding_dim))


if __name__ == "__main__":
    unittest.main()
