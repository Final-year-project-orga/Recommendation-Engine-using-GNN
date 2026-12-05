---
name: person-2-audit
description: Repository audit findings for Person 2 (GNN/ML Engineer) multi-behavioral game recommendation upgrade
metadata:
  type: project
---

## Existing codebase state (as of audit)

### What exists and works
- `reccomendation_engine/convertor.py`: hardcoded e-commerce demo data (num_users=6, num_items=10, interactions list of (user_idx, item_idx)). Global node indexing: users 0..U-1, items U..U+G-1. Bipartite.
- `reccomendation_engine/models/matrix_create.py`: builds adjacency, degree, symmetric-normalized adjacency `n_adj = D^-1/2 A D^-1/2`. All **dense numpy**, computed as module-level global `n_adj`. No sparse support.
- `reccomendation_engine/models/layers.py`: `LightGCNLayer` — pure `torch.matmul(n_adj, embeddings)`, no trainable params, converts n_adj to tensor each forward.
- `reccomendation_engine/models/lightgcn.py`: `LightGCN` module — user/item embeddings, K propagation layers over the single global `n_adj`, averages layer 0..K. Imports `n_adj` globally (not passed in). Returns user/item embeddings.
- `reccomendation_engine/training/losses.py`: `BPR_loss(user, pos, neg)` function — standard BPR, no regularization term.
- `reccomendation_engine/training/negative_sampling.py`: `generate_negative_samples()` — samples one negative per positive interaction, avoids known positives for that user.
- `reccomendation_engine/training/trainer.py`: hardcoded training **script** (300 epochs, lr=0.01, emb_dim=4, layers=3, batch=10), saves embeddings to `reccomendation_engine/exported_embedding/`.
- `reccomendation_engine/embeddings/__init__.py`: imports `generate_and_save_embeddings`, `load_embeddings` from `generate_embeddings.py` — but that file **does not exist**.
- `reccomendation_engine/exported_embedding/user_embeddings.pt`, `item_embeddings.pt` — existing exported embeddings.
- `models/checkpoints/lightgcn_best.pt` — existing checkpoint at top-level `models/checkpoints/`.
- `reccomendation_engine/evaluation/`: metrics, recall, ndcg, precision, evaluate, baseline_comparison.
- `reccomendation_engine/inference/`: model_loader, recommender, inference, candidate_pipeline.
- `reccomendation_engine/candidate_generation/`: candidate_generator, chroma_client, ranker, upload_embeddings.
- `tests/test_gnn.py`: aspirational tests importing GraphSAGE, GAT, BPRLoss, PointwiseBCELoss, NegativeSampler, CheckpointManager, Trainer, generate_and_save_embeddings, load_embeddings — most of these components **do not exist**.
- `tests/test_recommendations.py`: tests ModelLoader and Recommender.

### What is missing
- No `config/` directory, no YAML config files.
- No `checkpoint.py` (CheckpointManager).
- No `graphsage.py`, `gat.py` source files.
- No `generate_embeddings.py`, no `load_embeddings.py`.
- No `behavior_aggregator.py`, `multibehavior_gnn.py`, `behavior_loss.py`, `train.py`.
- No `behavior_loss.py`.
- All data hardcoded; no config-driven hyperparameters.
- Dense matrices only; no sparse graph ops.
- Existing `trainer.py` is a script, not a reusable class.
- Embedding export goes to `exported_embedding/` not `embeddings/exported/`; no metadata.json/model_config.json.

### Key integration contracts
- Global node indexing: users 0..U-1, games U..U+G-1 (matches target contract).
- Bipartite graph, symmetric normalization A_hat = D^-1/2 A D^-1/2.
- Inference ModelLoader expects `load_embeddings(dir, as_numpy=True)` returning `(user_emb, product_emb, metadata)` with metadata containing `user_ids`, `product_ids`.
- Recommender expects embeddings dir `reccomendation_engine/embeddings`.

### Domain change
- Moving e-commerce -> games: interactions are view/click/wishlist/play/complete (5 behaviors).
- Must NOT merge all behaviors into one weighted graph; separate graph branches + learnable aggregation.
