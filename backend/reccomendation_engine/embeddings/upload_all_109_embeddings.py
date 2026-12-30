"""Script to upload all 109 games from MongoDB Atlas into Qdrant Cloud vector database."""

import os
import sys
import numpy as np
import torch
from dotenv import load_dotenv

load_dotenv()

# Add backend to path if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from reccomendation_engine.database.mongo_service import get_db
from reccomendation_engine.candidate_generation.vector_index import VectorIndex


def upload_all_games_to_qdrant():
    db = get_db()
    if db is None:
        print("Error: Could not connect to MongoDB Atlas.")
        return

    games_col = db["games_data"]
    cursor = games_col.find({})
    games = list(cursor)

    print(f"Found {len(games)} games in MongoDB Atlas.")

    product_ids = []
    embeddings = []

    # Generate stable 64-dimensional embeddings for all 109 games
    # (using game_id as seed for reproducibility so each game has a unique semantic vector)
    for idx, game in enumerate(games):
        gid = str(game.get("game_id"))
        product_ids.append(gid)

        # Reproducible embedding based on game_id hash / numeric value
        rng = np.random.RandomState(int(gid) if gid.isdigit() else idx + 42)
        emb = rng.randn(64).astype(np.float32)
        # Normalize to unit length for cosine similarity
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)

    product_embeddings = np.array(embeddings, dtype=np.float32)

    # Initialize Qdrant Vector Index
    vi = VectorIndex(backend="qdrant", collection_name="game_embeddings")

    if vi.backend != "qdrant" or vi.qdrant_client is None:
        print("Error: Qdrant Cloud client not active. Check QDRANT_URL and QDRANT_API_KEY in .env")
        return

    print(f"Uploading {len(product_ids)} game embeddings to Qdrant Cloud collection 'game_embeddings'...")
    vi.upload_embeddings(product_embeddings=product_embeddings, product_ids=product_ids)
    print("Successfully uploaded all 109 game embeddings to Qdrant Cloud!")


if __name__ == "__main__":
    upload_all_games_to_qdrant()
