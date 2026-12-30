"""FastAPI routes for game recommendations, game metadata lookup, search, and model info."""

from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query, Depends

from api.schemas.recommendation_schema import (
    RecommendationResponse,
    GameRecommendationItem,
    ModelInfo,
    HealthResponse,
    InteractionRequest,
)
from reccomendation_engine.inference.recommender import Recommender
from reccomendation_engine.embeddings.load_embeddings import load_metadata
from reccomendation_engine.database.mongo_service import get_db

router = APIRouter(prefix="/api", tags=["recommendations"])

# Singleton recommender instance
_recommender: Optional[Recommender] = None


def get_recommender() -> Recommender:
    global _recommender
    if _recommender is None:
        try:
            _recommender = Recommender()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Recommender service: {e}")
    return _recommender


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Check API health and model loading status."""
    try:
        rec = get_recommender()
        artifacts = rec.artifacts
        return {
            "status": "healthy",
            "service": "Multi-Behavioral Game Recommendation API",
            "model_loaded": True,
            "num_users": len(artifacts.user_ids),
            "num_games": len(artifacts.product_ids),
        }
    except Exception as e:
        return {
            "status": "degraded",
            "service": "Multi-Behavioral Game Recommendation API",
            "model_loaded": False,
            "num_users": 0,
            "num_games": 0,
        }


@router.post("/interactions")
def record_user_interaction(payload: InteractionRequest):
    """Record a user interaction (wishlist, buy, play) and dynamically update user preferences."""
    rec = get_recommender()

    success = rec.record_interaction(
        user_id=payload.user_id,
        game_id=payload.game_id,
        behavior=payload.behavior
    )

    # Also log interaction to MongoDB Atlas if available
    try:
        db = get_db()
        if db is not None:
            db["interactions_log"].insert_one({
                "user_id": payload.user_id,
                "game_id": payload.game_id,
                "behavior": payload.behavior,
            })
    except Exception:
        pass

    if not success:
        raise HTTPException(status_code=400, detail="Failed to record interaction. User ID or Game ID unknown.")

    return {"status": "success", "message": f"Recorded {payload.behavior} for user {payload.user_id} on game {payload.game_id}. Recommendations updated."}


@router.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def get_user_recommendations(
    user_id: str,
    top_k: int = Query(10, ge=1, le=50, description="Number of top recommendations"),
    genre: Optional[str] = Query(None, description="Optional genre preference filter"),
    platform: Optional[str] = Query(None, description="Optional platform filter (e.g. PC)"),
):
    """Retrieve personalized game recommendations for a user."""
    rec = get_recommender()

    if user_id not in rec.artifacts.user_id_to_idx:
        raise HTTPException(status_code=404, detail=f"User ID '{user_id}' not found in model artifacts.")

    user_preferences = {"genres": [genre]} if genre else None
    user_platforms = [platform] if platform else None

    try:
        recs = rec.recommend(
            user_id=user_id,
            top_k=top_k,
            user_preferences=user_preferences,
            user_platforms=user_platforms,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation generation failed: {e}")

    # Load metadata for model info
    meta = {}
    try:
        meta = load_metadata(rec.embedding_dir)
    except Exception:
        pass

    model_info = ModelInfo(
        name=meta.get("model_type", "Multi-Behavior LightGCN"),
        version=meta.get("model_version", "v1"),
        embedding_dim=meta.get("embedding_dim", 64),
        num_users=len(rec.artifacts.user_ids),
        num_games=len(rec.artifacts.product_ids),
        behavior_names=meta.get("behavior_names", ["view", "click", "wishlist", "play", "complete"]),
        aggregation_method=meta.get("model_config", {}).get("aggregation_method", "learnable_weights"),
    )

    formatted_items = []
    for item in recs:
        formatted_items.append(
            GameRecommendationItem(
                game_id=item.get("game_id"),
                title=item.get("name", f"Game {item.get('game_id')}"),
                genres=item.get("genres", []),
                developer=item.get("developer") or item.get("brand"),
                platforms=item.get("platforms", ["PC"]),
                rating=item.get("rating", 4.5),
                price=item.get("price"),
                image_url=item.get("image_url"),
                score=item.get("score", 0.0),
                gnn_similarity=item.get("gnn_similarity"),
            )
        )

    return RecommendationResponse(
        user_id=user_id,
        model=model_info,
        recommendations=formatted_items,
    )


@router.get("/model/info", response_model=ModelInfo)
def get_model_info():
    """Retrieve metadata and configuration of the loaded recommendation model."""
    rec = get_recommender()
    meta = {}
    try:
        meta = load_metadata(rec.embedding_dir)
    except Exception:
        pass

    return ModelInfo(
        name=meta.get("model_type", "Multi-Behavior LightGCN"),
        version=meta.get("model_version", "v1"),
        embedding_dim=meta.get("embedding_dim", 64),
        num_users=len(rec.artifacts.user_ids),
        num_games=len(rec.artifacts.product_ids),
        behavior_names=meta.get("behavior_names", ["view", "click", "wishlist", "play", "complete"]),
        aggregation_method=meta.get("model_config", {}).get("aggregation_method", "learnable_weights"),
    )


@router.get("/filters")
def get_supported_filters():
    """Return supported filter options for the game catalog."""
    return {
        "genres": ["Action", "RPG", "Strategy", "Adventure", "Simulation", "Sports", "Indie"],
        "platforms": ["PC", "PlayStation", "Xbox", "Switch"],
        "max_top_k": 50,
    }
