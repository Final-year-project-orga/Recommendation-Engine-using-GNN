"""Pydantic request and response schemas for the Game Recommendation API (Person 4)."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class GameRecommendationItem(BaseModel):
    game_id: str
    title: str = Field(..., alias="name")
    genres: List[str] = []
    developer: Optional[str] = None
    platforms: List[str] = []
    rating: Optional[float] = None
    price: Optional[float] = None
    image_url: Optional[str] = None
    recommendation_score: float = Field(..., alias="score")
    gnn_similarity: Optional[float] = None
    reason: Optional[str] = "Matches your observed gaming preferences"

    class Config:
        populate_by_name = True


class ModelInfo(BaseModel):
    name: str
    version: str
    embedding_dim: int
    num_users: int
    num_games: int
    behavior_names: List[str]
    aggregation_method: Optional[str] = None


class RecommendationResponse(BaseModel):
    user_id: str
    model: ModelInfo
    recommendations: List[GameRecommendationItem]


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool
    num_users: int
    num_games: int


class InteractionRequest(BaseModel):
    user_id: str
    game_id: str
    behavior: str # "wishlist", "buy", "play", "view"
