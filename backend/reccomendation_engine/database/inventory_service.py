"""Inventory service integrating MongoDB as the primary database."""

import os
import logging
from typing import Dict, Any, List, Optional
from reccomendation_engine.database.mongo_service import get_available_items_mongo, seed_database

logger = logging.getLogger(__name__)

# Try to seed MongoDB on startup
try:
    seed_database()
except Exception as e:
    logger.warning(f"Could not seed MongoDB on startup: {e}")


def get_available_items(item_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Retrieve available game items from MongoDB, with fallback."""
    if not item_ids:
        return {}

    # Try MongoDB first
    items = get_available_items_mongo(item_ids)
    if items:
        return items

    # Fallback to default mock metadata if MongoDB is unreachable
    logger.warning("MongoDB unavailable. Returning fallback mock metadata for recommendations.")
    fallback = {}
    for gid in item_ids:
        fallback[gid] = {
            "game_id": gid,
            "item_id": gid,
            "name": f"Game Title {gid}",
            "genres": ["Action", "RPG"],
            "category": "Action",
            "brand": "Valve",
            "platforms": ["PC", "PS5", "Xbox"],
            "price": 24.99,
            "stock": 50,
            "rating": 4.5,
            "popularity": 90,
            "multiplayer": True,
            "image_url": "https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=600&q=80"
        }
    return fallback


def get_product(item_id: str) -> Optional[Dict[str, Any]]:
    items = get_available_items([item_id])
    return items.get(item_id)
