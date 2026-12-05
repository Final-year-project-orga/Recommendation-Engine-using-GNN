"""Extracts and normalizes additional ranking features (genre similarity, rating, popularity, recency)."""

from typing import Dict, Any, List, Optional
import datetime


def calculate_genre_similarity(candidate_genres: List[str], user_preferred_genres: Optional[List[str]]) -> float:
    """Compute Jaccard similarity between candidate genres and user preferred genres."""
    if not user_preferred_genres or not candidate_genres:
        return 0.5  # neutral default

    cand_set = {g.lower() for g in candidate_genres}
    pref_set = {g.lower() for g in user_preferred_genres}

    intersection = len(cand_set.intersection(pref_set))
    union = len(cand_set.union(pref_set))

    if union == 0:
        return 0.5
    return float(intersection / union)


def normalize_rating(rating: Optional[float], max_rating: float = 5.0) -> float:
    """Normalize rating to [0, 1]."""
    if rating is None:
        return 0.5
    return float(max(0.0, min(1.0, rating / max_rating)))


def normalize_popularity(popularity: Optional[float], max_popularity: Optional[float] = None) -> float:
    """Normalize popularity score (e.g. review count or play count) to [0, 1]."""
    if popularity is None:
        return 0.5
    if max_popularity and max_popularity > 0:
        return float(max(0.0, min(1.0, popularity / max_popularity)))
    # Simple sigmoid or log compression if max not provided
    return float(1.0 / (1.0 + 2.71828 ** (-popularity / 1000.0)))


def calculate_release_recency(release_date_str: Optional[str]) -> float:
    """Calculate a recency score between 0 and 1 based on release date."""
    if not release_date_str:
        return 0.5
    try:
        if len(release_date_str) == 4:
            pub_date = datetime.date(int(release_date_str), 1, 1)
        else:
            pub_date = datetime.date.fromisoformat(release_date_str[:10])

        today = datetime.date.today()
        days_diff = (today - pub_date).days
        if days_diff < 0:
            return 1.0  # upcoming
        # Decay over 10 years (3650 days)
        recency = max(0.0, 1.0 - (days_diff / 3650.0))
        return float(recency)
    except Exception:
        return 0.5
