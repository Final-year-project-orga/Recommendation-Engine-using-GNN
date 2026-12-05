"""Applies general business constraints such as minimum rating, price limits, and content restrictions."""

from typing import List, Dict, Any, Optional


class BusinessRulesFilter:
    """Filters candidates based on metadata rules (rating, price, availability)."""

    def __init__(
        self,
        min_rating: float = 0.0,
        max_price: Optional[float] = None,
        exclude_unavailable: bool = True,
        age_restriction: Optional[int] = None,
    ):
        self.min_rating = min_rating
        self.max_price = max_price
        self.exclude_unavailable = exclude_unavailable
        self.age_restriction = age_restriction

    def filter(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        filtered = []
        for candidate in candidates:
            # Rating check
            rating = candidate.get("rating")
            if rating is not None and rating < self.min_rating:
                continue

            # Price check
            price = candidate.get("price")
            if self.max_price is not None and price is not None and price > self.max_price:
                continue

            # Availability / stock check
            stock = candidate.get("stock")
            if self.exclude_unavailable and stock is not None and stock <= 0:
                continue

            filtered.append(candidate)
        return filtered
