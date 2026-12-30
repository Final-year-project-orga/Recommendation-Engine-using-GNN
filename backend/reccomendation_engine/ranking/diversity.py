"""Recommendation diversity optimization using Maximum Marginal Relevance (MMR) and genre caps."""

from typing import List, Dict, Any


class DiversityOptimizer:
    """Balances relevance and diversity in ranking."""

    def __init__(self, method: str = "mmr", lambda_param: float = 0.7, max_per_genre: int = 3):
        self.method = method.lower()
        self.lambda_param = lambda_param  # 1.0 = pure relevance, 0.0 = pure diversity
        self.max_per_genre = max_per_genre

    def diversify(self, scored_candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        if not scored_candidates:
            return []

        if self.method == "genre_diversification":
            return self._genre_cap_diversification(scored_candidates, top_k)
        elif self.method == "mmr":
            return self._mmr_diversification(scored_candidates, top_k)
        else:
            return scored_candidates[:top_k]

    def _genre_cap_diversification(self, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        selected = []
        genre_counts = {}

        for candidate in candidates:
            if len(selected) >= top_k:
                break

            genres = candidate.get("genres", ["Unknown"])
            primary_genre = genres[0] if genres else "Unknown"

            count = genre_counts.get(primary_genre, 0)
            if count < self.max_per_genre:
                selected.append(candidate)
                genre_counts[primary_genre] = count + 1

        # If we didn't fill top_k due to genre caps, backfill with remaining best candidates
        if len(selected) < top_k:
            selected_ids = {c.get("game_id") for c in selected}
            for candidate in candidates:
                if len(selected) >= top_k:
                    break
                if candidate.get("game_id") not in selected_ids:
                    selected.append(candidate)

        return selected

    def _mmr_diversification(self, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Maximum Marginal Relevance selection."""
        if len(candidates) <= top_k:
            return candidates

        selected = [candidates[0]]
        remaining = candidates[1:]

        while len(selected) < top_k and remaining:
            best_score = -float("inf")
            best_idx = -1

            for idx, candidate in enumerate(remaining):
                relevance = candidate.get("score", 0.0)

                # Similarity penalty based on genre overlap with already selected items
                max_similarity_to_selected = 0.0
                cand_genres = set(candidate.get("genres", []))

                for sel in selected:
                    sel_genres = set(sel.get("genres", []))
                    if cand_genres and sel_genres:
                        jaccard = len(cand_genres.intersection(sel_genres)) / len(cand_genres.union(sel_genres))
                        if jaccard > max_similarity_to_selected:
                            max_similarity_to_selected = jaccard

                mmr_score = self.lambda_param * relevance - (1.0 - self.lambda_param) * max_similarity_to_selected

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx != -1:
                selected.append(remaining.pop(best_idx))
            else:
                selected.append(remaining.pop(0))

        return selected
