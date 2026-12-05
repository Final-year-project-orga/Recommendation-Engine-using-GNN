"""Candidate generator interface for downstream recommendation pipeline."""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from reccomendation_engine.candidate_generation.retrieval import CandidateRetriever

logger = logging.getLogger(__name__)

# Global singleton retriever instance for easy import
_retriever: Optional[CandidateRetriever] = None


def get_retriever() -> CandidateRetriever:
    global _retriever
    if _retriever is None:
        _retriever = CandidateRetriever()
    return _retriever


def get_candidates(
    user_vector_or_id: Any,
    top_k: int = 100,
    filters: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Retrieve candidate games given either a user ID string or a direct embedding vector.

    Args:
        user_vector_or_id: str (user_id) or np.ndarray (user embedding)
        top_k: number of candidates to retrieve
        filters: optional metadata filters

    Returns:
        List of candidate dictionaries containing game_id, gnn_similarity, distance.
    """
    retriever = get_retriever()

    if isinstance(user_vector_or_id, str):
        return retriever.retrieve_candidates(user_id=user_vector_or_id, top_k=top_k)
    elif isinstance(user_vector_or_id, np.ndarray):
        # Direct vector query
        return retriever.vector_index.retrieve(user_vector=user_vector_or_id, top_k=top_k, filters=filters)
    else:
        raise TypeError("user_vector_or_id must be a user_id string or numpy ndarray embedding.")
