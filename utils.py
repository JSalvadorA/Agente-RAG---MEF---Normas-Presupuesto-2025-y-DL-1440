"""
Utility functions for the legal RAG application.

This module contains helper functions used across the retrieval and
reranking pipeline. In particular, it implements the Reciprocal Rank
Fusion (RRF) algorithm to combine ranked lists of search results from
multiple sources (e.g. BM25 and vector similarity). RRF assigns a
score to each candidate based on its rank in each list, giving higher
importance to items that appear near the top of any list. This
technique helps merge heterogeneous retrieval methods into a single
ranking without requiring complicated weighting schemes.
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any, Iterable, Optional


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Dict[str, Any], float]]],
    top_k: int = 50,
    rrf_k: int = 60,
) -> List[Tuple[Dict[str, Any], float]]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    ranked_lists : List[List[Tuple[Dict[str, Any], float]]]
        A list of ranked lists. Each inner list contains tuples of
        (segment, score), sorted by descending relevance according to
        that retrieval method.
    top_k : int, optional
        The maximum number of combined results to return. Defaults to 50.
    rrf_k : int, optional
        The constant used in RRF to dampen the contribution of lower
        ranked items. A larger value will make the fusion scores more
        uniform. Defaults to 60.

    Returns
    -------
    List[Tuple[Dict[str, Any], float]]
        A list of unique segments with aggregated RRF scores, sorted
        descending by score. Each tuple is (segment, aggregated_score).
    """
    # Aggregate scores by segment ID (assumes each segment has a unique 'id')
    scores: Dict[str, float] = {}
    payloads: Dict[str, Dict[str, Any]] = {}
    for result_list in ranked_lists:
        for rank, (segment, _) in enumerate(result_list):
            seg_id = segment.get('id')
            if seg_id is None:
                # Skip if no ID is present
                continue
            # RRF score contribution: 1 / (k + rank)
            score = 1.0 / (rrf_k + rank)
            scores[seg_id] = scores.get(seg_id, 0.0) + score
            # Store payload for later retrieval
            if seg_id not in payloads:
                payloads[seg_id] = segment
    # Create list of (segment, score)
    fused: List[Tuple[Dict[str, Any], float]] = [
        (payloads[seg_id], score) for seg_id, score in scores.items()
    ]
    # Sort by aggregated score descending and limit to top_k
    fused_sorted = sorted(fused, key=lambda x: x[1], reverse=True)[:top_k]
    return fused_sorted


def parse_article_number(query: str) -> Optional[str]:
    """Extract an article or disposition identifier from a query.

    This function attempts to detect explicit references to article numbers
    (e.g. "artículo 2", "artículo 68.4") or ordinal dispositions (e.g.
    "primera disposición", "vigésima sexta"), returning the numeric or
    textual identifier as it appears in the preprocessed corpus. The
    returned string should match the `numero_articulo` field in the
    segment metadata.

    Parameters
    ----------
    query : str
        The user query.

    Returns
    -------
    Optional[str]
        The extracted article or disposition identifier, or None if no
        explicit reference is found.
    """
    import re
    q = query.lower()
    # Match patterns like "articulo 2", "artículo 2", "articulo 68.4"
    m = re.search(r"art[ií]culo\s+(\d+(?:\.\d+)*)", q)
    if m:
        return m.group(1)
    # Match ordinal dispositions, e.g. "primera", "segunda", etc.
    # We'll only detect the word after "disposición" if present.
    m = re.search(r"disposici[oó]n\s+([a-záéíóú]+)", q)
    if m:
        # Capitalise first letter to match the preprocessed format
        return m.group(1).capitalize()
    return None