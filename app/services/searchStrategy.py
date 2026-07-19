from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, TYPE_CHECKING
from pinecone import Index
from app.services.embeddingService import HybridVector
if TYPE_CHECKING:
    # avoids a circular import at module-load time: storage_service.py
    # only needs SearchStrategy for a type hint (also under TYPE_CHECKING),
    # so neither module actually imports the other at runtime.
    from storageService import SearchMatch, EmbeddingLike, DenseVector


def _matches_from_response(response) -> list["SearchMatch"]:
    from app.services.storageService import SearchMatch  # local import: see note above

    return [
        SearchMatch(
            id=match["id"],
            score=match["score"],
            text=match["metadata"].get("text", ""),
            source=match["metadata"].get("source", ""),
            page=match["metadata"].get("page", -1),
            chunk_index=match["metadata"].get("chunk_index", -1),
        )
        for match in response.get("matches", [])
    ]


class SearchStrategy(ABC):
    @abstractmethod
    def search(
        self,
        index: Index,
        query_embedding: "EmbeddingLike",
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> list["SearchMatch"]:
        raise NotImplementedError


class DenseSearchStrategy(SearchStrategy):
    """One dense query vector -> one Pinecone query -> top_k matches."""

    def search(
        self,
        index: Index,
        query_embedding: "DenseVector",
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> list["SearchMatch"]:
        if not isinstance(query_embedding, list):
            raise TypeError(
                f"DenseSearchStrategy expects a dense vector (list[float]), got {type(query_embedding)}"
            )
        response = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )
        return _matches_from_response(response)


class HybridSearchStrategy(SearchStrategy):
    """
    Dense + sparse query vectors -> ONE Pinecone query -> Pinecone fuses
    scores natively via dot product. See module docstring for how `alpha`
    controls the dense/sparse balance.
    """

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")
        self.alpha = alpha

    def search(
        self,
        index: Index,
        query_embedding: HybridVector,
        top_k: int,
        metadata_filter: Optional[dict] = None,
    ) -> list["SearchMatch"]:
        if not isinstance(query_embedding, HybridVector):
            raise TypeError(
                f"HybridSearchStrategy expects a HybridVector, got {type(query_embedding)}"
            )
        scaled_dense, scaled_sparse = self._scale(query_embedding)
        response = index.query(
            vector=scaled_dense,
            sparse_vector=scaled_sparse,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )
        return _matches_from_response(response)

    def _scale(self, hybrid: HybridVector) -> tuple[list[float], dict]:
        """
        Applies the alpha convex-combination scaling. 
        NOTE: for this weighting to be meaningful, the same alpha-scaling convention
        should ideally be applied when vectors are UPSERTED too, not
        just at query time — otherwise you're comparing a scaled query
        against unscaled stored vectors, which skews the dot-product
        scores. Worth revisiting StorageService.store() once alpha
        tuning becomes a real focus rather than leaving stored vectors
        unscaled indefinitely.
        """
        dense_scaled = [v * self.alpha for v in hybrid.dense]
        sparse_scaled = {
            "indices": hybrid.sparse.indices,
            "values": [v * (1 - self.alpha) for v in hybrid.sparse.values],
        }
        return dense_scaled, sparse_scaled


def get_search_strategy(strategy: str, **kwargs) -> SearchStrategy:
    """
    get_search_strategy('dense')
    get_search_strategy('hybrid', alpha=0.7)
    """
    if strategy == "dense":
        return DenseSearchStrategy(**kwargs)
    if strategy == "hybrid":
        return HybridSearchStrategy(**kwargs)
    raise ValueError(f"Unknown search strategy '{strategy}'. Available: dense, hybrid")