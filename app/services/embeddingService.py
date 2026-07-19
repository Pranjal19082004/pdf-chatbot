from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Union

from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from pinecone_text.sparse import SpladeEncoder

TextInput = Union[str, list, Document]

def _to_texts(docs: TextInput) -> list[str]:
    """Normalizes any supported input shape into list[str]. Single source of truth."""
    if isinstance(docs, str):
        return [docs]

    if isinstance(docs, Document):
        return [docs.page_content] if docs.page_content else []

    if isinstance(docs, list):
        if not docs:
            return []
        if isinstance(docs[0], Document):
            return [d.page_content for d in docs if d.page_content]
        if isinstance(docs[0], str):
            return docs[:]
        raise TypeError(f"Unsupported list element type: {type(docs[0])}")

    raise TypeError(f"Unsupported input type: {type(docs)}")

@dataclass
class SparseVector:
    indices: list[int]
    values: list[float]
@dataclass
class HybridVector:
    dense: list[float]
    sparse: SparseVector
Embedding = Union[list[HybridVector] ,list[list[float]]  ]
class Embedder(ABC):
    @abstractmethod
    def embed(self, docs: TextInput)->"Embedding":
        """Text in, vectors out (batch). Shape depends on the implementation."""
        raise NotImplementedError

    def embed_query(self, text: str):
        return self.embed(text)[0]



class DenseEmbedder(Embedder):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, docs: TextInput) -> list[list[float]]:
        texts = _to_texts(docs)
        if not texts:
            return []
        return self.model.encode(texts, normalize_embeddings=True).tolist()

class SparseEmbedder(Embedder):

    def __init__(self, max_seq_len: int = 512):
        self.encoder = SpladeEncoder(max_seq_length=max_seq_len )

    def embed(self, docs: TextInput) -> list[SparseVector]:
        texts = _to_texts(docs)
        if not texts:
            return []
        results = self.encoder.encode_documents(texts)  # list of {"indices": [...], "values": [...]}
        return [SparseVector(indices=r["indices"], values=r["values"]) for r in results]





class HybridEmbedder(Embedder):
    """Composes a DenseEmbedder + SparseEmbedder; returns both vectors per input."""

    def __init__(self, dense_embedder: DenseEmbedder, sparse_embedder: SparseEmbedder):
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder

    def embed(self, docs: TextInput) -> list[HybridVector]:
        texts = _to_texts(docs)
        if not texts:
            return []
        dense_vectors = self.dense_embedder.embed(texts)
        sparse_vectors = self.sparse_embedder.embed(texts)
        return [HybridVector(dense=d, sparse=s) for d, s in zip(dense_vectors, sparse_vectors)]

    def embed_query(self, query: str) -> HybridVector:
        dense = self.dense_embedder.embed(query)[0]
        sparse = self.sparse_embedder.embed_query(query)
        return HybridVector(dense=dense, sparse=sparse)


def get_embedder(strategy: str, **kwargs) -> Embedder:
    """
    get_embedder('dense', model_name='all-MiniLM-L6-v2')
    get_embedder('sparse')
    get_embedder('hybrid', dense_embedder=..., sparse_embedder=...)
    """
    if strategy == "dense":
        return DenseEmbedder(**kwargs)
    if strategy == "sparse":
        return SparseEmbedder(**kwargs)
    if strategy == "hybrid":
        return HybridEmbedder(**kwargs)
    raise ValueError(f"Unknown embedding strategy '{strategy}'. Available: dense, sparse, hybrid")