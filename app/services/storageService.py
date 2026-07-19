from __future__ import annotations
import uuid
from dataclasses import dataclass
from typing import Optional, Sequence, TYPE_CHECKING, Union
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec, Index
from app.services.embeddingService import HybridVector 
if TYPE_CHECKING:
    from searchStrategy import SearchStrategy
    
DenseVector = list[float]
EmbeddingLike = Union[DenseVector, HybridVector]


@dataclass(frozen=True)
class SearchMatch:
    """One retrieval result. Deliberately plain data — no text/prompt logic here."""
    id: str
    score: float
    text: str
    source: str
    page: int
    chunk_index: int


@dataclass(frozen=True)
class StorageConfig:
    pinecone_key: str
    index_name: str
    dimension: int
    batch_size: int = 100
    metric: str = "cosine"
    cloud: str = "aws"
    region: str = "us-east-1"


class StorageService:
    def __init__(self, config: StorageConfig):
        self.config = config
        self.pc = Pinecone(api_key=config.pinecone_key)
        self.index: Index = self._get_or_create_index()
        
    def _get_or_create_index(self) -> Index:
        if not self.pc.has_index(self.config.index_name):
            self.pc.create_index(
                name=self.config.index_name,
                dimension=self.config.dimension,
                metric=self.config.metric,
                spec=ServerlessSpec(cloud=self.config.cloud, region=self.config.region),
            )
      
        return self.pc.Index(self.config.index_name)

    def store(
        self,
        chunks: Sequence[Document],
        embeddings: Sequence[EmbeddingLike],
        file_name: str,
        file_path: str,
    ) -> int:
        """
        store combination of chunks and vectors with metadata 
        ARGS:
			chunks(Sequnce[Document]): The Document object of langchain contain chunk content and metadata.
            embeddings(Sequence[EmbeddingLike]): contain dense vector or hybrid vector to used for retrieval.
            file_name(str):name of source file.
            file_path(str):path at which source file is stored.
        Return:
			int : number of chunks that are stored successfully.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must be the same length"
            )

        vectors = [
            self._to_pinecone_vector(chunk, embedding, file_name, file_path, i)
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

        for start in range(0, len(vectors), self.config.batch_size):
            batch = vectors[start : start + self.config.batch_size]
            self.index.upsert(vectors=batch)

        return len(vectors)

    def search(
        self,
        strategy: "SearchStrategy",
        query_embedding: "EmbeddingLike",
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> list[SearchMatch]:
        return strategy.search(self.index, query_embedding, top_k, metadata_filter)
    def _to_pinecone_vector(
        self , 
        chunk: Document,
        embedding: EmbeddingLike,
        file_name: str,
        file_path: str,
        chunk_index: int,
    ) -> dict:
        record = {
            "id": f"{file_name}-{chunk_index}-{uuid.uuid4().hex[:8]}",
            "metadata": {
                "text": chunk.page_content,
                "source_path": file_path,
                "source": file_name,
                "page": chunk.metadata.get("page", -1),
                "chunk_index": chunk_index,
            },
        }

        if isinstance(embedding, HybridVector):
            record["values"] = embedding.dense
            record["sparse_values"] = {
                "indices": embedding.sparse.indices,
                "values": embedding.sparse.values,
            }
        else:
            # plain dense vector (list[float])
            record["values"] = list(embedding)

        return record