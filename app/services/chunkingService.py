from abc import ABC, abstractmethod
from typing import Union

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker as _LCSemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

TextInput = Union[str, list, Document]


def _to_documents(text: TextInput) -> list[Document]:
    """
    Normalizes any supported input shape into list[Document].
    This is the ONLY place input-type branching happens.
    """
    if isinstance(text, Document):
        return [text]

    if isinstance(text, str):
        return [Document(page_content=text)]

    if isinstance(text, list):
        if not text:
            return []
        if isinstance(text[0], Document):
            return text
        if isinstance(text[0], str):
            return [Document(page_content=t) for t in text]
        raise TypeError(f"Unsupported list element type: {type(text[0])}")

    raise TypeError(f"Unsupported input type: {type(text)}")


class Chunker(ABC):
    """All chunkers operate on, and return, list[Document]."""

    @abstractmethod
    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents into smaller Document chunks."""
        raise NotImplementedError


class RecursiveChunker(Chunker):
    """Plain fixed-size recursive character splitting. Fast, predictable baseline."""

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        return self.splitter.split_documents(documents)


class SemanticSplitChunker(Chunker):
    """
    Splits on semantic similarity breakpoints rather than fixed size —
    tends to keep coherent ideas together at the cost of embedding calls
    at chunk-time (uses OpenAIEmbeddings, so this strategy has an API cost
    and network dependency the others don't).
    """

    def __init__(self, **semantic_chunker_kwargs):
        self.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        # any of langchain's SemanticChunker kwargs (breakpoint_threshold_type, etc.)
        # can be passed straight through
        self.splitter = _LCSemanticChunker(self.embedding, **semantic_chunker_kwargs)

    def split(self, documents: list[Document]) -> list[Document]:
        return self.splitter.split_documents(documents)


class TitleChunker(Chunker):
    """
    Splits on markdown headers first (so a chunk never crosses a
    section boundary), then recursively splits any header-section
    that's still too large. Best for structured/markdown-like PDFs
    (e.g. pymupdf4llm output).
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        self.headers_to_split_on = [
            ("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3"),
        ]
        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        # MarkdownHeaderTextSplitter only has split_text(str), not
        # split_documents(), so we split each doc's text ourselves and
        # carry the original metadata (e.g. source, page) forward.
        header_chunks: list[Document] = []
        for doc in documents:
            for chunk in self.header_splitter.split_text(doc.page_content):
                chunk.metadata = {**doc.metadata, **chunk.metadata}
                header_chunks.append(chunk)

        # if nothing had headers, header_chunks == the original docs
        # (unheaded text passes through as a single "chunk"); the
        # recursive splitter below still enforces the size limit on it.
        if not header_chunks:
            header_chunks = documents

        return self.recursive_splitter.split_documents(header_chunks)


_STRATEGIES: dict[str, type[Chunker]] = {
    "recursive": RecursiveChunker,
    "semantic": SemanticSplitChunker,
    "title": TitleChunker,
}


def get_chunker(strategy: str, **kwargs) -> Chunker:
    """Factory: get_chunker('recursive', chunk_size=800, chunk_overlap=100)"""
    cls = _STRATEGIES.get(strategy)
    if cls is None:
        raise ValueError(f"Unknown chunking strategy '{strategy}'. Available: {list(_STRATEGIES)}")
    return cls(**kwargs)


class ChunkingService:
    """Thin wrapper: normalizes input, delegates to whichever Chunker it holds."""

    def __init__(self, chunker: Chunker):
        self.chunker = chunker

    def split(self, text: TextInput) -> list[Document]:
        documents = _to_documents(text)
        if not documents:
            return []
        return self.chunker.split(documents)