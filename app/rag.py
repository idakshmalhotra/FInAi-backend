import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


class LocalHashingEmbeddings(Embeddings):
    """Offline embeddings that are stable across restarts.

    This avoids provider-specific embedding API issues while still supporting
    semantic-ish retrieval for local development and Gemini-backed chat.
    """

    def __init__(self, n_features: int = 1024) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            lowercase=True,
            ngram_range=(1, 2),
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        sparse_matrix = self.vectorizer.transform(texts)
        dense_matrix = normalize(sparse_matrix, norm="l2")
        return dense_matrix.astype(np.float32).toarray().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]


class RAGService:
    """Handles document ingestion and vector retrieval for financial documents."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str,
        provider: str,
        embedding_model: str,
        api_key: str,
    ) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=180,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        provider = provider.lower().strip()
        if provider == "openai":
            self.embeddings = OpenAIEmbeddings(
                model=embedding_model,
                openai_api_key=api_key,
            )
        elif provider in {"gemini", "groq"}:
            # Gemini and Groq are used for chat generation; embeddings run locally to avoid
            # provider-specific embedding API compatibility issues.
            self.embeddings = LocalHashingEmbeddings()
        else:
            raise ValueError("Unsupported provider. Use 'openai', 'gemini', or 'groq'.")

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(persist_directory),
        )

    def _load_documents(self, file_path: Path) -> List[Document]:
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix == ".csv":
            loader = CSVLoader(str(file_path))
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        docs = loader.load()
        logger.info("Loaded %s pages/rows from %s", len(docs), file_path.name)
        return docs

    def ingest_file(self, file_path: Path) -> int:
        """Load, split, and store embeddings for a file."""
        docs = self._load_documents(file_path)
        chunks = self.splitter.split_documents(docs)

        # Add stable metadata to help trace context in analysis responses.
        for chunk in chunks:
            chunk.metadata["source_file"] = file_path.name

        if not chunks:
            return 0

        self.vectorstore.add_documents(chunks)
        # Chroma persistence is automatic in recent versions; keep backward compatibility.
        if hasattr(self.vectorstore, "persist"):
            self.vectorstore.persist()
        logger.info("Indexed %s chunks for %s", len(chunks), file_path.name)
        return len(chunks)

    def similarity_search_with_scores(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_relevant_context(self, query: str, k: int = 4) -> str:
        docs = self.vectorstore.similarity_search(query, k=k)
        if not docs:
            return "No indexed financial context available."

        context_blocks = []
        for idx, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source_file", "unknown")
            context_blocks.append(f"[{idx}] Source: {source}\n{doc.page_content}")

        return "\n\n".join(context_blocks)

    def has_documents(self) -> bool:
        count = self.vectorstore._collection.count()
        return count > 0

    def total_chunks(self) -> int:
        return self.vectorstore._collection.count()
