"""
LangChain integration: E5 embeddings and Nakba retriever for use across the project.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import List, Optional
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun


class E5Embeddings(Embeddings):
    """LangChain Embeddings wrapper for multilingual-e5-large (passage/query prefix)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-large"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        return self.model.encode(prefixed, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        prefixed = f"query: {text}"
        return self.model.encode([prefixed], convert_to_numpy=True)[0].tolist()


class NakbaLangChainRetriever(BaseRetriever):
    """LangChain BaseRetriever that wraps SimpleRetriever and returns List[Document].
    Reuses a single SimpleRetriever instance so E5 loads only once per process."""

    top_k: int = 5
    collection_name: str = "nakba_stories_v3"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._simple_retriever = None

    def _get_simple_retriever(self):
        if self._simple_retriever is None:
            from retrieval.retriever import SimpleRetriever
            self._simple_retriever = SimpleRetriever(collection_name=self.collection_name)
        return self._simple_retriever

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        retriever = self._get_simple_retriever()
        chunks = retriever.retrieve(query, top_k=self.top_k)
        return [
            Document(page_content=c["text"], metadata=c.get("metadata", {}))
            for c in chunks
        ]
