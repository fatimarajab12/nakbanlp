from core.langchain_helpers import NakbaLangChainRetriever
from generation.rag_chain import run as rag_run


class NakbaRAGPipeline:
    """Full RAG pipeline using LangChain: retriever + prompt + LLM."""

    def __init__(self, top_k: int = 5):
        self.retriever = NakbaLangChainRetriever(top_k=top_k)
        self.top_k = top_k

    def calculate_confidence(self, question: str, answer: str, num_sources: int) -> float:
        """Simplified confidence score from answer and number of sources."""
        if num_sources == 0:
            return 0.0
        chunk_factor = min(num_sources / 5, 1.0) * 0.4
        answer_length = len(answer.split())
        length_factor = min(answer_length / 100, 1.0) * 0.3
        content_factor = 0.3 if any(w in answer for w in ["فلسطين", "نكبة", "لاجئ", "Nakba", "Palestine", "refugee"]) else 0.1
        return chunk_factor + length_factor + content_factor

    def run(self, question: str, top_k=None) -> dict:
        """Run the full RAG pipeline (LangChain retriever + generation)."""
        k = top_k if top_k is not None else self.top_k
        result = rag_run(question, top_k=k)
        result["confidence"] = self.calculate_confidence(
            question, result["answer"], len(result.get("sources") or [])
        )
        return result
