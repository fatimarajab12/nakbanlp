"""
RAG pipeline using LangChain: retriever -> format context -> prompt -> LLM.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import json

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    _USE_LANGCHAIN = True
except ModuleNotFoundError:
    _USE_LANGCHAIN = False

from core.langchain_helpers import NakbaLangChainRetriever
from core.config import load_config

PROMPT_PATH = ROOT / "prompts" / "prompt_template.txt"
OUTPUT_DIR = ROOT / "evaluation" / "answers_rag"


def load_prompt_template():
    return Path(PROMPT_PATH).read_text(encoding="utf-8")


def format_passages_from_docs(docs):
    """Format LangChain Documents for the prompt (same style as before)."""
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        source_file = meta.get("source", "Unknown Source")
        story_title = source_file.replace(".pdf", "").replace("-EN", "").replace("_", " ")
        parts.append(f"[{i}] (Story: {story_title} | File: {source_file})\n{doc.page_content}")
    return "\n\n".join(parts)


_cached_chain, _cached_retriever, _cached_backend, _cached_top_k = None, None, None, None


def build_rag_chain(top_k: int = 5):
    """Build RAG: retriever + (LangChain chain or OpenAI client). Reuses cache when top_k unchanged."""
    global _cached_chain, _cached_retriever, _cached_backend, _cached_top_k
    if _cached_top_k == top_k and _cached_retriever is not None:
        return _cached_chain, _cached_retriever, _cached_backend
    retriever = NakbaLangChainRetriever(top_k=top_k)
    if _USE_LANGCHAIN:
        config = load_config()
        gen = config.get("generation", {})
        llm = ChatOpenAI(
            model=gen.get("model", "gpt-4o"),
            temperature=gen.get("temperature", 0.3),
            max_tokens=gen.get("max_tokens", 1024),
        )
        prompt = ChatPromptTemplate.from_messages([
            ("human", load_prompt_template()),
        ])
        chain = prompt | llm | StrOutputParser()
        _cached_chain, _cached_retriever, _cached_backend, _cached_top_k = chain, retriever, "langchain", top_k
        return chain, retriever, "langchain"
    _cached_chain, _cached_retriever, _cached_backend, _cached_top_k = None, retriever, "openai", top_k
    return None, retriever, "openai"


def run(question: str, top_k: int = 5) -> dict:
    import time
    chain, retriever, backend = build_rag_chain(top_k=top_k)
    docs = retriever.invoke(question)
    passages = format_passages_from_docs(docs)
    template = load_prompt_template()
    prompt_text = template.format(question=question, passages=passages)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            if backend == "langchain":
                answer = chain.invoke({"question": question, "passages": passages})
            else:
                from openai import OpenAI
                config = load_config()
                gen = config.get("generation", {})
                client = OpenAI()
                resp = client.chat.completions.create(
                    model=gen.get("model", "gpt-4o"),
                    messages=[{"role": "user", "content": prompt_text}],
                    temperature=gen.get("temperature", 0.3),
                    max_tokens=gen.get("max_tokens", 1024),
                )
                answer = resp.choices[0].message.content
            break
        except Exception as e:
            is_rate_limit = (
                getattr(e, "code", None) == "rate_limit_exceeded"
                or "rate_limit" in str(type(e).__name__).lower()
                or "429" in str(getattr(e, "response", e))
            )
            if is_rate_limit and attempt < max_retries - 1:
                wait = 10 * (attempt + 1)
                time.sleep(wait)
                continue
            raise
    return {
        "question": question,
        "answer": answer,
        "sources": [d.metadata.get("source") for d in docs if d.metadata],
        "chunk_ids": [d.metadata.get("chunk_id") for d in docs if d.metadata],
    }


def run_batch(questions_path: Path, output_dir: Path):
    with open(questions_path, encoding="utf-8") as f:
        questions = json.load(f)
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(questions, 1):
        if isinstance(q, dict):
            q = q.get("question", str(q))
        result = run(q)
        out_path = output_dir / f"q{i}.txt"
        out_path.write_text(result["answer"], encoding="utf-8")
        meta_path = output_dir / f"q{i}_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "question": q,
                "sources": result["sources"],
                "chunk_ids": result["chunk_ids"]
            }, f, ensure_ascii=False, indent=2)
        print(f"[+] {i}/{len(questions)}: {q[:50]}...")
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    questions_path = ROOT / "evaluation" / "questions.json"
    run_batch(questions_path, OUTPUT_DIR)
