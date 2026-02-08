"""
Run all evaluation questions through RAG and save results to data/qa_test_results.json.
Use this from the terminal if the notebook kernel crashes (e.g. out of memory when loading E5).

From project root:
    python scripts/run_qa_batch.py
"""
import os
import sys
import json
from pathlib import Path

# Disable tqdm progress in terminal to avoid clutter
os.environ["TQDM_DISABLE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generation.rag_chain import run as run_rag


def _lang_tag(q: str) -> str:
    return "AR" if any("\u0600" <= c <= "\u06FF" for c in q) else "EN"


def main():
    questions_path = ROOT / "evaluation" / "questions.json"
    out_path = ROOT / "data" / "qa_test_results.json"

    with open(questions_path, encoding="utf-8") as f:
        raw = json.load(f)

    questions = []
    for q in raw:
        if isinstance(q, dict):
            q = q.get("question", str(q))
        questions.append((q.strip(), _lang_tag(q.strip())))

    print(f"Running RAG on {len(questions)} questions...")
    results = []
    for i, (question, lang) in enumerate(questions, 1):
        preview = question[:50] + "..." if len(question) > 50 else question
        print(f"[{i}/{len(questions)}] [{lang}] {preview}")
        out = run_rag(question, top_k=5)
        sources = list(dict.fromkeys(s for s in (out.get("sources") or []) if s))
        results.append({
            "num": i,
            "lang": lang,
            "question": question,
            "answer": out["answer"],
            "sources": sources,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
