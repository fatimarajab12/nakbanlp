"""
Rebuild the full RAG pipeline on the data:
  1. Extract PDFs -> chunk -> ingest into Chroma (indexing)
  2. Backup and collection use the same embedding function (with embed_query)

Run from project root:  python run_rag_rebuild.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "indexing"))

if __name__ == "__main__":
    from indexing.ingest_pdfs import process_pdfs_and_ingest
    process_pdfs_and_ingest()
