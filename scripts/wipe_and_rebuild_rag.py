"""
Wipe all RAG data (embeddings, chunks, Chroma DB) and optionally rebuild from PDFs.

- Closes any Chroma use first: close all Jupyter kernels / Python processes that use the project.
- Run from project root:  python scripts/wipe_and_rebuild_rag.py
- To rebuild after wipe:  python scripts/wipe_and_rebuild_rag.py --rebuild
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma_db"
CHROMA_OPENAI_TEST = ROOT / "data" / "chroma_db_openai_test"
CHUNKS_DIR = ROOT / "data" / "chunks"


def wipe():
    removed = []
    # Chroma DB (main)
    if CHROMA_DIR.exists():
        try:
            shutil.rmtree(CHROMA_DIR)
            removed.append(str(CHROMA_DIR))
        except Exception as e:
            print(f"[!] Could not remove {CHROMA_DIR}: {e}")
            print("    Close Jupyter and any Python process using Chroma, then run again.")
            return False
    # Chroma DB (OpenAI test)
    if CHROMA_OPENAI_TEST.exists():
        try:
            shutil.rmtree(CHROMA_OPENAI_TEST)
            removed.append(str(CHROMA_OPENAI_TEST))
        except Exception as e:
            print(f"[!] Could not remove {CHROMA_OPENAI_TEST}: {e}")
    # Chunk files (keep folder)
    for f in ("processed_chunks.jsonl", "chroma_backup.json"):
        p = CHUNKS_DIR / f
        if p.exists():
            try:
                p.unlink()
                removed.append(str(p))
            except Exception as e:
                print(f"[!] Could not remove {p}: {e}")
    if removed:
        print("[+] Removed:")
        for r in removed:
            print(f"    {r}")
    else:
        print("[*] Nothing to remove (already clean).")
    return True


def rebuild():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "indexing"))
    from indexing.ingest_pdfs import process_pdfs_and_ingest
    process_pdfs_and_ingest()


if __name__ == "__main__":
    do_rebuild = "--rebuild" in sys.argv
    if not wipe():
        sys.exit(1)
    if do_rebuild:
        print("\n[*] Rebuilding RAG pipeline...")
        rebuild()
