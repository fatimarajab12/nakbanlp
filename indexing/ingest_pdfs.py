"""
Pipeline to process PDFs and ingest into Chroma with improved metadata
"""

import os
import json
import chromadb
import yaml
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from pdf_extractor import PDFTextExtractor
from text_chunker import TextChunker
from tabular_metadata import get_tabular_store

# Configuration
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CONFIG_PATH = ROOT / "config" / "openai.yaml"
PDF_DIRS = {
    "en": ROOT / "data" / "PDF" / "EN" / "NakbaENStories",
    "ar": ROOT / "data" / "PDF" / "AR" / "NakbaARStories",
}

CHROMA_DB_DIR = ROOT / "data" / "chroma_db"
COLLECTION_NAME = "nakba_stories_v3" 
OUTPUT_CHUNKS_FILE = ROOT / "data" / "chunks" / "processed_chunks.jsonl"
MODEL_NAME = "intfloat/multilingual-e5-large"

def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)

class MultilingualE5EmbeddingFunction:
    """Custom embedding function using local multilingual-e5-large"""
    def __init__(self, model_name=MODEL_NAME):
        print(f"[*] Loading local embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
    def __call__(self, input: list[str]) -> list[list[float]]:
        # E5: "passage: " for indexing, "query: " for search
        texts = [f"passage: {t}" for t in input]
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, *args, **kwargs):
        """Single-query embedding. Chroma expects a list of one vector (Sequence[Sequence[float]])."""
        text = kwargs.get("input") or (args[0] if args else "")
        if isinstance(text, list):
            text = text[0] if text else ""
        return self([text or " "])

    def name(self):
        return "MultilingualE5"

def process_pdfs_and_ingest():
    """
    Main pipeline:
    1. Extract PDFs
    2. Chunk with overlap and improved metadata
    3. Ingest into Persistent Chroma
    """
    
    print("=" * 70)
    print("NAKBA RAG PIPELINE v3: PDF -> Chunks -> Persistent Chroma")
    print("=" * 70)
    
    # Step 1: Initialize components
    print("\n[1] Initializing components...")
    extractor = PDFTextExtractor()
    chunker = TextChunker(chunk_size=300, overlap=50)
    
    config = load_config()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[-] OPENAI_API_KEY not found in .env")
        return
    
    print("[+] Components ready")
    
    # Step 2: Extract PDFs
    print("\n[2] Extracting text from PDFs...")
    all_documents = []
    
    for lang, pdf_dir in PDF_DIRS.items():
        if pdf_dir.exists():
            print(f"\n  Processing {lang.upper()} PDFs in {pdf_dir.name}...")
            docs = extractor.extract_from_directory(str(pdf_dir))
            all_documents.extend(docs)
            print(f"  [+] {len(docs)} PDFs extracted")
        else:
            print(f"  [!] Directory not found: {pdf_dir}")
    
    if not all_documents:
        print("[-] No PDFs found to process")
        return
    
    print(f"\n[+] Total documents extracted: {len(all_documents)}")

    # Step 2b: Enrich with tabular metadata (categorized + annotations)
    try:
        tabular = get_tabular_store()
        for doc in all_documents:
            source = doc.get("source_file", "")
            doc["story_num"] = tabular.get_story_num_from_source(source)
            doc["metadata"] = tabular.merge_into_document_metadata(source, doc.get("metadata", {}))
        print("\n[+] Tabular metadata applied (story_num, themes, annotations)")
    except Exception as e:
        print(f"\n[!] Tabular metadata skipped: {e}")

    # Step 3: Chunk documents
    print("\n[3] Creating chunks with sentence-aware chunking and rich metadata...")
    all_chunks = []
    
    for doc in all_documents:
        # Pass the whole doc object which now contains rich metadata from PDFExtractor
        chunks = chunker.create_chunks_with_metadata(doc, chunk_type="sentences")
        all_chunks.extend(chunks)
        print(f"  {doc['source_file']}: {len(chunks)} chunks")
    
    print(f"\n[+] Total chunks created: {len(all_chunks)}")
    
    # Step 4: Save chunks to file
    print("\n[4] Saving chunks to file...")
    OUTPUT_CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    with open(OUTPUT_CHUNKS_FILE, 'w', encoding='utf-8') as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    
    print(f"[+] Chunks saved to {OUTPUT_CHUNKS_FILE}")
    
    # Step 5: Ingest into Chroma
    print("\n[5] Ingesting chunks into Chroma...")

    # Create directory if it doesn't exist
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    
    # Try PersistentClient with explicit settings
    try:
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=str(CHROMA_DB_DIR),
            settings=Settings(allow_reset=True, is_persistent=True)
        )
    except Exception as e:
        print(f"  [!] PersistentClient failed: {e}")
        print("  Using ephemeral ChromaDB client as fallback")
        client = chromadb.EphemeralClient()
    
    # Using local multilingual-e5-large embeddings
    embedding_function = MultilingualE5EmbeddingFunction()
    
    # Reset collection if exists to ensure clean start
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"  Deleted existing collection: {COLLECTION_NAME}")
    except:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    
    print(f"  Created collection: {COLLECTION_NAME}")
    
    # Prepare data for Chroma
    ids = []
    documents = []
    metadatas = []
    
    for chunk in all_chunks:
        ids.append(chunk['chunk_id'])
        documents.append(chunk['text'])
        
        # Clean metadata to ensure no None values (Chroma doesn't allow them)
        raw_meta = chunk['metadata']
        clean_meta = {k: (v if v is not None else "") for k, v in raw_meta.items()}
        metadatas.append(clean_meta)
    
    # Batch upsert into Chroma
    batch_size = 50
    total = len(ids)
    
    for i in range(0, total, batch_size):
        end = min(i + batch_size, total)
        print(f"  Ingesting {i} to {end}...")
        
        collection.upsert(
            ids=ids[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end]
        )
    
    print(f"\n[+] Successfully ingested {total} chunks into Chroma")
    
    # Save a backup of the collection data for reliability
    BACKUP_FILE = ROOT / "data" / "chunks" / "chroma_backup.json"
    backup_data = {
        "ids": ids,
        "documents": documents,
        "metadatas": metadatas
    }
    with open(BACKUP_FILE, 'w', encoding='utf-8') as f:
        json.dump(backup_data, f, ensure_ascii=False, indent=2)
    print(f"[+] Backup saved to {BACKUP_FILE}")
    
    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"\n[+] Total documents processed: {len(all_documents)}")
    print(f"[+] Total chunks created: {len(all_chunks)}")
    print(f"[+] Collection: {COLLECTION_NAME}")
    print(f"[+] ChromaDB location: {CHROMA_DB_DIR}")

if __name__ == "__main__":
    try:
        process_pdfs_and_ingest()
    except Exception as e:
        print(f"\n[-] Pipeline error: {e}")
        import traceback
        traceback.print_exc()
