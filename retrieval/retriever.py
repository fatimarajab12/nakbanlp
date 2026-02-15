import chromadb
import json
import os
import re
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config

CHROMA_DB_DIR = ROOT / "data" / "chroma_db"
BACKUP_FILE = ROOT / "data" / "chunks" / "chroma_backup.json"
MODEL_NAME = "intfloat/multilingual-e5-large"


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for better matching"""
    # Normalize Alef forms
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    
    # Remove diacritics (tashkeel)
    arabic_diacritics = re.compile(r"[\u064B-\u065F]")
    text = arabic_diacritics.sub('', text)
    
    return text

class MultilingualE5EmbeddingFunction:
    """E5 embedding function. Use prefix='query' for retrieval, prefix='passage' for indexing."""
    def __init__(self, model_name=MODEL_NAME, prefix: str = "query"):
        self.prefix = prefix
        print(f"[*] Loading local embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:
        texts = [f"{self.prefix}: {t}" for t in input]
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


_simple_retriever_cache = {}

class SimpleRetriever:
    """Simple retriever with robust fallback support using local Multilingual-E5"""

    def __init__(self, collection_name="nakba_stories_v3"):
        global _simple_retriever_cache
        if collection_name in _simple_retriever_cache:
            _cached = _simple_retriever_cache[collection_name]
            self.config = _cached.config
            self.embedding_function = _cached.embedding_function
            self.client = _cached.client
            self.collection = _cached.collection
            return
        self.config = load_config()
        self.embedding_function = MultilingualE5EmbeddingFunction()
        
        # Robust initialization
        try:
            # Try persistent storage first
            self.client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
            # Use get_or_create to avoid "already exists" or "not found" errors
            self.collection = self.client.get_or_create_collection(
                name=collection_name, 
                embedding_function=self.embedding_function
            )
            # Ensure Chroma uses an ef that has embed_query (collection may have been created with an older instance)
            _ef = getattr(self.collection, "_embedding_function", None) or getattr(self.collection, "embedding_function", None)
            if _ef is not None and not hasattr(_ef, "embed_query"):
                _ef.embed_query = self.embedding_function.embed_query

            # Check if collection is empty
            if self.collection.count() == 0:
                print(f"Persistent collection {collection_name} is empty. Loading from backup...")
                self._load_from_backup()
            else:
                print(f"Loaded persistent collection: {collection_name} ({self.collection.count()} chunks)")
            _simple_retriever_cache[collection_name] = self
        except Exception as e:
            print(f"Persistent storage error: {e}. Falling back to In-Memory mode.")
            self.client = chromadb.EphemeralClient()
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            _ef = getattr(self.collection, "_embedding_function", None) or getattr(self.collection, "embedding_function", None)
            if _ef is not None and not hasattr(_ef, "embed_query"):
                _ef.embed_query = self.embedding_function.embed_query
            self._load_from_backup()
        _simple_retriever_cache[collection_name] = self

    def _load_from_backup(self):
        if not BACKUP_FILE.exists():
            print(f"No backup file found at {BACKUP_FILE}")
            return
        
        try:
            with open(BACKUP_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            print(f"Loading {len(data['ids'])} chunks from backup into memory...")
            # Use upsert instead of add to be safer
            self.collection.upsert(
                ids=data['ids'],
                documents=data['documents'],
                metadatas=data['metadatas']
            )
            print("Backup loaded successfully.")
        except Exception as e:
            print(f"Error loading backup: {e}")
    
    def retrieve(self, query, top_k=5, filters=None):
        """Retrieve using embeddings with metadata filters and Arabic normalization"""
        processed_query = normalize_arabic(query)
        # Embed ourselves so we control format (Chroma expects list of vectors)
        query_embedding = self.embedding_function([processed_query])
        if not query_embedding:
            return []
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=filters if filters else None,
            include=["documents", "metadatas", "distances"]
        )
        
        chunks = []
        if not results['documents'] or not results['documents'][0]:
            return chunks
            
        for i in range(len(results['documents'][0])):
            chunks.append({
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "relevance_score": 1.0 - results['distances'][0][i]
            })
        
        return chunks

def retrieve(query, top_k=5):
    """Compatibility function for existing calls"""
    retriever = SimpleRetriever()
    return retriever.retrieve(query, top_k=top_k)
