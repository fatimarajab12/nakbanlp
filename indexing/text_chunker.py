"""
Text Chunking using LangChain
Splits documents into semantic chunks with overlap for better RAG,
with specialized support for Arabic and English Nakba stories.
"""

from typing import List, Dict
import re
from pathlib import Path
import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add root to path to import constants
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from core.constants import SYSTEM_SETTINGS
except ImportError:
    SYSTEM_SETTINGS = {'MAX_CHUNK_SIZE': 300, 'MIN_CHUNK_SIZE': 50}


def _str_from_themes(themes) -> str:
    """Normalize themes from list or string for metadata."""
    if themes is None:
        return ""
    if isinstance(themes, str):
        return themes.strip()
    if isinstance(themes, list):
        return ", ".join(str(t).strip() for t in themes if t)
    return str(themes).strip()


class TextChunker:
    """Advanced text splitter for Nakba stories using LangChain"""
    
    def __init__(self, chunk_size: int = None, overlap: int = 50):
        """
        Initialize chunker with LangChain splitters
        
        Args:
            chunk_size: Target words per chunk
            overlap: Words to overlap between chunks
        """
        self.chunk_size = chunk_size or SYSTEM_SETTINGS.get('MAX_CHUNK_SIZE', 300)
        self.overlap = overlap
        
        # Specialized Arabic Splitter
        self.ar_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            length_function=lambda x: len(x.split()), # Count by words
            separators=[
                "\n\n",       # Paragraphs
                "\n",         # Lines
                ". ",         # Sentences
                "؟ ",         # Arabic question mark
                "! ",         # Exclamation
                "، ",         # Arabic comma
                " ",          # Spaces
                "",
            ]
        )
        
        # Specialized English Splitter
        self.en_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            length_function=lambda x: len(x.split()), # Count by words
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                ", ",
                " ",
                "",
            ]
        )

    def create_chunks_with_metadata(
        self, 
        document: Dict,
        chunk_type: str = "auto"
    ) -> List[Dict]:
        """
        Create chunks from document using LangChain splitters with improved metadata
        """
        text = document["text"]
        doc_lang = document.get("language", "unknown")
        
        # Detect language if unknown
        if doc_lang == "unknown" or doc_lang == "mixed":
            doc_lang = "ar" if self._is_arabic(text) else "en"
            
        # Select splitter
        splitter = self.ar_splitter if doc_lang == "ar" else self.en_splitter
        
        # Perform splitting
        chunks = splitter.split_text(text)
        
        chunk_dicts = []
        doc_source = document.get("source_file", "Unknown")
        
        for i, chunk in enumerate(chunks):
            chunk_dict = {
                "chunk_id": f"{doc_source}_chunk_{i+1:03d}",
                "text": chunk,
                "metadata": {
                    "source": doc_source,
                    "language": doc_lang,
                    "chunk_index": i + 1,
                    "word_count": len(chunk.split()),
                    "year": str(self._extract_year_improved(chunk) or document.get("year") or ""),
                    "location": _str_from_themes(document.get("metadata", {}).get("location") or document.get("metadata", {}).get("locations")) or str(document.get("location") or ""),
                    "context": f"Story from {doc_source} in {doc_lang}",
                    # Rich metadata from document (incl. tabular when available)
                    "document_type": document.get("metadata", {}).get("document_type", ""),
                    "themes": _str_from_themes(document.get("metadata", {}).get("themes")),
                    "emotional_tone": document.get("metadata", {}).get("emotional_tone", ""),
                    "author": document.get("author", "Unknown"),
                    "story_num": str(document.get("story_num") or ""),
                }
            }
            meta = chunk_dict["metadata"]
            for k, v in document.get("metadata", {}).items():
                if v is None or (isinstance(v, float) and (v != v)):
                    continue
                if k in ("category", "dominant") or (isinstance(k, str) and k.startswith("annot_")):
                    meta[k] = " | ".join(str(x) for x in v) if isinstance(v, list) else str(v)
            chunk_dicts.append(chunk_dict)
        
        return chunk_dicts

    def _is_arabic(self, text: str) -> bool:
        """Detect if text is primarily Arabic"""
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        return arabic_chars > len(text) * 0.3

    def _extract_year_improved(self, text):
        """Improved year extraction for 1948 context"""
        # Look for years between 1900 and 1960
        years = re.findall(r'\b(19[0-5][0-9])\b', text)
        if years:
            # Prioritize 1948 if multiple years found
            if "1948" in years:
                return "1948"
            return years[0]
        return ""


if __name__ == "__main__":
    # Test chunking
    chunker = TextChunker(chunk_size=100, overlap=20)
    
    test_text_ar = "كانت حيفا مدينة جميلة جداً قبل عام 1948. " * 10
    test_doc_ar = {"text": test_text_ar, "source_file": "test_ar.pdf", "language": "ar"}
    
    chunks_ar = chunker.create_chunks_with_metadata(test_doc_ar)
    print(f"Created {len(chunks_ar)} Arabic chunks")
    if chunks_ar:
        print(f"First Arabic chunk metadata: {chunks_ar[0]['metadata']}")
