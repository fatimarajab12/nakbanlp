"""
PDF Text Extraction and Processing with Structural Awareness
Specialized for Arabic and English Nakba testimonies.
"""

import fitz  # PyMuPDF
import re
from pathlib import Path
from typing import Dict, List, Any


class PDFTextExtractor:
    """Extract and process text from PDF files with structural and cultural awareness"""
    
    def __init__(self):
        self.dialect_map = {
            "يللي": "الذي",
            "شو": "ما",
            "بدي": "أريد",
            "هون": "هنا",
            "هيك": "هكذا",
            "إجا": "جاء",
            "عم": "يقوم بـ",
            "رح": "سوف",
            "ما في": "لا يوجد",
            "كتير": "كثيراً",
            "هلق": "الآن",
            "منشان": "لأجل",
        }
        
    def extract_arabic_pdf(self, file_path: str) -> str:
        """
        Enhanced extraction for Arabic PDFs maintaining flow and block order
        """
        try:
            doc = fitz.open(file_path)
            text = ""
            
            for page in doc:
                # Extract text as blocks to maintain structure
                blocks = page.get_text("blocks")
                
                # Sort blocks by position: y (top to bottom), then x (right to left for Arabic)
                # Note: block[0]=x0, block[1]=y0, block[2]=x1, block[3]=y1, block[4]=text
                blocks.sort(key=lambda b: (b[1], -b[0]))  
                
                for block in blocks:
                    block_text = block[4].strip()
                    if block_text:
                        # Basic cleaning of the block text
                        block_text = re.sub(r'\s+', ' ', block_text)
                        text += block_text + "\n\n"
            
            doc.close()
            return text
        except Exception as e:
            print(f"[!] Error in extract_arabic_pdf for {file_path}: {e}")
            return ""

    def extract_text_with_structure(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text while preserving narrative structure and metadata
        """
        path = Path(file_path)
        raw_text = self.extract_arabic_pdf(file_path)
        
        # Detect language
        language = self.detect_language(raw_text)
        
        # Clean and preserve dialect if Arabic
        processed_text = self.clean_text(raw_text)
        if language in ["ar", "mixed"]:
            processed_text = self.preserve_palestinian_dialect(processed_text)
            processed_text = self.normalize_arabic(processed_text)

        # Extract basic structure
        lines = processed_text.split('\n\n')
        title = lines[0] if lines else path.stem
        author = "Unknown"
        if len(lines) > 1 and ("By" in lines[1] or "بقلم" in lines[1]):
            author = lines[1].replace("By", "").replace("بقلم:", "").replace("بقلم", "").strip()

        # Rich Metadata Extraction
        nakba_metadata = self.extract_nakba_metadata(processed_text, path.name)

        return {
            "title": title,
            "author": author,
            "text": processed_text,
            "language": language,
            "source_file": path.name,
            "source_path": str(path),
            "metadata": nakba_metadata,
            "text_length": len(processed_text.split())
        }

    def preserve_palestinian_dialect(self, text: str) -> str:
        """
        Maintain Palestinian dialect while adding standard Arabic equivalents for better search
        """
        for dialect, standard in self.dialect_map.items():
            # Use regex to replace whole words only
            pattern = r'\b' + re.escape(dialect) + r'\b'
            text = re.sub(pattern, f"{dialect} ({standard})", text)
        return text

    def extract_nakba_metadata(self, text: str, filename: str) -> Dict[str, Any]:
        """
        Minimal metadata from text only. themes, locations, emotional_tone come from
        tabular data (per story) in the ingest pipeline, not from keyword lists here.
        """
        metadata = {
            "document_type": "Testimony" if any(w in text for w in ["شهادة", "testimony", "interview", "مقابلة"]) else "Story",
            "time_periods": re.findall(r'\b(19\d{2}|20\d{2})\b', text),
            "locations": [],
            "themes": [],
            "emotional_tone": "",
            "has_dialogue": "True" if any(c in text for c in ["\"", "«", "»", " -"]) else "False"
        }
        return metadata

    def detect_language(self, text: str) -> str:
        arabic_pattern = re.compile(r'[\u0600-\u06FF]')
        english_pattern = re.compile(r'[a-zA-Z]')
        
        arabic_count = len(arabic_pattern.findall(text))
        english_count = len(english_pattern.findall(text))
        
        if arabic_count > english_count * 2: return "ar"
        if english_count > arabic_count * 2: return "en"
        return "mixed"

    def clean_text(self, text: str) -> str:
        text = re.sub(r'--- Page \d+ ---', '', text)
        text = re.sub(r'\n\n+', '\n\n', text)
        return text.strip()

    def normalize_arabic(self, text: str) -> str:
        # Subtle normalization to preserve meaning
        arabic_diacritics = re.compile(r"[\u064B-\u065F]")
        text = arabic_diacritics.sub('', text)
        return text

    def extract_from_directory(self, directory_path: str) -> List[Dict]:
        pdf_path = Path(directory_path)
        documents = []
        
        for pdf_file in sorted(pdf_path.glob("**/*.pdf")):
            print(f"Extracting Structurally: {pdf_file.name}...")
            doc_data = self.extract_text_with_structure(str(pdf_file))
            documents.append(doc_data)
            print(f"  [+] {doc_data['text_length']} words extracted with rich metadata")
        
        return documents


if __name__ == "__main__":
    extractor = PDFTextExtractor()
    # Test logic can be added here
