# Nakba RAG v3

> Multilingual Retrieval-Augmented Generation for Palestinian Oral History

A RAG system for the **Nakba-NLP 2026** workshop that preserves and analyzes Palestinian oral history, providing fact-grounded, cross-lingual answers from the Nakba Archive (Arabic originals and English translations).

---

## Table of Contents
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Scripts & Notebooks](#scripts--notebooks)
- [Evaluation](#evaluation)
- [Tech Stack](#tech-stack)

---

## Key Features

| Feature | Description |
|--------|-------------|
| **Cross-Lingual** | Query in Arabic or English; retrieve relevant context from both languages |
| **E5 Embeddings** | `intfloat/multilingual-e5-large` for unified vector space |
| **Sentence-Aware Chunking** | Preserves narrative context; no mid-sentence cuts |
| **Tabular Metadata** | Story metadata from Excel/CSV (`data/tabular/`) — story_num, themes, category |
| **LangChain** | Retriever + prompt + LLM chain; fallback to direct OpenAI |
| **Archival Accuracy** | Citations required; strict prompt to reduce hallucinations |
| **Robust Storage** | ChromaDB (persistent) + JSON backup (`chroma_backup.json`) |
| **Baseline vs RAG** | Compare generic GPT answers with RAG for 73 evaluation questions |

---

## Quick Start

### Prerequisites
- Python 3.10+
- OpenAI API key
- PDFs in `data/PDF/AR/` and `data/PDF/EN/` (see [Project Structure](#project-structure))

### 1. Install & Configure
```bash
pip install -r requirements.txt
```
Create `.env` in project root:
```
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...   # optional, for Hugging Face
```

### 2. Ingest Data
```bash
python indexing/ingest_pdfs.py
```
Or wipe and rebuild:
```bash
python scripts/wipe_and_rebuild_rag.py --rebuild
```

### 3. Run RAG
**Notebooks** (recommended):
- `notebooks/cross_lingual_rag_demo.ipynb` — bilingual demo
- `notebooks/baseline_vs_rag_test.ipynb` — Baseline vs RAG comparison

**Batch (terminal):**
```bash
python scripts/run_qa_batch.py
```

---

## Project Structure

```
nakbaV2/
├── config/              # openai.yaml, settings.yaml
├── core/                # Pipeline, LangChain helpers
├── data/
│   ├── PDF/             # Source PDFs (AR/EN)
│   ├── chroma_db/       # Vector store (ChromaDB)
│   ├── chunks/          # processed_chunks.jsonl, chroma_backup.json
│   └── tabular/         # Excel/CSV metadata
├── evaluation/
│   ├── questions.json   # 73 test questions
│   └── answers/         # Baseline + RAG results
├── generation/          # RAG chain (LangChain / OpenAI)
├── indexing/            # PDF extract, chunk, ingest
├── notebooks/           # Demos & tests
├── prompts/             # prompt_template.txt
├── retrieval/           # SimpleRetriever, E5 embeddings
├── scripts/             # wipe_and_rebuild, run_qa_batch
└── run_rag_rebuild.py   # One-shot ingest
```

---

## Scripts & Notebooks

### Scripts
| Script | Command | Description |
|--------|---------|-------------|
| Wipe & Rebuild | `python scripts/wipe_and_rebuild_rag.py [--rebuild]` | Delete Chroma + chunks; optionally rebuild |
| QA Batch | `python scripts/run_qa_batch.py` | RAG on all 73 questions → `data/qa_test_results.json` |
| Rebuild | `python run_rag_rebuild.py` | Ingest PDFs into Chroma |

### Notebooks
| Notebook | Description |
|----------|-------------|
| `cross_lingual_rag_demo.ipynb` | Bilingual AR/EN RAG demo |
| `baseline_vs_rag_test.ipynb` | Baseline vs RAG for all questions → `evaluation/answers/results.json` |
| `multilingual_pipeline_test.ipynb` | E5 embedding & retrieval test |

### Export Report
```bash
python -m jupyter nbconvert --to html notebooks/baseline_vs_rag_test.ipynb --output baseline_vs_rag_report.html
```
Then open in browser → Ctrl+P → Save as PDF.

---

## Evaluation

- **Questions**: `evaluation/questions.json` (73 AR + EN)
- **Results**: `evaluation/answers/results.json` — question, baseline_answer, rag_answer, rag_sources
- **RAG-only**: `data/qa_test_results.json` (from `run_qa_batch.py`)

---

## Tech Stack

- **Embeddings**: `intfloat/multilingual-e5-large` (sentence-transformers)
- **Vector DB**: ChromaDB (persistent)
- **LLM**: OpenAI GPT-4o (LangChain or direct API)
- **Metadata**: Tabular Excel/CSV
