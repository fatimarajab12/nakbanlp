# Nakba RAG v3

> Multilingual Retrieval-Augmented Generation for Palestinian Oral History

A RAG system for the **Nakba-NLP 2026** workshop that preserves and analyzes Palestinian oral history, providing fact-grounded, cross-lingual answers from the Nakba Archive (Arabic originals and English translations).

---

## Table of Contents

- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Metadata](#metadata)
- [Scripts & Notebooks](#scripts--notebooks)
- [Evaluation](#evaluation)
- [Tech Stack](#tech-stack)

---

## Key Features

| Feature | Description |
|--------|-------------|
| **Cross-Lingual** | Query in Arabic or English; retrieve relevant context from both languages |
| **E5 Embeddings** | `intfloat/multilingual-e5-large` — loaded once in the retriever |
| **Sentence-Aware Chunking** | Chunking preserves sentence boundaries; no mid-sentence cuts |
| **Tabular Metadata** | Story metadata from Excel/CSV (`data/tabular/`) — story_num, themes, category |
| **LangChain** | Retriever + prompt + LLM; fallback to direct OpenAI API |
| **Archival Accuracy** | Citations required; strict prompt to reduce hallucinations |
| **ChromaDB + Backup** | Persistent ChromaDB storage + JSON backup (`chroma_backup.json`) |
| **Baseline vs RAG** | Compare generic GPT answers with RAG on evaluation questions (with retry on rate limit 429) |

---

## Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key
- PDFs in `data/PDF/AR/` and `data/PDF/EN/`

### 1. Install & Configure

```bash
pip install -r requirements.txt
```

Create `.env` in the project root:

```
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...   # optional (Hugging Face)
```

### 2. Ingest Data

Run all commands from the project root.

```bash
python indexing/ingest_pdfs.py
```

Or wipe and rebuild:

```bash
python scripts/wipe_and_rebuild_rag.py --rebuild
```

### 3. Run RAG

**Notebooks (recommended):**

| Notebook | Description |
|----------|-------------|
| `notebooks/cross_lingual_rag_demo.ipynb` | Bilingual AR/EN demo |
| `notebooks/baseline_vs_rag_test.ipynb` | Baseline vs RAG (all questions) |
| `notebooks/baseline_vs_rag_test_ar.ipynb` | Same comparison — Arabic questions only |
| `notebooks/baseline_vs_rag_test_en.ipynb` | Same comparison — English questions only |
| `notebooks/multilingual_pipeline_test.ipynb` | E5 embedding and retrieval test |

**From the terminal (batch):**

```bash
python scripts/run_qa_batch.py
```

---

## Project Structure

```
nakbaV2/
├── config/                 # openai.yaml, settings
├── core/                   # Central config and LangChain helpers
│   └── config.py           # load_config(), ROOT, CONFIG_PATH
├── data/
│   ├── PDF/                # Source PDFs (AR/, EN/)
│   ├── chroma_db/          # ChromaDB store
│   ├── chunks/             # processed_chunks.jsonl, chroma_backup.json
│   └── tabular/            # Excel/CSV metadata
├── evaluation/
│   ├── questions.json      # Evaluation questions (AR+EN)
│   ├── questions_ar_test.json
│   ├── questions_en_test.json
│   └── answers/            # results.json, results_ar.json, results_en.json
├── generation/             # RAG chain (LangChain / OpenAI)
├── indexing/               # PDF extraction, chunking, ingest
├── notebooks/              # Demos and tests
├── prompts/                # prompt_template.txt
├── retrieval/              # SimpleRetriever, E5 (query/passage prefix)
├── scripts/                # wipe_and_rebuild, run_qa_batch
└── run_rag_rebuild.py      # One-shot ingest
```

---

## Metadata

Metadata describes each story and each chunk. It is **extracted from three places** and merged during ingest, then stored with every chunk in Chroma and used for citations and (optionally) filtering.

### 1. Where metadata comes from

| Source | Location | What it provides |
|--------|----------|------------------|
| **Excel (tabular)** | `data/tabular/` | Story-level labels: themes, category, dominant, locations, emotional tone, and any columns from the two Excel files. This is the main descriptive metadata. |
| **PDF extractor** | `indexing/pdf_extractor.py` | Light text-based hints: document_type (Story/Testimony), time_periods (years in text), has_dialogue. themes/locations/emotional_tone from PDF are left empty and filled from Excel. |
| **Pipeline (chunker)** | `indexing/text_chunker.py` | Per-chunk identity and counts: source (PDF filename), chunk_id, chunk_index, word_count, language, year (from chunk text), and context string. |

**Excel files used**

- **`data/tabular/categorized_stories_dominant_ruled.xlsx`** — Loaded by story number (1–20). All columns (except the story-number column) become metadata keys (lowercased, spaces → underscores). Used for category, dominant theme, and similar fields.
- **`data/tabular/Nakba-Annotations_for testing.xlsx`** — Same idea, but every key is prefixed with **`annot_`** so it does not clash with the first file. Used for evaluation/testing annotations.

**Linking PDFs to Excel**

The pipeline derives a **story number** (1–8) from each PDF filename (e.g. `_3` in `DAOUD_3.pdf`, or stem names like `shehabi`, `daoud`, `jomaa`). That number is used to look up the row in both Excel files. Code: `indexing/tabular_metadata.py` (`_story_num_from_source`, `SOURCE_STEM_TO_STORY`).

### 2. How it's extracted (ingest flow)

1. **Extract PDFs** — `pdf_extractor.py` reads each PDF and adds `extract_nakba_metadata()` (document_type, time_periods, has_dialogue, etc.) into the document's `metadata`.
2. **Merge Excel** — `ingest_pdfs.py` loads the tabular store and, for each document, calls `tabular.merge_into_document_metadata(source_file, doc["metadata"])`. Excel columns (and `story_num`) are merged into the document; Excel overwrites when the same key exists.
3. **Chunk** — `text_chunker.create_chunks_with_metadata()` splits the text and, for each chunk, builds metadata: pipeline fields (source, chunk_id, language, chunk_index, word_count, year, context) plus all fields from the document's merged metadata (themes, location, emotional_tone, category, dominant, annot_*, etc.).
4. **Store** — Each chunk's `metadata` is cleaned (no `None` values) and sent to Chroma with the chunk text; the same metadata is in `data/chunks/processed_chunks.jsonl` and `chroma_backup.json`.

### 3. Fields summary

| Field | From | Used in RAG |
|-------|------|-------------|
| `source` | Pipeline (PDF filename) | Yes — citations and context |
| `chunk_id` | Pipeline (e.g. `DAOUD_3.pdf_chunk_001`) | Yes — chunk identity in results |
| `language` | Pipeline (detected) | Optional |
| `story_num` | Excel + pipeline (from filename) | Optional — filtering/display |
| `themes`, `location`, `emotional_tone`, `category`, `dominant`, `annot_*` | Excel (and any from PDF if present) | Optional — filtering or display |

RAG responses today use **only** `source` and `chunk_id` for citations; the rest are available in the retrieved metadata for filtering or UI.

### 4. Code references

- **Tabular load and merge:** `indexing/tabular_metadata.py` — `TabularMetadataStore`, `get_tabular_store()`, `merge_into_document_metadata()`
- **PDF metadata:** `indexing/pdf_extractor.py` — `extract_nakba_metadata()`
- **Chunk metadata:** `indexing/text_chunker.py` — `create_chunks_with_metadata()`
- **Ingest and Chroma:** `indexing/ingest_pdfs.py` — steps 2b (tabular merge) and 5 (Chroma add with metadatas)
- **Retrieval use:** `generation/rag_chain.py` — formats context and `sources` / `chunk_ids` from `doc.metadata`

---

## Scripts & Notebooks

### Scripts

| Script | Command | Description |
|--------|---------|-------------|
| Wipe & Rebuild | `python scripts/wipe_and_rebuild_rag.py [--rebuild]` | Remove Chroma + chunks; optionally rebuild |
| QA Batch | `python scripts/run_qa_batch.py` | RAG on all questions → `data/qa_test_results.json` |
| Rebuild | `python run_rag_rebuild.py` | Ingest PDFs into Chroma |

### Export report from notebook

```bash
python -m jupyter nbconvert --to html notebooks/baseline_vs_rag_test.ipynb --output baseline_vs_rag_report.html
```

Then open the file in a browser → Ctrl+P → Save as PDF.

---

## Evaluation

- **Questions:** `evaluation/questions.json` (AR+EN), `questions_ar_test.json`, `questions_en_test.json`
- **Results:** `evaluation/answers/results.json` — question, baseline_answer, rag_answer, rag_sources
- **RAG-only (batch):** `data/qa_test_results.json` (from `run_qa_batch.py`)

---

## Tech Stack

- **Embeddings:** `intfloat/multilingual-e5-large` (sentence-transformers); use `prefix`: `"query"` for queries and `"passage"` for ingest
- **Vector store:** ChromaDB (persistent)
- **LLM:** OpenAI GPT-4o (via LangChain or direct API)
- **Central config:** `core/config.py` — `load_config()` from `config/openai.yaml`
