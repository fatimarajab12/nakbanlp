# Nakba RAG Architecture

This document describes the architectural mental model of the RAG system for Nakba testimonies.
**Core Concept:** ChromaDB serves as the vector memory, enabling semantic retrieval from historical documents.

## Directory Structure

```text
nakba-rag/
│
├── Nakba-main/         # Bilingual source data
│   └── data/PDF/       # Arabic/English Nakba testimonies
│       ├── AR/         # Arabic PDFs
│       └── EN/         # English PDFs
│
├── data/               # All STATE lives here
│   ├── chroma_db/      # Multilingual vector memory (ChromaDB)
│   └── chunks/         # Processed bilingual text chunks
│
├── indexing/           # Document processing and embedding
│   ├── ingest_pdfs.py  # Complete pipeline: PDF -> chunks -> vectors
│   ├── pdf_extractor.py # PDF text extraction
│   └── text_chunker.py  # Intelligent text chunking
│
├── retrieval/          # Semantic search
│   └── retriever.py    # Query -> relevant document chunks
│
├── generation/         # Answer generation
│   ├── rag_chain.py    # RAG with retrieved context
│   └── baseline_generator.py # Direct generation (no context)
│
├── evaluation/         # Results and metrics
│   ├── questions.json  # Test questions
│   └── answers_rag/    # Generated answers with sources
│
├── notebooks/          # Interactive experiments
│   └── cross_lingual_rag_experiments.ipynb
│
├── prompts/            # Textual prompts for LLMs
│   └── prompt_template.txt
│
└── config/             # Configuration (YAML)
    ├── openai.yaml     # Model settings
    └── settings.yaml   # Retrieval parameters
```

## 1. The Core Idea
ChromaDB serves as the **vector memory**, storing OpenAI embeddings from Nakba testimonies. This enables semantic retrieval where queries can find relevant historical context.
- It is NOT `ingestion`.
- It is NOT `retrieval`.
- It is the `knowledge base` that powers context-augmented generation.

## 2. Data Flow

### A. Document Ingestion (indexing/)
1. **Source Documents**: `Nakba-main/data/PDF/` (historical testimonies)
2. **Text Extraction**: Extract and clean text from PDF documents
3. **Intelligent Chunking**: Create semantically meaningful text chunks
4. **OpenAI Embedding**: Use `text-embedding-3-large` to create vectors
5. **Vector Storage**: Store in ChromaDB for semantic search

**Important**: The system processes both Arabic and English content simultaneously, enabling cross-lingual retrieval.

### B. Cross-Lingual Retrieval (retrieval/)
- **Input**: Query in Arabic or English (auto-detected)
- **Action**: `retriever.py` performs semantic search across multilingual embeddings
- **Cross-Lingual Matching**: Retrieves relevant chunks from both languages
- **Output**: Ranked list of bilingual chunks with language metadata
- **Note**: Language-agnostic retrieval powered by multilingual embeddings

### C. Language-Aware Generation (generation/)
- **Input**: Query + Retrieved bilingual context
- **Language Detection**: Automatic query language identification
- **Context Integration**: Combines Arabic/English sources for richer answers
- **Language-Appropriate Response**: Generates answers in query language when possible
- **Output**: Grounded answer with source attribution
- **Note**: No direct ChromaDB dependency - works with retrieved text chunks

### D. Cross-Lingual Evaluation (evaluation/)
- **Multilingual Metrics**: Evaluates performance across languages
- **Source Verification**: Checks historical accuracy against primary sources
- **Language Consistency**: Measures response language appropriateness
- **Cross-Lingual Insights**: Identifies patterns across Arabic/English testimonies

## 3. ChromaDB Structure
We use a **single collection** named `nakba_stories` that stores vectors from historical testimonies.

**Data Atom**:
- **ID**: Unique chunk ID (e.g., `ABOU_NAASEH-EN.pdf_chunk_001`)
- **Document**: Original text content from PDF
- **Metadata**:
  - `"source_file"`: Original PDF filename
  - `"chunk_index"`: Position in document
  - `"word_count"`: Chunk size
- **Embedding**: OpenAI text-embedding-3-large vector

**Vector Properties**:
- All chunks exist in same 3072-dimensional vector space
- Semantic similarity enables contextual retrieval
- Metadata supports source attribution and chunk ordering

## 4. System Rules
1. **Separation of Concerns**: Only `indexing` writes to Chroma. `retrieval` only reads. `generation` works with text chunks only.
2. **State Isolation**: All vector data is in `data/chroma_db/`. Source PDFs remain in `Nakba-main/`.
3. **Reproducibility**: If you delete `chroma_db`, you can rebuild it exactly from source PDFs using `indexing/ingest_pdfs.py`.
4. **Test Retrieval First**: Always verify retrieval quality before relying on generation.
5. **Context is Key**: Better retrieval context = better generation accuracy.

## 5. Detailed System Logic (Mental Model)

This section details the specific moments where the code interacts with the vector memory.

### The True Starting Point: Multilingual Indexing
The multilingual ChromaDB is built once and serves as the foundation for all cross-lingual queries.

**1. First Contact (Multilingual Indexing)**
- **Initialize**: `ingest_pdfs.py` creates bilingual processing pipeline
- **Extract**: Process both Arabic and English PDFs simultaneously
- **Multilingual Embeddings**: Use `MultilingualEmbeddingFunction` with `intfloat/multilingual-e5-large`
- **Collection**: Create `nakba_stories` collection for cross-lingual storage
- **The "Red Button" (Ingestion)**: When `collection.upsert()` is called:
    - Text chunks from both languages are embedded together
    - Vectors capture semantic meaning across language boundaries
    - Chroma stores **Multilingual Text + Language Metadata + Cross-lingual Vectors + IDs**
    - Unified index enables language-agnostic semantic search
- **Result**: Bilingual knowledge base ready for cross-lingual retrieval

**2. Second Contact (Semantic Retrieval)**
- **Reconnect**: The `retriever` opens ChromaDB at `data/chroma_db`
- **Embedding Alignment**: Uses same OpenAI embedding model as indexing
- **Semantic Query**: When `collection.query(question)` is called:
    - Query is embedded using OpenAI text-embedding-3-large
    - Chroma finds semantically similar chunks by vector distance
    - Returns top-K matches ranked by relevance
- **Note**: Retrieval uses vector similarity in embedding space

**3. Context-Augmented Generation**
- The `rag_chain` works with retrieved text chunks only (no ChromaDB knowledge)
- Receives relevant context from retriever
- Uses OpenAI GPT with retrieved context for accurate answers
- Creates "Air Gap" between vector storage and language generation

### Summary for Paper/Documentation
> "We implement a RAG architecture for Nakba historical testimonies using OpenAI's embedding and generation models. Source documents are processed, chunked, and indexed into a vector space using text-embedding-3-large. The system enables semantic search for relevant historical context, with generation augmented by retrieved document chunks. This approach provides factually grounded answers to questions about the 1948 Palestinian Nakba, ensuring historical accuracy through direct access to primary source materials."
