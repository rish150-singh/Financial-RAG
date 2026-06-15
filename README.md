# Financial Visual RAG

A multimodal Retrieval-Augmented Generation (RAG) system for querying financial reports, annual reports, investor presentations, balance sheets, income statements, tables, and charts using visual document understanding and grounded citations.

---

## Overview

Financial documents contain a mixture of:

* Text paragraphs
* Financial tables
* Charts and graphs
* Multi-column layouts
* Complex visual structures

Traditional text-only RAG systems often lose the visual context of these documents.

Financial Visual RAG addresses this problem by combining:

* Visual document parsing
* Multimodal embeddings (ColQwen)
* Vector search with Qdrant
* Conversational memory
* GPT-4o grounded response generation

The system retrieves relevant document pages based on both textual and visual semantics and generates source-grounded answers with page-level citations.

---

## Features

### PDF Ingestion

* Upload financial reports in PDF format
* Automatic page extraction
* High-resolution and low-resolution page rendering
* Raw text extraction using PyMuPDF

### Layout Understanding

* Word-level spatial extraction using Docling
* Bounding-box information for document elements
* Structured page representation

### Visual Embeddings

* ColQwen-based multimodal page embeddings
* Preserves visual structure of:

  * Tables
  * Charts
  * Figures
  * Financial statements

### Vector Database

* Qdrant multivector storage
* Late-interaction retrieval
* Cosine similarity search
* Efficient page-level indexing

### Retrieval-Augmented Generation

* Query embedding generation
* Top-K relevant page retrieval
* Context assembly
* GPT-4o response generation

### Conversational Memory

* Maintains interaction history
* Supports follow-up questions
* Multi-turn financial analysis

### Grounded Responses

Each response contains:

* Generated answer
* Source document references
* Page citations
* Relevant supporting evidence

---

## System Architecture

User Query
↓
Query Embedding (ColQwen)
↓
Qdrant Retrieval
↓
Relevant Financial Pages
↓
Memory Augmentation
↓
GPT-4o Generation
↓
Grounded Response + Citations

### Document Processing Pipeline

PDF Document
↓
PyMuPDF Parsing
↓
Page Images + Raw Text
↓
Docling Layout Analysis
↓
ColQwen Visual Embeddings
↓
Qdrant Storage

---

## Tech Stack

### Frontend

* Streamlit

### Document Processing

* PyMuPDF
* Docling
* Pillow

### Embeddings

* ColQwen
* Hugging Face Transformers
* PyTorch

### Vector Database

* Qdrant

### LLM Layer

* GPT-4o
* LangChain

### Infrastructure

* Python
* UUID
* Base64
* NumPy

---

## Project Structure

```text
Financial-RAG/
│
├── database/
│   ├── schema_database.py
│   └── data_database.py
│
├── embeddings/
│   └── colqwen_embeddings.py
│
├── finalLLM/
│   └── text_generator.py
│
├── memory/
│   └── memory_manager.py
│
├── parsers/
│   └── pdf_parser.py
│
├── pipeline/
│   └── rag_controller.py
│
├── retrievers/
│   └── qdrant_retriever.py
│
├── schemas/
│   └── citation_schemas.py
│
├── index.py
├── requirements.txt
└── README.md
```

---

## Retrieval Workflow

### Step 1

User uploads a financial PDF.

### Step 2

PyMuPDF converts every page into images and extracts textual content.

### Step 3

Docling performs layout analysis and extracts word-level spatial information.

### Step 4

ColQwen generates multimodal embeddings for each page.

### Step 5

Embeddings are stored in Qdrant.

### Step 6

User submits a financial question.

### Step 7

The query is embedded into the same semantic space.

### Step 8

Qdrant retrieves the most relevant document pages.

### Step 9

Retrieved pages are passed to GPT-4o along with conversation history.

### Step 10

The system generates a grounded answer with citations.

---

## Example Queries

* What was the company's net profit in FY2024?
* Compare revenue growth between FY2023 and FY2024.
* What risks are highlighted in the annual report?
* Summarize the balance sheet.
* What trends are shown in the revenue chart?
* Which segment contributed the highest revenue?

---

## Future Improvements

* Exact bounding-box visual citations
* Chart-specific reasoning
* Table-level retrieval
* Multi-document querying
* OCR fallback pipeline
* Hybrid dense + sparse retrieval
* Financial metric extraction
* Knowledge graph integration

---

## Use Cases

* Equity Research
* Financial Analysis
* Investor Relations
* Annual Report Exploration
* Due Diligence
* Corporate Intelligence
* Financial Question Answering

---

##

Rishabh Singh

Built as an exploration of multimodal Retrieval-Augmented Generation systems for financial document understanding using visual embeddings, vector databases, and large language models.
