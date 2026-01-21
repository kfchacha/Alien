# Aurion Memory Graph - Version 1 (MVP)

## Overview
This is the **first version (v1)** of the Aurion Memory Graph project. It implements a foundational memory system capable of:

- Storing user memories with content, embeddings, emotion scores, and importance scores.
- Retrieving relevant memories based on query input.
- Generating context for a cognitive core, including emotion-aware summaries.
- Tagging memories with keywords for enhanced retrieval.

> This version serves as the baseline for future improvements, including graph relationships, multi-modal context, and more advanced reasoning.

---

## Features in v1
- **Memory Ingestion:** Processes user input into structured `MemoryItem` objects.
- **Emotion & Importance Scoring:** Uses transformer-based emotion classification and keyword-based importance estimation.
- **Memory Storage:** Stores memories in a local vector database (ChromaDB).
- **Query & Retrieval:** Retrieves relevant memories using embeddings, emotion, and importance scoring.
- **Simulation:** Includes a `simulate_conversation.py` script to demonstrate memory storage and retrieval.

---

## Tech Stack
- **Python 3.11**
- **ChromaDB** for vector storage
- **SentenceTransformers** for embeddings
- **Transformers** (`j-hartmann/emotion-english-distilroberta-base`) for emotion classification
- **KeyBERT** for keyword extraction
- **Pydantic** for structured memory objects
- **Docker** (optional for running ChromaDB/Postgres)

---

## Directory Structure
x
