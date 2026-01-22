import os
from chromadb import PersistentClient
from chromadb.config import Settings
from app.models.memory import MemoryItem
from typing import List
from datetime import datetime

class MemoryGraphStorage:
    def __init__(self, persist_dir: str = "./data/chroma"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = PersistentClient(path=persist_dir)
        # collection for memories
        try:
            self.collection = self.client.get_collection("aurion_memories")
        except:
            self.collection = self.client.create_collection("aurion_memories")


    def store_memory(self, memory: MemoryItem):
        doc = memory.content
        emb = memory.embedding
        metadata = {
            "id": memory.id,
            "timestamp": memory.timestamp.isoformat(),
            "source": memory.source,
            "tags": ", ".join(memory.tags),  # ✅ Convert list → string
            "emotion": memory.emotion_label,
            "emotional_weight": memory.emotional_weight,
            "importance_score": memory.importance_score,
        }
        self.collection.add(
            ids=[memory.id],
            documents=[doc],
            embeddings=[emb],
            metadatas=[metadata]
        )

   
    def retrieve_relevant_memories(self, query_embedding, top_k=5, recency_threshold_hours=None):
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "embeddings", "metadatas"]
        )

        memories = []
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            # Attach the actual content for downstream readability
            meta["content"] = doc           # ✅ add this line
            meta["embedding"] = None        # optional: to reduce print clutter
            memories.append(meta)
        return memories


    def enrich_graph(self, similarity_threshold=0.85):
        # Placeholder for graph enrichment/deduplication logic
        # Could compute similarity between embeddings, merge related memories
        pass
