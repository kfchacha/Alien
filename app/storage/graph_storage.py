# app/storage/graph_storage.py
from chromadb import HttpClient, PersistentClient
from app.models.memory import MemoryItem
import os

class MemoryGraphStorage:
    def __init__(self):
        chroma_host = os.getenv("CHROMA_HOST", "localhost")
        chroma_port = os.getenv("CHROMA_PORT", "8000")
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")

        if self._is_remote(chroma_host):
            print(f"🔗 Connecting to remote Chroma at http://{chroma_host}:{chroma_port}")
            self.client = HttpClient(host=chroma_host, port=int(chroma_port))
        else:
            print(f"💾 Using local Chroma persistent storage at {persist_dir}")
            self.client = PersistentClient(path=persist_dir)

        self.collection = self.client.get_or_create_collection("memories")

    def _is_remote(self, host: str) -> bool:
        return host not in ["localhost", "127.0.0.1"]


# app/storage/graph_storage.py

    

    def store_memory(self, memory: MemoryItem):
        """
        Adds memory if it doesn't already exist (semantic deduplication).
        """
        # Step 1 — Search for near-identical memories (within cosine distance threshold)
        existing = self.collection.query(
            query_embeddings=[memory.embedding],
            n_results=3  # check top 3 most similar
        )

        duplicates = []
        if existing and existing.get("documents"):
            for doc, dist in zip(existing["documents"][0], existing["distances"][0]):
                if dist < 0.05:  # almost identical
                    duplicates.append(doc)

        if duplicates:
            print(f"[Duplicate Skipped] '{memory.content}' — similar to existing memory.")
            return  # Skip adding duplicate

        # Step 2 — Safe metadata serialization
        metadata = {
            "type": memory.type,
            "source": memory.source,
            "tags": ", ".join(memory.tags),
            "emotion_label": memory.emotion_label,
            "emotional_weight": float(memory.emotional_weight),
            "importance_score": float(memory.importance_score),
            "timestamp": memory.timestamp.isoformat(),
        }

        # Step 3 — Add new memory
        self.collection.add(
            ids=[memory.id],
            metadatas=[metadata],
            embeddings=[memory.embedding],
            documents=[memory.content],
        )

        print(f"[Stored] {memory.content} | Emotion: {memory.emotion_label} ({memory.emotional_weight:.2f}) | Importance: {memory.importance_score:.2f}")



    def retrieve_memory(self, query_embedding, top_k=5):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
