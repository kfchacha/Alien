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
        # Prepare Chroma-safe metadata
        metadata = memory.dict()
        metadata.pop("embedding", None)  # remove embedding (vector)

        # Convert datetime → ISO string
        if isinstance(metadata.get("timestamp"), (str, bytes)) is False:
            metadata["timestamp"] = memory.timestamp.isoformat()

        # Ensure lists are stringified (Chroma wants primitive types only)
        for key, value in metadata.items():
            if isinstance(value, (list, dict)):
                metadata[key] = str(value)

        # Add to Chroma
        self.collection.add(
            ids=[memory.id],
            documents=[memory.content],
            metadatas=[metadata],
            embeddings=[memory.embedding],
        )



    def retrieve_memory(self, query_embedding, top_k=5):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
