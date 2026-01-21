import chromadb
from sqlalchemy import create_engine, Table, Column, String, Float, DateTime, MetaData
from app.models.memory import MemoryItem

# Initialize Chroma client
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="memory_graph")

# PostgreSQL connection
engine = create_engine("postgresql+psycopg2://aurion:secret@localhost:5432/memory_graph")
metadata = MetaData()

memory_table = Table(
    "memories",
    metadata,
    Column("id", String, primary_key=True),
    Column("type", String),
    Column("content", String),
    Column("timestamp", DateTime),
    Column("source", String),
    Column("tags", String),
    Column("emotional_weight", Float),
    Column("importance_score", Float),
)

metadata.create_all(engine)

class MemoryStorage:
    def store_memory(self, memory: MemoryItem):
        # --- Store embedding in Chroma ---
        
        collection.add(
            documents=[memory.content],
            metadatas=[{
                "id": memory.id,
                "tags": ", ".join(memory.tags),  # ✅ Convert list to string
                "emotional_weight": float(memory.emotional_weight),
                "importance_score": float(memory.importance_score),
                "timestamp": str(memory.timestamp)
            }],
            ids=[memory.id],
            embeddings=[memory.embedding]
        )


        # --- Store metadata in Postgres ---
        with engine.begin() as conn:
            conn.execute(
                memory_table.insert().values(
                    id=memory.id,
                    type=memory.type,
                    content=memory.content,
                    timestamp=memory.timestamp,
                    source=memory.source,
                    tags=",".join(memory.tags),
                    emotional_weight=memory.emotional_weight,
                    importance_score=memory.importance_score
                )
            )

    def retrieve_memory(self, query_embedding, top_k=5):
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results
