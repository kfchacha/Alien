from fastapi import APIRouter
from app.ingestion.ingest import MemoryIngestor
from app.storage.storage import MemoryStorage

router = APIRouter()
ingestor = MemoryIngestor()
storage = MemoryStorage()

@router.post("/memory/store")
def store_memory_endpoint(content: str):
    memory = ingestor.process_input(content)
    storage.store_memory(memory)
    return memory.dict()

@router.get("/memory/query")
def query_memory_endpoint(query: str, top_k: int = 5):
    from app.retrieval.query import retrieve_relevant_memories
    results = retrieve_relevant_memories(query, top_k)
    return results
