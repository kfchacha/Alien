# app/models/edge.py
from pydantic import BaseModel

class MemoryEdge(BaseModel):
    from_id: str
    to_id: str
    relation_type: str  # e.g., "temporal", "cause-effect", "thematic"
    weight: float = 1.0  # strength of the connection
