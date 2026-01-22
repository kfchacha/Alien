# app/models/memory.py
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class MemoryItem(BaseModel):
    id: str
    type: str  # short-term / long-term
    content: str
    embedding: list
    timestamp: datetime
    source: str
    tags: List[str]
    emotional_weight: float
    importance_score: float
    emotion_label: str
    related_memory_ids: Optional[List[str]] = []  # Graph edges
