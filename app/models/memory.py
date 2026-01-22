from dataclasses import dataclass, field
from datetime import datetime
from typing import List

@dataclass
class MemoryItem:
    id: str
    content: str
    embedding: List[float]
    timestamp: datetime
    source: str
    tags: List[str]
    emotional_weight: float
    importance_score: float
    emotion_label: str
    related_memory_ids: List[str] = field(default_factory=list)

