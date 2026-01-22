# app/context/context_buffer.py
from collections import deque
from typing import List
from app.models.memory import MemoryItem

class ContextBuffer:
    """
    Simple in-memory short-term context buffer (STM).
    Holds the most recent N MemoryItem objects for the session.
    """

    def __init__(self, max_size: int = 20):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)

    def add(self, memory: MemoryItem) -> None:
        """Add a MemoryItem to the STM buffer."""
        self.buffer.append(memory)

    def get_all(self) -> List[MemoryItem]:
        """Return list (oldest->newest) of MemoryItem in STM."""
        return list(self.buffer)

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)
