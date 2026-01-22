# app/ingest/ingest.py
import uuid
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from keybert import KeyBERT
from app.storage.graph_storage import MemoryGraphStorage
from app.models.memory import MemoryItem

class MemoryIngestor:
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.emotion_model = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )
        self.keyword_model = KeyBERT()
        self.storage = MemoryGraphStorage()

    def process_input(self, text: str, type_: str="short-term", source: str="conversation"):
        memory_id = str(uuid.uuid4())

        # Embeddings
        embedding = self.embedding_model.encode(text).tolist()

        # Emotion
        emotions = self.emotion_model(text)[0]
        top_emotion = max(emotions, key=lambda x: x["score"])
        emotion_label = top_emotion["label"]
        emotional_weight = float(top_emotion["score"])

        # Keywords
        keywords = self.keyword_model.extract_keywords(text, top_n=5)
        tags = [k[0] for k in keywords]

        # Importance score: simple + semantic boost
        importance_score = min(1.0, 0.5 + 0.1 * len(tags) + 0.05 * emotional_weight)

        memory = MemoryItem(
            id=memory_id,
            type=type_,
            content=text,
            embedding=embedding,
            timestamp=datetime.utcnow(),
            source=source,
            tags=tags,
            emotional_weight=emotional_weight,
            importance_score=importance_score,
            emotion_label=emotion_label,
            related_memory_ids=[]
        )

        self.storage.store_memory(memory)
        return memory
