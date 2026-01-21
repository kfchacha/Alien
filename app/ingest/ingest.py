# app/ingest/ingest.py
import uuid
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from keybert import KeyBERT
from app.storage.storage import MemoryStorage
from app.models.memory import MemoryItem

# Initialize models
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)
keyword_model = KeyBERT()

storage = MemoryStorage()

class MemoryIngestor:
    def __init__(self):
        self.embedding_model = embedding_model
        self.emotion_model = emotion_model
        self.keyword_model = keyword_model
        self.storage = storage

    def process_input(self, text: str, type_: str = "short-term", source: str = "conversation"):
        memory_id = str(uuid.uuid4())

        # Embedding
        embedding = self.embedding_model.encode(text).tolist()

        # Emotion detection
        emotion_scores = self.emotion_model(text)[0]
        top_emotion = max(emotion_scores, key=lambda x: x["score"])
        emotion_label = top_emotion["label"]
        emotional_weight = float(top_emotion["score"])

        # Keywords / tags
        keywords = self.keyword_model.extract_keywords(text, top_n=5)
        tags = [k[0] for k in keywords]

        # Importance score: simple normalized formula
        importance_score = min(1.0, 0.5 + 0.1 * len(tags))

        # Create MemoryItem
        
# Correct — include emotion_label in the constructor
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
            emotion_label=emotion_label   # << must pass here
        )

        
        # Store memory
        self.storage.store_memory(memory)

        return memory

    def get_embedding(self, text: str):
        return self.embedding_model.encode(text).tolist()
