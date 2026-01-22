# app/retrieval/query.py
from app.storage.graph_storage import MemoryGraphStorage
from app.ingest.ingest import SentenceTransformer

class MemoryRetriever:
    def __init__(self):
        self.storage = MemoryGraphStorage()
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    def retrieve_relevant_memories(self, query_text, top_k=5):
        query_embedding = self.embedding_model.encode(query_text).tolist()
        results = self.storage.retrieve_memory(query_embedding, top_k=top_k*2)

        candidates = []
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i]
            sim_score = 1 - float(results['distances'][0][i])
            importance = float(meta.get("importance_score", 0.5))
            emotion_weight = float(meta.get("emotional_weight", 0.5))
            emotion_label = meta.get("emotion_label", "neutral")

            if emotion_label.lower() in ["anger", "sadness", "fear", "disgust", "stress"]:
                emotion_weight *= 0.7

            final_score = 0.6 * sim_score + 0.3 * importance + 0.1 * emotion_weight
            candidates.append((final_score, doc, meta))

        candidates.sort(reverse=True, key=lambda x: x[0])
        top_results = candidates[:top_k]

        documents = [x[1] for x in top_results]
        metadatas = [x[2] for x in top_results]

        return {"documents": documents, "metadatas": metadatas}

    def generate_cognitive_context(self, query_text, top_k=5):
        results = self.retrieve_relevant_memories(query_text, top_k)
        context_sentences = [
            f"{doc} (Emotion: {meta.get('emotion_label', 'neutral')})"
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]
        return context_sentences
