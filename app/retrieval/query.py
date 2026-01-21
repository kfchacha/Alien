# app/query/query.py
from app.storage.storage import MemoryStorage
from app.ingest.ingest import MemoryIngestor

storage = MemoryStorage()
ingestor = MemoryIngestor()

def retrieve_relevant_memories(query_text: str, top_k: int = 5, weighted: bool = True):
    query_embedding = ingestor.get_embedding(query_text)

    # Retrieve candidate memories
    raw_results = storage.retrieve_memory(query_embedding, top_k=top_k*3)  # fetch more for re-ranking

    candidates = []
    from time import time, mktime, strptime
    current_time = time()

    for i, doc in enumerate(raw_results["documents"][0]):
        meta = raw_results["metadatas"][0][i]
        sim_score = 1 - float(raw_results.get("distances", [[0]*len(raw_results["documents"][0])])[0][i])
        importance = float(meta.get("importance_score", 0.5))
        emotion_weight = float(meta.get("emotional_weight", 0.5))
        emotion_label = meta.get("emotion_label", "neutral")

        # Optional recency decay
        recency_score = 1.0
        timestamp = meta.get("timestamp")
        if timestamp:
            t = mktime(strptime(timestamp, "%Y-%m-%d %H:%M:%S.%f"))
            delta = current_time - t
            recency_score = 1.0 / (1.0 + delta / (3600 * 24))  # decays over days

        if weighted:
            if emotion_label.lower() in ["anger", "sadness", "fear", "disgust", "stress"]:
                emotion_weight *= 0.6
            final_score = 0.5 * sim_score + 0.25 * importance + 0.15 * emotion_weight + 0.10 * recency_score
        else:
            final_score = sim_score

        candidates.append((final_score, doc, meta))

    # Sort by final_score descending
    candidates.sort(reverse=True, key=lambda x: x[0])

    # Keep top_k
    top_results = candidates[:top_k]

    documents = [x[1] for x in top_results]
    metadatas = [x[2] for x in top_results]

    return {"documents": [documents], "metadatas": [metadatas]}


def generate_cognitive_context(query_text: str, top_k: int = 5):
    results = retrieve_relevant_memories(query_text, top_k)

    context_sentences = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        label = meta.get("emotion_label", "neutral")
        context_sentences.append(f"{doc} (Emotion: {label})")

    summary = f"Cognitive Core Context: {context_sentences}"
    return summary
