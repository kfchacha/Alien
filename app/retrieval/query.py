from app.storage.graph_storage import MemoryGraphStorage
from sentence_transformers import SentenceTransformer
from typing import List

class MemoryRetriever:
    def __init__(self):
        self.storage = MemoryGraphStorage()
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.stm_buffer = []  # in-memory STM for current conversation

    def add_to_stm(self, memory_meta):
        self.stm_buffer.append(memory_meta)
        # Optional: limit STM size to last N memories
        if len(self.stm_buffer) > 20:
            self.stm_buffer.pop(0)

    def generate_cognitive_context(self, query: str, top_k=5):
        query_emb = self.embedding_model.encode(query).tolist()
        # Retrieve LTM memories
        ltm_results = self.storage.retrieve_relevant_memories(query_emb, top_k=top_k)
        # Retrieve STM memories (filtered by similarity)
        stm_results = self.filter_stm(query_emb, top_k=top_k)

        # Merge STM + LTM, collapse duplicates by content
        merged = self.merge_memories(stm_results, ltm_results)
        return merged

    def filter_stm(self, query_embedding, top_k=5):
        from sklearn.metrics.pairwise import cosine_similarity
        if not self.stm_buffer:
            return []
        sims = []
        for mem in self.stm_buffer:
            sim = cosine_similarity([query_embedding], [mem['embedding']])[0][0]
            sims.append((sim, mem))
        sims.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in sims[:top_k]]

    
    def merge_memories(self, stm: List[dict], ltm: List[dict]):
        merged = []
        seen_contents = set()

        for mem in stm + ltm:
            # Try both sources safely
            content = mem.get('content') or mem.get('documents') or mem.get('id', '')
            content_lower = content.lower()

            if content_lower not in seen_contents:
                seen_contents.add(content_lower)
                # Normalize the memory to have a 'content' field for consistency
                normalized = {
                    "content": content,
                    "source": mem.get('source', 'ltm'),
                    "emotion": mem.get('emotion', mem.get('emotion_label', 'neutral')),
                    "score": mem.get('score', mem.get('importance_score', 0)),
                }
                merged.append(normalized)

        return merged
