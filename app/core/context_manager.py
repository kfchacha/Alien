# app/core/context_manager.py
from typing import List, Dict, Any
import numpy as np
from app.context.context_buffer import ContextBuffer
from app.models.memory import MemoryItem
from app.retrieval.query import MemoryRetriever

# Semantic deduplication threshold between STM and LTM (cosine similarity)
# If similarity >= merge_threshold, consider them duplicates (0..1)
MERGE_THRESHOLD = 0.85

class ContextManager:
    """
    Merges Short-Term Memory (STM) and Long-Term Memory (LTM) retrieval results.
    Deduplicates semantically overlapping items and returns a ranked context list.
    """

    def __init__(self, stm: ContextBuffer, retriever: MemoryRetriever):
        self.stm = stm
        self.retriever = retriever
        # Use retriever's embedding model for comparisons
        self.embed_model = retriever.embedding_model

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def build_context(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Returns an ordered list of context items (each a dict with content + metadata).
        Steps:
          1. Retrieve top LTM candidates from retriever (top_k * 2).
          2. Get STM items (recent memory nodes).
          3. Merge/dedupe STM vs LTM using cosine similarity.
          4. Rank merged items by a combined score (LTM relevance + STM recency boost + importance).
        """
        # 1) get LTM candidates
        ltm_results = self.retriever.retrieve_relevant_memories(query_text, top_k=top_k*2)
        ltm_docs = ltm_results.get("documents", [])
        ltm_metas = ltm_results.get("metadatas", [])

        # normalize into list of dicts
        ltm_items = []
        for doc, meta in zip(ltm_docs, ltm_metas):
            # embeddings might not be returned; try to get embedding via embedding model if needed
            emb = meta.get("embedding")
            if emb is None:
                # fallback: encode the document text (cheap for few items)
                emb = self.embed_model.encode(doc).tolist()
            ltm_items.append({
                "id": meta.get("id") or meta.get("memory_id") or doc,
                "content": doc,
                "meta": meta,
                "embedding": emb,
                "source": "ltm",
                "ltm_score": meta.get("score", 0.0)  # optional
            })

        # 2) get STM items
        stm_nodes = self.stm.get_all()
        stm_items = []
        # give STM items a recency score (newer items higher). newest index at end.
        n = len(stm_nodes)
        for idx, node in enumerate(stm_nodes):
            recency_boost = (idx + 1) / max(1, n)  # between 0..1, older smaller
            stm_items.append({
                "id": node.id,
                "content": node.content,
                "meta": {
                    "emotion_label": node.emotion_label,
                    "emotional_weight": node.emotional_weight,
                    "importance_score": node.importance_score,
                    "type": node.type,
                    "timestamp": node.timestamp.isoformat()
                },
                "embedding": node.embedding,
                "source": "stm",
                "recency_boost": recency_boost
            })

        # 3) Merge/dedupe: we create merged list where STM items take precedence for recentness,
        # but LTM provides broader recall. We avoid duplicate content via semantic similarity.
        merged = []
        used_ltm_indices = set()

        # First, add STM items to merged (most recent last -> we want newest first, so reverse)
        for item in reversed(stm_items):
            merged.append(item)

        # Now, add LTM items only when not semantically duplicate of any merged item
        for li, litem in enumerate(ltm_items):
            is_dup = False
            for m in merged:
                sim = self._cosine_similarity(litem["embedding"], m["embedding"])
                if sim >= MERGE_THRESHOLD:
                    is_dup = True
                    break
            if not is_dup:
                merged.append(litem)
                used_ltm_indices.add(li)

        # 4) Score & rank merged items
        scored = []
        for item in merged:
            importance = float(item["meta"].get("importance_score", 0.5))
            emotional = float(item["meta"].get("emotional_weight", 0.0)) if item["meta"].get("emotional_weight") is not None else 0.0
            base_score = importance * 0.6 + emotional * 0.3
            # give STM items additional recency boost
            if item["source"] == "stm":
                base_score += 0.15 * float(item.get("recency_boost", 0.5))
            # LTM items could have similarity score baked in meta; add small boost if present
            if "ltm_score" in item and item["ltm_score"]:
                base_score += 0.05 * float(item["ltm_score"])
            scored.append( (base_score, item) )

        scored.sort(reverse=True, key=lambda x: x[0])

        # format result: list of dicts with content + meta
        final = []
        for score, item in scored[:top_k]:
            result_meta = dict(item["meta"])
            result_meta["source"] = item["source"]
            result_meta["score"] = float(score)
            final.append({
                "content": item["content"],
                "meta": result_meta
            })

        return final
