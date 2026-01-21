from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import retrieve_relevant_memories, generate_cognitive_context
import time

ingestor = MemoryIngestor()

def simulate_conversation():
    print("=== Starting Conversation Simulation ===\n")

    user_inputs = [
        "I really enjoyed the jazz concert yesterday evening.",
        "I like rainy day walks in the park.",
        "I want to check the new jazz cafe downtown this weekend.",
        "I had a stressful meeting at work today.",
        "I like football so much",
        "I prefer a concert on weekends"
    ]

    # Store memories
    for text in user_inputs:
        memory = ingestor.process_input(text)
        print(f"[Stored Memory] {memory.content} | Emotion: {memory.emotion_label} ({memory.emotional_weight:.2f}) | Importance: {memory.importance_score:.2f}")
        time.sleep(0.5)

    print("\n=== Stored Memories Complete ===\n")

    # Query memories
    query_text = "What activities do I enjoy on weekends?"
    print(f"[Query] {query_text}\n")

    results = retrieve_relevant_memories(query_text, top_k=3)

    print("=== Retrieved Relevant Memories ===")
    for i, doc in enumerate(results['documents'][0]):
        meta = results['metadatas'][0][i]
        print(f"\nMemory {i+1}:")
        print(f"Content: {doc}")
        print(f"Tags: {meta.get('tags', [])}")
        print(f"Emotion: {meta.get('emotion_label', 'neutral')} ({meta.get('emotional_weight', 0):.2f})")
        print(f"Importance Score: {meta.get('importance_score', 0):.2f}")
        print(f"Timestamp: {meta.get('timestamp')}")

    # Cognitive Core Context
    summary = generate_cognitive_context(query_text, top_k=3)
    print("\n=== Context Sent to Cognitive Core ===")
    print(summary)


if __name__ == "__main__":
    simulate_conversation()
