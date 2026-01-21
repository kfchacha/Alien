from app.ingestion.ingest import MemoryIngestor
from app.storage.storage import MemoryStorage
from app.retrieval.query import retrieve_relevant_memories
import time

# Initialize modules
ingestor = MemoryIngestor()
storage = MemoryStorage()

def simulate_conversation():
    print("=== Starting Conversation Simulation ===\n")

    # --- Step 1: User speaks / memory is stored ---
    user_inputs = [
        "I really enjoyed the jazz concert yesterday evening.",
        "I like rainy day walks in the park.",
        "I want to check the new jazz cafe downtown this weekend.",
        "I had a stressful meeting at work today.",
        "I like football so much",
        "I prefer a concert on weekends"
    ]

    stored_memories = []
    for text in user_inputs:
        memory = ingestor.process_input(text)
        storage.store_memory(memory)
        stored_memories.append(memory)
        print(f"[Stored Memory] {memory.content}")
        time.sleep(0.5)

    print("\n=== Stored Memories Complete ===\n")

    # --- Step 2: Query memory relevant to user's mood / preference ---
    query_text = "What activities do I enjoy on weekends?"
    print(f"[Query] {query_text}\n")

    results = retrieve_relevant_memories(query_text, top_k=3)

    print("=== Retrieved Relevant Memories ===")
    for i, doc in enumerate(results['documents'][0]):
        meta = results['metadatas'][0][i]
        print(f"\nMemory {i+1}:")
        print(f"Content: {doc}")
        print(f"Tags: {meta.get('tags', [])}")
        print(f"Emotion Score: {meta.get('emotional_weight', 0)}")
        print(f"Importance Score: {meta.get('importance_score', 0)}")
        print(f"Timestamp: {meta.get('timestamp')}")
    
    # --- Step 3: Feed to Cognitive Core (simulated) ---
    print("\n=== Context Sent to Cognitive Core ===")
    cognitive_context = [doc for doc in results['documents'][0]]
    print(f"Cognitive Core Context: {cognitive_context}")

if __name__ == "__main__":
    simulate_conversation()
