from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import MemoryRetriever
import time

ingestor = MemoryIngestor()
retriever = MemoryRetriever()

def simulate_conversation_ltm():
    print("=== LTM Robustness Test ===\n")

    # --- Insert new diverse memories ---
    user_inputs = [
        "I fixed my car engine last weekend after watching a tutorial.",
        "I visited the mountains and enjoyed nature with my friends.",
        "I am passionate about space exploration and astronomy.",
        "I started learning how to bake chocolate cake.",
        "I love gardening, especially planting herbs and tomatoes.",
        "My dog loves running in the park every morning.",
        "I spent time coding a chatbot project using Python.",
        "I took a long road trip across the country last summer.",
        "I want to improve my photography and buy a better lens.",
        "I had a stressful meeting with my boss yesterday about performance."
    ]

    print("Storing new memories into LTM...\n")
    for text in user_inputs:
        mem = ingestor.process_input(text)
        print(f"[Stored Memory] {mem.content} | Emotion: {mem.emotion_label} ({mem.emotional_weight:.2f})")
        time.sleep(0.2)

    print("\n--- Memories stored successfully ---\n")

    # --- Now test queries that need reasoning across topics ---
    queries = [
        "Have I ever mentioned working on a car or fixing engines?",
        "What outdoor activities do I enjoy?",
        "Which of my hobbies involve technology or coding?",
        "What food-related activities do I like?",
        "Have I ever gone on long trips or travels?"
    ]

    for query in queries:
        print(f"\n[Query] {query}")
        context = retriever.generate_cognitive_context(query, top_k=5)
        print("=== Retrieved (Merged STM + LTM Context) ===")
        for c in context:
            print(c)
        print("\n--- End of Context ---\n")
        time.sleep(1)

if __name__ == "__main__":
    simulate_conversation_ltm()
