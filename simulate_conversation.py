# simulate_conversation.py
from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import MemoryRetriever
import time

ingestor = MemoryIngestor()
retriever = MemoryRetriever()

def simulate_conversation():
    print("=== Starting Conversation Simulation ===\n")

    user_inputs = [
        "I really enjoyed the jazz concert yesterday evening.",
        "I like rainy day walks in the park.",
        "I want to check the new jazz cafe downtown this weekend.",
        "I had a stressful meeting at work today.",
        "I like football so much",
        "I prefer a concert on weekends",
        "I enjoyed playing paddle with sarah too",
        "I almost got hospitalized from Malaria last weekend",
        "I should start going for marathons"
    ]

    for text in user_inputs:
        memory = ingestor.process_input(text)
        print(f"[Stored Memory] {memory.content} | Emotion: {memory.emotion_label} ({memory.emotional_weight:.2f}) | Importance: {memory.importance_score:.2f}")
        time.sleep(0.5)

    print("\n=== Stored Memories Complete ===\n")

    query_text = "What activities do I enjoy on weekends?"
    print(f"[Query] {query_text}\n")

    context = retriever.generate_cognitive_context(query_text, top_k=5)
    print("=== Retrieved Relevant Memories ===")
    for c in context:
        print(c)

    print("\n=== Context Sent to Cognitive Core ===")
    print(f"Cognitive Core Context: {context}")

if __name__ == "__main__":
    simulate_conversation()
