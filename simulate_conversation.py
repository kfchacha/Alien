# simulate_conversation.py
from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import MemoryRetriever
import time

ingestor = MemoryIngestor()
retriever = MemoryRetriever()

def simulate_conversation():
    print("=== Starting Conversation Simulation ===\n")

    user_inputs = [
        "On monday I went to work and got to meet my supervisor.",
        "found this mix by dj sarah on youtube and it was really awesome",
        "So I met precious finnaly, shes really beautiful. I have a crush on her",
        "Maybe I could go for a hike on Valentines day ",
        "I'm learning how to code LLMs to be good in class too",
        "I might need new shoes to look cooler",
        "I hope to one day travel to europe to see france",
        "I think I'll go to church on sunday",
        "Or maybe my mum will cook something delicious"
    ]

    for text in user_inputs:
        memory = ingestor.process_input(text)
        print(f"[Stored Memory] {memory.content} | Emotion: {memory.emotion_label} ({memory.emotional_weight:.2f}) | Importance: {memory.importance_score:.2f}")
        time.sleep(0.5)

    print("\n=== Stored Memories Complete ===\n")

    query_text = "I want to take a girl on a date, what should we do?"
    print(f"[Query] {query_text}\n")

    context = retriever.generate_cognitive_context(query_text, top_k=5)
    print("=== Retrieved Relevant Memories ===")
    for c in context:
        print(c)

    print("\n=== Context Sent to Cognitive Core ===")
    print(f"Cognitive Core Context: {context}")

if __name__ == "__main__":
    simulate_conversation()
