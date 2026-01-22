from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import MemoryRetriever
import time

ingestor = MemoryIngestor()
retriever = MemoryRetriever()

def simulate_conversation():
    print("=== Starting Conversation Simulation ===\n")

    user_inputs = [
        "I love playing football every Saturday morning.",
        "I’ve been feeling anxious about my upcoming presentation.",
        "I love experimenting with new pasta recipes.",
        "I enjoy late-night coding sessions when the city is quiet.",
        "I had a delicious breakfast with my mum on Sunday.",
        "My brother graduated from college and we celebrated together.",
        "I went hiking in the mountains last weekend.",
        "I watched an amazing documentary on space exploration.",
        "I bought a new camera and tried photography.",
        "I recently tried pottery classes and really enjoyed it.",
        "I need to fix my car engine soon.",
        "I planted tomatoes and peppers in my backyard garden.",
        "I have been reading political news regularly.",
        "I want to plan a surprise party for my friend.",
        "I am learning to play the guitar and practice daily."
    ]

    print("Storing memories...\n")
    for text in user_inputs:
        memory = ingestor.process_input(text)
        retriever.add_to_stm({
            'content': memory.content,
            'embedding': memory.embedding,
            'source': 'stm',
            'emotion': memory.emotion_label,
            'score': memory.importance_score
        })
        print(f"[Stored Memory] {memory.content} | Emotion: {memory.emotion_label} ({memory.emotional_weight:.2f}) | Importance: {memory.importance_score:.2f}")
        time.sleep(0.1)

    print("\n=== Stored Memories Complete ===\n")

    # Tricky queries (not directly present)
    queries = [
        "Do I know how to fix a car engine?",
        "Have I ever mentioned gardening tools?",
        "What are my political views?",
        "What musical instruments am I learning?",
        "Tell me about any trips to mountains or nature?",
        "What do I do on weekends?",
        "What foods do I like cooking or trying?"
    ]

    for query in queries:
        print(f"[Query] {query}")
        context = retriever.generate_cognitive_context(query, top_k=5)
        print("=== Retrieved (Merged STM + LTM Context) ===")
        for idx, mem in enumerate(context, 1):
            content = mem.get('content') or mem.get('documents')
            source = mem.get('source', 'unknown')
            emotion = mem.get('emotion', 'neutral')
            score = mem.get('score', mem.get('importance_score', 0))
            print(f"{idx}. {content} — source: {source}, emotion: {emotion}, score: {score:.3f}")
        print("\n--- End of Context ---\n")

if __name__ == "__main__":
    simulate_conversation()

