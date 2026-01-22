from app.ingest.ingest import MemoryIngestor
from app.retrieval.query import MemoryRetriever
import time
import random

ingestor = MemoryIngestor()
retriever = MemoryRetriever()

def simulate_full_conversation():
    print("=== AURION Long-Term & Short-Term Memory Full Simulation ===\n")

    # -------------------------------
    # 🧠 Step 1: Ingest diverse memories
    # -------------------------------
    personal_memories = [
        "I had coffee with my sister at our favorite cafe downtown.",
        "I love jogging early in the morning before sunrise.",
        "I cooked a big breakfast with eggs, toast, and fruit on Sunday.",
        "I spent the weekend fixing small things around the house.",
        "I enjoy reading mystery novels at night.",
        "I bought a new guitar and started learning to play.",
        "I adopted a cat and named her Luna.",
        "I love gardening, especially growing herbs and tomatoes.",
        "I went hiking on the forest trail near the lake.",
        "I usually meditate after work to relax."
    ]

    work_memories = [
        "I completed a Python automation project at work.",
        "I attended a cybersecurity webinar on protecting cloud infrastructure.",
        "I fixed a Kubernetes deployment issue in production last week.",
        "I love building backend APIs using FastAPI.",
        "I have been exploring generative AI models for automation.",
        "I helped a colleague debug a networking issue in the lab.",
        "I was proud when my team finished the DevOps migration successfully.",
        "I learned a lot about container orchestration with Docker and Kubernetes.",
        "I’m trying to understand reinforcement learning and its real-world applications.",
        "I presented a talk on AI ethics during a team meeting."
    ]

    social_memories = [
        "I went to a friend’s wedding last month; it was beautiful.",
        "I met Sarah at a jazz concert and we talked about travel.",
        "I want to plan a surprise party for my best friend.",
        "I miss my family back home sometimes.",
        "I’m thinking about taking a solo trip to the mountains.",
        "I watched a romantic movie and cried a little.",
        "I met a new colleague who also loves football.",
        "I visited a local art exhibition with friends.",
        "I took my parents out for dinner on their anniversary.",
        "I love dancing when I’m in a good mood."
    ]

    all_memories = personal_memories + work_memories + social_memories
    random.shuffle(all_memories)

    print("Storing a large batch of diverse memories...\n")
    for text in all_memories:
        mem = ingestor.process_input(text)
        print(f"[Stored Memory] {mem.content} | Emotion: {mem.emotion_label} ({mem.emotional_weight:.2f})")
        time.sleep(0.2)

    print("\n--- Memory ingestion complete ---\n")

    # -------------------------------
    # 💬 Step 2: Sustained conversation queries
    # -------------------------------
    queries = [
        "What kind of hobbies do I enjoy on weekends?",
        "Have I ever mentioned playing a musical instrument?",
        "What stressful work issues have I handled before?",
        "What skills do I have related to AI or programming?",
        "Do I prefer mornings or evenings for activities?",
        "What things make me feel relaxed after work?",
        "Have I talked about anyone named Sarah before?",
        "What kind of movies or shows do I enjoy?",
        "Have I been to any weddings recently?",
        "Do I enjoy working on projects with others?",
        "What kind of trips do I like to plan?",
        "Have I mentioned cooking or food before?",
        "What do I do to stay active or healthy?",
        "Have I talked about my family recently?",
        "What makes me feel proud about my work?"
    ]

    for query in queries:
        print(f"\n[Query] {query}")
        context = retriever.generate_cognitive_context(query, top_k=8)
        print("=== Retrieved (Merged STM + LTM Context) ===")
        for idx, c in enumerate(context, 1):
            print(f"{idx}. {c}")
        print("\n--- End of Context ---\n")
        time.sleep(1)

if __name__ == "__main__":
    simulate_full_conversation()
