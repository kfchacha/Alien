from chromadb import PersistentClient
client = PersistentClient(path="./data/chroma")
col = client.get_collection("aurion_memories")
print(col.count())  # should show how many memories exist
