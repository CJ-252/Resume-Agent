# embed_projects.py

import json
import chromadb
import ollama

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("projects")

with open("data/projects.json","r") as f:
    projects = json.load(f)

for project in projects:

    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=project["description"]
    )

    collection.add(
        ids=[project["name"]],
        embeddings=[response["embedding"]],
        documents=[project["description"]]
    )

print("Projects indexed")
