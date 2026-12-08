# tailor_resume.py

import importlib

try:
    ollama = importlib.import_module("ollama")
except ModuleNotFoundError as exc:
    if exc.name != "ollama":
        raise
    raise RuntimeError(
        "The 'ollama' package is required. Install it with: pip install ollama"
    ) from exc

try:
    chromadb = importlib.import_module("chromadb")
except ModuleNotFoundError as exc:
    if exc.name != "chromadb":
        raise
    raise RuntimeError(
        "The 'chromadb' package is required. Install it with: pip install chromadb"
    ) from exc

resume = open("data/resume.txt").read()
job = open("job.txt").read()

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("projects")

query_embedding = ollama.embeddings(
    model="nomic-embed-text",
    prompt=job
)["embedding"]

projects = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

relevant_projects = "\n".join(
    projects["documents"][0]
)

prompt = f"""
You are a resume tailoring assistant.

Rules:
- Never invent skills.
- Use only information provided.
- Prioritize relevant projects.
- Improve ATS matching.

Job Posting:
{job}

Resume:
{resume}

Relevant Projects:
{relevant_projects}

Generate a tailored resume.
"""

response = ollama.chat(
    model="qwen2.5:7b",
    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]
)

print(response["message"]["content"])