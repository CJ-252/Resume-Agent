# retrieve_projects.py

import importlib
import json
from urllib.request import Request, urlopen

try:
    chromadb = importlib.import_module("chromadb")
except ModuleNotFoundError as exc:
    if exc.name != "chromadb":
        raise
    raise SystemExit(
        "The 'chromadb' package is not installed. Run: python -m pip install chromadb"
    ) from exc

job_posting = open("job.txt","r").read()

request = Request(
    "http://localhost:11434/api/embeddings",
    data=json.dumps({"model": "nomic-embed-text", "prompt": job_posting}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    query_embedding = json.load(response)["embedding"]

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("projects")

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print(results["documents"])
