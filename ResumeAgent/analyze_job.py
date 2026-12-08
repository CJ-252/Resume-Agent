# analyze_job.py

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

with open("job.txt", "r", encoding="utf-8") as file:
    job_posting = file.read()

prompt = f"""
Extract:

1. Required skills
2. Preferred skills
3. Responsibilities
4. Key ATS terms

Return structured markdown.

{job_posting}
"""

request = Request(
    "http://localhost:11434/api/chat",
    data=json.dumps({
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

try:
    with urlopen(request) as response:
        result = json.load(response)
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise SystemExit(f"Unexpected response from Ollama: {result!r}")
    print(message["content"])
except HTTPError as error:
    details = error.read().decode("utf-8", errors="replace")
    raise SystemExit(
        f"Ollama returned HTTP {error.code}: {details or error.reason}"
    ) from error
except URLError as error:
    raise SystemExit(f"Could not connect to Ollama at localhost:11434: {error}")
except (json.JSONDecodeError, UnicodeDecodeError) as error:
    raise SystemExit(f"Ollama returned invalid JSON: {error}") from error