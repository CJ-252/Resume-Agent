# Resume Agent

Resume Agent compares a job posting with your resume and project portfolio, then creates
an ATS-friendly resume draft focused on the strongest matches.

## Dependencies

- Python 3.12
- Python packages listed in [`requirements.txt`](./requirements.txt):
  - FastAPI and Uvicorn serve the web application.
  - ChromaDB stores the project embedding index.
  - Ollama's Python client calls the local models.
  - pypdf extracts text from the base resume PDF.
- Ollama installed and running locally, with these models available:
  - `nomic-embed-text`
  - `qwen2.5:7b`

Keep your base resume at `ResumeAgent/data/Resume2026.pdf`. The PDF and
`ResumeAgent/data/resume.txt` are excluded from Git because they contain personal data.
The app reads the PDF when present and falls back to the text file.

## Models and matching

`nomic-embed-text` converts the job posting and resume into embeddings. The app uses
Python to combine semantic similarity with keyword overlap, rank projects from the
ChromaDB index, filter the results, and choose two or three projects. The match score
uses resume relevance and selected-project relevance; it does not ask Qwen to calculate
the score.

`qwen2.5:7b` is called once at the end to turn the supplied resume, job posting, and
selected projects into a polished draft. It is not used for project search or ranking.
Each project entry includes a context and technology line followed by exactly two
fact-based description sentences. Both models run locally through Ollama.

## How to run

From the repository root, create a virtual environment and install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start Ollama if it is not already running, then download the required models if needed:

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
```

Start the web app:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir ResumeAgent --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and paste a job posting.
