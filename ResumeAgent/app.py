import json
import math
import re
from pathlib import Path
from typing import Sequence, TypedDict

import chromadb
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
RESUME_PATH = BASE_DIR / "data" / "resume.txt"
RESUME_PDF_PATH = BASE_DIR / "data" / "Resume2026.pdf"
CHROMA_PATH = BASE_DIR / "chroma_db"
INDEX_PATH = BASE_DIR / "index.html"
PROJECTS_PATH = BASE_DIR / "data" / "projects.json"
STOP_WORDS = {
    "ability", "about", "and", "are", "based", "build", "for", "from",
    "have", "into", "job", "our", "required", "role", "skills", "that",
    "the", "their", "this", "using", "was", "were", "will", "with", "you",
    "your",
}

app = FastAPI()


class TailorRequest(BaseModel):
    job_posting: str = Field(min_length=1, max_length=30000)


class RankedProject(TypedDict):
    name: str
    description: str
    status: str
    course: str
    category: str
    technologies: list[str]
    skills: list[str]
    score: float


class Project(TypedDict):
    name: str
    description: str
    status: str
    course: str
    category: str
    technologies: list[str]
    skills: list[str]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Job and project embeddings have different dimensions.")

    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0

    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _keywords(text: str) -> set[str]:
    return {
        token.rstrip(".")
        for token in re.findall(r"[a-z0-9][a-z0-9+#.]*", text.lower())
        if len(token.rstrip(".")) > 1 and token.rstrip(".") not in STOP_WORDS
    }


def _relevance_score(
    job_embedding: Sequence[float],
    document_embedding: Sequence[float],
    job_keywords: set[str],
    document: str,
) -> float:
    semantic_score = max(0.0, _cosine_similarity(job_embedding, document_embedding))
    document_keywords = _keywords(document)
    keyword_score = (
        len(job_keywords & document_keywords) / len(job_keywords) if job_keywords else 0.0
    )
    return 0.8 * semantic_score + 0.2 * keyword_score


def _select_projects(
    ranked_projects: Sequence[RankedProject],
) -> tuple[list[Project], float]:
    if not ranked_projects:
        return [], 0.0

    cutoff = max(0.2, ranked_projects[0]["score"] * 0.45)
    selected = [project for project in ranked_projects if project["score"] >= cutoff][:3]
    minimum_count = min(2, len(ranked_projects))
    if len(selected) < minimum_count:
        selected = list(ranked_projects[:minimum_count])

    project_score = sum(project["score"] for project in selected) / len(selected)
    projects = [
        {
            "name": project["name"],
            "description": project["description"],
            "status": project["status"],
            "course": project["course"],
            "category": project["category"],
            "technologies": project["technologies"],
            "skills": project["skills"],
        }
        for project in selected
    ]
    return projects, project_score


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.post("/analyze")
def analyze(request: TailorRequest) -> dict:
    job_posting = request.job_posting.strip()
    if not job_posting:
        raise HTTPException(status_code=422, detail="Paste a job posting to analyze.")

    if RESUME_PDF_PATH.exists():
        resume = "\n".join(
            page.extract_text() or "" for page in PdfReader(RESUME_PDF_PATH).pages
        ).strip()
    else:
        resume = RESUME_PATH.read_text(encoding="utf-8").strip()
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection("projects")
    project_data = collection.get(include=["documents", "embeddings"])
    project_ids = project_data["ids"]
    descriptions = project_data["documents"]
    project_vectors = project_data["embeddings"]
    if descriptions is None or project_vectors is None:
        raise RuntimeError("The project index is missing documents or embeddings.")

    project_catalog = json.loads(PROJECTS_PATH.read_text(encoding="utf-8"))
    catalog_by_name = {
        re.sub(r"[^a-z0-9]", "", project["name"].lower()): project
        for project in project_catalog
    }

    embedding_inputs = [job_posting]
    if resume:
        embedding_inputs.append(resume)
    embedding_response = ollama.embed(
        model="nomic-embed-text",
        input=embedding_inputs,
    )
    embeddings = embedding_response.embeddings
    if len(embeddings) != len(embedding_inputs):
        raise RuntimeError("Ollama returned an unexpected number of embeddings.")

    job_embedding = embeddings[0]
    resume_embedding = embeddings[1] if resume else None
    job_keywords = _keywords(job_posting)
    ranked_projects = []
    for project_id, description, vector in zip(
        project_ids, descriptions, project_vectors
    ):
        catalog_project = catalog_by_name.get(
            re.sub(r"[^a-z0-9]", "", project_id.lower()), {}
        )
        project_name = catalog_project.get("name", project_id)
        project_description = catalog_project.get("description") or description or ""
        status = catalog_project.get("status", "")
        course = catalog_project.get("course", "")
        category = catalog_project.get("category", "")
        technologies = catalog_project.get("technologies", [])
        skills = catalog_project.get("skills", [])
        searchable_details = " ".join(
            [
                project_name,
                project_description,
                status,
                course,
                category,
                *technologies,
                *skills,
            ]
        )
        score = _relevance_score(
            job_embedding,
            vector,
            job_keywords,
            searchable_details,
        )
        ranked_projects.append(
            {
                "name": project_name,
                "description": project_description,
                "status": status,
                "course": course,
                "category": category,
                "technologies": technologies,
                "skills": skills,
                "score": score,
            }
        )
    ranked_projects.sort(key=lambda project: project["score"], reverse=True)
    top_projects, project_score = _select_projects(ranked_projects)

    if resume_embedding is not None:
        resume_score = _relevance_score(
            job_embedding, resume_embedding, job_keywords, resume
        )
        match_score = round(100 * (0.7 * resume_score + 0.3 * project_score))
    else:
        match_score = round(100 * project_score)

    relevant_projects = "\n\n".join(
        "\n".join(
            [
                f"Project: {project['name']}",
                f"Status: {project['status'] or 'not specified'}",
                f"Course: {project['course'] or 'not specified'}",
                f"Category: {project['category'] or 'not specified'}",
                "Technologies: "
                + (", ".join(project["technologies"]) or "not specified"),
                "Documented work: " + project["description"],
                "Skills: " + (", ".join(project["skills"]) or "not specified"),
            ]
        )
        for project in top_projects
    ) or "(No indexed project met the Python relevance filter.)"
    prompt = f"""Create a concise, ATS-friendly resume draft tailored to this job posting.
Use only details from the existing resume and project descriptions below. Do not invent
names, contact details, employers, dates, qualifications, or accomplishments. If the
existing resume is empty, write a project-focused draft using only the listed projects.
In the Projects section, include only the selected projects below, each once. Format each
entry as a bold project title, then one context and technology line, followed by exactly
two complete descriptive sentences. Use the documented course and category for the context
line and list only the provided technologies. Make the first sentence describe the project
and role; make the second describe documented contributions and relevant skills. Match
present or past tense to the project's status. Do not list other projects from the resume.
Return readable plain text without markdown code fences. Project search, ranking, filtering,
and match scoring have already been performed in Python; do not re-rank or re-score them.

Job posting:
{job_posting}

Existing resume:
{resume or "(No existing resume text provided.)"}

Relevant projects:
{relevant_projects}
"""
    response = ollama.chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "match_score": match_score,
        "top_projects": top_projects,
        "generated_resume": response.message.content,
    }
