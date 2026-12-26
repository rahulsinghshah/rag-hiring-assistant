import gc
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from backend.rag import (
        build_resume_index,
        create_vector_store,
        extract_experience,
        extract_skills,
        load_documents_with_report,
        normalize_skill_name,
        retrieve,
        split_documents,
    )
    from backend.utils import generate_answer
except ModuleNotFoundError:
    from rag import (
        build_resume_index,
        create_vector_store,
        extract_experience,
        extract_skills,
        load_documents_with_report,
        normalize_skill_name,
        retrieve,
        split_documents,
    )
    from utils import generate_answer

FRONTEND_DIR = ROOT_DIR / "frontend"
DATA_DIR = ROOT_DIR / "data"
SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".doc"}

app = FastAPI(title="RAG Hiring Assistant")


@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_ARCHIVE_LOCK = threading.Lock()
_ARCHIVE_STATE: Dict[str, Any] = {
    "loaded": False,
    "index": None,
    "texts": [],
    "metadata": [],
    "resume_data": {},
    "parsed_files": [],
    "failed_files": [],
}


def _count_archive_files() -> int:
    if not DATA_DIR.exists():
        return 0
    return sum(
        1
        for entry in DATA_DIR.iterdir()
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS
    )


def _get_archive_state() -> Dict[str, Any]:
    """Lazily load and index data/ only when /query is actually requested."""
    if _ARCHIVE_STATE["loaded"]:
        return _ARCHIVE_STATE

    with _ARCHIVE_LOCK:
        if not _ARCHIVE_STATE["loaded"]:
            docs, parsed_files, failed_files = load_documents_with_report(str(DATA_DIR))
            chunks = split_documents(docs)
            del docs

            if chunks:
                index, texts, metadata = create_vector_store(chunks)
                resume_data = build_resume_index(texts, metadata)
            else:
                index, texts, metadata, resume_data = None, [], [], {}

            del chunks
            gc.collect()

            _ARCHIVE_STATE.update(
                {
                    "loaded": True,
                    "index": index,
                    "texts": texts,
                    "metadata": metadata,
                    "resume_data": resume_data,
                    "parsed_files": parsed_files,
                    "failed_files": failed_files,
                }
            )
    return _ARCHIVE_STATE


def _parse_csv_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _collect_all_skills(data: dict) -> List[str]:
    skills = set()
    for info in data.values():
        for s in info.get("skills", []):
            skills.add(s)
    return sorted(skills)


@app.get("/", response_class=HTMLResponse)
def home():
    index_file = FRONTEND_DIR / "index.html"
    with open(index_file, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    if _ARCHIVE_STATE["loaded"]:
        candidate_count = len(_ARCHIVE_STATE["resume_data"])
        failed_count = len(_ARCHIVE_STATE["failed_files"])
    else:
        candidate_count = _count_archive_files()
        failed_count = 0
    return {
        "status": "ok",
        "indexed_candidates": candidate_count,
        "archive_loaded": _ARCHIVE_STATE["loaded"],
        "failed_files": failed_count,
    }


@app.get("/query")
def query_local(
    q: str = Query(..., min_length=1),
    top_k: int = Query(25, ge=1, le=200),
    min_experience: Optional[float] = Query(None, ge=0),
    skills: Optional[str] = Query(None),
    skill_mode: str = Query("any"),
    file_types: Optional[str] = Query(None),
    sort_by: str = Query("relevance"),
):
    try:
        state = _get_archive_state()
        index = state["index"]
        resume_data = state["resume_data"]

        if index is None or not resume_data:
            return JSONResponse(
                status_code=400,
                content={"error": "No local resumes are currently available in data/."},
            )

        explicit_skills = [normalize_skill_name(s) for s in _parse_csv_list(skills)]
        parsed_file_types = _parse_csv_list(file_types)

        results = retrieve(
            q,
            index,
            state["texts"],
            state["metadata"],
            resume_data,
            k=top_k,
            min_experience=min_experience,
            required_skills_override=explicit_skills,
            skill_match_mode=skill_mode,
            file_types=parsed_file_types,
            sort_by=sort_by,
        )

        if results and "error" in results[0]:
            return JSONResponse(status_code=500, content={"error": results[0]["error"]})

        req_skills = sorted(set(extract_skills(q, extra_skills=explicit_skills)) | set(explicit_skills))
        req_years = max(extract_experience(q), float(min_experience or 0.0))

        answer = generate_answer(
            q,
            results,
            total_screened=len(resume_data),
            required_skills=req_skills,
            required_years=req_years,
        )

        return {
            "query": q,
            "answer": answer,
            "results_count": len(results),
            "total_candidates": len(resume_data),
            "parsed_files": state["parsed_files"],
            "failed_files": state["failed_files"],
            "extracted_criteria": {
                "skills": req_skills,
                "min_experience": req_years,
            },
            "all_detected_skills": _collect_all_skills(resume_data),
            "sources": results,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/analyze")
async def analyze(
    query: str = Form(...),
    files: List[UploadFile] = File(...),
    top_k: int = Form(100),
    min_experience: Optional[float] = Form(None),
    skills: Optional[str] = Form(None),
    skill_mode: str = Form("any"),
    file_types: Optional[str] = Form(None),
    sort_by: str = Form("relevance"),
):
    if not query.strip():
        return JSONResponse(status_code=400, content={"error": "Please enter a job requirement prompt."})
    if not files:
        return JSONResponse(status_code=400, content={"error": "Please upload at least one resume file."})

    temp_dir = tempfile.mkdtemp()
    temp_index = None
    temp_texts = []
    temp_metadata = []
    temp_resume_data = {}

    try:
        seen_names: Dict[str, int] = {}
        for file in files:
            base = os.path.basename(file.filename or "resume.txt")
            if base in seen_names:
                seen_names[base] += 1
                stem, ext = os.path.splitext(base)
                safe_filename = f"{stem}_{seen_names[base]}{ext}"
            else:
                seen_names[base] = 1
                safe_filename = base

            file_path = os.path.join(temp_dir, safe_filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            await file.close()

        temp_docs, parsed_files, failed_files = load_documents_with_report(temp_dir)
        temp_chunks = split_documents(temp_docs)
        del temp_docs

        if not temp_chunks:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "No readable text could be extracted from the uploaded files.",
                    "failed_files": failed_files,
                },
            )

        temp_index, temp_texts, temp_metadata = create_vector_store(temp_chunks)
        del temp_chunks
        temp_resume_data = build_resume_index(temp_texts, temp_metadata)

        explicit_skills = [normalize_skill_name(s) for s in _parse_csv_list(skills)]
        parsed_file_types = _parse_csv_list(file_types)

        results = retrieve(
            query,
            temp_index,
            temp_texts,
            temp_metadata,
            temp_resume_data,
            k=max(1, min(top_k, 500)),
            min_experience=min_experience,
            required_skills_override=explicit_skills,
            skill_match_mode=skill_mode,
            file_types=parsed_file_types,
            sort_by=sort_by,
        )

        if results and "error" in results[0]:
            return JSONResponse(status_code=500, content={"error": results[0]["error"]})

        req_skills = sorted(set(extract_skills(query, extra_skills=explicit_skills)) | set(explicit_skills))
        req_years = max(extract_experience(query), float(min_experience or 0.0))

        answer = generate_answer(
            query,
            results,
            total_screened=len(temp_resume_data),
            required_skills=req_skills,
            required_years=req_years,
        )

        return {
            "query": query,
            "answer": answer,
            "results_count": len(results),
            "total_candidates": len(temp_resume_data),
            "parsed_files": parsed_files,
            "failed_files": failed_files,
            "extracted_criteria": {
                "skills": req_skills,
                "min_experience": req_years,
            },
            "all_detected_skills": _collect_all_skills(temp_resume_data),
            "sources": results,
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        del temp_index, temp_texts, temp_metadata, temp_resume_data
        shutil.rmtree(temp_dir, ignore_errors=True)
        gc.collect()
