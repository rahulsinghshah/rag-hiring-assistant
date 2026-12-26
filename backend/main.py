from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import List
import os
import shutil
import tempfile
from backend.rag import load_documents, split_documents, create_vector_store, build_resume_index, retrieve
from backend.utils import generate_answer

app = FastAPI(title="RAG Hiring Assistant")

print("🔄 Starting system...")

docs = load_documents()
chunks = split_documents(docs)
index, texts, metadata = create_vector_store(chunks)
resume_data = build_resume_index(texts, metadata)

print("✅ System Ready!")

# Mount the static frontend
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/query")
def query_local(q: str):
    try:
        results = retrieve(q, index, texts, metadata, resume_data)
        answer = generate_answer(q, results)

        return {
            "query": q,
            "answer": answer,
            "results_count": len(results),
            "sources": results
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/analyze")
async def analyze(query: str = Form(...), files: List[UploadFile] = File(...)):
    temp_dir = tempfile.mkdtemp()
    try:
        # Save temporary files
        for file in files:
            safe_filename = os.path.basename(file.filename)
            file_path = os.path.join(temp_dir, safe_filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        
        # Run RAG on the temporary directory
        temp_docs = load_documents(temp_dir)
        temp_chunks = split_documents(temp_docs)
        
        if not temp_chunks:
            return {"error": "No text could be extracted from the uploaded files."}
            
        temp_index, temp_texts, temp_metadata = create_vector_store(temp_chunks)
        temp_resume_data = build_resume_index(temp_texts, temp_metadata)
        results = retrieve(query, temp_index, temp_texts, temp_metadata, temp_resume_data)
        answer = generate_answer(query, results)

        return {
            "query": query,
            "answer": answer,
            "results_count": len(results),
            "sources": results
        }

    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)