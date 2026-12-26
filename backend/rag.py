import os
import faiss
import re
from sentence_transformers import SentenceTransformer

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

model = SentenceTransformer('all-MiniLM-L6-v2')


def extract_experience(text):
    try:
        text = text.lower()
        text = text.replace("–", "-").replace("—", "-")

        max_yrs = 0.0

        # Formats like "5+ years of experience" or "1.5 yrs exp"
        exp_matches = re.findall(r'(\d+(?:\.\d+)?)\+?\s*(?:yr|yrs|year|years)(?:\s+of)?\s+(?:exp|experience)', text)
        if exp_matches:
            max_yrs = max(max_yrs, max([float(y) for y in exp_matches]))

        # General "X years" (take the highest reasonable one under 40)
        general_matches = re.findall(r'(\d+(?:\.\d+)?)\+?\s*(?:yr|yrs|year|years)(?!\s*old)', text)
        if general_matches:
            valid_yrs = [float(y) for y in general_matches if 0 < float(y) < 40]
            if valid_yrs:
                max_yrs = max(max_yrs, max(valid_yrs))

        # Formats like "2018 - 2022" or "2020 - present"
        ranges = re.findall(r'(19\d{2}|20\d{2})\s*(?:-|to|–|—)\s*(19\d{2}|20\d{2}|present|current|now|till\s*date)', text)
        intervals: list[tuple[int, int]] = []
        current_year = 2026
        for start_str, end_str in ranges:
            start_yr = int(start_str)
            
            end_str_clean = end_str.strip()
            if end_str_clean.startswith('present') or end_str_clean.startswith('current') or end_str_clean.startswith('now') or end_str_clean.startswith('till'):
                end_yr = current_year
            else:
                end_yr = int(end_str_clean)
                
            if start_yr <= end_yr and (end_yr - start_yr) < 40:
                intervals.append((start_yr, end_yr))
                
        if intervals:
            intervals.sort()
            merged = [intervals[0]]
            for current in intervals[1:]:
                last = merged[-1]
                if current[0] <= last[1]:
                    merged[-1] = (last[0], max(last[1], current[1]))
                else:
                    merged.append(current)
            total_range_yrs = sum(end - start for start, end in merged)
            max_yrs = max(max_yrs, float(total_range_yrs))

        # Check for months format if no years found (e.g. 6 months)
        if max_yrs == 0:
            month_matches = re.findall(r'(\d+)\s*(?:month|mos|months)', text)
            if month_matches:
                valid_mos = [float(m) for m in month_matches if 0 < float(m) < 120]
                if valid_mos:
                    max_yrs = max(max_yrs, max(valid_mos) / 12.0)

        return round(max_yrs, 1)
    except Exception as e:
        print(f"Error in extract_experience: {e}")
        return 0


# -----------------------------
# SKILL EXTRACTION
# -----------------------------
def extract_skills(text):
    try:
        skills = []

        skill_keywords = {
            "python": ["python"],
            "java": ["java"],
            "testing": ["testing", "qa", "quality assurance"],
            "frontend": ["react", "javascript", "html", "css"]
        }

        text_lower = text.lower()

        for skill, variants in skill_keywords.items():
            for word in variants:
                if word in text_lower:
                    skills.append(skill)
                    break

        return list(set(skills))
    except:
        return []


# -----------------------------
# LOAD DOCUMENTS
# -----------------------------
def load_documents(data_path="data"):
    documents = []

    print("📂 Loading files...")

    if not os.path.exists(data_path):
        print("❌ Data folder not found!")
        return

    for file in os.listdir(data_path):
        file_path = os.path.join(data_path, file)

        try:
            if file.endswith(".pdf"):
                loader = PyPDFLoader(file_path)

            elif file.endswith(".txt"):
                loader = TextLoader(file_path)

            elif file.endswith(".docx") or file.endswith(".doc"):
                loader = UnstructuredWordDocumentLoader(file_path)

            else:
                continue

            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = file

            documents.extend(docs)

        except Exception as e:
            print(f"❌ Failed loading {file}: {e}")

    print(f"✅ Loaded documents: {len(documents)}")
    
    return documents


# -----------------------------
# SPLIT DOCUMENTS
# -----------------------------
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["source"] = chunk.metadata.get("source", "unknown")

    print(f"✂️ Total chunks: {len(chunks)}")

    return chunks


# -----------------------------
# VECTOR STORE
# -----------------------------
def create_vector_store(chunks):
    if not chunks:
        raise ValueError("❌ No chunks found. Check data folder.")

    texts = [doc.page_content for doc in chunks if doc.page_content.strip()]
    metadata = [doc.metadata for doc in chunks if doc.page_content.strip()]

    if not texts:
        raise ValueError("❌ All documents are empty.")

    embeddings = model.encode(texts)

    if len(embeddings.shape) < 2:
        raise ValueError("❌ Embedding failed.")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, texts, metadata


# -----------------------------
# BUILD RESUME INDEX
# -----------------------------
def build_resume_index(texts, metadata):
    resume_data = {}

    for text, meta in zip(texts, metadata):
        source = meta["source"]

        if source not in resume_data:
            resume_data[source] = {
                "full_text": "",
                "skills": [],
                "experience": 0
            }

        resume_data[source]["full_text"] += " " + text

    for source in resume_data:
        full_text = resume_data[source]["full_text"]

        resume_data[source]["skills"] = extract_skills(full_text)
        resume_data[source]["experience"] = extract_experience(full_text)

    return resume_data


# -----------------------------
# RETRIEVE
# -----------------------------
def retrieve(query, index, texts, metadata, resume_data, k=5):
    try:
        query_embedding = model.encode([query])
        # Only search up to the number of elements in the index to avoid -1
        search_k = min(k, index.ntotal)
        if search_k == 0:
            return []
            
        distances, indices = index.search(query_embedding, search_k)

        required_years = extract_experience(query)
        required_skills = extract_skills(query)

        results = []

        for idx, i in enumerate(indices[0]):
            if i == -1:
                continue
                
            text = texts[i]
            meta = metadata[i]
            source = meta.get("source", "Unknown")

            candidate_years = float(resume_data[source].get("experience", 0.0))
            candidate_skills = resume_data[source].get("skills", [])

            keyword_score: int = 0
            
            for skill in required_skills:
                if skill in candidate_skills:
                    keyword_score += 3

            if required_years > 0 and candidate_years >= required_years:
                keyword_score += 3

            semantic_score = float(1 / (1 + float(distances[0][idx])))
            final_score = float(keyword_score + semantic_score)

            missing_skills = [s for s in required_skills if s not in candidate_skills]
            lacking_experience = max(0, required_years - candidate_years)

            results.append({
                "text": text,
                "source": source,
                "candidate_skills": candidate_skills,
                "candidate_experience": round(float(candidate_years), 1),
                "missing_skills": missing_skills,
                "lacking_experience": round(float(lacking_experience), 1),
                "keyword_score": int(keyword_score),
                "semantic_score": round(semantic_score, 3),
                "final_score": round(final_score, 3)
            })

        results.sort(key=lambda x: x["final_score"], reverse=True)
        return results

    except Exception as e:
        return [{"error": str(e)}]