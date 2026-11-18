
import re
import uuid
from pathlib import Path

import pandas as pd
import pymupdf
from docx import Document
import joblib

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "fake_job_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_jobs.csv"


# --------------------------------------------------
# APP INITIALIZATION
# --------------------------------------------------

app = FastAPI(
    title="JobGuard AI",
    description="AI-powered fake job detection and resume matching API",
    version="1.0.0"
)

# Store uploaded resume text temporarily in memory.
resume_store = {}

# Load the trained fake job detection model.
try:
    fake_job_model = joblib.load(MODEL_PATH)
except Exception:
    fake_job_model = None


# --------------------------------------------------
# SKILLS
# --------------------------------------------------

SKILLS = [
    "python", "java", "c++", "javascript", "typescript",
    "sql", "mongodb", "postgresql", "mysql",
    "machine learning", "deep learning", "artificial intelligence",
    "nlp", "data science", "pandas", "numpy",
    "scikit-learn", "tensorflow", "pytorch",
    "fastapi", "flask", "django",
    "html", "css", "react", "node.js",
    "aws", "azure", "docker", "kubernetes",
    "git", "github", "linux",
    "langchain", "langgraph", "llm",
    "power bi", "tableau", "excel",
    "rest api", "data analysis"
]


# --------------------------------------------------
# REQUEST SCHEMAS
# --------------------------------------------------

class JobRequest(BaseModel):
    job_description: str = Field(min_length=1)


class RecommendationRequest(BaseModel):
    resume_id: str
    top_n: int = Field(default=5, ge=1, le=20)


# --------------------------------------------------
# RESUME FUNCTIONS
# --------------------------------------------------

def extract_resume_text(file_path):
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        text = ""

        with pymupdf.open(file_path) as pdf:
            for page in pdf:
                text += page.get_text() + "\n"

        return text

    elif extension == ".docx":
        document = Document(file_path)

        return "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    else:
        raise ValueError("Only PDF and DOCX files are supported.")


def extract_skills(text):
    text = text.lower()
    found_skills = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return sorted(set(found_skills))


# --------------------------------------------------
# HOME / HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to JobGuard AI API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": fake_job_model is not None,
        "dataset_available": DATA_PATH.exists()
    }


# --------------------------------------------------
# FAKE JOB DETECTION
# --------------------------------------------------

@app.post("/detect-job")
def detect_job(request: JobRequest):

    if fake_job_model is None:
        raise HTTPException(
            status_code=503,
            detail="Fake job detection model could not be loaded."
        )

    try:
        prediction = int(
            fake_job_model.predict([request.job_description])[0]
        )

        probabilities = fake_job_model.predict_proba(
            [request.job_description]
        )[0]

        fraud_probability = float(probabilities[1]) * 100

        return {
            "prediction": (
                "Fraudulent" if prediction == 1 else "Genuine"
            ),
            "fraud_probability": round(fraud_probability, 2),
            "confidence": round(
                float(probabilities[prediction]) * 100, 2
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# RESUME UPLOAD
# --------------------------------------------------

@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in [".pdf", ".docx"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    temp_path = PROJECT_ROOT / "data" / "resumes" / (
        f"upload_{uuid.uuid4().hex}{extension}"
    )

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(content)

        resume_text = extract_resume_text(temp_path)

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the resume."
            )

        skills = extract_skills(resume_text)

        resume_id = str(uuid.uuid4())

        resume_store[resume_id] = resume_text

        return {
            "message": "Resume uploaded successfully",
            "resume_id": resume_id,
            "skills": skills,
            "total_skills": len(skills)
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Resume processing failed: {str(error)}"
        )

    finally:
        if temp_path.exists():
            temp_path.unlink()


# --------------------------------------------------
# JOB RECOMMENDATIONS
# --------------------------------------------------

@app.post("/recommend-jobs")
def recommend_jobs(request: RecommendationRequest):

    resume_text = resume_store.get(request.resume_id)

    if resume_text is None:
        raise HTTPException(
            status_code=404,
            detail="Resume not found. Upload your resume again."
        )

    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Cleaned jobs dataset not found."
        )

    try:
        jobs = pd.read_csv(DATA_PATH)

        genuine_jobs = jobs[
            jobs["fraudulent"] == 0
        ].copy().reset_index(drop=True)

        if genuine_jobs.empty:
            return {"recommendations": []}

        job_texts = (
            genuine_jobs["combined_text"]
            .fillna("")
            .astype(str)
        )

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2),
            min_df=2
        )

        all_texts = [resume_text] + job_texts.tolist()

        vectors = vectorizer.fit_transform(all_texts)

        similarities = cosine_similarity(
            vectors[0], vectors[1:]
        ).flatten()

        resume_skills = set(extract_skills(resume_text))

        results = []

        for index in range(len(genuine_jobs)):

            job = genuine_jobs.iloc[index]

            job_skills = set(
                extract_skills(str(job["combined_text"]))
            )

            matched = sorted(resume_skills & job_skills)
            missing = sorted(job_skills - resume_skills)

            skill_score = (
                len(matched) / len(job_skills) * 100
                if job_skills else 0
            )

            similarity_score = float(similarities[index]) * 100

            final_score = (
                0.4 * similarity_score
                + 0.6 * skill_score
            )

            results.append({
                "job_title": str(job["title"]),
                "department": (
                    str(job["department"])
                    if pd.notna(job.get("department"))
                    and str(job.get("department")).strip()
                    else "Not specified"
                ),
                "similarity_score": round(similarity_score, 2),
                "skill_match_score": round(skill_score, 2),
                "final_score": round(final_score, 2),
                "matched_skills": matched,
                "missing_skills": missing[:10]
            })

        results.sort(
            key=lambda item: item["final_score"],
            reverse=True
        )

        return {
            "resume_skills": sorted(resume_skills),
            "total_jobs_analyzed": len(genuine_jobs),
            "recommendations": results[:request.top_n]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation failed: {str(error)}"
        )
