
import os
import re
import uuid
from pathlib import Path

import joblib
import pandas as pd
import pymupdf
import requests
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

MODEL_PATH = PROJECT_ROOT / "models" / "fake_job_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_jobs.csv"

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "").strip()
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "").strip()

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"


# --------------------------------------------------
# APP INITIALIZATION
# --------------------------------------------------

app = FastAPI(
    title="JobGuard AI",
    description="AI-powered fake job detection and resume matching API",
    version="1.1.0"
)

resume_store = {}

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
    "machine learning", "deep learning",
    "artificial intelligence", "nlp", "data science",
    "pandas", "numpy", "scikit-learn", "tensorflow",
    "pytorch", "fastapi", "flask", "django",
    "html", "css", "react", "node.js",
    "aws", "azure", "docker", "kubernetes",
    "git", "github", "linux", "langchain",
    "langgraph", "llm", "power bi", "tableau",
    "excel", "rest api", "data analysis"
]


# --------------------------------------------------
# REQUEST SCHEMAS
# --------------------------------------------------

class JobRequest(BaseModel):
    job_description: str = Field(min_length=1)


class RecommendationRequest(BaseModel):
    resume_id: str
    top_n: int = Field(default=5, ge=1, le=20)


class LiveRecommendationRequest(BaseModel):
    resume_id: str
    top_n: int = Field(default=10, ge=1, le=20)
    query: str | None = Field(default=None, max_length=100)


# --------------------------------------------------
# RESUME FUNCTIONS
# --------------------------------------------------

def extract_resume_text(file_path: Path) -> str:

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        with pymupdf.open(file_path) as pdf:
            return "\n".join(
                page.get_text() for page in pdf
            )

    if extension == ".docx":

        document = Document(file_path)

        return "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    raise ValueError("Only PDF and DOCX files are supported.")


def extract_skills(text: str) -> list[str]:

    text = (text or "").lower()

    return sorted({
        skill
        for skill in SKILLS
        if re.search(
            r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
            text
        )
    })


def match_scores(resume_text: str, job_texts: list[str]) -> list[float]:

    if not job_texts:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
        min_df=1
    )

    matrix = vectorizer.fit_transform(
        [resume_text] + job_texts
    )

    return (
        cosine_similarity(matrix[0], matrix[1:]).flatten() * 100
    ).tolist()


def score_job(
    resume_skills: set[str],
    job_text: str,
    similarity: float
) -> dict:

    job_skills = set(extract_skills(job_text))

    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)

    skill_score = (
        len(matched) / len(job_skills) * 100
        if job_skills else 0.0
    )

    final_score = (
        0.4 * float(similarity)
        + 0.6 * skill_score
    )

    return {
        "similarity_score": round(float(similarity), 2),
        "skill_match_score": round(skill_score, 2),
        "final_score": round(final_score, 2),
        "matched_skills": matched,
        "missing_skills": missing[:10]
    }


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
        "dataset_available": DATA_PATH.exists(),
        "adzuna_configured": bool(
            ADZUNA_APP_ID and ADZUNA_APP_KEY
        )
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
            fake_job_model.predict(
                [request.job_description]
            )[0]
        )

        probabilities = fake_job_model.predict_proba(
            [request.job_description]
        )[0]

        return {
            "prediction": (
                "Fraudulent" if prediction == 1 else "Genuine"
            ),
            "fraud_probability": round(
                float(probabilities[1]) * 100, 2
            ),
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

    temp_path = (
        PROJECT_ROOT
        / "data"
        / "resumes"
        / f"upload_{uuid.uuid4().hex}{extension}"
    )

    try:

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        temp_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_path.write_bytes(content)

        text = extract_resume_text(temp_path)

        if not text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in the resume."
            )

        skills = extract_skills(text)

        resume_id = str(uuid.uuid4())

        resume_store[resume_id] = text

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
            detail=f"Resume processing failed: {error}"
        )

    finally:

        if temp_path.exists():
            temp_path.unlink()


# --------------------------------------------------
# EXISTING DATASET-BASED JOB RECOMMENDATIONS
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

        if "fraudulent" not in jobs or "combined_text" not in jobs:

            raise HTTPException(
                status_code=500,
                detail="Dataset needs fraudulent and combined_text columns."
            )

        genuine = jobs[
            jobs["fraudulent"] == 0
        ].copy().reset_index(drop=True)

        texts = (
            genuine["combined_text"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        similarities = match_scores(resume_text, texts)

        resume_skills = set(extract_skills(resume_text))

        results = []

        for i, job in genuine.iterrows():

            department = job.get("department")

            results.append({
                "job_title": str(
                    job.get("title", "Untitled job")
                ),
                "department": (
                    str(department)
                    if pd.notna(department)
                    and str(department).strip()
                    else "Not specified"
                ),
                **score_job(
                    resume_skills,
                    texts[i],
                    similarities[i]
                )
            })

        results.sort(
            key=lambda x: x["final_score"],
            reverse=True
        )

        return {
            "resume_skills": sorted(resume_skills),
            "total_jobs_analyzed": len(genuine),
            "recommendations": results[:request.top_n]
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Recommendation failed: {error}"
        )


# --------------------------------------------------
# LIVE INDIA JOBS - ADZUNA API
# --------------------------------------------------

@app.post("/recommend-live-jobs")
def recommend_live_jobs(request: LiveRecommendationRequest):

    resume_text = resume_store.get(request.resume_id)

    if resume_text is None:

        raise HTTPException(
            status_code=404,
            detail="Resume not found. Upload your resume again."
        )

    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:

        raise HTTPException(
            status_code=503,
            detail=(
                "Adzuna credentials are missing. "
                "Check the project-root .env file and restart the backend."
            )
        )

    resume_skills = set(extract_skills(resume_text))

    search_query = (
        (request.query or "").strip()
        or " ".join(sorted(resume_skills)[:3])
    )

    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "results_per_page": 50,
        "what": search_query,
        "where": "India",
        "content-type": "application/json"
    }

    try:

        response = requests.get(
            ADZUNA_URL,
            params=params,
            timeout=25
        )

        if response.status_code in (401, 403):

            raise HTTPException(
                status_code=502,
                detail=(
                    "Adzuna rejected the credentials. "
                    "Check your keys in .env."
                )
            )

        response.raise_for_status()

        payload = response.json()

    except HTTPException:
        raise

    except requests.Timeout:

        raise HTTPException(
            status_code=504,
            detail="Adzuna request timed out."
        )

    except requests.RequestException as error:

        raise HTTPException(
            status_code=502,
            detail=f"Adzuna request failed: {error}"
        )

    except ValueError:

        raise HTTPException(
            status_code=502,
            detail="Adzuna returned an invalid response."
        )

    jobs = []

    for item in payload.get("results", []):

        company = item.get("company") or {}
        location = item.get("location") or {}
        category = item.get("category") or {}

        title = item.get("title") or "Untitled job"
        description = item.get("description") or ""

        text = (
            f"{title} {description} "
            f"{category.get('label', '')}"
        )

        jobs.append({
            "job_title": title,
            "company": company.get("display_name") or "Not specified",
            "location": location.get("display_name") or "India",
            "category": category.get("label") or "Not specified",
            "salary_min": item.get("salary_min"),
            "salary_max": item.get("salary_max"),
            "created": item.get("created"),
            "apply_url": item.get("redirect_url"),
            "job_text": text
        })

    texts = [
        job["job_text"] for job in jobs
    ]

    similarities = match_scores(
        resume_text,
        texts
    )

    results = []

    for i, job in enumerate(jobs):

        results.append({
            **{
                key: value
                for key, value in job.items()
                if key != "job_text"
            },
            **score_job(
                resume_skills,
                job["job_text"],
                similarities[i]
            )
        })

    results.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    return {
        "source": "Adzuna",
        "location": "India",
        "search_query": search_query or "Resume skills",
        "total_jobs_found": len(results),
        "resume_skills": sorted(resume_skills),
        "recommendations": results[:request.top_n],
        "notice": (
            "Live listings are supplied by Adzuna. "
            "Match scores show text and skill similarity; "
            "they do not verify employers or guarantee a listing is genuine."
        )
    }
