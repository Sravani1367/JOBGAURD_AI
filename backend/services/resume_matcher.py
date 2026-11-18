
import pandas as pd
import re
import sys
import os
from pathlib import Path

from docx import Document
import pymupdf

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


def extract_resume_text(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Resume not found: {file_path}")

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


def match_jobs(resume_text, jobs, top_n=5):
    job_texts = jobs["combined_text"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2
    )

    all_texts = [resume_text] + job_texts.tolist()
    vectors = vectorizer.fit_transform(all_texts)

    resume_vector = vectors[0]
    job_vectors = vectors[1:]

    similarities = cosine_similarity(
        resume_vector, job_vectors
    ).flatten()

    resume_skills = set(extract_skills(resume_text))
    results = []

    for index in range(len(jobs)):
        job = jobs.iloc[index]

        job_text = str(job["combined_text"])
        job_skills = set(extract_skills(job_text))

        matched = sorted(resume_skills & job_skills)
        missing = sorted(job_skills - resume_skills)

        skill_match_score = (
            round(len(matched) / len(job_skills) * 100, 2)
            if job_skills else 0
        )

        similarity_score = round(
            float(similarities[index]) * 100, 2
        )

        final_score = round(
            (0.4 * similarity_score)
            + (0.6 * skill_match_score),
            2
        )

        results.append({
            "job_title": job["title"],
            "department": job.get("department") or "Not specified",
            "similarity_score": similarity_score,
            "skill_match_score": skill_match_score,
            "final_score": final_score,
            "matched_skills": matched,
            "missing_skills": missing[:10],
            "fraudulent": int(job["fraudulent"])
        })

    results.sort(
        key=lambda job: job["final_score"],
        reverse=True
    )

    return results[:top_n], resume_skills


def main():
    if len(sys.argv) < 2:
        print(
            "Usage: python backend/services/resume_matcher.py "
            "data/resumes/your_resume.pdf"
        )
        return

    resume_path = sys.argv[1]

    print("\nLoading resume...")

    resume_text = extract_resume_text(resume_path)

    if not resume_text.strip():
        print("No readable text found in resume.")
        return

    print("Resume extracted successfully!")

    resume_skills = extract_skills(resume_text)

    print("\n========== RESUME SKILLS ==========")

    if resume_skills:
        for skill in resume_skills:
            print("-", skill)
    else:
        print("No known skills detected.")

    jobs = pd.read_csv("data/processed/cleaned_jobs.csv")

    genuine_jobs = jobs[
        jobs["fraudulent"] == 0
    ].copy()

    print("\nAnalyzing genuine job postings...")

    results, _ = match_jobs(
        resume_text,
        genuine_jobs,
        top_n=5
    )

    print("\n========== TOP 5 JOB MATCHES ==========")

    for number, result in enumerate(results, start=1):
        print(f"\n{number}. {result['job_title']}")
        print("Similarity:", str(result["similarity_score"]) + "%")
        print("Skill Match:", str(result["skill_match_score"]) + "%")
        print("Final Score:", str(result["final_score"]) + "%")
        print(
            "Matched skills:",
            ", ".join(result["matched_skills"]) or "None"
        )
        print(
            "Missing skills:",
            ", ".join(result["missing_skills"]) or "None"
        )

    os.makedirs("data/processed", exist_ok=True)

    output = pd.DataFrame(results)

    output.to_json(
        "data/processed/job_matches.json",
        orient="records",
        indent=4
    )

    print("\nResults saved to data/processed/job_matches.json")


if __name__ == "__main__":
    main()
