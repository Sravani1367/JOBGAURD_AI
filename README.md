# 🛡️ JobGuard AI – Fake Job Detection & Resume Matching

An AI-powered application designed to help job seekers identify potentially fraudulent job postings, match resumes with job descriptions, and discover relevant job opportunities.

## 🚀 Project Overview

JobGuard AI combines Machine Learning, Natural Language Processing (NLP), and web technologies to make the job search process safer and more efficient.

The application provides fake job detection, resume matching, skill extraction, and job recommendations through an interactive Streamlit interface.

## ✨ Key Features

### 1. Fake Job Detection
- Detects potentially fraudulent job postings using Machine Learning.
- Uses TF-IDF for text feature extraction.
- Implements Logistic Regression and Random Forest classification models.
- Predicts whether a job posting is potentially fraudulent or legitimate.

### 2. Resume Matching
- Supports PDF and DOCX resume uploads.
- Extracts relevant information and skills from resumes.
- Compares resume content with job descriptions.
- Calculates a resume relevance score.

### 3. Job Recommendations
- Recommends jobs based on resume information.
- Uses text similarity and skill matching to identify relevant opportunities.
- Helps users discover jobs that align with their skills.

### 4. Live Job Recommendations
- Integrates the Adzuna API to retrieve live job listings.
- Ranks available job listings based on relevance to the resume.
- Helps users explore additional job opportunities.

## 🧠 Machine Learning Approach

The fake job detection model is trained using the EMSCAD dataset, containing 17,880 job postings.

**Algorithms used:**
- Logistic Regression
- Random Forest Classifier

**Text processing:**
- Natural Language Processing
- TF-IDF Vectorization
- Text preprocessing and feature extraction

**Reported Logistic Regression accuracy: 98.57%.**

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| Algorithms | Logistic Regression, Random Forest |
| API Integration | Adzuna API |
| Resume Processing | PDF and DOCX parsing |

## 📂 Project Structure

```text
AIGAURD/
│
├── backend/
│   ├── main.py
│   └── services/
│       └── resume_matcher.py
│
├── frontend/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── fake_job_model.pkl
│
├── notebooks/
│
├── DOC-20261126-WA0001.pdf
├── JobGuard_AI_Project_Review_.pptx
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.9 or above
- Git
- pip

### Step 1: Clone the repository

```bash
git clone https://github.com/Sravani1367/JOBGAURD_AI.git
cd JOBGAURD_AI
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

For Windows PowerShell:

```powershell
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure environment variables

Create a `.env` file in the project root and add the required Adzuna API credentials for live job recommendations.

**Never upload your `.env` file or API secrets to GitHub.**

## ▶️ Running the Application

### Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the Streamlit frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

## 🔗 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend health |
| POST | `/detect-job` | Detects potentially fraudulent job postings |
| POST | `/upload-resume` | Uploads a resume |
| POST | `/recommend-jobs` | Recommends relevant jobs |
| POST | `/recommend-live-jobs` | Retrieves relevant live job listings |

## 📊 Resume Matching Logic

The resume matching approach combines two components:

- **Text Similarity – 40%**
- **Skill Matching – 60%**

The combined score helps identify how closely a resume aligns with a job description.

## ⚠️ Important Note

Live job listings retrieved through the Adzuna API are ranked based on relevance. They are not automatically verified as legitimate by the historical fake job detection model.

Machine Learning predictions are not a guarantee that a job posting is genuine or fraudulent. Users should independently verify employers and job opportunities.

## 🔮 Future Enhancements

- Improve model generalization using additional datasets.
- Enhance resume parsing and skill extraction.
- Improve job recommendation accuracy.
- Add explainable AI features for fraud predictions.
- Develop a more comprehensive user experience.

## 👩‍💻 Author

**Pentakota Sravani**

Computer Science and Engineering

GitHub: [Sravani1367](https://github.com/Sravani1367)

---

⭐ If you find this project interesting, feel free to explore the repository!
