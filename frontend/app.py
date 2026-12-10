
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="JobGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #111c30;
}
[data-testid="stMetric"] {
    background: #17243a;
    border: 1px solid #263750;
    padding: 16px;
    border-radius: 12px;
}
.stButton button {
    background: #0d9488;
    color: white;
    border-radius: 9px;
    border: none;
    min-height: 42px;
    font-weight: 600;
}
.stButton button:hover {
    background: #0f766e;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

PAGES = [
    "🏠 Dashboard",
    "🔍 Fake Job Detector",
    "📄 Resume Matcher",
    "🎯 Job Recommendations"
]

for key, default in {
    "page_navigation": PAGES[0],
    "resume_id": None,
    "resume_skills": [],
    "recommendations": None,
    "live_recommendations": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def navigate_to(page):
    st.session_state["page_navigation"] = page


# ---------------- API HELPERS ----------------

def check_backend():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        return (True, response.json()) if response.ok else (False, {})

    except requests.RequestException:
        return False, {}


def show_api_error(response, action):
    try:
        details = response.json()
    except ValueError:
        details = response.text or "No error details returned."

    st.error(f"{action} failed (HTTP {response.status_code}).")
    st.code(str(details))


def show_scores(job):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Final Match",
        f"{float(job.get('final_score', 0)):.1f}%"
    )

    col2.metric(
        "Skill Match",
        f"{float(job.get('skill_match_score', 0)):.1f}%"
    )

    col3.metric(
        "Text Similarity",
        f"{float(job.get('similarity_score', 0)):.1f}%"
    )

    matched = job.get("matched_skills", [])
    missing = job.get("missing_skills", [])

    st.markdown("**Matched Skills**")

    if matched:
        st.success(", ".join(matched))
    else:
        st.info("No matched skills detected.")

    st.markdown("**Skills to Develop**")

    if missing:
        st.warning(", ".join(missing))
    else:
        st.success(
            "No missing skills detected by the current skill dictionary."
        )


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🛡️ JobGuard AI")
    st.caption("AI-Powered Job Safety Platform")
    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Navigate",
        PAGES,
        key="page_navigation",
        label_visibility="collapsed"
    )

    st.divider()

    online, health = check_backend()

    if online:

        st.success("🟢 Backend Connected")

        if health.get("model_loaded") is False:
            st.warning("Detection model is not loaded")

        if health.get("adzuna_configured"):
            st.success("🟢 Adzuna Configured")
        else:
            st.warning("Adzuna credentials not configured")

    else:
        st.error("🔴 Backend Offline")

    st.divider()

    st.caption("Python | ML | FastAPI | Streamlit | Adzuna")


# ---------------- COMMON HEADER ----------------

st.title("🛡️ JobGuard AI")

st.subheader(
    "Your intelligent assistant for safer job searching"
)

st.write(
    "Detect fraudulent job postings, analyze resumes "
    "and discover relevant job opportunities."
)

st.divider()


# ==================================================
# DASHBOARD
# ==================================================

if selected_page == PAGES[0]:

    st.header("Dashboard Overview")

    a, b, c = st.columns(3)

    a.metric("ML Models", "2", "Trained")
    b.metric("Job Dataset", "17,880", "Postings")

    c.metric(
        "Resume Skills",
        len(st.session_state.resume_skills)
    )

    st.divider()

    st.subheader("Welcome to JobGuard AI")

    st.write(
        "Your AI-powered platform for detecting fake jobs "
        "and finding opportunities that match your skills."
    )

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown("### 🔍 Fake Job Detector")

            st.write(
                "Analyze job descriptions for potential fraud."
            )

            st.button(
                "Open Fake Job Detector",
                key="go_detect",
                on_click=navigate_to,
                args=(PAGES[1],)
            )

    with b:

        with st.container(border=True):

            st.markdown("### 📄 Resume Matcher")

            st.write(
                "Upload your resume and extract technical skills."
            )

            st.button(
                "Open Resume Matcher",
                key="go_resume",
                on_click=navigate_to,
                args=(PAGES[2],)
            )

    with st.container(border=True):

        st.markdown("### 🎯 Job Recommendations")

        st.write(
            "Find dataset matches and live India job listings."
        )

        st.button(
            "Explore Recommendations",
            key="go_recommend",
            on_click=navigate_to,
            args=(PAGES[3],)
        )


# ==================================================
# FAKE JOB DETECTOR
# ==================================================

elif selected_page == PAGES[1]:

    st.header("🔍 Fake Job Detection")

    st.write(
        "Paste a job description below to check "
        "whether it may be fraudulent."
    )

    description = st.text_area(
        "Job Description",
        height=250,
        placeholder="Paste the complete job description here..."
    )

    if st.button(
        "Analyze Job Posting",
        use_container_width=True
    ):

        if not description.strip():

            st.warning("Please enter a job description.")

        else:

            try:

                with st.spinner("Analyzing job posting..."):

                    response = requests.post(
                        f"{API_URL}/detect-job",
                        json={"job_description": description},
                        timeout=90
                    )

                if response.ok:

                    result = response.json()

                    a, b, c = st.columns(3)

                    a.metric(
                        "Prediction",
                        result["prediction"]
                    )

                    b.metric(
                        "Fraud Probability",
                        f"{float(result['fraud_probability']):.1f}%"
                    )

                    c.metric(
                        "Confidence",
                        f"{float(result['confidence']):.1f}%"
                    )

                    st.progress(
                        min(
                            max(
                                float(result["fraud_probability"]) / 100,
                                0
                            ),
                            1
                        )
                    )

                    if result["prediction"].lower() == "fraudulent":

                        st.error(
                            "⚠️ This posting may be fraudulent. "
                            "Verify the employer before sharing "
                            "personal information or money."
                        )

                    else:

                        st.success(
                            "The model classified this posting as genuine. "
                            "This does not guarantee the job is safe."
                        )

                else:

                    show_api_error(
                        response,
                        "Job analysis"
                    )

            except requests.RequestException as error:

                st.error(
                    f"Backend request failed: {error}"
                )


# ==================================================
# RESUME MATCHER
# ==================================================

elif selected_page == PAGES[2]:

    st.header("📄 Resume Analyzer")

    st.write(
        "Upload your resume in PDF or DOCX format "
        "to automatically extract your skills."
    )

    uploaded = st.file_uploader(
        "Choose your resume",
        type=["pdf", "docx"]
    )

    if st.button(
        "Upload and Analyze Resume",
        use_container_width=True
    ):

        if uploaded is None:

            st.warning("Please choose a resume first.")

        else:

            try:

                with st.spinner("Extracting resume skills..."):

                    response = requests.post(
                        f"{API_URL}/upload-resume",
                        files={
                            "file": (
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type
                            )
                        },
                        timeout=120
                    )

                if response.ok:

                    result = response.json()

                    st.session_state.resume_id = result["resume_id"]

                    st.session_state.resume_skills = result.get(
                        "skills",
                        []
                    )

                    st.session_state.recommendations = None
                    st.session_state.live_recommendations = None

                    st.success("Resume uploaded successfully!")

                    st.metric(
                        "Total Skills Detected",
                        result.get(
                            "total_skills",
                            len(st.session_state.resume_skills)
                        )
                    )

                    st.subheader("Extracted Skills")

                    if st.session_state.resume_skills:

                        st.write(
                            " · ".join(
                                st.session_state.resume_skills
                            )
                        )

                    else:

                        st.info("No known skills detected.")

                    st.info(
                        "Your resume is ready for job recommendations."
                    )

                else:

                    show_api_error(
                        response,
                        "Resume upload"
                    )

            except requests.RequestException as error:

                st.error(
                    f"Resume upload failed: {error}"
                )

    if st.session_state.resume_id:

        st.divider()

        st.success(
            "Resume is saved for this backend session."
        )

        st.caption(
            f"Resume ID: {st.session_state.resume_id}"
        )


# ==================================================
# JOB RECOMMENDATIONS
# ==================================================

elif selected_page == PAGES[3]:

    st.header("🎯 Intelligent Job Recommendations")

    st.write(
        "Compare historical dataset matches "
        "with live India job listings."
    )

    if not st.session_state.resume_id:

        st.warning(
            "Please upload your resume in the Resume Matcher page first."
        )

        st.button(
            "Go to Resume Matcher",
            key="go_resume_from_recommendations",
            on_click=navigate_to,
            args=(PAGES[2],)
        )

    else:

        st.success("Resume is ready for matching.")

        tab_data, tab_live = st.tabs([
            "📚 Dataset Recommendations",
            "🌐 Live India Jobs (Adzuna)"
        ])


        # ------------------------------------------
        # DATASET RECOMMENDATIONS
        # ------------------------------------------

        with tab_data:

            n = st.slider(
                "Number of dataset recommendations",
                1,
                20,
                5,
                key="dataset_n"
            )

            if st.button(
                "Find Dataset Matching Jobs",
                use_container_width=True
            ):

                try:

                    with st.spinner("Analyzing dataset jobs..."):

                        response = requests.post(
                            f"{API_URL}/recommend-jobs",
                            json={
                                "resume_id": st.session_state.resume_id,
                                "top_n": n
                            },
                            timeout=300
                        )

                    if response.ok:

                        st.session_state.recommendations = (
                            response.json()
                        )

                    else:

                        st.session_state.recommendations = None

                        show_api_error(
                            response,
                            "Dataset recommendation"
                        )

                except requests.RequestException as error:

                    st.error(
                        f"Could not retrieve recommendations: {error}"
                    )

            result = st.session_state.recommendations

            if result is not None:

                jobs = result.get("recommendations", [])

                a, b = st.columns(2)

                a.metric(
                    "Genuine Historical Jobs Analyzed",
                    f"{result.get('total_jobs_analyzed', 0):,}"
                )

                b.metric(
                    "Recommendations",
                    len(jobs)
                )

                st.subheader("Your Resume Skills")

                st.write(
                    " · ".join(
                        result.get(
                            "resume_skills",
                            st.session_state.resume_skills
                        )
                    )
                )

                for i, job in enumerate(jobs, 1):

                    with st.container(border=True):

                        st.markdown(
                            f"### {i}. {job.get('job_title', 'Untitled job')}"
                        )

                        st.caption(
                            f"Department: {job.get('department') or 'Not specified'}"
                        )

                        show_scores(job)


        # ------------------------------------------
        # LIVE ADZUNA JOBS
        # ------------------------------------------

        with tab_live:

            st.caption(
                "Live listings returned by Adzuna for India."
            )

            query = st.text_input(
                "Job role or search keywords (optional)",
                placeholder="e.g. Python Developer, Data Analyst"
            )

            n_live = st.slider(
                "Number of live jobs to show",
                1,
                20,
                10,
                key="live_n"
            )

            if st.button(
                "Find Live India Jobs",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Fetching live India jobs and matching your resume..."
                    ):

                        response = requests.post(
                            f"{API_URL}/recommend-live-jobs",
                            json={
                                "resume_id": st.session_state.resume_id,
                                "top_n": n_live,
                                "query": query.strip() or None
                            },
                            timeout=60
                        )

                    if response.ok:

                        st.session_state.live_recommendations = (
                            response.json()
                        )

                    else:

                        st.session_state.live_recommendations = None

                        show_api_error(
                            response,
                            "Live job search"
                        )

                except requests.RequestException as error:

                    st.error(
                        f"Could not retrieve live jobs: {error}"
                    )

            result = st.session_state.live_recommendations

            if result is not None:

                jobs = result.get("recommendations", [])

                st.success(
                    f"{result.get('total_jobs_found', 0)} "
                    "live listings retrieved from Adzuna."
                )

                st.caption(
                    f"Search: {result.get('search_query') or 'Resume skills'} · India"
                )

                if result.get("notice"):

                    st.info(result["notice"])

                if not jobs:

                    st.warning(
                        "No jobs returned. Try a broader job title or skill."
                    )

                for i, job in enumerate(jobs, 1):

                    with st.container(border=True):

                        st.markdown(
                            f"### {i}. {job.get('job_title', 'Untitled job')}"
                        )

                        st.write(
                            f"**Company:** {job.get('company') or 'Not specified'}"
                        )

                        st.write(
                            f"**Location:** {job.get('location') or 'India'}"
                        )

                        st.write(
                            f"**Category:** {job.get('category') or 'Not specified'}"
                        )

                        low = job.get("salary_min")
                        high = job.get("salary_max")

                        if low is not None and high is not None:

                            st.write(
                                f"**Salary shown by source:** {low:,.0f} – {high:,.0f}"
                            )

                        elif low is not None:

                            st.write(
                                f"**Salary shown by source:** From {low:,.0f}"
                            )

                        elif high is not None:

                            st.write(
                                f"**Salary shown by source:** Up to {high:,.0f}"
                            )

                        else:

                            st.write(
                                "**Salary:** Not provided by source"
                            )

                        show_scores(job)

                        if job.get("apply_url"):

                            st.link_button(
                                "View job / Apply on Adzuna",
                                job["apply_url"]
                            )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center;color:#94a3b8;padding:15px;">
🛡️ <b>JobGuard AI</b><br>
AI-Powered Fake Job Detection & Resume Matching<br>
Built using Python, Scikit-learn, FastAPI, Streamlit and Adzuna
</div>
""", unsafe_allow_html=True)
