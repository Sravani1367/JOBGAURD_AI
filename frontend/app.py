import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="JobGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown(
    """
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
    """,
    unsafe_allow_html=True
)

# ---------------- SESSION STATE ----------------

PAGES = [
    "🏠 Dashboard",
    "🔍 Fake Job Detector",
    "📄 Resume Matcher",
    "🎯 Job Recommendations"
]

if "page_navigation" not in st.session_state:
    st.session_state["page_navigation"] = PAGES[0]

if "resume_id" not in st.session_state:
    st.session_state["resume_id"] = None

if "resume_skills" not in st.session_state:
    st.session_state["resume_skills"] = []

if "recommendations" not in st.session_state:
    st.session_state["recommendations"] = None


def navigate_to(page):
    """Update navigation before Streamlit creates the radio widget."""
    st.session_state["page_navigation"] = page


# ---------------- API HELPERS ----------------

def check_backend():
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.ok:
            try:
                return True, response.json()
            except ValueError:
                return True, {}
        return False, {}
    except requests.RequestException:
        return False, {}


def show_api_error(response, action):
    try:
        details = response.json()
    except ValueError:
        details = response.text or "No error details returned."

    st.error(f"{action} failed (HTTP {response.status_code}).")
    st.code(str(details))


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

    backend_online, health_data = check_backend()

    if backend_online:
        st.success("🟢 Backend Connected")
        if health_data.get("model_loaded") is False:
            st.warning("Detection model is not loaded")
    else:
        st.error("🔴 Backend Offline")

    st.divider()
    st.caption("Python | ML | FastAPI | Streamlit")


# ---------------- COMMON HEADER ----------------

st.title("🛡️ JobGuard AI")
st.subheader("Your intelligent assistant for safer job searching")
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

    col1, col2, col3 = st.columns(3)
    col1.metric("ML Models", "2", "Trained")
    col2.metric("Job Dataset", "17,880", "Postings")
    col3.metric("Resume Skills", len(st.session_state.resume_skills))

    st.divider()
    st.subheader("Welcome to JobGuard AI")
    st.write(
        "Your AI-powered platform for detecting fake jobs "
        "and finding opportunities that match your skills."
    )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🔍 Fake Job Detector")
            st.write("Analyze job descriptions for potential fraud.")
            st.button(
                "Open Fake Job Detector",
                key="go_detect",
                on_click=navigate_to,
                args=(PAGES[1],)
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 📄 Resume Matcher")
            st.write("Upload your resume and extract technical skills.")
            st.button(
                "Open Resume Matcher",
                key="go_resume",
                on_click=navigate_to,
                args=(PAGES[2],)
            )

    with st.container(border=True):
        st.markdown("### 🎯 Job Recommendations")
        st.write("Discover genuine jobs matching your resume.")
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

    job_description = st.text_area(
        "Job Description",
        height=250,
        placeholder="Paste the complete job description here..."
    )

    if st.button("Analyze Job Posting", use_container_width=True):
        if not job_description.strip():
            st.warning("Please enter a job description.")
        else:
            try:
                with st.spinner("Analyzing job posting..."):
                    response = requests.post(
                        f"{API_URL}/detect-job",
                        json={"job_description": job_description},
                        timeout=90
                    )

                if response.ok:
                    result = response.json()
                    prediction = result["prediction"]
                    fraud_probability = float(result["fraud_probability"])
                    confidence = float(result["confidence"])

                    st.divider()
                    st.subheader("Analysis Results")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Prediction", prediction)
                    col2.metric(
                        "Fraud Probability",
                        f"{fraud_probability:.1f}%"
                    )
                    col3.metric("Confidence", f"{confidence:.1f}%")

                    st.progress(
                        min(max(fraud_probability / 100, 0), 1)
                    )

                    if prediction.lower() == "fraudulent":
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
                    show_api_error(response, "Job analysis")

            except requests.Timeout:
                st.error(
                    "Job analysis timed out. Check the FastAPI terminal."
                )
            except requests.RequestException as error:
                st.error(f"Backend connection failed: {error}")
            except (KeyError, ValueError) as error:
                st.error(f"The API returned an unexpected response: {error}")


# ==================================================
# RESUME MATCHER
# ==================================================

elif selected_page == PAGES[2]:
    st.header("📄 Resume Analyzer")
    st.write(
        "Upload your resume in PDF or DOCX format "
        "to automatically extract your skills."
    )

    uploaded_file = st.file_uploader(
        "Choose your resume",
        type=["pdf", "docx"]
    )

    if st.button("Upload and Analyze Resume", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please choose a resume first.")
        else:
            try:
                with st.spinner("Extracting resume skills..."):
                    response = requests.post(
                        f"{API_URL}/upload-resume",
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type
                            )
                        },
                        timeout=120
                    )

                if response.ok:
                    result = response.json()
                    st.session_state.resume_id = result["resume_id"]
                    st.session_state.resume_skills = result.get("skills", [])
                    st.session_state.recommendations = None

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
                            " · ".join(st.session_state.resume_skills)
                        )
                    else:
                        st.info("No known skills detected.")

                    st.info(
                        "Your resume is ready for job recommendations."
                    )
                else:
                    show_api_error(response, "Resume upload")

            except requests.Timeout:
                st.error("Resume upload timed out. Please try again.")
            except requests.RequestException as error:
                st.error(f"Resume upload failed: {error}")
            except (KeyError, ValueError) as error:
                st.error(
                    f"The API returned an unexpected response: {error}"
                )

    if st.session_state.resume_id:
        st.divider()
        st.success("Resume is saved for this session.")
        st.caption(f"Resume ID: {st.session_state.resume_id}")


# ==================================================
# JOB RECOMMENDATIONS
# ==================================================

elif selected_page == PAGES[3]:
    st.header("🎯 Intelligent Job Recommendations")
    st.write("Discover genuine job postings matching your resume.")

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

        top_n = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=20,
            value=5
        )

        if st.button("Find Matching Jobs", use_container_width=True):
            try:
                with st.spinner(
                    "Analyzing genuine job postings. This may take a little while..."
                ):
                    response = requests.post(
                        f"{API_URL}/recommend-jobs",
                        json={
                            "resume_id": st.session_state.resume_id,
                            "top_n": top_n
                        },
                        timeout=300
                    )

                if response.ok:
                    st.session_state.recommendations = response.json()
                else:
                    st.session_state.recommendations = None
                    show_api_error(response, "Recommendation request")

            except requests.Timeout:
                st.error(
                    "The recommendation request took longer than 5 minutes. "
                    "Check the FastAPI terminal."
                )
            except requests.RequestException as error:
                st.error(
                    f"Could not retrieve recommendations: {error}"
                )
            except (ValueError, TypeError) as error:
                st.error(
                    f"The API returned an unexpected response: {error}"
                )

        # Render saved results on every rerun.
        result = st.session_state.recommendations

        if result is not None:
            recommendations = result.get("recommendations", [])

            st.success("Recommendations generated!")

            col1, col2 = st.columns(2)
            col1.metric(
                "Genuine Jobs Analyzed",
                f"{result.get('total_jobs_analyzed', 0):,}"
            )
            col2.metric(
                "Recommendations",
                len(recommendations)
            )

            st.divider()
            st.subheader("Your Resume Skills")
            resume_skills = result.get(
                "resume_skills",
                st.session_state.resume_skills
            )

            if resume_skills:
                st.write(" · ".join(resume_skills))
            else:
                st.info("No resume skills were returned.")

            st.divider()
            st.subheader("Top Matching Jobs")

            if not recommendations:
                st.info("No recommendations found.")

            for index, job in enumerate(recommendations, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"### {index}. "
                        f"{job.get('job_title', 'Untitled job')}"
                    )

                    st.caption(
                        "Department: "
                        f"{job.get('department') or 'Not specified'}"
                    )

                    col1, col2, col3 = st.columns(3)
                    col1.metric(
                        "Final Score",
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

                    st.markdown("**Matched Skills**")
                    matched = job.get("matched_skills", [])

                    if matched:
                        st.success(", ".join(matched))
                    else:
                        st.info("No matched skills detected.")

                    st.markdown("**Skills to Develop**")
                    missing = job.get("missing_skills", [])

                    # Use normal if/else blocks. Do not use a conditional
                    # expression with Streamlit display functions here.
                    if missing:
                        st.warning(", ".join(missing))
                    else:
                        st.success(
                            "No missing skills detected by the current "
                            "skill dictionary."
                        )


# ---------------- FOOTER ----------------

st.divider()
st.markdown(
    """
    <div style="text-align:center;color:#94a3b8;padding:15px;">
        🛡️ <b>JobGuard AI</b><br>
        AI-Powered Fake Job Detection & Resume Matching<br>
        Built using Python, Scikit-learn, FastAPI and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
