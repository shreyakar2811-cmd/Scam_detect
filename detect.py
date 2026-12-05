
import streamlit as st
import joblib
import os

# PAGE CONFIG
st.set_page_config(
    page_title="ScamShield",
    page_icon="🛡️",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {background:#F5F8F7;}
h1 {color:#145C46;}
div.stButton>button {
    background:#176B50;
    color:white;
    border-radius:8px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    model = joblib.load("outputs/scamshield_binary_model.pkl")
    tfidf = joblib.load("outputs/tfidf_vectorizer.pkl")
    return model, tfidf

try:
    if not os.path.exists("outputs/scamshield_binary_model.pkl"):
        st.error("ML model file not found!")
        st.stop()

    if not os.path.exists("outputs/tfidf_vectorizer.pkl"):
        st.error("TF-IDF file not found!")
        st.stop()

    model, tfidf = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# SIDEBAR
st.sidebar.title("🛡️ ScamShield")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Scam Detection", "About"]
)

st.sidebar.divider()
st.sidebar.success("ML Model Loaded")
st.sidebar.success("TF-IDF Loaded")

# HOME PAGE
if page == "Home":

    st.title("🛡️ ScamShield")
    st.subheader("NLP-Based Job and Internship Scam Detection System")

    st.write("""
    Protect yourself from fraudulent job offers and internship
    opportunities using Machine Learning and Natural Language Processing.
    """)

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.info("🧠 **NLP Analysis**\n\nAnalyzes recruitment messages.")
    c2.success("🛡️ **Scam Detection**\n\nIdentifies suspicious offers.")
    c3.warning("🔐 **User Safety**\n\nProvides safety recommendations.")

    st.subheader("How It Works")

    st.markdown("""
    1. Paste a job or internship message.
    2. TF-IDF converts text into numerical features.
    3. The ML model analyzes the message.
    4. The system predicts SAFE or SCAM.
    5. Safety recommendations are displayed.
    """)

    if st.button("Start Scam Detection"):
        st.session_state["page"] = "Scam Detection"
        st.rerun()

# DETECTION PAGE
elif page == "Scam Detection":

    st.title("🔍 Message Analyzer")
    st.write("Paste any job or internship opportunity below.")

    examples = {
        "Suspicious Internship Offer":
        "Congratulations! You are selected. Pay Rs. 1500 registration fee to confirm your internship.",

        "Normal Job Opportunity":
        "We are hiring software engineering interns. Submit your resume through our official careers portal."
    }

    example = st.selectbox(
        "Try an example",
        ["Select example"] + list(examples.keys())
    )

    if st.button("Use Example") and example != "Select example":
        st.session_state["message"] = examples[example]

    message = st.text_area(
        "Enter Recruitment Message",
        value=st.session_state.get("message", ""),
        height=180,
        key="job_input"
    )

    if st.button("🔍 Analyze Message", use_container_width=True):

        if not message.strip():
            st.warning("Please enter a message first.")

        else:
            try:
                vector = tfidf.transform([message])
                prediction = model.predict(vector)[0]
                label = str(prediction).upper()

                is_scam = "SCAM" in label or "FRAUD" in label

                st.divider()
                st.header("📊 Detection Result")

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(vector)[0]
                    classes = [str(x).upper() for x in model.classes_]

                    confidence = max(probs) * 100

                    scam_prob = next(
                        (p * 100 for x, p in zip(classes, probs)
                         if "SCAM" in x or "FRAUD" in x),
                        None
                    )

                    safe_prob = next(
                        (p * 100 for x, p in zip(classes, probs)
                         if "SAFE" in x or "LEGIT" in x),
                        None
                    )

                else:
                    confidence = None
                    scam_prob = safe_prob = None

                c1, c2 = st.columns(2)

                with c1:
                    if is_scam:
                        st.error("⚠️ POSSIBLE SCAM")
                    else:
                        st.success("✅ CLASSIFIED AS SAFE")

                    st.subheader(label)

                with c2:
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%" if confidence is not None else "Unavailable"
                    )

                if scam_prob is not None:
                    c1, c2 = st.columns(2)
                    c1.metric("Scam Probability", f"{scam_prob:.2f}%")
                    c2.metric("Safe Probability", f"{safe_prob:.2f}%"
                              if safe_prob is not None else "Unavailable")
                    st.progress(min(max(scam_prob / 100, 0), 1))

                st.divider()
                st.header("🛡️ Recommended Actions")

                if is_scam:
                    st.error("Potentially fraudulent message detected!")
                    st.markdown("""
                    - Do not pay registration or interview fees.
                    - Never share OTPs or banking details.
                    - Avoid suspicious links.
                    - Verify the company through its official website.
                    - Report suspected fraud.
                    """)

                elif confidence is not None and confidence < 70:
                    st.warning("Manual verification is recommended.")
                    st.markdown("""
                    - Verify the company independently.
                    - Check the official job advertisement.
                    - Confirm recruiter identity.
                    - Never pay money to secure a job.
                    """)

                else:
                    st.success("The message has been classified as SAFE.")
                    st.markdown("""
                    - Verify the official company website.
                    - Check the recruiter's email.
                    - Read the job description carefully.
                    - Never pay money to obtain a job.
                    """)

                st.divider()
                st.caption(
                    "Disclaimer: AI predictions are not guarantees. "
                    "Always independently verify job opportunities."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ABOUT PAGE
elif page == "About":

    st.title("ℹ️ About ScamShield")

    st.write("""
    ScamShield is an academic project designed to identify
    potentially fraudulent job and internship opportunities.

    It uses Natural Language Processing and Machine Learning
    to classify recruitment messages.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Machine Learning
    - Natural Language Processing
    - TF-IDF Vectorization
    - Joblib
    """)

    st.subheader("System Workflow")

    st.code("""
User Input
    ↓
TF-IDF Processing
    ↓
Trained ML Model
    ↓
SAFE / SCAM Prediction
    ↓
Safety Recommendations
    """)

# FOOTER
st.divider()
st.caption("🛡️ ScamShield | AI-Based Job and Internship Scam Detection")
