
import streamlit as st
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScamShield",
    page_icon="🛡️",
    layout="centered"
)

# ==========================================
# 2. LOAD EXISTING TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "outputs/scamshield_binary_model.pkl"
    )

    tfidf = joblib.load(
        "outputs/tfidf_vectorizer.pkl"
    )

    return model, tfidf


model, tfidf = load_model()

# ==========================================
# 3. HEADER
# ==========================================

st.title("🛡️ ScamShield")

st.subheader(
    "NLP-Based Job and Internship Scam Detection System"
)

st.write(
    "Detect suspicious job and internship messages using "
"Natural Language Processing (NLP)."
)

st.divider()

# ==========================================
# 4. USER INPUT
# ==========================================

st.markdown("### Enter Job or Internship Message")

message = st.text_area(
    "Paste your message below:",
    height=180,
    placeholder="Enter your job offer or recruitment message..."
)

# ==========================================
# 5. DETECTION BUTTON
# ==========================================

if st.button("🔍 Check Message", use_container_width=True):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        # TF-IDF transformation
        message_vector = tfidf.transform([message])

        # Model prediction
        prediction = model.predict(message_vector)[0]

        # Prediction probabilities
        probabilities = model.predict_proba(
            message_vector
        )[0]

        # Confidence of predicted class
        predicted_index = list(model.classes_).index(
            prediction
        )

        confidence = (
            probabilities[predicted_index] * 100
        )

        # ======================================
        # 6. DISPLAY PREDICTION
        # ======================================

        st.divider()

        st.header("Detection Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Prediction",
                prediction
            )

        with col2:
            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

        st.progress(int(confidence))

        # ======================================
        # 7. RECOMMENDATION MODULE
        # ======================================

        st.header("Recommended Actions")

        if prediction == "SCAM":

            st.error(
                "⚠️ POSSIBLE JOB SCAM DETECTED!"
            )

            st.write(
                "Our system has identified suspicious "
                "signs in this recruitment message."
            )

            st.markdown("""
            **Recommended Actions:**

            1. Do not pay registration or interview fees.
            2. Do not share OTP, passwords or bank details.
            3. Avoid clicking suspicious links.
            4. Verify the company through its official website.
            5. Report the message if it is fraudulent.
            """)

        elif confidence < 70:

            st.warning(
                "⚠️ MANUAL VERIFICATION REQUIRED"
            )

            st.write(
                "The model classified this message as SAFE, "
                "but its confidence is relatively low."
            )

            st.markdown("""
            **Recommended Actions:**

            1. Do not rely only on this prediction.
            2. Verify the company and recruiter independently.
            3. Check the official job posting.
            4. Do not pay money to secure a job.
            5. Never share sensitive personal information.
            """)

        else:

            st.success(
                "✅ JOB MESSAGE APPEARS LEGITIMATE"
            )

            st.write(
                "Our model classified this message as SAFE."
            )

            st.markdown("""
            **Recommended Actions:**

            1. Proceed with normal recruitment verification.
            2. Check the company's official website.
            3. Verify the recruiter's identity and email.
            4. Read the job description carefully.
            5. Never pay money to secure a job.
            """)

        # ======================================
        # 8. DISCLAIMER
        # ======================================

        st.divider()

        st.caption(
            "Disclaimer: ScamShield provides AI-based "
            "predictions. A SAFE result does not guarantee "
            "that a job is genuine. Always verify independently."
        )

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "ScamShield"
)


