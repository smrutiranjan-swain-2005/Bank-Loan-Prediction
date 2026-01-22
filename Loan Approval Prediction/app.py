# =============================================================
# app.py — Clean, Beautiful Multipage Loan Prediction System
# =============================================================

import streamlit as st
import pandas as pd
from PIL import Image
import pickle as pk
import time

# =============================================================
# Load Model & Scaler
# =============================================================
try:
    model = pk.load(open("model.pkl", "rb"))
    scaler = pk.load(open("scaler.pkl", "rb"))
    load_error = None
except Exception as e:
    model, scaler = None, None
    load_error = str(e)

# Correct home page banner image
image_path = "loan pic.jpeg"   # <-- FIXED


# =============================================================
# Page Config
# =============================================================
st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="💰",
    layout="wide",
)

# =============================================================
# Sidebar Navigation
# =============================================================
st.sidebar.markdown("## 💼 Loan Prediction System")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Loan Prediction", "Instructions", "About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("Made with  by **Smruti Ranjan Swain**")

if load_error:
    st.sidebar.error("Model Load Failed")
    st.sidebar.caption(load_error)


# =============================================================
# PAGE: HOME — Beautiful UI
# =============================================================
if page == "Home":

    st.markdown("""
        <style>
        .hero-title {
            text-align: center;
            font-size: 46px;
            font-weight: 900;
            margin-top: -15px;
            background: -webkit-linear-gradient(45deg, #0066ff, #ff6600);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-sub {
            text-align: center;
            font-size: 20px;
            color: #555;
            margin-top: -10px;
            margin-bottom: 35px;
        }

        .home-card {
            background: white;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0px 4px 14px rgba(0,0,0,0.08);
            transition: 0.3s ease-in-out;
        }
        .home-card:hover {
            transform: translateY(-5px);
            box-shadow: 0px 6px 20px rgba(0,0,0,0.12);
        }

        .overview-title {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        </style>
    """, unsafe_allow_html=True)

    # Title
    st.markdown('<h1 class="hero-title">💰 Loan Prediction System</h1>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Smart, fast & explainable loan approval predictions using Machine Learning.</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.2, 1])

    # LEFT: Banner Image
    with col1:
        try:
            banner = Image.open(image_path)
            # UPDATED: use_container_width instead of deprecated use_column_width
            st.image(banner, use_container_width=True)
        except:
            st.info("⚠ Image not found — ensure 'loan pic.jpeg' is in the folder.")

    # RIGHT: Overview Card
    with col2:

        st.markdown('<div class="overview-title">🔍 Overview</div>',
                    unsafe_allow_html=True)

        st.write("""
        • Perform **'what-if' loan approval checks**  
        • Get **approval probability**  
        • Understand **financial red-flags**  
        • AI-powered, accurate & fast prediction  
        """)

        st.markdown("</div>", unsafe_allow_html=True)

        if model and scaler:
            st.success("✔ Model & Scaler Loaded Successfully")
        else:
            st.error("❌ Model or Scaler Not Loaded")

    st.markdown("<br><br>", unsafe_allow_html=True)


# =============================================================
# PAGE: LOAN PREDICTION
# =============================================================
elif page == "Loan Prediction":

    # Centered title + subtitle using custom CSS
    st.markdown("""
        <style>
        .loan-title {
            text-align: center;
            font-size: 40px;
            font-weight: 800;
            margin-bottom: 0px;
        }
        .loan-subtitle {
            text-align: center;
            font-size: 18px;
            color: #555;
            margin-top: 5px;
            margin-bottom: 25px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="loan-title">📊 Loan Approval Prediction</h1>',
                unsafe_allow_html=True)
    st.markdown(
        '<p class="loan-subtitle">Enter the details below and click <b>Predict Loan Approval</b>.</p>',
        unsafe_allow_html=True
    )

    # Center the whole form/content in the page
    left_pad, center_col, right_pad = st.columns([0.12, 0.76, 0.12])

    with center_col:

        with st.form("loan_form"):

            c1, c2 = st.columns(2)
            with c1:
                no_dep = st.selectbox("Dependents", [0, 1, 2, 3, 4, 5])
                education = st.selectbox("Education", ["Graduated", "Not Graduated"])
                self_emp = st.selectbox("Self Employed?", ["No", "Yes"])
                loan_term = st.slider("Loan Duration (Years)", 1, 20, 10)
                loan_amt = st.number_input("Loan Amount (₹)", 0, value=250000)

            with c2:
                income = st.number_input("Annual Income (₹)", 0, value=500000)
                cibil = st.slider("CIBIL Score", 100, 1000, 700)
                assets = st.number_input("Assets (₹)", 0, value=100000)
                st.caption("More realistic numbers → better accuracy.")

            # Centered submit button
            b1, b2, b3 = st.columns([1, 1, 1])
            with b2:
                submit = st.form_submit_button("Predict Loan Approval")

        # Metrics
        dti = loan_amt / max(income, 1)
        affordability = "Good" if dti < 0.5 else "Moderate" if dti < 1 else "Poor"

        cA, cB, cC = st.columns(3)
        cA.metric("Debt-to-Income Ratio", f"{dti:.2f}")
        cB.metric("CIBIL Score", cibil)
        cC.metric("Affordability", affordability)

        if submit:

            if not model or not scaler:
                st.error("Model not loaded.")
                st.stop()

            edu = 0 if education == "Graduated" else 1
            emp = 0 if self_emp == "No" else 1

            df = pd.DataFrame([[
                no_dep, edu, emp, income, loan_amt,
                loan_term, cibil, assets
            ]], columns=[
                "no_of_dependents", "education", "self_employed",
                "income_annum", "loan_amount", "loan_term",
                "cibil_score", "Assets"
            ])

            # Adjust features if model expects 7
            try:
                if model.n_features_in_ == 7:
                    df = df.drop(columns=["Assets"])
            except:
                pass

            # Predict
            scaled = scaler.transform(df)
            pred = model.predict(scaled)[0]
            proba = model.predict_proba(scaled)[0].max() if hasattr(model, "predict_proba") else None

            if pred == 1:
                st.success("🎉 Loan Approved!")
            else:
                st.error("❌ Loan Rejected")

            if proba:
                st.caption(f"Confidence: {proba:.2f}")

            # Explanation
            st.subheader("🔎 Explanation / Red Flags")
            reasons = []
            if cibil < 600:
                reasons.append("Low CIBIL score")
            if dti > 1:
                reasons.append("High Debt-to-Income ratio")
            if loan_amt > income * 1.5:
                reasons.append("Loan amount too high")
            if assets < loan_amt * 0.2:
                reasons.append("Low collateral/assets")

            if reasons:
                for r in reasons:
                    st.write(f"• {r}")
            else:
                st.caption("No major risk factors detected.")

            # Chart
            st.bar_chart(pd.DataFrame({
                "Annual Income": [income],
                "Loan Amount": [loan_amt],
                "Assets": [assets]
            }).T)

            st.balloons()


# =============================================================
# PAGE: INSTRUCTIONS
# =============================================================
elif page == "Instructions":

    st.markdown(
        "<h1 style='text-align:center;'>📌 Instructions</h1>",
        unsafe_allow_html=True,
    )

    # "Drop box" style using expanders + bold points
    with st.expander("How to Use the App", expanded=True):
        st.markdown("""
        1. **Go to** the **Loan Prediction** page  
        2. **Fill** all required inputs carefully  
        3. Click **Predict Loan Approval**  
        4. **Review** the approval status and explanations  
        """)

    with st.expander("Factors Affecting Approval", expanded=True):
        st.markdown("""
        - **CIBIL Score** – reflects your credit history  
        - **Applicant Income** – shows repayment capacity  
        - **Loan Amount** – higher amount → higher risk  
        - **DTI Ratio** (Debt-to-Income) – balance of loans vs income  
        - **Assets & Collateral** – additional financial security  
        """)


# =============================================================
# PAGE: ABOUT
# =============================================================
elif page == "About":

    st.markdown(
        "<h1 style='text-align:center;'>👨‍💻 About Developer</h1>",
        unsafe_allow_html=True,
    )

    with st.expander("Developer Details", expanded=True):
        st.markdown("""
        - **Name:** Smruti Ranjan Swain  
        - **Role:** CSE - AIML Student  
        - **Email:** bankloanhelpline114@gmail.com  
        """)

    with st.expander("Team Members", expanded=True):
        st.markdown("""
        - **Ranjita Sahoo**  
        - **Sai Sudeshna Nayak**  
        """)

    with st.expander("Tech Stack", expanded=True):
        st.markdown("""
        - **Python**  
        - **Scikit-Learn**  
        - **Streamlit**  
        - **Machine Learning**  
        """)
