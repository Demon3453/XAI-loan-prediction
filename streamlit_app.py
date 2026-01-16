import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from fpdf import FPDF
import io
import os
import numpy as np

# Try importing shap for XAI
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

MODEL_PATH = "models/rf_pipeline.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()


# ---------------- Page Config ----------------
st.set_page_config(page_title="Loan Decision Dashboard", layout="wide")


# ---------------- Modern UI Styling ----------------
st.markdown("""
<style>

body {
    background-color: #eef2f7;
}

h1 {
    color: #0d47a1;
    text-shadow: 1px 1px 2px #90caf9;
    font-weight: 900;
}

h2, h3 {
    color: #0d47a1;
    font-weight: 800;
}

/* Gradient Buttons */
div.stButton button {
    background: linear-gradient(90deg, #1e88e5, #42a5f5);
    color: white !important;
    border-radius: 10px;
    padding: 10px 22px;
    border: none;
    font-size: 17px;
    font-weight: bold;
}

div.stButton button:hover {
    background: linear-gradient(90deg, #42a5f5, #64b5f6);
}

/* Glass Card Styling */
.card {
    background: rgba(255, 255, 255, 0.70);
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 25px;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 18px rgba(0,0,0,0.08);
}

/* Highlight metric box */
.metric-box {
    padding: 18px;
    border-radius: 12px;
    background: linear-gradient(90deg, #1565c0, #42a5f5);
    color: white;
    text-align: center;
    font-size: 20px;
    margin-bottom: 15px;
}

/* FIXED: Readable Recommendation Box */
.recommend-box {
    padding: 16px;
    background: #ffffffdd;
    border-left: 6px solid #1565c0;
    font-size: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: #0d47a1;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)



# ---------------- Helper Functions ----------------

def format_currency(x):
    return f"₹ {x:,.2f}"

def compute_emi(principal, annual_rate_percent, months):
    if months <= 0:
        return 0.0
    r = annual_rate_percent / 100 / 12
    if r == 0:
        return principal / months
    emi = principal * r * (1 + r)**months / ((1 + r)**months - 1)
    return emi


def amortization_schedule(principal, rate, months):
    schedule = []
    balance = principal
    r = rate / 100 / 12
    emi = compute_emi(principal, rate, months)

    for m in range(1, months + 1):
        interest = balance * r
        principal_paid = emi - interest
        balance -= principal_paid
        balance = max(balance, 0)
        schedule.append({"month": m, "balance": balance})

    return schedule


def generate_pdf(applicant, decision, reasons, eligible_amount, chart_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 8, "Loan Decision Report", ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Decision: {decision}", ln=True)
    pdf.cell(0, 8, f"Eligible Loan: {format_currency(eligible_amount)}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Applicant Details:", ln=True)
    pdf.set_font("Arial", "", 10)
    for k, v in applicant.items():
        pdf.cell(0, 5, f"{k}: {v}", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 6, "Reasons:", ln=True)
    pdf.set_font("Arial", "", 10)
    for r in reasons:
        pdf.multi_cell(0, 5, f"- {r}")

    pdf.ln(8)
    pdf.image(chart_path, w=170)

    out = io.BytesIO()
    pdf.output(out)
    out.seek(0)
    return out



# ---------------- UI Layout ----------------

st.title("💳 Loan Decision Dashboard")

tab1, tab2 = st.tabs(["🔍 Loan Application", "📂 Batch Prediction"])



# ---------------- TAB 1 ----------------
with tab1:

    col1, col2 = st.columns([1, 1.2])


    # ---------------- Applicant Form ----------------
    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.header("🧑 Applicant Details")

        Age = st.number_input("Age", 18, 100, 30)
        Income = st.number_input("Monthly Income (₹)", 0, 500000, 50000)
        LoanAmount = st.number_input("Loan Amount Requested (₹)", 0, 10000000, 200000)
        CreditScore = st.number_input("Credit Score", 300, 900, 700)
        MonthsEmployed = st.number_input("Months Employed", 0, 600, 12)
        NumCreditLines = st.number_input("Number of Credit Lines", 0, 20, 2)
        InterestRate = st.number_input("Interest Rate (%)", 0.0, 40.0, 10.0)
        LoanTerm = st.number_input("Loan Term (months)", 1, 360, 36)
        DTIRatio = st.number_input("DTI Ratio (0-1)", 0.0, 1.0, 0.25)

        Education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate"])
        EmploymentType = st.selectbox("Employment Type", ["Salaried", "Self-Employed"])
        MaritalStatus = st.selectbox("Marital Status", ["Single", "Married"])
        HasMortgage = st.selectbox("Has Mortgage", ["Yes", "No"])
        HasDependents = st.selectbox("Has Dependents", ["Yes", "No"])
        LoanPurpose = st.selectbox("Loan Purpose", ["Personal", "Auto", "Home", "Business"])
        HasCoSigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

        # 🔥 NEW FIELD: Assets
        AssetsValue = st.number_input("Total Assets Value (₹)", 0, 50000000, 100000)

        # Correct input_df
        input_df = pd.DataFrame([{
            "Age": Age,
            "Income": Income,
            "LoanAmount": LoanAmount,
            "CreditScore": CreditScore,
            "MonthsEmployed": MonthsEmployed,
            "NumCreditLines": NumCreditLines,
            "InterestRate": InterestRate,
            "LoanTerm": LoanTerm,
            "DTIRatio": DTIRatio,
            "Education": Education,
            "EmploymentType": EmploymentType,
            "MaritalStatus": MaritalStatus,
            "HasMortgage": HasMortgage,
            "HasDependents": HasDependents,
            "LoanPurpose": LoanPurpose,
            "HasCoSigner": HasCoSigner,
            "AssetsValue": AssetsValue
        }])

        st.markdown("</div>", unsafe_allow_html=True)


        # ---------------- EMI Calculator ----------------
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("📘 EMI Calculator")

        c_loan = st.number_input("Loan Amount (₹)", 0, 10000000, 200000, key="c1")
        c_rate = st.number_input("Interest Rate (%)", 0.0, 40.0, 10.0, key="c2")
        c_term = st.number_input("Loan Term (months)", 1, 360, 36, key="c3")

        if st.button("Calculate EMI", key="emi_btn"):
            emi_calc = compute_emi(c_loan, c_rate, c_term)
            st.success(f"Monthly EMI: {format_currency(emi_calc)}")

        st.markdown("</div>", unsafe_allow_html=True)



    # ---------------- Column 2: Results ----------------
    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.header("📊 Loan Decision & Analysis")


        if st.button("Run Analysis"):

            pred = int(model.predict(input_df)[0])
            proba = float(model.predict_proba(input_df)[0][1])

            status = "APPROVED" if proba < 0.5 else "REJECTED"

            st.markdown(
                f"<div class='metric-box'>Loan Status: <strong>{status}</strong></div>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<div class='metric-box'>Default Probability: <strong>{proba:.2f}</strong></div>",
                unsafe_allow_html=True
            )


            # ---------- SCORE ----------
            score = 100
            score -= proba * 50

            if CreditScore < 600:
                score -= 25
            elif CreditScore < 700:
                score -= 10

            if DTIRatio > 0.50:
                score -= 25
            elif DTIRatio > 0.40:
                score -= 15
            elif DTIRatio > 0.30:
                score -= 5

            if MonthsEmployed < 6:
                score -= 20
            elif MonthsEmployed < 12:
                score -= 10

            if Income < 15000:
                score -= 20
            elif Income < 30000:
                score -= 10

            # 🔥 NEW: Asset-based score adjustment
            if AssetsValue > 2000000:
                score += 15
            elif AssetsValue > 1000000:
                score += 10
            elif AssetsValue < 100000:
                score -= 10

            score = max(0, min(100, round(score)))


            # ---------- Risk Category ----------
            if score >= 80:
                risk_category = "Prime (Very Low Risk)"
            elif score >= 60:
                risk_category = "Near Prime (Moderate Risk)"
            elif score >= 40:
                risk_category = "Subprime (High Risk)"
            else:
                risk_category = "Deep Subprime (Very High Risk)"

            st.markdown(
                f"<div class='metric-box'>Score: <b>{score}/100</b><br/>Category: <b>{risk_category}</b></div>",
                unsafe_allow_html=True
            )


            # ---------- REASONS ----------
            st.subheader("Reasons for Decision")

            reasons = []

            if proba > 0.75:
                reasons.append("Very high probability of loan default.")
            elif proba > 0.60:
                reasons.append("High default risk detected.")
            elif proba > 0.50:
                reasons.append("Moderate default risk.")
            else:
                reasons.append("Low predicted default risk.")

            if CreditScore < 600:
                reasons.append("Credit score is too low.")
            elif CreditScore > 750:
                reasons.append("Excellent credit score.")

            if DTIRatio > 0.45:
                reasons.append("Debt-to-income ratio is too high.")
            else:
                reasons.append("Healthy debt-to-income ratio.")

            if MonthsEmployed < 6:
                reasons.append("Insufficient employment history.")
            elif MonthsEmployed > 24:
                reasons.append("Good job stability.")

            if Income < 20000:
                reasons.append("Low income may affect repayment capacity.")

            # 🔥 NEW: Asset-based reasons
            if AssetsValue > 2000000:
                reasons.append("Strong financial assets provide security for lenders.")
            elif AssetsValue < 100000:
                reasons.append("Low asset holding increases borrower vulnerability.")

            for r in reasons:
                st.markdown(f"<div class='recommend-box'>{r}</div>", unsafe_allow_html=True)



            # ---------- LOAN RECOMMENDATION ----------
            st.subheader("Loan Eligibility & Recommendations")

            max_emi = Income * 0.40
            eligible_amount = max_emi * (LoanTerm / 12)

            safe_emi = Income * 0.30
            safe_loan = safe_emi * (LoanTerm / 12)

            recommended_amount = min(eligible_amount, safe_loan, LoanAmount)
            recommended_amount = max(0, recommended_amount)
            recommended_emi = compute_emi(recommended_amount, InterestRate, LoanTerm)

            st.markdown(
                f"<div class='metric-box'>Bank Eligible Amount: <b>{format_currency(eligible_amount)}</b></div>",
                unsafe_allow_html=True
            )

            st.markdown(
                f"<div class='metric-box'>Recommended Safe Loan: <b>{format_currency(recommended_amount)}</b><br/>"
                f"Recommended EMI: <b>{format_currency(recommended_emi)}</b></div>",
                unsafe_allow_html=True
            )


            # ---------- CREDIT IMPROVEMENT ----------
            st.subheader("How to Improve Approval Chances")

            tips = []

            if CreditScore < 700:
                tips.append("Improve credit score by timely payments.")

            if DTIRatio > 0.40:
                tips.append("Reduce some debts to improve your DTI ratio.")

            if MonthsEmployed < 12:
                tips.append("Maintain employment stability for 12+ months.")

            if Income < 25000:
                tips.append("Increase income or apply for a smaller loan.")

            if LoanAmount > recommended_amount:
                tips.append("Reduce your requested loan amount.")

            if AssetsValue < 100000:
                tips.append("Increase financial assets/savings to improve creditworthiness.")
            else:
                tips.append("High assets increase approval chances—negotiate interest rates.")

            if HasCoSigner == "No":
                tips.append("Add a co-signer with strong credit to boost approval chances.")

            for t in tips:
                st.markdown(f"<div class='recommend-box'>{t}</div>", unsafe_allow_html=True)


            # ---------- EMI Chart ----------
            st.subheader("📉 EMI Amortization Chart")

            schedule = amortization_schedule(LoanAmount, InterestRate, LoanTerm)
            months = [s["month"] for s in schedule]
            balances = [s["balance"] for s in schedule]

            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(months, balances, color="#1565c0", linewidth=2)
            ax.fill_between(months, balances, color="#bbdefb")
            ax.set_title("EMI Amortization Chart")
            ax.set_xlabel("Month")
            ax.set_ylabel("Remaining Balance (₹)")
            ax.grid(True)

            st.pyplot(fig)

            chart_path = f"emi_chart_{LoanAmount}_{InterestRate}_{LoanTerm}.png"
            fig.savefig(chart_path, format="png")


            # ---------- SHAP EXPLAINABILITY ----------
            st.subheader("🔍 Explainable AI – Top Factors Affecting Default Risk")

            if SHAP_AVAILABLE:
                try:
                    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps and "model" in model.named_steps:
                        pre = model.named_steps["preprocessor"]
                        clf = model.named_steps["model"]

                        X_proc = pre.transform(input_df)
                        feature_names = pre.get_feature_names_out()

                        explainer = shap.TreeExplainer(clf)
                        shap_values = explainer.shap_values(X_proc)

                        if isinstance(shap_values, list):
                            shap_for_default = shap_values[1][0]
                        else:
                            shap_for_default = shap_values[0]

                        shap_df = pd.DataFrame({
                            "feature": feature_names,
                            "shap_value": shap_for_default,
                            "abs_val": np.abs(shap_for_default)
                        }).sort_values("abs_val", ascending=False).head(8)

                        fig2, ax2 = plt.subplots(figsize=(6, 4))
                        ax2.barh(shap_df["feature"], shap_df["shap_value"])
                        ax2.set_title("SHAP Impact (Top Risk Factors)")
                        ax2.set_xlabel("SHAP Value")
                        ax2.invert_yaxis()
                        st.pyplot(fig2)

                except Exception as e:
                    st.info(f"SHAP could not be computed: {e}")

            else:
                st.info("Install SHAP: pip install shap")


            # ---------- PDF ----------
            applicant = {
                "Age": Age,
                "Income": Income,
                "Loan Amount": LoanAmount,
                "Credit Score": CreditScore,
                "Assets Value": AssetsValue,
                "DTI Ratio": DTIRatio,
                "Months Employed": MonthsEmployed,
                "Risk Score": score,
                "Risk Category": risk_category
            }

            pdf_bytes = generate_pdf(applicant, status, reasons, eligible_amount, chart_path)

            st.download_button(
                "📄 Download Loan Report (PDF)",
                data=pdf_bytes,
                file_name="Loan_Report.pdf",
                mime="application/pdf"
            )


        st.markdown("</div>", unsafe_allow_html=True)



# ---------------- TAB 2: Batch Prediction ----------------
with tab2:
    st.header("📂 Upload CSV for Batch Prediction")

    file = st.file_uploader("Upload CSV File", type=["csv"])

    if file:
        df = pd.read_csv(file)
        preds = model.predict(df)
        probs = model.predict_proba(df)[:, 1]

        df["prediction"] = preds
        df["default_probability"] = probs

        st.dataframe(df)

        st.download_button(
            "Download Results",
            df.to_csv(index=False).encode(),
            "batch_results.csv"
        )
