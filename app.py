import streamlit as st
import pandas as pd
import joblib
import sklearn
import shap
import matplotlib.pyplot as plt
from pypdf import PdfReader

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="CrediScope AI",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("creditscope_model.pkl")

package = load_model()
model = package["model"]
features = package["features"]

# -------------------------------
# CUSTOM DESIGN
# -------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 {
    color: #142D4E;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}
div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.title("📊 CrediScope AI")
st.markdown("### Explainable Credit Risk Intelligence")
st.write(
    "A machine learning application for estimating "
    "credit card payment default probability."
)
st.info(
    "Educational prototype only. Uses historical Taiwanese "
    "credit card data. Not suitable for real lending decisions."
)
st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("CrediScope AI")
st.sidebar.caption("Machine Learning Dashboard")
st.sidebar.markdown("---")
st.sidebar.markdown("### Project Information")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Dataset: UCI Credit Card Default")
st.sidebar.write(f"Features: {len(features)}")
st.sidebar.markdown("---")
st.sidebar.caption("Built with Python, Scikit-learn, SHAP and Streamlit.")

# -------------------------------
# INPUT FORM
# -------------------------------
st.header("Customer Financial Profile")
st.caption("Enter sample information to explore the model.")

with st.form("customer_form"):
    st.subheader("1. Personal Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        LIMIT_BAL = st.number_input(
            "Credit Limit", min_value=10000, max_value=1000000,
            value=200000, step=10000
        )
    with col2:
        SEX = st.selectbox("Sex (dataset code)", [1, 2])
    with col3:
        AGE = st.number_input("Age", min_value=21, max_value=79, value=30)

    col1, col2 = st.columns(2)
    with col1:
        EDUCATION = st.selectbox("Education code", [1, 2, 3, 4, 5, 6, 0])
    with col2:
        MARRIAGE = st.selectbox("Marriage status code", [1, 2, 3, 0])

    st.divider()
    st.subheader("2. Repayment History")
    st.caption(
        "-2: No consumption | -1: Paid duly | "
        "0: Revolving credit | 1 or above: Payment delay"
    )
    pay_cols = st.columns(3)
    PAY_0 = pay_cols[0].selectbox("PAY_0 – Recent", list(range(-2, 9)))
    PAY_2 = pay_cols[1].selectbox("PAY_2", list(range(-2, 9)))
    PAY_3 = pay_cols[2].selectbox("PAY_3", list(range(-2, 9)))

    pay_cols = st.columns(3)
    PAY_4 = pay_cols[0].selectbox("PAY_4", list(range(-2, 9)))
    PAY_5 = pay_cols[1].selectbox("PAY_5", list(range(-2, 9)))
    PAY_6 = pay_cols[2].selectbox("PAY_6", list(range(-2, 9)))

    st.divider()
    st.subheader("3. Bill Amounts")
    bill_cols = st.columns(3)
    BILL_AMT1 = bill_cols[0].number_input("Bill Amount 1", value=50000)
    BILL_AMT2 = bill_cols[1].number_input("Bill Amount 2", value=45000)
    BILL_AMT3 = bill_cols[2].number_input("Bill Amount 3", value=40000)

    bill_cols = st.columns(3)
    BILL_AMT4 = bill_cols[0].number_input("Bill Amount 4", value=35000)
    BILL_AMT5 = bill_cols[1].number_input("Bill Amount 5", value=30000)
    BILL_AMT6 = bill_cols[2].number_input("Bill Amount 6", value=25000)

    st.divider()
    st.subheader("4. Previous Payment Amounts")
    payment_cols = st.columns(3)
    PAY_AMT1 = payment_cols[0].number_input("Payment Amount 1", min_value=0, value=5000)
    PAY_AMT2 = payment_cols[1].number_input("Payment Amount 2", min_value=0, value=5000)
    PAY_AMT3 = payment_cols[2].number_input("Payment Amount 3", min_value=0, value=4000)

    payment_cols = st.columns(3)
    PAY_AMT4 = payment_cols[0].number_input("Payment Amount 4", min_value=0, value=4000)
    PAY_AMT5 = payment_cols[1].number_input("Payment Amount 5", min_value=0, value=3000)
    PAY_AMT6 = payment_cols[2].number_input("Payment Amount 6", min_value=0, value=3000)

    submitted = st.form_submit_button(
        "🔍 Analyze Credit Risk", type="primary", use_container_width=True
    )

# -------------------------------
# PREDICTION AND INDIVIDUAL SHAP EXPLANATION
# -------------------------------
if submitted:
    customer_data = {
        "LIMIT_BAL": LIMIT_BAL,
        "SEX": SEX,
        "EDUCATION": EDUCATION,
        "MARRIAGE": MARRIAGE,
        "AGE": AGE,
        "PAY_0": PAY_0,
        "PAY_2": PAY_2,
        "PAY_3": PAY_3,
        "PAY_4": PAY_4,
        "PAY_5": PAY_5,
        "PAY_6": PAY_6,
        "BILL_AMT1": BILL_AMT1,
        "BILL_AMT2": BILL_AMT2,
        "BILL_AMT3": BILL_AMT3,
        "BILL_AMT4": BILL_AMT4,
        "BILL_AMT5": BILL_AMT5,
        "BILL_AMT6": BILL_AMT6,
        "PAY_AMT1": PAY_AMT1,
        "PAY_AMT2": PAY_AMT2,
        "PAY_AMT3": PAY_AMT3,
        "PAY_AMT4": PAY_AMT4,
        "PAY_AMT5": PAY_AMT5,
        "PAY_AMT6": PAY_AMT6
    }
    input_df = pd.DataFrame([customer_data])[features]

    prediction = model.predict(input_df)[0]
    default_index = list(model.classes_).index(1)
    probability = model.predict_proba(input_df)[0][default_index]

    st.divider()
    st.header("Prediction Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Estimated Default Probability", f"{probability * 100:.2f}%")
    with col2:
        st.metric("Model Classification", "Default" if prediction == 1 else "No Default")

    st.progress(float(probability))
    st.caption(
        "This probability is a model estimate, not a guarantee "
        "of future repayment behaviour."
    )

    # Individual SHAP explanation for the default (class 1) output
    st.subheader("Why did the model make this prediction?")
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(input_df)
        default_shap_values = shap_values[:, :, default_index]

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(default_shap_values[0], show=False)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        st.caption(
            "SHAP values explain how each input moves this model's output "
            "relative to its baseline. They show model associations, not causation."
        )
    except Exception as e:
        st.error("The prediction was completed, but the SHAP explanation could not be generated.")
        st.exception(e)

# -------------------------------
# GLOBAL MODEL EXPLAINABILITY
# -------------------------------
st.divider()
st.header("Model Explainability")
st.write(
    "Global feature importance indicates which variables "
    "contributed most to the Random Forest's overall decisions."
)
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})
importance_df = importance_df.sort_values(
    "Importance", ascending=False
).head(15)
st.bar_chart(importance_df.set_index("Feature"), horizontal=True)
st.caption(
    "Global feature importance is not an explanation "
    "of an individual prediction."
)

# -------------------------------
# PDF DOCUMENT ANALYSIS
# -------------------------------

st.divider()
st.header("📄 Upload Financial Document")

st.write(
    "Upload an individual credit report in PDF format "
    "to extract and review its text."
)

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)

if uploaded_file is not None:
    try:
        pdf_reader = PdfReader(uploaded_file)

        extracted_text = ""

        for page in pdf_reader.pages:
            extracted_text += page.extract_text() or ""

        if extracted_text.strip():
            st.success("PDF uploaded and text extracted successfully!")

            st.subheader("Extracted Document Text")
            st.text_area(
                "PDF Content",
                extracted_text,
                height=300
            )
        else:
            st.warning(
                "No readable text found. "
                "This may be a scanned PDF."
            )

    except Exception as e:
        st.error(f"Could not read PDF: {e}")
# -------------------------------
# STRUCTURED FINANCIAL DATA EXTRACTION
# -------------------------------

import re

if uploaded_file is not None and extracted_text.strip():

    st.divider()
    st.header("📊 Extracted Financial Information")

    text_data = extracted_text

    def extract_value(pattern):
        match = re.search(pattern, text_data, re.IGNORECASE)
        return match.group(1) if match else "Not found"

    monthly_income = extract_value(
        r"Monthly income\s+INR\s*([\d,]+)"
    )

    active_accounts = extract_value(
        r"Total active accounts:\s*(\d+)"
    )

    overdue_accounts = extract_value(
        r"currently overdue:\s*(\d+)"
    )

    credit_limit = extract_value(
        r"Credit card A\s+INR\s*([\d,]+)"
    )

    credit_balance = extract_value(
        r"Credit card A\s+INR\s*[\d,]+\s+INR\s*([\d,]+)"
    )

    loan_balance = extract_value(
        r"Personal loan B\s+INR\s*[\d,]+\s+INR\s*([\d,]+)"
    )

    st.subheader("Financial Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Monthly Income", f"₹{monthly_income}")
        st.metric("Credit Card Limit", f"₹{credit_limit}")
        st.metric("Active Accounts", active_accounts)

    with col2:
        st.metric("Credit Card Balance", f"₹{credit_balance}")
        st.metric("Personal Loan Balance", f"₹{loan_balance}")
        st.metric("Overdue Accounts", overdue_accounts)

    st.info(
        "These values are extracted from the uploaded document. "
        "Please verify them before using them for financial analysis."
    )
# -------------------------------
# FOOTER
# -------------------------------
st.divider()
st.markdown("**CrediScope AI** · Explainable Machine Learning Project")
st.caption(
    f"Random Forest | Scikit-learn {sklearn.__version__} "
    "| Educational prototype"
)
