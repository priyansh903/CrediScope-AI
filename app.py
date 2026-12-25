import io
import re
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from pypdf import PdfReader
import sklearn

# ============================================================
# CrediScope AI — multi-workspace educational research prototype
# ============================================================
st.set_page_config(
    page_title="CrediScope AI | Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "creditscope_model.pkl"
 
# ---------------------------- Styling -----------------------

st.markdown(
    """
    <style>
    :root {
        --bg: #0b1120;
        --surface: #111c2e;
        --surface-2: #17243a;
        --border: #344760;
        --text: #ffffff;
        --muted: #e2e8f0;
        --teal: #2dd4bf;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0b1120, #101b2d);
        color: #ffffff !important;
    }

    /* Main text */
    .stApp p,
    .stApp li,
    .stApp small,
    .stApp label,
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown span,
    [data-testid="stMarkdownContainer"] {
        color: #ffffff !important;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Secondary/helper text */
    .stCaption,
    [data-testid="stCaptionContainer"],
    [data-testid="stTooltipContent"],
    .small-muted {
        color: #e2e8f0 !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1424 0%, #101e32 100%);
        border-right: 1px solid #2b4059;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        border-radius: 9px;
        padding: 9px 12px;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #1c3049;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: #153b42;
        border-left: 3px solid #2dd4bf;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #2b4059;
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: #17243a;
        border: 1px solid #344760;
        padding: 19px;
        border-radius: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #e2e8f0 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #2dd4bf !important;
        font-weight: 700;
    }

    /* Forms and expanders */
    div[data-testid="stForm"],
    div[data-testid="stExpander"] {
        background: #111c2e;
        border: 1px solid #344760;
        border-radius: 14px;
        padding: 16px;
    }

    /* White input cells with dark readable values */
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
        background: #ffffff !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stTextInput"] div[data-baseweb="input"] {
        background: #ffffff !important;
        border: 1px solid #52657d !important;
        border-radius: 9px !important;
    }

    input::placeholder,
    textarea::placeholder {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        opacity: 1 !important;
    }

    /* Select boxes */
    div[data-baseweb="select"] > div {
        background: #17243a !important;
        border: 1px solid #52657d !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="popover"] * {
        color: #ffffff !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #e2e8f0 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #2dd4bf !important;
    }

    /* Radio and checkbox */
    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {
        color: #ffffff !important;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        background: linear-gradient(90deg, #0f9f91, #14b8a6);
        color: #ffffff !important;
        border: none;
        border-radius: 9px;
        font-weight: 650;
    }

    .stButton > button *,
    .stDownloadButton > button * {
        color: #ffffff !important;
    }

    /* File uploader */
    section[data-testid="stFileUploader"] {
        background: #111c2e;
        border: 1px dashed #52657d;
        border-radius: 12px;
        padding: 12px;
    }

    section[data-testid="stFileUploader"] * {
        color: #ffffff !important;
    }

    /* Tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #344760;
        border-radius: 12px;
    }

    div[data-testid="stDataFrame"] * {
        color: #ffffff !important;
    }

    /* Success, warning and error message styling */
div[data-testid="stAlert"] {
    background: #17243a !important;
    border: 1px solid #2dd4bf !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

    /* Important highlighted values */
    .stMarkdown strong,
    .stMarkdown code {
        color: #5eead4 !important;
    }

    /* Disabled text */
    .stApp [disabled],
    .stApp [aria-disabled="true"] {
        color: #e2e8f0 !important;
        -webkit-text-fill-color: #e2e8f0 !important;
        opacity: 1 !important;
    }

    /* Links and dividers */
    a {
        color: #5eead4 !important;
    }

    hr {
        border-color: #344760;
    }

    
/* ===== Final PDF and Secondary Text Contrast Fix ===== */

/* File uploader instructions and file-size limit */
.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploader"] span,
.stApp [data-testid="stFileUploader"] p,
.stApp [data-testid="stFileUploader"] label,
.stApp [data-testid="stFileUploader"] section {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

/* Upload PDF headings and instructions */
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] span {
    color: #ffffff !important;
}

/* Captions and helper instructions */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {
    color: #e2e8f0 !important;
    -webkit-text-fill-color: #e2e8f0 !important;
    opacity: 1 !important;
}

/* Report and corporate analysis notices */
.stApp [data-testid="stAlert"],
.stApp [data-testid="stAlert"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* PDF uploader text contrast */
.stApp [data-testid="stFileUploader"] * {
    color: #17243a !important;
    -webkit-text-fill-color: #17243a !important;
    opacity: 1 !important;
}

.stApp [data-testid="stFileUploader"] button {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* PDF uploader dark theme */
.stApp [data-testid="stFileUploader"] section {
    background-color: #17243a !important;
    border: 1px dashed #2dd4bf !important;
    border-radius: 10px !important;
}

.stApp [data-testid="stFileUploader"] section * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

.stApp [data-testid="stFileUploader"] section button {
    background-color: #2dd4bf !important;
    color: #17243a !important;
    -webkit-text-fill-color: #17243a !important;
}

/* Extracted PDF text - force white */
div[data-testid="stExpander"] pre,
div[data-testid="stExpander"] code,
div[data-testid="stExpander"] [data-testid="stText"],
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

/* Streamlit text area inside PDF viewer */
div[data-testid="stExpander"] textarea {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Corporate PDF success message */
div[data-testid="stAlert"][data-alert-type="success"] {
    background-color: #123047 !important;
    border: 1px solid #20b8a5 !important;
}

div[data-testid="stAlert"][data-alert-type="success"] p,
div[data-testid="stAlert"][data-alert-type="success"] span,
div[data-testid="stAlert"][data-alert-type="success"] div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Force dark background on Streamlit alert boxes */
.stApp div[data-testid="stAlert"],
.stApp div[data-testid="stAlert"] div,
.stApp div[data-testid="stAlert"] p,
.stApp div[data-testid="stAlert"] span {
    background-color: #17243a !important;
    background-image: none !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

.stApp div[data-testid="stAlert"] {
    border: 1px solid #2dd4bf !important;
    border-radius: 10px !important;
}
    

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- Model -------------------------
@st.cache_resource
def load_model_package():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)

model_package = None
model_error = None
try:
    model_package = load_model_package()
    model = model_package["model"]
    features = model_package["features"]
except Exception as exc:
    model = None
    features = []
    model_error = str(exc)

# ---------------------------- Helpers -----------------------
def safe_divide(numerator, denominator):
    if denominator is None or denominator == 0:
        return None
    return numerator / denominator


def format_ratio(value, suffix="x"):
    return "Not available" if value is None else f"{value:,.2f}{suffix}"


def parse_amount(text):
    if text is None:
        return None
    cleaned = str(text).replace(",", "").replace("₹", "").replace("Rs.", "").replace("INR", "")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    return float(match.group()) if match else None

def extract_labeled_value(text, labels):
    if not text:
        return None

    text = str(text).replace("\xa0", " ")
    text = text.replace("■", " ")
    text = text.replace("\u25a0", " ")
    text = re.sub(r"[ \t]+", " ", text)

    for label in labels:
        pattern = (
            rf"{label}"
            rf"[\s:：\-–—]*"
            rf"(?:₹|Rs\.?\s*|INR\s*)?"
            rf"([\d,]+(?:\.\d+)?)"
        )

        match = re.search(pattern, text, flags=re.IGNORECASE)

        if match:
            return parse_amount(match.group(1))

    return None

def money(value):
    return "Not found" if value is None else f"₹{value:,.2f}"


def make_credit_input(values):
    return pd.DataFrame([values])[features]


def credit_form():
    st.subheader("Customer financial profile")
    st.caption("Enter the 23 dataset-compatible fields. The model was trained on historical Taiwanese credit-card data.")
    with st.form("credit_profile_form"):
        st.markdown("**Personal information**")
        c1, c2, c3 = st.columns(3)
        limit_bal = c1.number_input("Credit limit", min_value=10000, max_value=1000000, value=200000, step=10000)
        sex = c2.selectbox("Sex code (dataset)", [1, 2])
        age = c3.number_input("Age", min_value=21, max_value=79, value=30)
        c1, c2 = st.columns(2)
        education = c1.selectbox("Education code", [1, 2, 3, 4, 5, 6, 0])
        marriage = c2.selectbox("Marriage code", [1, 2, 3, 0])

        st.markdown("**Repayment status history**")
        st.caption("Dataset codes: -2 = no consumption, -1 = paid duly, 0 = revolving credit, positive values = payment delay level.")
        pay_values = {}
        pay_cols = st.columns(3)
        for i, key in enumerate(["PAY_0", "PAY_2", "PAY_3"]):
            pay_values[key] = pay_cols[i].selectbox(key, list(range(-2, 9)), index=2)
        pay_cols = st.columns(3)
        for i, key in enumerate(["PAY_4", "PAY_5", "PAY_6"]):
            pay_values[key] = pay_cols[i].selectbox(key, list(range(-2, 9)), index=2)

        st.markdown("**Recent bill amounts**")
        bill_values = {}
        bill_cols = st.columns(3)
        defaults = [50000, 45000, 40000, 35000, 30000, 25000]
        for i, key in enumerate([f"BILL_AMT{x}" for x in range(1, 7)]):
            bill_values[key] = bill_cols[i % 3].number_input(key, value=defaults[i], step=1000, key=f"bill_{i}")
            if i == 2:
                bill_cols = st.columns(3)

        st.markdown("**Previous payment amounts**")
        payment_values = {}
        payment_cols = st.columns(3)
        payment_defaults = [5000, 5000, 4000, 4000, 3000, 3000]
        for i, key in enumerate([f"PAY_AMT{x}" for x in range(1, 7)]):
            payment_values[key] = payment_cols[i % 3].number_input(key, min_value=0, value=payment_defaults[i], step=500, key=f"payment_{i}")
            if i == 2:
                payment_cols = st.columns(3)

        submitted = st.form_submit_button("Analyze credit risk", type="primary", use_container_width=True)

    if submitted:
        values = {
            "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education,
            "MARRIAGE": marriage, "AGE": age, **pay_values,
            **bill_values, **payment_values,
        }
        st.session_state["last_credit_input"] = values
        return True
    return False


def render_credit_result(values):
    if model is None:
        st.error("The trained model could not be loaded. Check that creditscope_model.pkl is present in the repository.")
        return
    try:
        input_df = make_credit_input(values)
        prediction = int(model.predict(input_df)[0])
        classes = list(model.classes_)
        default_index = classes.index(1)
        probability = float(model.predict_proba(input_df)[0][default_index])
        st.session_state["last_prediction"] = {
            "prediction": prediction,
            "probability": probability,
            "input": values,
        }
        st.divider()
        st.subheader("Credit-risk result")
        c1, c2 = st.columns(2)
        c1.metric("Estimated default probability", f"{probability * 100:.2f}%")
        c2.metric("Model classification", "Default class" if prediction == 1 else "Non-default class")
        st.progress(probability)
        st.caption("This is a model estimate for an educational prototype, not a real lending decision or a guarantee of future behaviour.")
        with st.expander("View local SHAP explanation", expanded=True):
            explainer = load_shap_explainer(model)
            shap_values = explainer(input_df)
            class_shap = shap_values[:, :, default_index]
            fig, ax = plt.subplots(figsize=(9, 5))
            shap.plots.waterfall(class_shap[0], show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            plt.close("all")
    except Exception as exc:
        st.error(f"Could not complete the prediction or explanation: {exc}")

 
def parse_credit_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)

    text_parts = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    full_text = "\n".join(text_parts)
    full_text = full_text.replace("■", " ")
    full_text = full_text.replace("\u25a0", " ")

    extracted = {
        "Monthly income": extract_labeled_value(
            full_text,
            [r"Monthly\s+Income", r"Monthly\s+Salary", r"Net\s+Monthly\s+Income"]
        ),
        "Credit card limit": extract_labeled_value(
            full_text,
            [r"Credit\s+Card\s+Limit", r"Total\s+Credit\s+Limit", r"Card\s+Limit"]
        ),
        "Credit card balance": extract_labeled_value(
            full_text,
            [r"Credit\s+Card\s+Balance", r"Outstanding\s+Card\s+Balance", r"Card\s+Outstanding"]
        ),
        "Personal loan balance": extract_labeled_value(
            full_text,
            [r"Personal\s+Loan\s+Balance", r"Personal\s+Loan\s+Outstanding", r"Loan\s+Balance"]
        ),
        "Active accounts": extract_labeled_value(
            full_text,
            [r"Active\s+Accounts", r"Number\s+of\s+Active\s+Accounts"]
        ),
        "Overdue accounts": extract_labeled_value(
            full_text,
            [r"Overdue\s+Accounts", r"Number\s+of\s+Overdue\s+Accounts"]
        ),
    }

    return full_text, extracted



def calculate_personal_indicators(extracted):
    income = extracted.get("Monthly income")
    limit_value = extracted.get("Credit card limit")
    card_balance = extracted.get("Credit card balance")
    loan_balance = extracted.get("Personal loan balance")
    utilisation = safe_divide(card_balance, limit_value)
    total_debt = None if card_balance is None and loan_balance is None else (card_balance or 0) + (loan_balance or 0)
    debt_income = safe_divide(total_debt, income) if income is not None and total_debt is not None else None
    return utilisation, total_debt, debt_income


def parse_corporate_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)

    text_parts = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    full_text = "\n".join(text_parts)
    full_text = full_text.replace("■", " ")
    full_text = full_text.replace("\u25a0", " ")

    labels = {
        "Current assets": [
            r"Current\s+Assets",
            r"Total\s+Current\s+Assets"
        ],
        "Current liabilities": [
            r"Current\s+Liabilities",
            r"Total\s+Current\s+Liabilities"
        ],
        "Cash and cash equivalents": [
            r"Cash\s+and\s+Cash\s+Equivalents",
            r"Cash\s+Equivalents",
            r"Cash\s+Balance"
        ],
        "Revenue": [
            r"Total\s+Revenue",
            r"Revenue",
            r"Net\s+Sales",
            r"Sales"
        ],
        "Net income": [
            r"Net\s+Income",
            r"Net\s+Profit\s+After\s+Tax",
            r"Profit\s+After\s+Tax",
            r"PAT"
        ],
        "Operating profit": [
            r"Operating\s+Profit",
            r"Operating\s+Income",
            r"EBIT"
        ],
        "Total debt": [
            r"Total\s+Debt",
            r"Total\s+Borrowings",
            r"Total\s+Loans"
        ],
        "Total assets": [
            r"Total\s+Assets"
        ],
        "Shareholders equity": [
            r"Shareholders['’]?\s+Equity",
            r"Total\s+Equity",
            r"Share\s+Capital\s+and\s+Reserves"
        ],
        "Working capital": [
            r"Working\s+Capital"
        ],
        "Operating cash flow": [
            r"Operating\s+Cash\s+Flow",
            r"Cash\s+Flow\s+from\s+Operating\s+Activities",
            r"Net\s+Cash\s+from\s+Operating\s+Activities"
        ],
    }

    extracted = {}

    for field, field_labels in labels.items():
        extracted[field] = extract_labeled_value(
            full_text,
            field_labels
        )

    # Calculate working capital if it was not explicitly reported.
    if extracted["Working capital"] is None:
        current_assets = extracted["Current assets"]
        current_liabilities = extracted["Current liabilities"]

        if current_assets is not None and current_liabilities is not None:
            extracted["Working capital"] = (
                current_assets - current_liabilities
            )

    return full_text, extracted


# ---------------------------- Sidebar -----------------------
st.sidebar.title("📊 CrediScope AI")
st.sidebar.caption("Financial Intelligence Workspace")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "WORKSPACES",
    [
        "Overview",
        "Individual Credit Analysis",
        "PDF Document Analysis",
        "Financial Health",
        "Explainable AI",
        "Reports",
        "Corporate Analysis",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("Random Forest · UCI Credit Card Default dataset")
st.sidebar.caption(f"Model features available: {len(features)}")

# ---------------------------- Overview ----------------------
if page == "Overview":
    st.title("CrediScope AI")
    st.subheader("Explainable Credit Risk & Financial Health Intelligence")
    st.write("A modular research platform for exploring individual credit-risk prediction, document-based financial extraction, financial indicators and explainable machine learning.")
    st.markdown("""
<div style="
    background: #17243a;
    border: 1px solid #2dd4bf;
    border-left: 4px solid #2dd4bf;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0 20px 0;
">
    <div style="
        color: #5eead4;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 5px;
    ">EDUCATIONAL RESEARCH NOTICE</div>
    <div style="
        color: #f1f5f9;
        font-size: 14px;
        line-height: 1.6;
    ">
        This is an educational research prototype only. It is not designed
        for real lending, investment, or credit decisions.
    </div>
</div>
""", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training records", "30,000")
    c2.metric("Model input features", str(len(features)))
    c3.metric("Primary model", "Random Forest")
    c4.metric("AI explainability", "SHAP")
    st.markdown("### Workspaces")
    cards = [
        ("Individual Credit Analysis", "Run the existing credit-default model using its 23 compatible inputs."),
        ("PDF Document Analysis", "Upload a PDF, extract supported fields and calculate basic personal-finance indicators."),
        ("Financial Health", "Review income, debt, credit utilisation and overdue-account indicators."),
        ("Explainable AI", "Explore global feature importance and the latest individual SHAP explanation."),
        ("Reports", "Download a summary of the latest analysis."),
        ("Corporate Analysis", "Explore company financial ratios and a cash-flow stress scenario."),
    ]
    cols = st.columns(2)
    for index, (heading, description) in enumerate(cards):
        with cols[index % 2]:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                st.write(description)
    st.markdown("### Model information")
    st.write("The current prediction model uses 23 fields from the UCI Default of Credit Card Clients dataset. PDF-extracted values are analysed separately and are not automatically passed into this model because they do not contain the model's required inputs.")

# --------------------- Individual Credit Analysis ----------
elif page == "Individual Credit Analysis":
    st.title("Individual Credit Analysis")
    st.write("Enter the historical credit-profile variables expected by the trained Random Forest model.")
    if model_error:
        st.error(f"Model loading issue: {model_error}")
    if credit_form():
        render_credit_result(st.session_state["last_credit_input"])
    elif "last_prediction" in st.session_state:
        st.caption("Your previous result is retained for this session. Submit the form again to run a new analysis.")


# --------------------- PDF Document Analysis ---------------
elif page == "PDF Document Analysis":
    st.title("PDF Document Analysis")
    st.write("Upload a text-based PDF to extract supported personal financial fields.")

    st.markdown("""
    <div style="
        background: #17243a;
        border: 1px solid #2dd4bf;
        border-left: 4px solid #2dd4bf;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 12px 0 20px 0;
    ">
        <div style="color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;margin-bottom:5px;">
            PDF EXTRACTION INFORMATION
        </div>
        <div style="color:#f1f5f9;font-size:14px;line-height:1.6;">
            PDF extraction depends on document labels and text quality.
            Scanned image-only PDFs may need OCR, which is not included
            in this version.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background:#17243a;
        border:1px solid #344760;
        border-radius:10px;
        padding:12px 16px;
        margin-bottom:10px;
    ">
        <div style="color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;">
            UPLOAD INSTRUCTIONS
        </div>
        <div style="color:#f1f5f9;font-size:14px;margin-top:5px;">
            Upload a credit or financial report in PDF format.
            Maximum file size: 200 MB.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
<div style="background:#17243a;border:1px solid #344760;border-radius:10px;padding:12px 16px;margin-bottom:10px;">
    <div style="color:#f1f5f9;font-size:14px;">
        Maximum file size: 200 MB. Supported format: PDF.
    </div>
</div>
""", unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader(
        "Select your PDF document",
        type=["pdf"],
        key="personal_pdf"
    )

    if uploaded_pdf is not None:
        try:
            extracted_text, extracted_values = parse_credit_pdf(uploaded_pdf)
            st.session_state["last_pdf_values"] = extracted_values
            st.session_state["last_pdf_name"] = uploaded_pdf.name
            st.subheader("Extracted information")

            display_df = pd.DataFrame([
                {
                    "Field": k,
                    "Extracted value": (
                        money(v) if k not in ["Active accounts", "Overdue accounts"]
                        else ("Not found" if v is None else int(v))
                    )
                }
                for k, v in extracted_values.items()
            ])

            st.dataframe(display_df, use_container_width=True, hide_index=True)

            with st.expander("View extracted PDF text"):
                st.text(extracted_text[:12000] if extracted_text else "No selectable text was found in this PDF.")

            if not extracted_text.strip():
                st.error("No selectable text was found. This may be a scanned PDF; OCR support is not included yet.")
            else:
                st.markdown("""
<div style="
    background: #17243a;
    border: 1px solid #2dd4bf;
    border-left: 4px solid #2dd4bf;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 12px 0;
">
    <div style="
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 5px;
    ">
        PDF EXTRACTION COMPLETED
    </div>
    <div style="
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-size: 14px;
        line-height: 1.6;
    ">
        PDF text extraction completed successfully.
        Please verify the extracted values against the original document.
    </div>
</div>
""", unsafe_allow_html=True)

        except Exception as exc:
            st.error(f"Could not read this PDF: {exc}")


# --------------------- Financial Health --------------------
elif page == "Financial Health":
    st.title("Personal Financial Health")
    st.write("Calculate simple indicators from extracted PDF information or enter values manually.")
    source = st.radio("Data source", ["Use latest PDF extraction", "Enter values manually"], horizontal=True)
    if source == "Use latest PDF extraction":
        vals = st.session_state.get("last_pdf_values")
        if not vals:
            st.markdown("""
<div style="background:#17243a;border:1px solid #2dd4bf;border-left:4px solid #2dd4bf;border-radius:10px;padding:14px 18px;margin:12px 0;">
    <div style="color:#f1f5f9;font-size:14px;line-height:1.6;">
        Upload a PDF in the PDF Document Analysis workspace first, or choose manual entry.
    </div>
</div>
""", unsafe_allow_html=True)
        else:
            income, limit_value = vals.get("Monthly income"), vals.get("Credit card limit")
            card_balance, loan_balance = vals.get("Credit card balance"), vals.get("Personal loan balance")
            utilisation, total_debt, debt_income = calculate_personal_indicators(vals)
            c1, c2, c3 = st.columns(3)
            c1.metric("Credit utilisation", "Not available" if utilisation is None else f"{utilisation * 100:.1f}%")
            c2.metric("Total listed debt", money(total_debt))
            c3.metric("Debt / monthly income", format_ratio(debt_income))
            st.caption("Debt-to-income here is total listed debt divided by one month's income. It is a simple indicator, not a standardised underwriting ratio.")
            if vals.get("Overdue accounts") is not None:
                st.metric("Overdue accounts", int(vals["Overdue accounts"]))
    else:
        c1, c2 = st.columns(2)
        income = c1.number_input("Monthly income (₹)", min_value=0.0, value=45000.0, step=1000.0)
        limit_value = c2.number_input("Credit card limit (₹)", min_value=0.0, value=80000.0, step=1000.0)
        c1, c2 = st.columns(2)
        card_balance = c1.number_input("Credit card balance (₹)", min_value=0.0, value=18500.0, step=500.0)
        loan_balance = c2.number_input("Personal loan balance (₹)", min_value=0.0, value=96000.0, step=1000.0)
        utilisation = safe_divide(card_balance, limit_value)
        total_debt = card_balance + loan_balance
        debt_income = safe_divide(total_debt, income)
        c1, c2, c3 = st.columns(3)
        c1.metric("Credit utilisation", "Not available" if utilisation is None else f"{utilisation * 100:.1f}%")
        c2.metric("Total listed debt", money(total_debt))
        c3.metric("Debt / monthly income", format_ratio(debt_income))
        st.caption("These calculations are descriptive indicators only. They do not produce a validated credit score.")

# --------------------- Explainable AI -----------------------
elif page == "Explainable AI":
    st.title("Explainable AI")
    st.write("Understand model behaviour at both global and individual-prediction levels.")
    if model is None:
        st.error("The trained model is unavailable. Check creditscope_model.pkl.")
    else:
        st.subheader("Global feature importance")
        importance_df = pd.DataFrame({"Feature": features, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(15)
        st.bar_chart(importance_df.set_index("Feature"), horizontal=True)
        st.caption("Global feature importance describes overall model usage. It does not explain one particular prediction or prove causation.")
        latest = st.session_state.get("last_prediction")
        if latest:
            st.divider()
            st.subheader("Latest individual prediction — SHAP")
            st.write(f"Estimated default probability: **{latest['probability'] * 100:.2f}%**")
            try:
                input_df = make_credit_input(latest["input"])
                default_index = list(model.classes_).index(1)
                explanation = load_shap_explainer(model)(input_df)
                class_explanation = explanation[:, :, default_index]
                shap.plots.waterfall(class_explanation[0], show=False)
                st.pyplot(plt.gcf(), clear_figure=True)
                plt.close("all")
            except Exception as exc:
                st.error(f"Could not render the SHAP explanation: {exc}")
        else:
            st.markdown("""
<div style="background:#17243a;border:1px solid #2dd4bf;border-left:4px solid #2dd4bf;border-radius:10px;padding:14px 18px;margin:12px 0;">
    <div style="color:#f1f5f9;font-size:14px;line-height:1.6;">
        Run an analysis in Individual Credit Analysis to see a local SHAP explanation here.
    </div>
</div>
""", unsafe_allow_html=True)
            

# --------------------- Reports ------------------------------
elif page == "Reports":
    st.title("Reports")
    st.write("Create a simple downloadable summary of the latest analysis in this session.")
    latest = st.session_state.get("last_prediction")
    pdf_values = st.session_state.get("last_pdf_values")
    report_lines = [
        "CREDISCOPE AI — EDUCATIONAL ANALYSIS REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "IMPORTANT: Educational prototype only. Not for real lending or financial decisions.",
        "",
    ]
    if latest:
        report_lines += [
            "INDIVIDUAL CREDIT MODEL RESULT",
            f"Classification: {'Default class' if latest['prediction'] == 1 else 'Non-default class'}",
            f"Estimated default probability: {latest['probability'] * 100:.2f}%",
            "Model: Random Forest trained on UCI Default of Credit Card Clients dataset.",
            "",
        ]
    if pdf_values:
        report_lines += ["PDF EXTRACTED VALUES", f"Source file: {st.session_state.get('last_pdf_name', 'Uploaded PDF')}"]
        for key, value in pdf_values.items():
            report_lines.append(f"{key}: {'Not found' if value is None else value}")
        utilisation, total_debt, debt_income = calculate_personal_indicators(pdf_values)
        report_lines += [f"Credit utilisation: {'Not available' if utilisation is None else f'{utilisation * 100:.2f}%'}", f"Total listed debt: {'Not available' if total_debt is None else total_debt}", f"Debt / monthly income: {'Not available' if debt_income is None else f'{debt_income:.2f}x'}"]
    if not latest and not pdf_values:
        st.markdown("""
<div style="background:#17243a;border:1px solid #2dd4bf;border-left:4px solid #2dd4bf;border-radius:10px;padding:14px 18px;margin:12px 0;">
    <div style="color:#f1f5f9;font-size:14px;line-height:1.6;">
        No analysis is available yet. Run an individual analysis or upload a PDF first.
    </div>
</div>
""", unsafe_allow_html=True)
        
          
    else:
        report_text = "\n".join(report_lines)
        st.text_area("Report preview", report_text, height=300)
        st.download_button("Download report (.txt)", data=report_text.encode("utf-8"), file_name="CrediScope_Analysis_Report.txt", mime="text/plain", type="primary")

 
 
# --------------------- Corporate Analysis ------------------
elif page == "Corporate Analysis":
    st.title("Corporate Financial Analysis")
    st.write(
        "Analyse company financial statements, calculate financial "
        "ratios and test hypothetical cash-flow scenarios."
    )
    
    st.markdown("""
    <div style="
        background:#17243a;
        border:1px solid #2dd4bf;
        border-left:4px solid #2dd4bf;
        border-radius:10px;
        padding:14px 18px;
        margin:12px 0 20px 0;
    ">
        <div style="color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;margin-bottom:5px;">
            CORPORATE ANALYSIS NOTICE
        </div>
        <div style="color:#f1f5f9;font-size:14px;line-height:1.6;">
            No trained corporate bankruptcy model is included.
            These calculations are educational indicators, not bankruptcy predictions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    corporate_tool = st.radio(
        "Corporate tools",
        ["Financial Health Score", "Cash-Flow Stress Simulator"],
        horizontal=True
    )

    if corporate_tool == "Financial Health Score":

        st.subheader("Upload company financial statement")

        uploaded_corporate_pdf = st.file_uploader(
            "Upload corporate financial statement (PDF)",
            type=["pdf"],
            key="corporate_pdf"
        )

        
        st.markdown("""
        <div style="
            background:#17243a;
            border:1px solid #344760;
            border-radius:10px;
            padding:12px 16px;
            margin-bottom:10px;
        ">
            <div style="color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;">
                UPLOAD INSTRUCTIONS
            </div>
            <div style="color:#f1f5f9;font-size:14px;margin-top:5px;">
                Upload a company financial statement in PDF format.
                Maximum file size: 200 MB.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if uploaded_corporate_pdf is not None:

            if st.button(
                "Extract corporate financial data",
                type="primary"
            ):
                try:
                    corporate_text, corporate_values = parse_corporate_pdf(
                        uploaded_corporate_pdf
                    )

                    st.session_state["corporate_pdf_values"] = corporate_values
                    st.session_state["corporate_pdf_name"] = uploaded_corporate_pdf.name

                    defaults = {
                        "Current assets": 500000.0,
                        "Current liabilities": 250000.0,
                        "Cash and cash equivalents": 100000.0,
                        "Revenue": 1000000.0,
                        "Net income": 80000.0,
                        "Operating profit": 120000.0,
                        "Total debt": 300000.0,
                        "Total assets": 900000.0,
                        "Shareholders equity": 600000.0,
                        "Working capital": 250000.0,
                        "Operating cash flow": 100000.0,
                    }

                    widget_keys = {
                        "Current assets": "corp_current_assets",
                        "Current liabilities": "corp_current_liabilities",
                        "Cash and cash equivalents": "corp_cash",
                        "Revenue": "corp_revenue",
                        "Net income": "corp_net_income",
                        "Operating profit": "corp_operating_profit",
                        "Total debt": "corp_total_debt",
                        "Total assets": "corp_total_assets",
                        "Shareholders equity": "corp_equity",
                        "Working capital": "corp_working_capital",
                        "Operating cash flow": "corp_operating_cash_flow",
                    }

                    for field, key in widget_keys.items():
                        value = corporate_values.get(field)
                        st.session_state[key] = (
                            float(value) if value is not None
                            else defaults[field]
                        )

                    st.success(
                        "Corporate PDF processed. Review the extracted figures below."
                    )

                except Exception as exc:
                    st.error(f"Could not process corporate PDF: {exc}")

        corporate_values = st.session_state.get(
            "corporate_pdf_values"
        )

        if corporate_values:
            st.markdown("### Extracted corporate information")

            display_df = pd.DataFrame([
                {
                    "Financial field": field,
                    "Extracted value": money(value)
                }
                for field, value in corporate_values.items()
            ])

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Please compare extracted figures with the original "
                "financial statement and correct any inaccurate values."
            )

        st.divider()
        st.subheader("Company financial indicators")

        defaults = {
            "Current assets": 500000.0,
            "Current liabilities": 250000.0,
            "Cash and cash equivalents": 100000.0,
            "Revenue": 1000000.0,
            "Net income": 80000.0,
            "Operating profit": 120000.0,
            "Total debt": 300000.0,
            "Total assets": 900000.0,
            "Shareholders equity": 600000.0,
            "Working capital": 250000.0,
            "Operating cash flow": 100000.0,
        }

        widget_keys = {
            "Current assets": "corp_current_assets",
            "Current liabilities": "corp_current_liabilities",
            "Cash and cash equivalents": "corp_cash",
            "Revenue": "corp_revenue",
            "Net income": "corp_net_income",
            "Operating profit": "corp_operating_profit",
            "Total debt": "corp_total_debt",
            "Total assets": "corp_total_assets",
            "Shareholders equity": "corp_equity",
            "Working capital": "corp_working_capital",
            "Operating cash flow": "corp_operating_cash_flow",
        }

        for field, key in widget_keys.items():
            if key not in st.session_state:
                st.session_state[key] = defaults[field]

        st.caption(
            "Review or edit the figures. Use the same reporting period "
            "and currency throughout."
        )

        with st.form("corporate_health_form"):

            a, b, c = st.columns(3)

            current_assets = a.number_input(
                "Current assets",
                min_value=0.0,
                key="corp_current_assets"
            )

            current_liabilities = b.number_input(
                "Current liabilities",
                min_value=0.0,
                key="corp_current_liabilities"
            )

            cash = c.number_input(
                "Cash and cash equivalents",
                min_value=0.0,
                key="corp_cash"
            )

            a, b, c = st.columns(3)

            revenue = a.number_input(
                "Revenue / sales",
                min_value=0.0,
                key="corp_revenue"
            )

            net_income = b.number_input(
                "Net income",
                key="corp_net_income"
            )

            operating_profit = c.number_input(
                "Operating profit",
                key="corp_operating_profit"
            )

            a, b, c = st.columns(3)

            total_debt_c = a.number_input(
                "Total debt",
                min_value=0.0,
                key="corp_total_debt"
            )

            total_assets = b.number_input(
                "Total assets",
                min_value=0.0,
                key="corp_total_assets"
            )

            shareholders_equity = c.number_input(
                "Shareholders' equity",
                key="corp_equity"
            )

            a, b = st.columns(2)

            working_capital = a.number_input(
                "Working capital",
                key="corp_working_capital"
            )

            operating_cash_flow = b.number_input(
                "Operating cash flow",
                key="corp_operating_cash_flow"
            )

            calculate_company = st.form_submit_button(
                "Calculate financial indicators",
                type="primary",
                use_container_width=True
            )

        if calculate_company:

            ratios = {
                "Current ratio": safe_divide(
                    current_assets, current_liabilities
                ),
                "Cash ratio": safe_divide(
                    cash, current_liabilities
                ),
                "Net profit margin": safe_divide(
                    net_income, revenue
                ),
                "Operating profit margin": safe_divide(
                    operating_profit, revenue
                ),
                "Debt / assets": safe_divide(
                    total_debt_c, total_assets
                ),
                "Debt / equity": safe_divide(
                    total_debt_c, shareholders_equity
                ),
                "Working capital / assets": safe_divide(
                    working_capital, total_assets
                ),
                "Operating cash flow / debt": safe_divide(
                    operating_cash_flow, total_debt_c
                ),
            }

            st.session_state["corporate_ratios"] = ratios

            st.session_state["corporate_input_values"] = {
                "Current assets": current_assets,
                "Current liabilities": current_liabilities,
                "Cash and equivalents": cash,
                "Revenue": revenue,
                "Net income": net_income,
                "Operating profit": operating_profit,
                "Total debt": total_debt_c,
                "Total assets": total_assets,
                "Shareholders equity": shareholders_equity,
                "Working capital": working_capital,
                "Operating cash flow": operating_cash_flow,
            }

        ratios = st.session_state.get("corporate_ratios")

        if ratios:

            st.markdown("### Calculated financial ratios")

            ratio_df = pd.DataFrame([
                {
                    "Indicator": name,
                    "Value": (
                        "Not available" if value is None
                        else (
                            f"{value * 100:.2f}%"
                            if "margin" in name.lower()
                            or name == "Debt / assets"
                            or name == "Working capital / assets"
                            else f"{value:.2f}x"
                        )
                    )
                }
                for name, value in ratios.items()
            ])

            st.dataframe(
                ratio_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "These are descriptive accounting ratios. They do not "
                "constitute a validated financial-health score or "
                "bankruptcy prediction."
            )

            report = [
                "CREDISCOPE AI — CORPORATE FINANCIAL ANALYSIS",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Source PDF: {st.session_state.get('corporate_pdf_name', 'Manual entry')}",
                "",
                "FINANCIAL RATIOS",
            ]

            for name, value in ratios.items():
                report.append(
                    f"{name}: {'Not available' if value is None else f'{value:.4f}'}"
                )

            report += [
                "",
                "Educational analysis only. Not a bankruptcy prediction."
            ]

            st.download_button(
                "Download corporate analysis report",
                data="\n".join(report).encode("utf-8"),
                file_name="CrediScope_Corporate_Analysis.txt",
                mime="text/plain",
                type="primary"
            )

    else:

        st.subheader("Cash-flow stress simulator")

        st.write(
            "Test how hypothetical changes in collections and expenses "
            "affect monthly cash movement."
        )

        a, b = st.columns(2)

        opening_cash = a.number_input(
            "Opening cash balance (₹)",
            min_value=0.0,
            value=500000.0,
            step=10000.0
        )

        collections = b.number_input(
            "Monthly cash collections (₹)",
            min_value=0.0,
            value=300000.0,
            step=10000.0
        )

        a, b = st.columns(2)

        operating_expenses = a.number_input(
            "Monthly operating expenses (₹)",
            min_value=0.0,
            value=180000.0,
            step=5000.0
        )

        loan_repayments = b.number_input(
            "Monthly loan repayments (₹)",
            min_value=0.0,
            value=40000.0,
            step=5000.0
        )

        a, b = st.columns(2)

        other_outflows = a.number_input(
            "Other monthly outflows (₹)",
            min_value=0.0,
            value=20000.0,
            step=5000.0
        )

        months = b.slider(
            "Simulation period (months)",
            min_value=1,
            max_value=12,
            value=6
        )

        revenue_decline = st.slider(
            "Collections decline (%)",
            min_value=0,
            max_value=80,
            value=10
        )

        expense_increase = st.slider(
            "Operating expense increase (%)",
            min_value=0,
            max_value=80,
            value=10
        )

        if st.button(
            "Run cash-flow simulation",
            type="primary",
            use_container_width=True
        ):

            rows = []
            balance = opening_cash

            stressed_collections = (
                collections * (1 - revenue_decline / 100)
            )

            stressed_expenses = (
                operating_expenses * (1 + expense_increase / 100)
            )

            for month in range(1, months + 1):

                net_flow = (
                    stressed_collections
                    - stressed_expenses
                    - loan_repayments
                    - other_outflows
                )

                previous_balance = balance
                balance += net_flow

                rows.append({
                    "Month": month,
                    "Opening cash": previous_balance,
                    "Collections": stressed_collections,
                    "Total outflows": (
                        stressed_expenses
                        + loan_repayments
                        + other_outflows
                    ),
                    "Net cash flow": net_flow,
                    "Closing cash": balance
                })

            simulation_df = pd.DataFrame(rows)

            st.session_state["cashflow_simulation"] = simulation_df

        simulation_df = st.session_state.get("cashflow_simulation")

        if simulation_df is not None:

            final_cash = float(
                simulation_df.iloc[-1]["Closing cash"]
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Projected closing cash",
                f"₹{final_cash:,.2f}"
            )

            c2.metric(
                "Lowest projected cash",
                f"₹{simulation_df['Closing cash'].min():,.2f}"
            )

            st.line_chart(
                simulation_df.set_index("Month")[["Closing cash"]]
            )

            st.dataframe(
                simulation_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Scenario output is hypothetical and depends entirely "
                "on the assumptions entered. It is not a forecast."
            )
           

# ---------------------------- Footer ------------------------
st.divider()
st.markdown("**CrediScope AI** · Explainable Credit Risk & Financial Intelligence")
st.caption(f"Educational research prototype · Scikit-learn {sklearn.__version__} · Not for real-world lending or financial decisions")
