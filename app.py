
import streamlit as st
import pandas as pd
import joblib
import sklearn

# -------------------------------
# 1. Load trained model
# -------------------------------

package = joblib.load("creditscope_model.pkl")

model = package["model"]
features = package["features"]

st.set_page_config(
    page_title="CrediScope AI",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# 2. Dashboard heading
# -------------------------------

st.title("CrediScope AI")
st.subheader("Explainable Credit Risk Prediction System")

st.write(
    "An educational machine learning application "
    "that estimates credit default probability."
)

st.info(
    "Educational prototype only. This model uses historical "
    "Taiwanese credit card data and must not be used for real "
    "lending decisions."
)

# -------------------------------
# 3. Customer information
# -------------------------------

st.header("Customer Financial Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal Information")

        LIMIT_BAL = st.number_input(
            "Credit Limit",
            min_value=10000,
            max_value=1000000,
            value=200000,
            step=10000
        )

        SEX = st.selectbox(
            "Sex (dataset code)",
            [1, 2]
        )

        EDUCATION = st.selectbox(
            "Education",
            [1, 2, 3, 4, 5, 6, 0]
        )

        MARRIAGE = st.selectbox(
            "Marriage Status",
            [1, 2, 3, 0]
        )

        AGE = st.number_input(
            "Age",
            min_value=21,
            max_value=79,
            value=30
        )

    with col2:
        st.subheader("Repayment History")

        st.caption(
            "-2: No consumption | -1: Paid duly | "
            "0: Revolving credit | 1 or above: Payment delay"
        )

        PAY_0 = st.selectbox("Most Recent Repayment Status (PAY_0)",
                             list(range(-2, 9)))

        PAY_2 = st.selectbox("Previous Repayment Status (PAY_2)",
                             list(range(-2, 9)))

        PAY_3 = st.selectbox("PAY_3", list(range(-2, 9)))
        PAY_4 = st.selectbox("PAY_4", list(range(-2, 9)))
        PAY_5 = st.selectbox("PAY_5", list(range(-2, 9)))
        PAY_6 = st.selectbox("PAY_6", list(range(-2, 9)))

    st.divider()

    st.subheader("Bill Amounts")

    bill_col1, bill_col2, bill_col3 = st.columns(3)

    with bill_col1:
        BILL_AMT1 = st.number_input("Bill Amount 1", value=50000)
        BILL_AMT2 = st.number_input("Bill Amount 2", value=45000)

    with bill_col2:
        BILL_AMT3 = st.number_input("Bill Amount 3", value=40000)
        BILL_AMT4 = st.number_input("Bill Amount 4", value=35000)

    with bill_col3:
        BILL_AMT5 = st.number_input("Bill Amount 5", value=30000)
        BILL_AMT6 = st.number_input("Bill Amount 6", value=25000)

    st.divider()

    st.subheader("Previous Payment Amounts")

    pay_col1, pay_col2, pay_col3 = st.columns(3)

    with pay_col1:
        PAY_AMT1 = st.number_input("Payment Amount 1", min_value=0, value=5000)
        PAY_AMT2 = st.number_input("Payment Amount 2", min_value=0, value=5000)

    with pay_col2:
        PAY_AMT3 = st.number_input("Payment Amount 3", min_value=0, value=4000)
        PAY_AMT4 = st.number_input("Payment Amount 4", min_value=0, value=4000)

    with pay_col3:
        PAY_AMT5 = st.number_input("Payment Amount 5", min_value=0, value=3000)
        PAY_AMT6 = st.number_input("Payment Amount 6", min_value=0, value=3000)

    submitted = st.form_submit_button(
        "Predict Credit Default Risk",
        type="primary"
    )

# -------------------------------
# 4. Prediction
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

    input_df = pd.DataFrame([customer_data])
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    default_index = list(model.classes_).index(1)

    probability = model.predict_proba(input_df)[0][default_index]

    st.divider()
    st.header("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Predicted Default Probability",
            f"{probability * 100:.2f}%"
        )

    with result_col2:
        if prediction == 1:
            st.error("Model prediction: Default")
        else:
            st.success("Model prediction: No Default")

    st.progress(float(probability))

    st.caption(
        "Probability is the model's estimated output, "
        "not a guarantee of future repayment behaviour."
    )

# -------------------------------
# 5. Explainability
# -------------------------------

st.divider()
st.header("Model Explainability")

st.write(
    "The chart below shows which features the Random Forest "
    "model relies on most across its trained trees."
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
).head(15)

st.bar_chart(
    importance_df.set_index("Feature")
)

st.caption(
    "These are global feature importances, not explanations "
    "of an individual customer's prediction."
)

# -------------------------------
# 6. Footer
# -------------------------------

st.divider()

st.caption(
    f"CrediScope AI | Random Forest | "
    f"Scikit-learn {sklearn.__version__}"
)
