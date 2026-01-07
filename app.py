import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# Load trained model
# -------------------------------
model = joblib.load("rf_churn_model.pkl")

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# -------------------------------
# Session state for navigation
# -------------------------------
if "page" not in st.session_state:
    st.session_state.page = "input"

# =========================================================
# PAGE 1: INPUT PAGE
# =========================================================
if st.session_state.page == "input":

    st.markdown(
        """
        <h1 style="text-align:center;">📊 Customer Churn Prediction</h1>
        <p style="text-align:center; color:gray;">
        Enter customer details to predict churn risk
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    st.subheader("🧾 Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        customer_age = st.number_input("Customer Age", 18, 100, 30)
        months_with_company = st.number_input("Months with Company", 0, 120, 12)
        num_of_transactions = st.number_input("Number of Transactions", 0, 1000, 20)
        satisfaction_score = st.slider("Satisfaction Score (1–5)", 1, 5, 3)

    with col2:
        account_balance = st.number_input("Account Balance", value=5000.0)
        customer_support_calls = st.number_input("Customer Support Calls", 0, 50, 1)
        last_login_days = st.number_input("Days Since Last Login", 0, 365, 10)

    st.subheader("📌 Account Details")

    col3, col4, col5 = st.columns(3)

    with col3:
        has_premium_account = st.selectbox("Premium Account?", ["Yes", "No"])
    with col4:
        active_last_month = st.selectbox("Active Last Month?", ["Yes", "No"])
    with col5:
        region = st.selectbox("Region", ["East", "North", "South", "West"])

    st.divider()

    if st.button("🔍 Predict Churn Risk", use_container_width=True):

        # Build input
        input_data = pd.DataFrame({
            "customer_id": [0],
            "customer_age": [customer_age],
            "account_balance": [account_balance],
            "months_with_company": [months_with_company],
            "num_of_transactions": [num_of_transactions],
            "customer_support_calls": [customer_support_calls],
            "satisfaction_score": [satisfaction_score],
            "last_login_days": [last_login_days],
            "has_premium_account": [1 if has_premium_account == "Yes" else 0],
            "active_last_month": [1 if active_last_month == "Yes" else 0],
            "region": [{
                "East": 0, "North": 1, "South": 2, "West": 3
            }[region]]
        })

        FEATURES = [
            "customer_id",
            "customer_age",
            "account_balance",
            "months_with_company",
            "num_of_transactions",
            "customer_support_calls",
            "satisfaction_score",
            "last_login_days",
            "has_premium_account",
            "active_last_month",
            "region"
        ]

        input_data = input_data[FEATURES]

        # Predict
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        # Save results to session
        st.session_state.prediction = pred
        st.session_state.probability = prob
        st.session_state.inputs = input_data.iloc[0]

        # Navigate to result page
        st.session_state.page = "result"
        st.rerun()

# =========================================================
# PAGE 2: RESULT PAGE
# =========================================================
elif st.session_state.page == "result":

    prob = st.session_state.probability

    st.markdown(
        "<h1 style='text-align:center;'>📈 Churn Prediction Result</h1>",
        unsafe_allow_html=True
    )

    st.divider()

    # Risk band
    if prob < 0.30:
        risk = "Low"
        st.success(f"🟢 **Low Churn Risk**  \nProbability: **{prob:.2%}**")
    elif prob < 0.60:
        risk = "Medium"
        st.warning(f"🟡 **Medium Churn Risk**  \nProbability: **{prob:.2%}**")
    else:
        risk = "High"
        st.error(f"🔴 **High Churn Risk**  \nProbability: **{prob:.2%}**")

    # -------------------------------
    # Chart
    # -------------------------------
    st.subheader("📊 Churn Probability")

    fig, ax = plt.subplots()
    ax.bar(["Churn Risk"], [prob])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    st.pyplot(fig)

    # -------------------------------
    # Explanation
    # -------------------------------
    st.subheader("🧠 Explanation")

    inp = st.session_state.inputs
    reasons = []

    if inp["satisfaction_score"] <= 2:
        reasons.append("Low satisfaction score")
    if inp["customer_support_calls"] >= 3:
        reasons.append("High number of support calls")
    if inp["last_login_days"] > 30:
        reasons.append("Customer inactive for long duration")
    if inp["active_last_month"] == 0:
        reasons.append("Inactive last month")
    if inp["has_premium_account"] == 0:
        reasons.append("Non-premium customer")

    if reasons:
        for r in reasons:
            st.write("•", r)
    else:
        st.write("• Customer shows healthy engagement")

    # -------------------------------
    # Business Recommendation
    # -------------------------------
    st.subheader("💼 Recommendation")

    if risk == "High":
        st.write("🚨 Immediate retention action required")
    elif risk == "Medium":
        st.write("⚠️ Monitor and engage with offers")
    else:
        st.write("✅ Maintain relationship")

    st.divider()

    if st.button("⬅️ Back to Input Page"):
        st.session_state.page = "input"
        st.rerun()
