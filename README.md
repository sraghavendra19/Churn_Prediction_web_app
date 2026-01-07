# 📊 Customer Churn Prediction System

A Machine Learning–based web application that predicts whether a customer is likely to churn and shows the risk level using customer behavior data.

## 🔧 Tech Stack
-Python, Pandas, NumPy
-Random Forest Classifier
-Scikit-learn
-Streamlit (Web App)
-Matplotlib

## ⚙️ How It Works
1. Customer details are collected through a Streamlit interface
2. A trained Random Forest model predicts churn probability
3. Risk is classified as Low, Medium, or High
4. Results, charts, and explanations are shown on a separate result page


## ▶️ Run Locally
```bash
pip install streamlit scikit-learn pandas numpy matplotlib
strimlit run app.py
