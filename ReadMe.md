# 📉 Customer Churn Prediction & Retention Insights

## 📌 Overview

This project predicts customer churn using an interpretable machine learning pipeline and presents the results through an interactive **Streamlit dashboard**.
The primary goal is to help **product and business teams** identify at-risk customers early and take proactive retention actions.

The project emphasizes:

* Business impact
* Interpretability
* Clean ML engineering practices
* Product-oriented decision making

---

## 🎯 Business Problem

Customer churn directly affects revenue, growth, and customer lifetime value.
By predicting churn probability, product teams can:

* Target high-risk customers with retention offers
* Improve service experience
* Reduce customer acquisition costs

This project focuses on **actionable insights**, not just model accuracy.

---

## 🧠 Solution Approach

### 1️⃣ Data Preprocessing

* Cleaned non-numeric values in `TotalCharges` using a custom preprocessing function
* Handled mixed feature types using `ColumnTransformer`:

  * **Categorical features** → One-Hot Encoding
  * **Ordinal features (Contract)** → Ordinal Encoding
  * **Numerical features** → Standard Scaling
* Implemented preprocessing inside a **scikit-learn Pipeline** to avoid data leakage

---

### 2️⃣ Modeling

* Used **Logistic Regression** for interpretability and business explainability
* Addressed class imbalance using `class_weight="balanced"`
* Tuned hyperparameters using **GridSearchCV** with stratified cross-validation
* Optimized using **ROC-AUC**, suitable for imbalanced classification

---

### 3️⃣ Evaluation

Model performance was evaluated during training using:

* ROC-AUC
* Confusion Matrix
* Classification Report

Evaluation metrics are **not exposed in the UI**, following production best practices.

---

## 📊 Key Insights

* Customers on **month-to-month contracts** are more likely to churn
* Longer tenure strongly correlates with retention
* Higher monthly charges increase churn probability

These insights directly support pricing, contract design, and retention strategy decisions.

---

## 🖥️ Streamlit Dashboard

The project includes a Streamlit application that:

* Accepts customer profile inputs
* Predicts churn probability in real time
* Displays clear churn risk decisions
* Provides **actionable retention recommendations**
* Visualizes churn probability in a simple, business-friendly manner

This demonstrates how predictive analytics can be embedded into real product workflows.

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Pickle

---

## 📁 Project Structure

```
├── app.py                # Streamlit application
├── utils.py              # Shared preprocessing utilities
├── model.pkl             # Serialized ML pipeline
├── churn_model.ipynb     # Training & evaluation notebook
├── README.md
```

---

## 🚀 How to Run the Application

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Streamlit app

```bash
streamlit run app.py
```

Ensure `model.pkl` and `utils.py` are present in the same directory.

---

## 💡 Why Logistic Regression?

* High interpretability for business stakeholders
* Stable performance on structured data
* Easy to explain risk drivers
* Comparable performance to more complex models
* Well-suited for product and analytics use cases

---

## 📈 Future Improvements

* Threshold optimization based on business cost
* Cohort-level churn analysis
* Integration with CRM or analytics tools
* Comparison with tree-based models

---

## 🧾 Resume Summary

**Customer Churn Prediction & Retention Dashboard**

* Built an end-to-end ML pipeline to predict customer churn and support retention strategy
* Developed an interactive Streamlit dashboard for real-time churn risk assessment
* Focused on interpretability and actionable insights for product decision-making
* Applied best practices to prevent data leakage and ensure production-ready inference

---

## 👤 Target Roles

* Product Analyst
* Product Analytics
* Business Analyst
* Data Analyst

---

## ✅ Final Note

This project demonstrates how machine learning can be effectively used to **support product decisions**, not just generate predictions.
It is designed to reflect **real-world analytics and product thinking**, making it well-suited for analytics and product-focused roles.




