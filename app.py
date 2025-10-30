import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")

@st.cache_data
def load_dataset():
    if os.path.exists("creditcard.csv"):
        return pd.read_csv("creditcard.csv")

    np.random.seed(42)
    n = 5000
    data = {
        "Amount": np.random.exponential(50, n),
        "Time": np.random.randint(0, 172800, n)
    }
    for i in range(1, 29):
        data[f"V{i}"] = np.random.randn(n)
    data["Class"] = np.random.choice([0, 1], n, p=[0.998, 0.002])
    return pd.DataFrame(data)

df = load_dataset()

page = st.sidebar.radio("Navigation", ["📊 Explore Data", "🤖 Train Model", "🔍 Predict"])

if page == "📊 Explore Data":
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(df))
    col2.metric("Fraud Cases", int(df["Class"].sum()))
    col3.metric("Fraud Rate", f"{(df['Class'].mean() * 100):.3f}%")

    st.dataframe(df.head())

    fig, ax = plt.subplots()
    df["Class"].value_counts().plot(kind="bar", ax=ax)
    ax.set_xticklabels(["Legit", "Fraud"], rotation=0)
    st.pyplot(fig)

elif page == "🤖 Train Model":
    st.header("Train Model")

    test_split = st.slider("Test Size (%)", 10, 40, 20)

    if st.button("Train"):
        X = df.drop("Class", axis=1)
        y = df["Class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_split / 100, stratify=y, random_state=42
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = RandomForestClassifier(n_estimators=60, max_depth=12, random_state=42)
        model.fit(X_train_scaled, y_train)

        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)

        st.write(f"Accuracy: {acc * 100:.2f}%")

        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        st.pyplot(fig)

        st.dataframe(pd.DataFrame(
            classification_report(y_test, preds, output_dict=True)
        ).transpose())

        joblib.dump(model, "fraud_model.pkl")
        joblib.dump(scaler, "fraud_scaler.pkl")

else:
    st.header("Fraud Prediction")

    if not os.path.exists("fraud_model.pkl"):
        st.error("Train model first")
    else:
        model = joblib.load("fraud_model.pkl")
        scaler = joblib.load("fraud_scaler.pkl")

        mode = st.radio("Input mode", ["Random Sample", "Manual Input"])

        if mode == "Random Sample":
            if st.button("Sample"):
                sample = df.sample(1)
                real = sample["Class"].values[0]

                st.write(sample[["Amount", "Time"]])

                X = scaler.transform(sample.drop("Class", axis=1))
                pred = model.predict(X)[0]
                prob = model.predict_proba(X)[0][1]

                st.write(f"Fraud Probability: {prob*100:.2f}%")
                st.write("Fraud" if pred == 1 else "Legit")

        else:
            amt = st.number_input("Amount", 0.0, 50000.0, 100.0)
            time = st.number_input("Time", 0, 200000, 50000)

            if st.button("Predict"):
                data = {"Amount": amt, "Time": time}
                for i in range(1, 29):
                    data[f"V{i}"] = 0.0

                X = scaler.transform(pd.DataFrame([data]))
                pred = model.predict(X)[0]
                prob = model.predict_proba(X)[0][1]

                st.write(f"Fraud Probability: {prob*100:.2f}%")
                st.write("Fraud" if pred == 1 else "Legit")
