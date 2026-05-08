import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import numpy as np

model = pickle.load(open("diabetes_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Diabetes Dashboard", layout="wide")

st.title("🏥 Diabetes Prediction Dashboard")

uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset to start",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("diabetes.csv")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Graphs",
    "📋 Predictions",
    "💡 Insights",
    "🎯 Predict"
])

with tab1:
    st.subheader("Glucose vs BMI Analysis")

    fig = px.scatter(
        df,
        x="Glucose",
        y="BMI",
        color="Outcome",
        title="Relationship between Glucose and BMI"
    )

    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Dataset Predictions")

    if 'Outcome' in df.columns:
        features = df.drop(columns=['Outcome'])
    else:
        features = df

    X_scaled = scaler.transform(features)

    predictions = model.predict(X_scaled)

    df["Predicted_Outcome"] = predictions

    st.write(df)

    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        "Download Predictions",
        csv,
        "predictions.csv",
        "text/csv"
    )

with tab3:
    st.subheader("Model Insights")

    if hasattr(model, 'feature_importances_'):

        importance = model.feature_importances_

        feature_names = features.columns

        importances_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        })

        importances_df = importances_df.sort_values(
            by='Importance',
            ascending=False
        )

        fig_imp = px.bar(
            importances_df,
            x='Feature',
            y='Importance',
            title="Key Risk Drivers"
        )

        st.plotly_chart(fig_imp)

    else:
        st.write("Feature importance not available.")

with tab4:
    st.subheader("Manual Risk Assessment")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0)
        glucose = st.number_input("Glucose", min_value=0)
        bloodpressure = st.number_input("Blood Pressure", min_value=0)
        skinthickness = st.number_input("Skin Thickness", min_value=0)

    with col2:
        insulin = st.number_input("Insulin", min_value=0)
        bmi = st.number_input("BMI", min_value=0.0)
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0
        )
        age = st.number_input("Age", min_value=0)

    if st.button("Calculate Risk"):

        user_data = np.array([[
            pregnancies,
            glucose,
            bloodpressure,
            skinthickness,
            insulin,
            bmi,
            dpf,
            age
        ]])

        user_scaled = scaler.transform(user_data)

        prediction = model.predict(user_scaled)

        if prediction[0] == 1:
            st.error("High Risk of Diabetes")
        else:
            st.success("Low Risk of Diabetes")