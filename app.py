"""Dengue dashboard. Run with: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import train

ROOT = Path(__file__).parent
st.set_page_config(page_title="Dengue Prediction Dashboard", page_icon="🦟", layout="wide")

if not (ROOT / "models" / "model.joblib").exists():
    with st.spinner("Training the model for the first time..."):
        train.main()

df = pd.read_csv(ROOT / "data" / "Dengue_clinical_dataset.csv")
model = joblib.load(ROOT / "models" / "model.joblib")
rep = json.loads((ROOT / "models" / "report.json").read_text())

st.title("Dengue clinical prediction dashboard")
st.caption("Academic project. Not for medical diagnosis.")
overview, perf, predict, batch = st.tabs(
    ["Data overview", "Model performance", "Predict a patient", "Predict from CSV"])

with overview:
    places = st.multiselect("Location", sorted(df["Location"].unique()))
    view = df[df["Location"].isin(places)] if places else df
    a, b, c = st.columns(3)
    a.metric("Patients", len(view))
    b.metric("Positive rate", f"{(view['Outcome'] == 'Positive').mean():.1%}")
    c.metric("Average age", f"{view['Age'].mean():.1f}")
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(view, x="Location", color="Outcome", title="Cases by location"))
    right.plotly_chart(px.histogram(view, x="Age", color="Outcome", title="Age distribution"))
    left.plotly_chart(px.box(view, x="Outcome", y="Platelet Count", color="Outcome"))
    right.plotly_chart(px.box(view, x="Outcome", y="WBC", color="Outcome"))
    st.dataframe(view, hide_index=True)

with perf:
    st.subheader(f"Selected model: {rep['best']}")
    for col, (k, v) in zip(st.columns(5), rep["test"].items()):
        col.metric(k.replace("_", " ").upper(), f"{v:.3f}")
    st.write("5-fold cross-validation on the training data")
    st.dataframe(pd.DataFrame(rep["cv"]), hide_index=True)
    left, right = st.columns(2)
    labels = ["Negative", "Positive"]
    left.plotly_chart(px.imshow(rep["confusion"], x=labels, y=labels, text_auto=True,
                                labels={"x": "Predicted", "y": "Actual"},
                                title="Confusion matrix (test set)"))
    right.plotly_chart(px.line(x=rep["roc"]["fpr"], y=rep["roc"]["tpr"], title="ROC curve",
                               labels={"x": "False positive rate", "y": "True positive rate"}))
    imp = pd.Series(rep["importance"]).sort_values()
    st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h",
                           title="Feature importance (drop in ROC AUC)"))

with predict:
    with st.form("patient"):
        a, b = st.columns(2)
        row = {
            "Gender": a.selectbox("Gender", ["Male", "Female"]),
            "Age": a.number_input("Age", 0, 110, 30),
            "Platelet Count": a.number_input("Platelet count", 1000, 600000, 150000, 1000),
            "WBC": a.number_input("WBC", 500, 30000, 6000, 100),
            "Location": a.selectbox("Location", sorted(df["Location"].unique())),
            "Duration_of_Fever": b.slider("Days of fever", 0, 14, 3),
        }
        for name in ["Fever", "Headache", "Muscle_Pain", "Rash", "Vomiting"]:
            row[name] = b.checkbox(name.replace("_", " "))
        go = st.form_submit_button("Predict")
    if go:
        p = model.predict_proba(pd.DataFrame([row]))[0, 1]
        (st.error if p >= 0.5 else st.success)(
            f"Model result: {'Positive' if p >= 0.5 else 'Negative'} "
            f"(estimated probability of dengue {p:.1%})")
        st.caption("A negative result does not rule out dengue. Anyone with symptoms should see a doctor.")

with batch:
    up = st.file_uploader("Upload a CSV with the same columns as the dataset", type="csv")
    if up:
        new = pd.read_csv(up)
        missing = set(model.feature_names_in_) - set(new.columns)
        if missing:
            st.error(f"Add these columns and upload again: {', '.join(sorted(missing))}")
        else:
            new["Probability"] = model.predict_proba(new[model.feature_names_in_])[:, 1]
            new["Prediction"] = new["Probability"].ge(0.5).map({True: "Positive", False: "Negative"})
            st.dataframe(new, hide_index=True)
            st.download_button("Download predictions", new.to_csv(index=False), "predictions.csv")
