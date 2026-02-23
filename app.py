import streamlit as st
import joblib
import re

# Load model files
model = joblib.load("resume_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# App UI
st.title("Resume Classification App")
st.write("Paste resume text below to predict job category")

resume_text = st.text_area("Resume Text", height=250)

if st.button("Predict"):
    if resume_text.strip() == "":
        st.warning("Please enter resume text")
    else:
        cleaned_text = clean_text(resume_text)
        vector = tfidf.transform([cleaned_text])
        prediction = model.predict(vector)
        category = le.inverse_transform(prediction)[0]

        st.success(f"Predicted Resume Category: {category}")
