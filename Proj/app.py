import streamlit as st
from model_utils import load_vectorizer, load_model, predict_news
import ui
from text_utils import preprocess

# 🔥 Hide menu + header (clean UI)
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------- PAGE SETUP ----------------
ui.setup_page()
ui.show_sidebar_info()

# ---------------- TITLE ----------------
st.markdown("""
<h1 style='text-align:center; color:red; font-size:40px; font-weight:bold;'>
📰 Fake News Detection System
</h1>
<p style='text-align:center; font-size:18px;'>
Detect whether news is <b>Fake</b> or <b>Real</b> using Machine Learning
</p>
""", unsafe_allow_html=True)

st.divider()

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_artifacts():
    vectorizer = load_vectorizer("vectorizer.jb")
    model = load_model("lr_model.jb")
    return vectorizer, model

vectorizer, model = load_artifacts()

# ---------------- USER INPUT ----------------
news_text = ui.get_input_text()

# ---------------- BUTTON ----------------
if st.button("🔍 Check News"):

    if news_text and news_text.strip() != "":

        # 🔎 Show preprocessing (only for display)
        processed_text = preprocess(news_text)
        ui.show_processed_text(news_text, processed_text)

        # 🔥 Better prediction input (improves accuracy)
        final_input = news_text + " " + news_text

        # ✅ Prediction
        with st.spinner("🔎 Analyzing news..."):
            prediction = predict_news(final_input, vectorizer, model)

        # ---------------- RESULT ----------------
        if prediction == 1:
            st.success("🟢 This news is REAL")
        else:
            st.error("🔴 This news is FAKE")

    else:
        ui.show_warning("Please enter some text to analyze.")

st.divider()

st.caption("🚀 Fake News Detection System | BSc IT Data Science Project")