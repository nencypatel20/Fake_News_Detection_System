import streamlit as st
import os
from model_utils import load_vectorizer, load_model, predict_news
import ui

# Setup clean UI
ui.setup_page()
ui.render_header()

# Load models once (cached)
@st.cache_resource
def load_artifacts():
    vectorizer_path = "vectorizer.jb"
    model_path = "lr_model.jb"
    
    if os.path.exists(vectorizer_path) and os.path.exists(model_path):
        v = load_vectorizer(vectorizer_path)
        m = load_model(model_path)
        return v, m
    else:
        st.error("Model files not found. Please ensure vectorizer.jb and lr_model.jb exist in the same directory.")
        st.stop()

vectorizer, model = load_artifacts()

# User input for the news text
news_text = ui.get_input_text()

# Check News button
if st.button("Check News"):
    if news_text.strip():
        with st.spinner("Analyzing..."):
            # predict_news handles preprocessing and ensures consistency with training
            prediction, confidence = predict_news(news_text, vectorizer, model)
            
        # Display the result and confidence score
        ui.display_result(prediction, confidence)
    else:
        ui.show_warning("Please enter some text to analyze.")
