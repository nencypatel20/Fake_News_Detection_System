import streamlit as st

def setup_page():
    """Configure the Streamlit page settings."""
    st.set_page_config(
        page_title="Fake News Detector",
        page_icon="📰",
        layout="centered",
        initial_sidebar_state="expanded"
    )

def show_sidebar_info():
    st.sidebar.header("📌 About Project")
    st.sidebar.write(
        """
        **Fake News Detector** classifies news as Real or Fake using a ML model.
        • Text is cleaned and vectorized
        • Logistic Regression model makes predictions
        • Built with Streamlit
        """
    )
    st.sidebar.markdown("---")

def render_header():
    st.title("📰 Fake News Detector")
    st.write("Enter a news article below to check if it is fake or real.")
    st.markdown("---")

def get_input_text():
    return st.text_area("Paste news article here:", height=200)

def show_processed_text(original, processed):
    st.markdown("### 🔍 Preprocessing Preview")
    st.write("**Original text:**")
    st.write(original)
    st.write("**Processed text:**")
    st.write(processed)
    st.markdown("---")

def display_result(prediction):
    if prediction == 1:
        st.success("✅ The news appears to be REAL.")
    else:
        st.error("❌ The news appears to be FAKE.")

def show_warning(text):
    st.warning(text)
