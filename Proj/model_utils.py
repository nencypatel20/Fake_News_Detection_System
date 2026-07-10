import joblib
from text_utils import preprocess   # IMPORTANT

# Load vectorizer
def load_vectorizer(path="vectorizer.jb"):
    return joblib.load(path)

# Load model
def load_model(path="lr_model.jb"):
    return joblib.load(path)

# Predict function
def predict_news(text, vectorizer, model):
    """
    1 → Real News
    0 → Fake News
    """

    # ✅ Step 1: Preprocess text (same as training)
    processed_text = preprocess(text)

    # ✅ Step 2: Convert to TF-IDF
    transform_input = vectorizer.transform([processed_text])

    # ✅ Step 3: Predict
    prediction = model.predict(transform_input)

    return prediction[0]