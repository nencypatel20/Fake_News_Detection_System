import re
import nltk
from nltk.corpus import stopwords

# Download once
# NLTK(Natural Language Toolkit is a Python library used for processing and analyzing human language data.
nltk.download("stopwords", quiet=True)

def clean_text(text: str) -> str:
    """
    Removes URLs, special characters, and digits;
    lowercases the text; removes extra whitespace.
    """
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove non-letters
    text = re.sub(r"[^A-Za-z\s]", " ", text)

    # Lowercase and strip
    text = text.lower().strip()

    # Remove multiple spaces
    text = re.sub(r"\s+", " ", text)

    return text

def remove_stopwords(text: str) -> str:
    """
    Removes common English stopwords (like 'the', 'is', 'and').
    """
    sw = set(stopwords.words("english"))
    tokens = text.split()
    filtered = [word for word in tokens if word not in sw]
    return " ".join(filtered)

def preprocess(text: str) -> str:
    """
    Combine cleaning and stopword removal.
    """
    cleaned = clean_text(text)
    no_sw = remove_stopwords(cleaned)
    return no_sw


