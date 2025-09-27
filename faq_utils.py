import pandas as pd
import nltk
from sentence_transformers import SentenceTransformer
import numpy as np

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

def preprocess_text(text: str) -> str:
    """Lowercase, remove stopwords, keep only alphabetic words."""
    if not isinstance(text, str):
        return ""
    words = [
        w.lower()
        for w in text.split()
        if w.lower() not in stop_words and w.isalpha()
    ]
    return " ".join(words)

def load_faqs(filepath: str):
    """Load FAQs CSV and preprocess questions."""
    try:
        df = pd.read_csv(filepath, quotechar='"', on_bad_lines="skip")
    except Exception as e:
        raise RuntimeError(f"Error loading CSV: {e}")
    
    if "question" not in df.columns or "answer" not in df.columns:
        raise ValueError("CSV must have 'question' and 'answer' columns")
    
    df["processed"] = df["question"].apply(preprocess_text)
    return df

def build_embeddings(faq_df):
    """Build embeddings using SentenceTransformer."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(faq_df["processed"].tolist(), convert_to_numpy=True)
    return model, embeddings

def find_best_answer(user_input: str, faq_df, model, embeddings, threshold=0.4):
    """Return best answer using semantic similarity."""
    processed = preprocess_text(user_input)
    if not processed.strip():
        return "⚠️ Please enter a valid question."

    user_emb = model.encode([processed], convert_to_numpy=True)
    sims = np.dot(embeddings, user_emb.T).squeeze()
    best_idx = int(np.argmax(sims))
    best_score = sims[best_idx]

    if best_score < threshold:
        return "❓ Sorry, I don’t know the answer to that question."
    return faq_df.iloc[best_idx]["answer"]
