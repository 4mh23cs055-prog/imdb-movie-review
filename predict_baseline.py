import pickle
import sys
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br />', ' ', text)
    return text

def load_artifacts():
    try:
        with open('baseline_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        return model, tfidf
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return None, None

def main():
    model, tfidf = load_artifacts()
    if model is None:
        return

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = "This movie was absolutely brilliant! The acting was superb."
        print(f"No review provided, using sample: \"{text}\"")

    cleaned = clean_text(text)
    features = tfidf.transform([cleaned])
    prediction = model.predict(features)[0]
    # logistic regression also has predict_proba
    prob = model.predict_proba(features)[0]
    confidence = max(prob)

    print(f"\nReview: {text}")
    print(f"Sentiment: {prediction} (Confidence: {confidence:.4f})")

if __name__ == "__main__":
    main()
