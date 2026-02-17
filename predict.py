import sys
# Prioritize the custom library path
sys.path.insert(0, r'K:\libs')

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

# Set parameters (must match train.py)
max_len = 200

def load_artifacts():
    try:
        model = tf.keras.models.load_model('sentiment_lstm_model.h5')
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        return model, tokenizer, le
    except Exception as e:
        print(f"Error loading model or artifacts: {e}")
        return None, None, None

def predict_sentiment(text, model, tokenizer, le):
    # Preprocess the input text
    text = text.lower().replace('<br />', ' ')
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    # Predict
    prediction = model.predict(padded)[0][0]
    sentiment_label = le.inverse_transform([1 if prediction > 0.5 else 0])[0]
    
    return sentiment_label, prediction

def main():
    model, tokenizer, le = load_artifacts()
    if model is None:
        return

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, score = predict_sentiment(text, model, tokenizer, le)
        print(f"\nReview: {text}")
        print(f"Sentiment: {label} (Confidence: {score:.4f})")
    else:
        print("Usage: python predict.py \"Your movie review here\"")
        # Sample test
        sample_review = "This movie was absolutely fantastic! I loved every minute of it."
        label, score = predict_sentiment(sample_review, model, tokenizer, le)
        print(f"\nSample Review: {sample_review}")
        print(f"Sentiment: {label} (Confidence: {score:.4f})")

if __name__ == "__main__":
    main()
