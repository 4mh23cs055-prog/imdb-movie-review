import numpy as np
import pickle
import sys
from lstm_core import SimpleLSTM, clean_text

# Same settings as train_lstm_numpy.py
max_len = 50

def text_to_sequence(text, vocab, max_len):
    tokens = text.split()
    seq = [vocab.get(word, vocab['<OOV>']) for word in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

def load_model():
    try:
        with open('lstm_numpy_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vocab_numpy.pkl', 'rb') as f:
            vocab = pickle.load(f)
        return model, vocab
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def main():
    model, vocab = load_model()
    if not model:
        print("Model not trained yet! Run python train_lstm_numpy.py first.")
        return

    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "This movie was absolutely wonderful and I enjoyed every bit."
    
    cleaned = clean_text(text)
    seq = text_to_sequence(cleaned, vocab, max_len)
    
    y_pred, _, _ = model.forward(seq)
    score = y_pred[0][0]
    label = "positive" if score > 0.5 else "negative"
    
    print(f"\nReview: {text}")
    print(f"Sentiment: {label} (Confidence: {score:.4f})")

if __name__ == "__main__":
    main()
