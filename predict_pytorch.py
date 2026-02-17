import torch
import torch.nn as nn
import pickle
import numpy as np
import sys
import re

# Set parameters (must match train_pytorch.py)
max_words = 10000
max_len = 200
embedding_dim = 128
hidden_dim = 64

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, output_dim)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, text):
        embedded = self.embedding(text)
        _, (hidden, _) = self.lstm(embedded)
        cat = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        rel = self.relu(self.fc1(cat))
        drop = self.dropout(rel)
        return self.sigmoid(self.fc2(drop))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br />', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def text_to_sequence(text, vocab, max_len):
    tokens = text.split()
    seq = [vocab.get(word, vocab['<OOV>']) for word in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

def load_artifacts():
    try:
        with open('vocab.pkl', 'rb') as f:
            vocab = pickle.load(f)
        with open('label_encoder_pytorch.pkl', 'rb') as f:
            le = pickle.load(f)
        
        model = LSTMModel(max_words, embedding_dim, hidden_dim, 1)
        model.load_state_dict(torch.load('sentiment_lstm_pytorch.pth', map_location=torch.device('cpu')))
        model.eval()
        
        return model, vocab, le
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return None, None, None

def predict_sentiment(text, model, vocab, le):
    cleaned = clean_text(text)
    seq = text_to_sequence(cleaned, vocab, max_len)
    input_tensor = torch.tensor([seq], dtype=torch.long)
    
    with torch.no_grad():
        prediction = model(input_tensor).item()
        
    label = le.inverse_transform([1 if prediction > 0.5 else 0])[0]
    return label, prediction

def main():
    model, vocab, le = load_artifacts()
    if model is None:
        return

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = "This movie was absolutely fantastic! I loved every minute of it."
        print(f"No review provided, using sample: \"{text}\"")

    label, score = predict_sentiment(text, model, vocab, le)
    print(f"\nReview: {text}")
    print(f"Sentiment: {label} (Confidence: {score:.4f})")

if __name__ == "__main__":
    main()
