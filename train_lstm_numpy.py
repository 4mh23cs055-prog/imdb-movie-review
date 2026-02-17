import numpy as np
import pandas as pd
import pickle
import os
import re
from collections import Counter

# Set parameters
max_words = 5000
max_len = 50 # Shortened for NumPy speed
embedding_dim = 32
hidden_dim = 16
learning_rate = 0.01
epochs = 2
sample_size = 1000 # Small sample for NumPy training speed

from lstm_core import SimpleLSTM, clean_text

def tokenize(texts, max_words):
    word_counts = Counter()
    for text in texts:
        word_counts.update(text.split())
    
    most_common = word_counts.most_common(max_words - 2)
    vocab = {word: i + 2 for i, (word, _) in enumerate(most_common)}
    vocab['<PAD>'] = 0
    vocab['<OOV>'] = 1
    return vocab

def text_to_sequence(text, vocab, max_len):
    tokens = text.split()
    seq = [vocab.get(word, vocab['<OOV>']) for word in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

def main():
    dataset_path = 'IMDB Dataset.csv'
    if not os.path.exists(dataset_path):
        print("Data not found!")
        return

    print("Loading data for NumPy LSTM...")
    df = pd.read_csv(dataset_path).sample(n=sample_size, random_state=42)
    df['review'] = df['review'].apply(clean_text)
    
    vocab = tokenize(df['review'], max_words)
    df['seq'] = df['review'].apply(lambda x: text_to_sequence(x, vocab, max_len))
    
    y = (df['sentiment'] == 'positive').astype(float).values
    X = df['seq'].values
    
    model = SimpleLSTM(max_words, embedding_dim, hidden_dim)
    
    print(f"Training NumPy LSTM on {sample_size} samples...")
    for epoch in range(epochs):
        total_error = 0
        for i in range(len(X)):
            error = model.train_step(X[i], y[i])
            total_error += error
            if i % 200 == 0:
                print(f"Batch {i} error: {error[0][0]:.4f}")
        print(f"Epoch {epoch+1} Mean Error: {total_error/len(X)}")

    print("Saving model...")
    with open('lstm_numpy_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vocab_numpy.pkl', 'wb') as f:
        pickle.dump(vocab, f)
    
    print("Training finished successfully here!")

if __name__ == "__main__":
    main()
