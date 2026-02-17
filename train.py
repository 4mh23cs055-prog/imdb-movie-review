import sys
import os
# Prioritize the custom library path
sys.path.insert(0, r'K:\libs')

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# Set parameters
max_words = 10000
max_len = 200
embedding_dim = 128

def load_data(file_path, sample_size=None):
    print("Loading data...")
    df = pd.read_csv(file_path)
    if sample_size and sample_size < len(df):
        print(f"Using a subset of {sample_size} reviews for faster training.")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Clean text (basic)
    df['review'] = df['review'].str.replace('<br />', ' ')
    df['review'] = df['review'].str.lower()
    
    # Encode labels
    le = LabelEncoder()
    df['sentiment'] = le.fit_transform(df['sentiment'])
    
    # Tokenization
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['review'])
    sequences = tokenizer.texts_to_sequences(df['review'])
    
    # Padding
    padded_sequences = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    return padded_sequences, df['sentiment'].values, tokenizer, le

def build_model():
    print("Building model...")
    model = Sequential([
        Embedding(max_words, embedding_dim, input_length=max_len),
        Bidirectional(LSTM(64, return_sequences=True)),
        Bidirectional(LSTM(32)),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def main():
    dataset_path = 'IMDB Dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found!")
        return

    # Using 10,000 samples for a faster demonstration. 
    # Change to None to use the full 50,000 dataset for final production.
    df = load_data(dataset_path, sample_size=10000)
    
    X, y, tokenizer, le = preprocess_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = build_model()
    model.summary()
    
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )
    
    print("Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Save the model and artifacts
    print("Saving model and artifacts...")
    model.save('sentiment_lstm_model.h5')
    
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
        
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
        
    print("Done!")

if __name__ == "__main__":
    main()
