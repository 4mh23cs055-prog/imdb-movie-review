import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import pickle
import os
import re

# Set parameters
max_words = 10000
max_len = 200
embedding_dim = 128
hidden_dim = 64
batch_size = 64
epochs = 3

class SentimentDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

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
        # hidden shape: [num_layers * num_directions, batch, hidden_dim]
        # concatenate the final forward and backward hidden states
        cat = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        rel = self.relu(self.fc1(cat))
        drop = self.dropout(rel)
        return self.sigmoid(self.fc2(drop))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br />', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def tokenize(texts, max_words):
    word_counts = Counter()
    for text in texts:
        word_counts.update(text.split())
    
    # Most common words
    most_common = word_counts.most_common(max_words - 2) # -2 for padding and OOV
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
        print(f"Error: {dataset_path} not found!")
        return

    print("Loading data...")
    df = pd.read_csv(dataset_path)
    # Using subset for faster training
    df = df.sample(n=10000, random_state=42).reset_index(drop=True)
    
    print("Preprocessing...")
    df['review'] = df['review'].apply(clean_text)
    
    le = LabelEncoder()
    df['sentiment'] = le.fit_transform(df['sentiment'])
    
    vocab = tokenize(df['review'], max_words)
    
    df['sequence'] = df['review'].apply(lambda x: text_to_sequence(x, vocab, max_len))
    
    X = np.array(df['sequence'].tolist())
    y = df['sentiment'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    train_ds = SentimentDataset(X_train, y_train)
    test_ds = SentimentDataset(X_test, y_test)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMModel(max_words, embedding_dim, hidden_dim, 1).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"Training on {device}...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data).squeeze()
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
        
        print(f"Epoch {epoch+1} Average Loss: {total_loss/len(train_loader):.4f}")

    print("Evaluating...")
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data).squeeze()
            preds = (output > 0.5).float()
            correct += (preds == target).sum().item()
            
    accuracy = correct / len(test_ds)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("Saving model and artifacts...")
    torch.save(model.state_dict(), 'sentiment_lstm_pytorch.pth')
    with open('vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)
    with open('label_encoder_pytorch.pkl', 'wb') as f:
        pickle.dump(le, f)
    
    print("Done!")

if __name__ == "__main__":
    main()
