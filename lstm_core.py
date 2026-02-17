import numpy as np
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<br />', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

class SimpleLSTM:
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # Weights initialization (Xavier)
        self.W = np.random.randn(4 * hidden_dim, embed_dim + hidden_dim) / np.sqrt(embed_dim + hidden_dim)
        self.b = np.zeros((4 * hidden_dim, 1))
        
        # Embedding layer
        self.embeddings = np.random.randn(vocab_size, embed_dim) * 0.01
        
        # Output layer
        self.Wy = np.random.randn(1, hidden_dim) / np.sqrt(hidden_dim)
        self.by = np.zeros((1, 1))

    def forward(self, x_indices):
        h = np.zeros((self.hidden_dim, 1))
        c = np.zeros((self.hidden_dim, 1))
        
        history = []
        
        for idx in x_indices:
            x = self.embeddings[idx].reshape(-1, 1)
            concat = np.vstack((h, x))
            
            # LSTM math
            z = np.dot(self.W, concat) + self.b
            i = sigmoid(z[:self.hidden_dim])
            f = sigmoid(z[self.hidden_dim:2*self.hidden_dim])
            o = sigmoid(z[2*self.hidden_dim:3*self.hidden_dim])
            c_tilde = tanh(z[3*self.hidden_dim:])
            
            c = f * c + i * c_tilde
            h = o * tanh(c)
            
            history.append((h, c, i, f, o, c_tilde, concat))
            
        y_out = sigmoid(np.dot(self.Wy, h) + self.by)
        return y_out, h, history

    def train_step(self, x_idx, y_true, learning_rate=0.01):
        y_pred, h_final, history = self.forward(x_idx)
        dy = y_pred - y_true
        dWy = np.dot(dy, h_final.T)
        dby = dy
        
        self.Wy -= learning_rate * dWy
        self.by -= learning_rate * dby
        return np.abs(dy)
