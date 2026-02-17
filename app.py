from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os
from lstm_core import SimpleLSTM, clean_text

app = Flask(__name__)
CORS(app)

# --- Load Models ---
def load_models():
    models = {}
    try:
        # Load Baseline
        with open('baseline_model.pkl', 'rb') as f:
            models['baseline'] = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            models['tfidf'] = pickle.load(f)
        
        # Load NumPy LSTM
        with open('lstm_numpy_model.pkl', 'rb') as f:
            models['lstm'] = pickle.load(f)
        with open('vocab_numpy.pkl', 'rb') as f:
            models['vocab'] = pickle.load(f)
            
        return models
    except Exception as e:
        print(f"Error loading models: {e}")
        return None

models = load_models()

def text_to_sequence(text, vocab, max_len=50):
    tokens = text.split()
    seq = [vocab.get(word, vocab['<OOV>']) for word in tokens]
    if len(seq) < max_len:
        seq = seq + [vocab['<PAD>']] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models:
        return jsonify({'error': 'Models not loaded'}), 500
        
    data = request.json
    review = data.get('review', '')
    
    if not review:
        return jsonify({'error': 'No review provided'}), 400

    # 1. Baseline Prediction
    cleaned_baseline = review.lower().replace('<br />', ' ')
    tfidf_feat = models['tfidf'].transform([cleaned_baseline])
    baseline_pred = models['baseline'].predict(tfidf_feat)[0]
    baseline_prob = models['baseline'].predict_proba(tfidf_feat)[0]
    baseline_conf = float(max(baseline_prob))
    
    # 2. LSTM Prediction
    cleaned_lstm = clean_text(review)
    seq = text_to_sequence(cleaned_lstm, models['vocab'])
    lstm_out, _, _ = models['lstm'].forward(seq)
    lstm_score = float(lstm_out[0][0])
    lstm_label = "positive" if lstm_score > 0.5 else "negative"
    lstm_conf = lstm_score if lstm_score > 0.5 else 1 - lstm_score

    return jsonify({
        'baseline': {
            'label': baseline_pred,
            'confidence': baseline_conf
        },
        'lstm': {
            'label': lstm_label,
            'confidence': lstm_conf
        },
        'review': review
    })

if __name__ == '__main__':
    app.run(debug=True, port=5002)
