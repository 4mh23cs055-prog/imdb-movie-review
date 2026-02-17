import gradio as gr
import pickle
import numpy as np
import os
import re
from lstm_core import SimpleLSTM, clean_text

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

def predict(review):
    if not models or not review.strip():
        return "Error: Could not process request."
        
    # 1. Baseline Prediction
    cleaned_baseline = review.lower().replace('<br />', ' ')
    tfidf_feat = models['tfidf'].transform([cleaned_baseline])
    baseline_pred = models['baseline'].predict(tfidf_feat)[0]
    
    # 2. LSTM Prediction
    cleaned_lstm = clean_text(review)
    seq = text_to_sequence(cleaned_lstm, models['vocab'])
    lstm_out, _, _ = models['lstm'].forward(seq)
    lstm_score = float(lstm_out[0][0])
    lstm_label = "positive" if lstm_score > 0.5 else "negative"

    return {
        "Baseline (Keywords)": f"{baseline_pred.upper()} ",
        "Custom LSTM (Sequence)": f"{lstm_label.upper()} (Score: {lstm_score:.4f})"
    }

# --- Create UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎬 IMDB Sentiment Analyzer")
    gr.Markdown("Deploying dual-engine intelligence for movie review classification.")
    
    with gr.Row():
        input_text = gr.Textbox(label="Enter Movie Review", placeholder="Type your review here...", lines=5)
    
    btn = gr.Button("Analyze Sentiment", variant="primary")
    
    with gr.Row():
        out1 = gr.Label(label="Results")
        
    btn.click(fn=predict, inputs=input_text, outputs=out1)
    
    gr.Examples(
        examples=[
            ["This movie was a masterpiece. The acting was superb and the plot was deep."],
            ["Absolute trash. I want my money back. Don't waste your time."],
            ["It was okay, but the ending was a bit confusing."]
        ],
        inputs=input_text
    )

if __name__ == "__main__":
    demo.launch()
