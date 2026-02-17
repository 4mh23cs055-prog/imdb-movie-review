---
title: IMDB Sentiment Analyzer
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.0.0
app_file: app_hf.py
pinned: false
---

# 🎬 IMDB Sentiment Analyzer

A dual-engine sentiment analysis system for movie reviews using:
- **Baseline Model**: TF-IDF + Logistic Regression for keyword-based classification
- **Custom LSTM**: NumPy-based LSTM implementation for sequence-based analysis

## Features
- Real-time sentiment prediction
- Dual model comparison
- Clean, intuitive Gradio interface
- Pre-trained models included

## How It Works
1. Enter a movie review in the text box
2. Click "Analyze Sentiment"
3. Get predictions from both models with confidence scores

## Models
- **Baseline**: Fast, keyword-focused classification using TF-IDF vectorization
- **LSTM**: Deep learning approach capturing sequential patterns with custom NumPy implementation

Try it out with your own movie reviews!
