# IMDB Movie Review Sentiment Analysis with LSTM

This project implements an end-to-end sentiment analysis model using a Bidirectional LSTM (Long Short-Term Memory) network trained on the IMDB Dataset.

## Project Structure

- `IMDB Dataset.csv`: The raw dataset containing 50,000 movie reviews and their sentiments (positive/negative).
- `train.py`: The main script to preprocess data, build the LSTM model, train it, and save the results.
- `predict.py`: A script to make predictions on new movie reviews using the trained model.
- `requirements.txt`: Python dependencies.
- `tokenizer.pkl`: Saved tokenizer artifact (generated after training).
- `label_encoder.pkl`: Saved label encoder artifact (generated after training).
- `sentiment_lstm_model.h5`: The trained Keras model (generated after training).

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```
This will:
- Load the dataset.
- Preprocess the text (cleaning, tokenization, padding).
- Build a Bidirectional LSTM model.
- Train the model for 5 epochs.
- Save the model and preprocessing artifacts.

### 3. Make Predictions
```bash
python predict.py "This movie was amazing! I highly recommend it."
```

## Model Architecture
The model uses:
- **Embedding Layer**: To convert words into dense vectors.
- **Bidirectional LSTM Layers**: To capture context from both directions in the text.
- **Dense Layers**: For classification.
- **Dropout**: To prevent overfitting.
