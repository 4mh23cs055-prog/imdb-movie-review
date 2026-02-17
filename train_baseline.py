import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

def load_data(file_path):
    print("Loading data...")
    df = pd.read_csv(file_path)
    return df

def main():
    dataset_path = 'IMDB Dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found!")
        return

    df = load_data(dataset_path)
    
    # Preprocessing
    df['review'] = df['review'].str.replace('<br />', ' ').str.lower()
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['review'], df['sentiment'], test_size=0.2, random_state=42
    )
    
    print("Vectorizing text (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print("Training Logistic Regression (Baseline)...")
    model = LogisticRegression()
    model.fit(X_train_tfidf, y_train)
    
    y_pred = model.predict(X_test_tfidf)
    print(f"Baseline Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save
    print("Saving baseline model...")
    with open('baseline_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    print("Baseline training done!")

if __name__ == "__main__":
    main()
