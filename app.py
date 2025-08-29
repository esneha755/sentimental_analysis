import joblib

# Load model & vectorizer
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

def predict_sentiment(text):
    text_tfidf = tfidf.transform([text])
    prediction = model.predict(text_tfidf)[0]
    return "Positive 😊" if prediction == 1 else "Negative 😡"

if __name__ == "__main__":
    print("Test Predictions:\n")
    print("Text: I love this app! →", predict_sentiment("I love this app!"))
    print("Text: This is the worst service ever. →", predict_sentiment("This is the worst service ever."))
