
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

data = pd.read_csv("training_data.csv")

data = data.dropna()
data["category"] = data["category"].str.lower().str.strip()

print("Dataset Summary:")
print(data["category"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["category"],
    test_size=0.2,
    random_state=42,
    stratify=data["category"]
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

predictions = model.predict(X_test_vectorized)

print("\nModel Training Successful!")
print("Accuracy:", accuracy_score(y_test, predictions) * 100)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

with open("sms_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel files saved successfully!")
