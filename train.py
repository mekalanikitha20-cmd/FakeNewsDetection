import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

data = {
    "news": [
        "Government announced new education policy",
        "Scientists discovered a new planet",
        "India launched a new satellite",
        "Schools announced summer holidays",
        "Aliens landed in my garden",
        "Drinking water makes you immortal",
        "Earth will disappear tomorrow",
        "Mobile phones can read human thoughts"
    ],
    "label": [
        "Real", "Real", "Real", "Real",
        "Fake", "Fake", "Fake", "Fake"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["news"])
y = df["label"]

model = LogisticRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully!")