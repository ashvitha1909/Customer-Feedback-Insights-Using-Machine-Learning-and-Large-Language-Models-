import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import json

DATA_PATH = "data/processed/reviews_clean.csv"
RESULT_PATH = "results/sentiment_metrics.json"

print("Loading cleaned data...")
df = pd.read_csv(DATA_PATH)

X = df['Text']          # review text
y = df['sentiment']     # 0 = negative, 1 = positive

# TF-IDF Vectorization
print("Vectorizing text...")
tfidf = TfidfVectorizer(stop_words='english', max_features=50000)
X_tfidf = tfidf.fit_transform(X)

# Train/test split
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

print("Training model...")
model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

print("Evaluating model...")
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, output_dict=True)

# Save results
results = {"accuracy": acc, "report": report}

with open(RESULT_PATH, "w") as f:
    json.dump(results, f, indent=4)

print("\n Classical Model Accuracy:", acc)
print(" Results saved to:", RESULT_PATH)
