
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]

# Load cleaned dataset
df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_tickets.csv"
)

X = df["Ticket Text"]
y = df["Ticket Type"]

# Build final model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train on all available cleaned records
model.fit(X, y)

# Save final model
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

joblib.dump(
    model,
    models_dir / "ticket_classifier_final.pkl"
)

print("Final model trained and saved!")
print("Training records:", len(X))
print("Categories:", model.classes_)
