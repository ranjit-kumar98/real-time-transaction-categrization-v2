from pathlib import Path
from typing import Tuple, Dict, Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)


DATA_PATH = Path("data/processed/transactions_combined_v3.csv")
MODEL_DIR = Path("models/baseline_v3")
MODEL_PATH = MODEL_DIR / "model.joblib"


def load_data(path: Path = DATA_PATH) -> Tuple[pd.Series, pd.Series]:
    """Load combined dataset and return (X_text, y_labels)."""
    df = pd.read_csv(path)

    # make sure text & labels exist
    if "text" not in df.columns or "category_clean" not in df.columns:
        raise ValueError("Expected columns 'text' and 'category_clean' in dataset")

    X = df["text"].fillna("").astype(str)
    y = df["category_clean"].astype(str)

    print(f"Loaded {len(df)} rows")
    print("\nLabel distribution:")
    print(y.value_counts())

    print("\nSample text + label:")
    print(df[["text", "category_clean"]].head())

    return X, y


def build_pipeline() -> Pipeline:
    """Create a TF-IDF + Calibrated LinearSVC pipeline."""
    tfidf = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=2,
        strip_accents="unicode",
    )

    base_clf = LinearSVC()
    # In newer scikit-learn versions the argument is `estimator`, not `base_estimator`
    clf = CalibratedClassifierCV(
        estimator=base_clf,
        cv=5,
        method="sigmoid",
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("tfidf", tfidf),
            ("clf", clf),
        ]
    )
    return pipe



def train_and_save_model() -> Dict[str, Any]:
    """Train model, print metrics, and save it to disk."""
    X, y = load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    clf = build_pipeline()
    print("\n🚀 Training TF-IDF + Calibrated LinearSVC model...")
    clf.fit(X_train, y_train)

    print("\n🔍 Evaluating on validation set...")
    y_pred = clf.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    print(f"\nAccuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}\n")

    print("Detailed classification report:")
    print(classification_report(y_val, y_pred))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\n✅ Saved baseline_v3 model to: {MODEL_PATH}")

    return {"accuracy": acc, "macro_f1": macro_f1}


def load_model():
    """Load the trained baseline_v3 model from disk."""
    return joblib.load(MODEL_PATH)


def predict_category(model, text: str):
    """
    Predict category for a single text.
    Returns (best_category, confidence, full_prob_dict).
    """
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    best_idx = probs.argmax()
    best_cat = classes[best_idx]
    conf = float(probs[best_idx])
    prob_dict = {cls: float(p) for cls, p in zip(classes, probs)}
    return best_cat, conf, prob_dict


if __name__ == "__main__":
    train_and_save_model()
