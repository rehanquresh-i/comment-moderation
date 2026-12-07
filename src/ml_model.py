import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

MODEL_PATH = "models/tfidf_logreg.joblib"


def train():
    train_df = pd.read_csv("data/train_split.csv")
    val_df = pd.read_csv("data/val_split.csv")

    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=200_000,
        sublinear_tf=True, strip_accents="unicode",
    )
    X_train = vec.fit_transform(train_df["comment_text"])

    clf = LogisticRegression(C=4, class_weight="balanced", max_iter=1000)
    clf.fit(X_train, train_df["is_toxic"])

    os.makedirs("models", exist_ok=True)
    joblib.dump({"vec": vec, "clf": clf}, MODEL_PATH)

    probs = clf.predict_proba(vec.transform(val_df["comment_text"]))[:, 1]
    print("Validation ROC-AUC:", round(roc_auc_score(val_df["is_toxic"], probs), 4))


def load_model():
    return joblib.load(MODEL_PATH)


def predict_proba(texts, model):
    """Probability that each comment is toxic."""
    return model["clf"].predict_proba(model["vec"].transform(texts))[:, 1]


if __name__ == "__main__":
    train()