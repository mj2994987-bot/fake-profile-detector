from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/raw/profiles.csv")
ARTIFACT_PATH = Path("ml/artifacts/model.joblib")

def main():
    df = pd.read_csv(DATA_PATH)
    df["bio"] = df["bio"].fillna("")
    df["follower_following_ratio"] = df["followers"] / (df["following"] + 1)
    df["posts_per_day"] = df["posts"] / (df["account_age_days"] + 1)

    features = [
        "bio",
        "followers",
        "following",
        "posts",
        "account_age_days",
        "has_profile_pic",
        "has_external_url",
        "follower_following_ratio",
        "posts_per_day",
    ]
    X = df[features]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("bio_tfidf", TfidfVectorizer(max_features=100), "bio"),
            (
                "num",
                StandardScaler(),
                [
                    "followers",
                    "following",
                    "posts",
                    "account_age_days",
                    "has_profile_pic",
                    "has_external_url",
                    "follower_following_ratio",
                    "posts_per_day",
                ],
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    print(classification_report(y_test, preds, zero_division=0))

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_PATH)
    print(f"Saved model to {ARTIFACT_PATH}")

if __name__ == "__main__":
    main()
