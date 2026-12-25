from pathlib import Path
import joblib
import pandas as pd

ARTIFACT_PATH = Path("ml/artifacts/model.joblib")

def predict_profile(profile: dict) -> dict:
    model = joblib.load(ARTIFACT_PATH)
    df = pd.DataFrame([profile])
    df["bio"] = df["bio"].fillna("")
    df["follower_following_ratio"] = df["followers"] / (df["following"] + 1)
    df["posts_per_day"] = df["posts"] / (df["account_age_days"] + 1)

    proba = float(model.predict_proba(df)[0][1])
    label = "fake" if proba >= 0.5 else "real"
    return {"label": label, "fake_probability": round(proba, 4)}

if __name__ == "__main__":
    sample = {
        "bio": "DM for quick crypto signals http://bit.ly/z",
        "followers": 8,
        "following": 3100,
        "posts": 1,
        "account_age_days": 5,
        "has_profile_pic": 0,
        "has_external_url": 1,
    }
    print(predict_profile(sample))
