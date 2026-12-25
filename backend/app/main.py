from pathlib import Path
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parents[2]))
from ml.predict import predict_profile

app = FastAPI(title="Fake Profile Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ProfileRequest(BaseModel):
    bio: str = ""
    followers: int
    following: int
    posts: int
    account_age_days: int
    has_profile_pic: int
    has_external_url: int

@app.get("/")
def root():
    return {"status": "ok", "service": "Fake Profile Detector"}

@app.post("/analyze")
def analyze(profile: ProfileRequest):
    return predict_profile(profile.model_dump())
