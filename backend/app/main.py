import csv
import io
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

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
    followers: int = Field(..., ge=0)
    following: int = Field(..., ge=0)
    posts: int = Field(..., ge=0)
    account_age_days: int = Field(..., ge=0)
    has_profile_pic: int = Field(..., ge=0, le=1)
    has_external_url: int = Field(..., ge=0, le=1)


@app.get("/")
def root():
    return {"status": "ok", "service": "Fake Profile Detector"}


@app.post("/analyze")
def analyze(profile: ProfileRequest):
    return predict_profile(profile.model_dump())


@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    content = (await file.read()).decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file is empty or missing headers.")

    results = []
    for idx, row in enumerate(reader, start=1):
        try:
            payload = ProfileRequest(
                bio=row.get("bio", "") or "",
                followers=int(row["followers"]),
                following=int(row["following"]),
                posts=int(row["posts"]),
                account_age_days=int(row["account_age_days"]),
                has_profile_pic=int(row["has_profile_pic"]),
                has_external_url=int(row["has_external_url"]),
            )
            pred = predict_profile(payload.model_dump())
            results.append({"row": idx, **pred})
        except Exception as exc:
            results.append({"row": idx, "error": str(exc)})

    return {"total_rows": len(results), "results": results}
