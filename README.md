# Fake Profile Detector

Full-stack fake profile detection dashboard powered by FastAPI and scikit-learn.

## Team
- **Muskan Jabbar** — Frontend & Dashboard UI
- **Malik Owais Raza** — FastAPI Backend & /analyze-csv Validation
- **Musfera Atif** — Dataset Expansion & ML Model Retraining

## Endpoints
- POST /analyze — Single profile prediction
- POST /analyze-csv — Batch CSV screening

## Run Locally
1. .\.venv\Scripts\uvicorn.exe backend.app.main:app --reload
2. Start-Process .\frontend\index.html
