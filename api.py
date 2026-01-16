from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import io

MODEL_PATH = "models/rf_pipeline.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Loan Default Prediction API")

class Applicant(BaseModel):
    no_of_dependents: int
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: float
    cibil_score: float
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float

@app.post("/predict")
def predict(payload: Applicant):
    df = pd.DataFrame([payload.dict()])

    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1])

    return {"prediction": pred, "probability_of_default": proba}

@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))

    preds = model.predict(df)
    probs = model.predict_proba(df)[:, 1]

    df["prediction"] = preds
    df["probability_default"] = probs

    return df.to_dict(orient="records")
