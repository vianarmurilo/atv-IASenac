import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.schemas import PredictionOutput, ShipmentInput

MODEL_PATH = os.path.join("models", "delivery_model.joblib")
STATIC_DIR = os.path.join("app", "static")

app = FastAPI(
    title="API de Predição de Atraso em Entregas",
    description="Aplicação End-to-End de Machine Learning para classificação de risco logístico.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

model = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_delivery(payload: ShipmentInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não encontrado. Execute 'python src/prepare_data.py' e 'python src/train.py'.",
        )

    input_df = pd.DataFrame([payload.model_dump()])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    delay_prob = round(float(probabilities[1]), 4)

    if prediction == 1:
        status_label = "Alto Risco de Atraso"
        recommended_action = (
            "Priorizar triagem na expedição, avaliar troca para modal aéreo/expresso "
            "e enviar notificação proativa ao cliente."
        )
    else:
        status_label = "Entrega no Prazo"
        recommended_action = (
            "Seguir fluxo normal de despacho e rastreamento padrão."
        )

    return PredictionOutput(
        delayed=prediction,
        status_label=status_label,
        delay_probability=delay_prob,
        recommended_action=recommended_action,
    )
