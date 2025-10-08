from typing import List, Union
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression

from src.app.utilits import load_model
from src.model_definition.logistic_regression import infer_sigModel

LOGISTIC_PATH = "models/regression1.joblib"


class PredictIn(BaseModel):
    model_type: str
    vectors: List[float]


class PredictOut(BaseModel):
    ok: bool
    prob: Union[float, List[float]]
    pred: Union[int, List[int]]


app = FastAPI(title="ML API")


@app.get("/healthz")
def healtz():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn):
    if payload.model_type != "logistic_regression":
        raise HTTPException(status_code=400, detail="model_type inválido")

    try:
        model = load_model(LOGISTIC_PATH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"No se pudo cargar el modelo: {e}")

    if not isinstance(model, LogisticRegression):
        raise HTTPException(
            status_code=500, detail="El modelo cargado no es LogisticRegression"
        )

    result = infer_sigModel(x=payload.vectors, clf=model)
    return result
