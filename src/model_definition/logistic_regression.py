import os
from typing import Any, Dict, List, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_sigModel(
    x: Union[List[List[float]], np.ndarray],
    y: Union[List[int], np.ndarray],
    MODEL_PATH: str,
) -> Dict[str, Any]:
    """
    Entrena un modelo logístico y lo guarda en disco.
    x: shape (n_samples, n_features)
    y: shape (n_samples,)
    """
    print("Training model...")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)

    if x.ndim != 2:
        raise ValueError("x debe ser 2D: (n_samples, n_features)")
    if len(x) != len(y):
        raise ValueError("x e y deben tener el mismo número de muestras")

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x, y)

    y_hat = clf.predict(x)
    acc = accuracy_score(y, y_hat)

    # Guardar modelo
    joblib.dump(clf, MODEL_PATH, compress=3)
    print(f"Modelo guardado en {MODEL_PATH}. Train Acc: {acc:.4f}")

    return {"ok": True, "train_acc": float(acc), "model_path": MODEL_PATH}


def infer_sigModel(
    x: Union[List[float], List[List[float]], np.ndarray],
    MODEL_PATH: str,
) -> Dict[str, Any]:
    """
    Carga el modelo guardado y devuelve probas/preds.
    Acepta:
      - Un solo vector: [f1, f2, ...]
      - Un batch: [[f1, f2, ...], [...], ...]
    """
    if not os.path.exists(MODEL_PATH):
        return {
            "ok": False,
            "msg": f"No se encontró el modelo en {MODEL_PATH}. Entrena primero.",
        }

    clf: LogisticRegression = joblib.load(MODEL_PATH)

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)  # único vector -> batch de 1
    elif x.ndim != 2:
        raise ValueError("x debe ser 1D (un vector) o 2D (batch)")

    proba = clf.predict_proba(x)
    preds = clf.predict(x)

    if proba.shape[1] == 2:
        prob_out: Union[List[float], List[List[float]]] = proba[:, 1].tolist()
    else:
        prob_out = proba.tolist()

    single_input = len(x) == 1
    result = {
        "ok": True,
        "prob": prob_out[0] if single_input else prob_out,
        "pred": int(preds[0]) if single_input else preds.tolist(),
    }
    return result
