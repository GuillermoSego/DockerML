from joblib import load


def load_model(MODEL_PATH: str):
    try:
        model = load(MODEL_PATH)
    except Exception as e:
        model = None
        print(f"[WARN] No se pudo cargar el modelo en {MODEL_PATH}: {e}")

    return model
