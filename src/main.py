from typing import cast
import numpy as np
from sklearn.linear_model import LogisticRegression

from model_definition.logistic_regression import train_sigModel, infer_sigModel
from app.utilits import load_model


def train_test_main():
    # Entrenamiento del modelo
    # Generación de un dataset sintético
    rng = np.random.default_rng(42)
    n_samples, n_features = 200, 5
    x_train = rng.normal(size=(n_samples, n_features))
    # Genera etiquetas
    w_true = rng.normal(size=(n_features,))
    logits = x_train @ w_true + 0.2 * rng.normal(size=n_samples)
    y_train = (logits > 0).astype(int)

    # Model path
    MODEL_PATH = "models/regression1.joblib"

    # Entrenar
    info = train_sigModel(x=x_train, y=y_train, MODEL_PATH=MODEL_PATH)
    print(info)

    # Carga modelo
    model = load_model(MODEL_PATH=MODEL_PATH)
    model = cast(LogisticRegression, model)

    # Inferencia con un vector
    x1 = rng.normal(size=n_features)
    x2 = [0.1, 0.1, 0.2, 0.2, 0.2]
    print(f"Vector: {x2}. Tipo: {type(x2)}")
    print("Inferencia (vector):", infer_sigModel(x1, clf=model))


if __name__ == "__main__":

    train_test_main()
