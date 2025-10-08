import numpy as np

from model_definition.logistic_regression import train_sigModel, infer_sigModel


def main():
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

    # Inferencia con un vector
    x1 = rng.normal(size=n_features)
    print(f"Vector: {x1}")
    print("Inferencia (vector):", infer_sigModel(x1, MODEL_PATH=MODEL_PATH))


if __name__ == "__main__":

    main()
