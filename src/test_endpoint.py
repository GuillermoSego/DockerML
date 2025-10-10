import requests


def main():
    azure_endpoint = (
        "https://ml-serving-test.delightfulcliff-125b1539.eastus2.azurecontainerapps.io"
    )

    # Health check
    response = requests.get(f"{azure_endpoint}/healthz")
    print("Health check:", response.status_code, response.text)

    vectors = [0.1, 0.1, 0.1, 0.3, 0.4]
    payload = {"vectors": vectors, "model_type": "logistic_regression"}

    prediction = requests.post(f"{azure_endpoint}/predict", json=payload)
    print("Prediction status:", prediction.status_code)
    print("Prediction response:", prediction.text)


if __name__ == "__main__":
    main()
