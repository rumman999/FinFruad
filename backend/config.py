import json
import os
import pickle

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
COMMON_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "common")


def load_latest_model():
    metadata_path = os.path.join(MODELS_DIR, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"No model metadata found at {metadata_path}. "
            "Run training/train.py first."
        )

    with open(metadata_path) as f:
        metadata = json.load(f)

    model_path = os.path.join(MODELS_DIR, metadata["model"])
    scaler_path = os.path.join(MODELS_DIR, metadata["scaler"])

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file {model_path} not found. "
            "Run training/train.py first."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    feature_names = metadata["feature_names"]
    risk_thresholds = metadata["risk_thresholds"]

    return model, scaler, feature_names, risk_thresholds, metadata
