"""
predict.py — Standalone predictor
    Load saved model + scaler and classify any new measurement.
    Usage:  python src/predict.py
"""

import os
import pickle
import numpy as np

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

FEATURE_NAMES = [
    'sepal length (cm)', 'sepal width (cm)',
    'petal length (cm)', 'petal width (cm)'
]
CLASS_NAMES = ['Setosa', 'Versicolor', 'Virginica']


def load_assets():
    """Return (model, scaler) from saved pickle files."""
    model_path  = os.path.join(MODELS_DIR, 'best_model.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model not found. Run  python src/iris_classifier.py  first."
        )
    with open(model_path,  'rb') as f: model  = pickle.load(f)
    with open(scaler_path, 'rb') as f: scaler = pickle.load(f)
    return model, scaler


def predict_single(sepal_length, sepal_width, petal_length, petal_width):
    """
    Predict species for one flower.

    Parameters
    ----------
    sepal_length : float  (cm)
    sepal_width  : float  (cm)
    petal_length : float  (cm)
    petal_width  : float  (cm)

    Returns
    -------
    dict with keys: species, confidence, probabilities
    """
    model, scaler = load_assets()
    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    X_scaled = scaler.transform(X)

    pred  = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]

    return {
        'species'      : CLASS_NAMES[pred],
        'class_index'  : int(pred),
        'confidence'   : float(proba.max()),
        'probabilities': {
            name: float(p) for name, p in zip(CLASS_NAMES, proba)
        }
    }


if __name__ == '__main__':
    # ── Demo predictions ──────────────────────────────────────
    test_cases = [
        (5.1, 3.5, 1.4, 0.2,  "expected: Setosa"),
        (6.0, 2.9, 4.5, 1.5,  "expected: Versicolor"),
        (6.7, 3.0, 5.5, 2.1,  "expected: Virginica"),
    ]

    print("\n" + "═"*55)
    print("  Iris Flower Predictor — Demo")
    print("═"*55)

    for sl, sw, pl, pw, note in test_cases:
        result = predict_single(sl, sw, pl, pw)
        print(f"\n  Input  : SL={sl}  SW={sw}  PL={pl}  PW={pw}")
        print(f"  → {result['species']}  (confidence: {result['confidence']:.1%})  [{note}]")
        print(f"    Probs : " + "  ".join(
            f"{k}: {v:.3f}" for k, v in result['probabilities'].items()
        ))

    print("\n" + "═"*55)
