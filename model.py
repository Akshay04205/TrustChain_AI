"""Train and serve a calibrated Random Forest decision model."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from data import load_data

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.pkl"
METRICS_PATH = BASE / "model_metrics.json"
_cache = {}
ACTIONS = ["ROLLBACK", "RESTART", "IGNORE"]
FEATURES = ["cpu", "memory", "error_rate", "latency_ms", "last_deploy_min", "db_code"]
DB_CODES = {"ok": 0, "slow": 1, "missing": 2}
FEATURE_DEFAULTS = {"cpu": 50, "memory": 50, "error_rate": 2.0,
                    "latency_ms": 200, "last_deploy_min": 300, "db_code": 2}


def to_features(incident):
    """Convert an incident to one model row; absent metrics use documented neutral defaults."""
    values = {
        "cpu": incident.get("cpu", FEATURE_DEFAULTS["cpu"]),
        "memory": incident.get("memory", FEATURE_DEFAULTS["memory"]),
        "error_rate": incident.get("error_rate", FEATURE_DEFAULTS["error_rate"]),
        "latency_ms": incident.get("latency_ms", FEATURE_DEFAULTS["latency_ms"]),
        "last_deploy_min": incident.get("last_deploy_min", FEATURE_DEFAULTS["last_deploy_min"]),
        "db_code": DB_CODES.get(incident.get("db_metrics"), 2),
    }
    for key, default in FEATURE_DEFAULTS.items():
        if values[key] is None or values[key] == "":
            values[key] = default
    return pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)


def _atomic_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def train():
    """Train, calibrate on training folds, and evaluate once on a held-out split."""
    df = load_data()
    df["db_code"] = df["db_metrics"].map(DB_CODES)
    X, y = df[FEATURES], df["correct_action"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    base = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    # Calibration is fitted only on training folds; the test set remains untouched.
    classifier = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)
    classes = list(classifier.classes_)
    p, r, f, support = precision_recall_fscore_support(
        y_test, y_pred, labels=ACTIONS, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=ACTIONS)
    one_hot = label_binarize(y_test, classes=classes)
    multiclass_brier = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
    top_conf = probabilities.max(axis=1)
    top_correct = (y_pred == y_test.to_numpy()).astype(float)
    ece = 0.0
    for lower in [i / 10 for i in range(10)]:
        mask = (top_conf >= lower) & (top_conf < lower + 0.1 if lower < 0.9 else top_conf <= 1.0)
        if mask.any():
            ece += float(mask.mean()) * abs(float(top_conf[mask].mean()) - float(top_correct[mask].mean()))

    metrics = {
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "multiclass_brier_score": multiclass_brier,
        "top_label_ece": float(ece),
        "log_loss": float(log_loss(y_test, probabilities, labels=classes)),
        "calibration_method": "sigmoid calibration using 3-fold training-only cross-validation",
        "evaluation_data": "synthetic incidents; not real production performance",
        "per_class": {a: {"precision": float(p[i]), "recall": float(r[i]),
                           "f1": float(f[i]), "support": int(support[i])}
                      for i, a in enumerate(ACTIONS)},
        "confusion": {t: {pr: int(cm[i][j]) for j, pr in enumerate(ACTIONS)}
                      for i, t in enumerate(ACTIONS)},
    }
    joblib.dump(classifier, MODEL_PATH)
    _atomic_json(METRICS_PATH, metrics)
    _cache.clear()
    return metrics


def load_metrics():
    if not METRICS_PATH.exists():
        train()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_model():
    if "m" not in _cache:
        if not MODEL_PATH.exists():
            train()
        try:
            _cache["m"] = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise RuntimeError(
                "Could not load model.pkl. Install the pinned requirements and run `python model.py` to rebuild it."
            ) from exc
    return _cache["m"]


def predict(incident):
    """Return full-precision class probabilities sorted by descending score."""
    classifier = load_model()
    probabilities = classifier.predict_proba(to_features(incident))[0]
    ranked = sorted(zip(classifier.classes_, probabilities), key=lambda item: item[1], reverse=True)
    return {str(action): float(probability) for action, probability in ranked}


if __name__ == "__main__":
    train()  # silent on purpose: metrics are shown in the web page (Model Metrics tab)
