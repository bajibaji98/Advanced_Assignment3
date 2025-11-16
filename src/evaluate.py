"""
Evaluation utilities: compute metrics, plot ROC and confusion matrix, save outputs.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay)
import json

def evaluate_model(model, X_test, y_test, outdir="./figures", prefix="test"):
    os.makedirs(outdir, exist_ok=True)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    try:
        fig, ax = plt.subplots()
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(f"{prefix.capitalize()} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["Class 0","Class 1"])
        ax.set_yticklabels(["Class 0","Class 1"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center")
        fig.savefig(os.path.join(outdir, f"{prefix}_confusion_matrix.png"))
        plt.close(fig)
    except Exception as e:
        print("Failed to plot confusion matrix:", e)

    # ROC plot
    if y_prob is not None:
        f = os.path.join(outdir, f"{prefix}_roc.png")
        RocCurveDisplay.from_predictions(y_test, y_prob)
        plt.title(f"{prefix.capitalize()} ROC Curve")
        plt.savefig(f)
        plt.close()

    # Feature importances if available
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_.tolist()
        with open(os.path.join(outdir, f"{prefix}_feature_importances.json"), "w") as fh:
            json.dump(importances, fh)

    # save metrics
    with open(os.path.join(outdir, f"{prefix}_metrics.json"), "w") as fh:
        json.dump(metrics, fh)

    return metrics
