"""
Train GradientBoostingClassifier with justified hyperparameters.

Justifications (inline):
 - n_estimators: 100 (reasonable default; can increase if underfitting)
 - learning_rate: 0.1 (common default; lower for more conservative boosting)
 - max_depth: 3 (shallow trees to control overfitting)
 - subsample: 0.8 (stochastic GBM to improve generalization)
 - random_state: reproducibility
 - n_iter_no_change: 10 & validation_fraction=0.1 for early stopping
"""
from sklearn.ensemble import GradientBoostingClassifier
import joblib
import numpy as np

def train_gbm(X_train, y_train, random_state=42):
    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=random_state,
        validation_fraction=0.1,
        n_iter_no_change=10,
        tol=1e-4,
    )
    model.fit(X_train, y_train)
    info = {
        "n_estimators_used": int(getattr(model, "n_estimators_", model.n_estimators)),
        "params": model.get_params()
    }
    return model, info
