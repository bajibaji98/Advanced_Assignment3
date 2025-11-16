#!/usr/bin/env python3
"""
Entry point: runs EDA, preprocessing, GBM training, evaluation, and saves figures.
Usage:
    python src/main.py --dataset=breast_cancer --outdir=./figures --random_state=42
    python src/main.py --dataset=path/to/data.csv --target=target_col --outdir=./figures
"""
import argparse
import os
import json

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from preprocessing import build_preprocessor
from model_gbm import train_gbm
from evaluate import evaluate_model
from utils import save_json

from sklearn.model_selection import train_test_split

def load_dataset(dataset_arg, target=None):
    if dataset_arg == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        X = data.frame.drop(columns=[data.target_names[0]]) if False else data.data
        X = data.data
        y = data.target
        feature_names = list(X.columns)
        return X, y, feature_names, "breast_cancer (sklearn)"
    else:
        # assume path to CSV
        df = pd.read_csv(dataset_arg)
        if target is None:
            raise ValueError("For external CSV dataset, --target must specify the target column name.")
        y = df[target]
        X = df.drop(columns=[target])
        return X, y, list(X.columns), f"CSV: {dataset_arg}"

def main(args):
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    X, y, feature_names, dataset_info = load_dataset(args.dataset, target=args.target)
    print(f"Loaded dataset: {dataset_info}; X.shape={X.shape}; y.shape={y.shape}")

    # Basic EDA (concise)
    print("Class balance:")
    print(y.value_counts(normalize=True))
    # Save EDA summary
    eda = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "class_balance": y.value_counts().to_dict()
    }
    save_json(eda, os.path.join(outdir, "eda_summary.json"))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.random_state
    )
    print(f"Train/test split: {X_train.shape} / {X_test.shape}")

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Fit the preprocessor on training data and transform
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Train model
    model, model_info = train_gbm(X_train_proc, y_train, random_state=args.random_state)
    print("Model training complete. Info:", model_info)
    save_json(model_info, os.path.join(outdir, "model_info.json"))

    # Evaluate
    metrics = evaluate_model(model, X_test_proc, y_test, outdir=outdir, prefix="test")
    print("Test metrics:", metrics)

    # Optional: CV on training set
    from sklearn.model_selection import cross_validate, StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    cv_res = cross_validate(model, X_train_proc, y_train,
                            cv=cv,
                            scoring=['accuracy','precision','recall','f1','roc_auc'],
                            n_jobs=-1, return_train_score=False)
    # aggregate
    cv_summary = {k: float(np.mean(v)) for k, v in cv_res.items() if isinstance(v, (list, np.ndarray))}
    save_json(cv_summary, os.path.join(outdir, "cv_summary.json"))
    print("CV summary:", cv_summary)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="breast_cancer",
                        help="Either 'breast_cancer' or path to CSV file")
    parser.add_argument("--target", type=str, default=None,
                        help="Target column name if using external CSV")
    parser.add_argument("--outdir", type=str, default="./figures", help="Output directory for plots and JSON")
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()
    main(args)
