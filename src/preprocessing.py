"""
Preprocessing pipeline builder.

- Detects numeric vs categorical columns.
- For categoricals: OneHotEncoder(handle_unknown='ignore')
- For numeric: passthrough (GBM doesn't require scaling)
- Returns a fitted ColumnTransformer or Pipeline compatible object with .fit_transform and .transform.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def build_preprocessor(X: pd.DataFrame):
    # Identify column types conservatively
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    transformers = []
    if len(categorical_cols) > 0:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), categorical_cols))
    if len(numeric_cols) > 0:
        transformers.append(("num", "passthrough", numeric_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    # Wrap in pipeline to keep API consistent
    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline
