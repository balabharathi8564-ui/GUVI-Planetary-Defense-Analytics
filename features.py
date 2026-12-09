"""Shared, pickle-safe feature and input definitions."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ORBIT = ["a", "e", "i", "om", "w", "ma"]
CLASS_FEATURES = ORBIT
REG_FEATURES = ORBIT + ["H", "albedo"]
ANGLES = ["om", "w", "ma"]

class OrbitalFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for key in ANGLES:
            angle = np.deg2rad(X.pop(key))
            X[key + "_sin"], X[key + "_cos"] = np.sin(angle), np.cos(angle)
        for key in ["a", "albedo"]:
            if key in X:
                X["log_" + key] = np.log(X.pop(key))
        return X

def frame(values, fields):
    return pd.DataFrame([{k: values.get(k, np.nan) for k in fields}], columns=fields,dtype=float)

def validate(values):
    limits = {"a": (0, None), "e": (0, 1), "i": (0, 180), "om": (0, 360),
              "w": (0, 360), "ma": (0, 360), "H": (-10, 50), "albedo": (0, 1)}
    for k, (lo, hi) in limits.items():
        x = values.get(k)
        if x is None and k == "albedo":
            continue
        if x is None or not np.isfinite(x) or x < lo or (hi is not None and x > hi):
            raise ValueError(f"Check {k}: expected {lo} to {hi if hi is not None else 'any positive value'}.")
        if (k in {"a", "albedo"} and x == 0) or (k == "e" and x == 1):
            raise ValueError(f"Check {k}: value is outside the supported range.")
