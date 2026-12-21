"""Benchmark loading, with an on-disk cache so nothing is downloaded twice."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.datasets import (load_breast_cancer, fetch_california_housing,
                              fetch_covtype, fetch_openml)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

__all__ = ["LOADERS", "load_all", "split", "MAX_TRAIN_ROWS"]

MAX_TRAIN_ROWS = 30_000
MAX_VAL_ROWS = 10_000
MAX_TEST_ROWS = 20_000
VAL_FRACTION = 0.2   # of the non-test part, used only to choose models


def _openml_numeric(name: str = None, version: int = 1, data_id: int = None):
    d = (fetch_openml(data_id=data_id, as_frame=True) if data_id
         else fetch_openml(name, version=version, as_frame=True))
    X = d.data.copy()
    cat = X.select_dtypes(include=["category", "object"]).columns
    if len(cat):
        X[cat] = OrdinalEncoder().fit_transform(X[cat].astype(str))
    return X.fillna(-1).to_numpy(float), np.asarray(pd.Categorical(d.target).codes)


LOADERS = {
    "breast_cancer":      ("clf", lambda: load_breast_cancer(return_X_y=True)),
    "california_housing": ("reg", lambda: (lambda d: (d.data, d.target))(fetch_california_housing())),
    "covertype_binary":   ("clf", lambda: (lambda d: (d.data, (d.target == 2).astype(int)))(fetch_covtype())),
    "mushroom":           ("clf", lambda: _openml_numeric("mushroom")),
    "kr-vs-kp":           ("clf", lambda: _openml_numeric("kr-vs-kp")),
    # the three benchmarks of Herrmann et al. not used in the conference version
    "kin8nm":             ("reg", lambda: (lambda d: (d.data, d.target.astype(float)))(
                                fetch_openml(data_id=189, as_frame=False))),
    "wine_quality":       ("mc",  lambda: (lambda d: (d.data.to_numpy(float),
                                np.asarray(pd.Categorical(d.target.astype(int)).codes)))(
                                fetch_openml(data_id=287, as_frame=True))),
    "covertype_multiclass": ("mc", lambda: (lambda d: (d.data, d.target.astype(int) - 1))(fetch_covtype())),
}


def load_all(cache_dir: str = "cache", verbose: bool = True):
    """Load every benchmark, caching each as an .npz after the first fetch."""
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for name, (task, fn) in LOADERS.items():
        path = os.path.join(cache_dir, f"{name}.npz")
        try:
            if os.path.exists(path):
                z = np.load(path, allow_pickle=True)
                X, y = z["X"], z["y"]
                src = "cache"
            else:
                X, y = fn()
                X, y = np.asarray(X, float), np.asarray(y)
                np.savez_compressed(path, X=X, y=y)
                src = "downloaded"
            out[name] = (task, X, y)
            if verbose:
                print(f"  {name:20s} {X.shape}  {task}  ({src})")
        except Exception as exc:
            print(f"  {name:20s} skipped ({type(exc).__name__}: {exc})")
    return out


def split(task, X, y, seed: int):
    """Train, validation and test parts; stratified for classification.

    The validation part is used only to choose which model reaches a quality
    level. Every reported quality number comes from the test part. Each part is
    capped so the grid stays tractable.
    """
    strat = y if task in ("clf", "mc") else None
    Xrest, Xte, yrest, yte = train_test_split(X, y, test_size=0.2,
                                              random_state=seed, stratify=strat)
    strat = yrest if task in ("clf", "mc") else None
    Xtr, Xva, ytr, yva = train_test_split(Xrest, yrest, test_size=VAL_FRACTION,
                                          random_state=seed, stratify=strat)
    rng = np.random.RandomState(seed)
    def cap(A, b, m):
        if len(A) > m:
            i = rng.choice(len(A), m, replace=False)
            return A[i], b[i]
        return A, b
    Xtr, ytr = cap(Xtr, ytr, MAX_TRAIN_ROWS)
    Xva, yva = cap(Xva, yva, MAX_VAL_ROWS)
    Xte, yte = cap(Xte, yte, MAX_TEST_ROWS)
    f = lambda A: np.asarray(A, float)
    return f(Xtr), f(Xva), f(Xte), ytr, yva, yte
