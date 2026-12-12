"""Churn model pipeline for ECON PS5:
This includes the three required functions (build_pipeline, evaluate and targeting_value) and also a leakage check.
All preprocessing steps are kept inside the pipeline so each CV fold only uses its own training data"""
from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _preprocessor(numeric: Sequence[str], categorical: Sequence[str]) -> ColumnTransformer:
    """Fill in missing values, put the numbers on the same scale, and convert categories into numbers. The numeric block comes first in the output"""
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_steps = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric_steps, list(numeric)), ("cat", categorical_steps, list(categorical))])


def build_pipeline(numeric: Sequence[str], categorical: Sequence[str], C: float = 0.01,
                   estimator=None) -> Pipeline:
    """Return the pipeline so that preprocessing is fitted separately within each CV fold. Smaller C values mean a stronger penalty"""
    if estimator is None:
        estimator = LogisticRegression(C=C, max_iter=1000)
    return Pipeline([("pre", _preprocessor(numeric, categorical)), ("model", estimator)])


class _FrozenPreprocessor(BaseEstimator, TransformerMixin):
    """A preprocessor fitted on All the data in advance, whose fit() does nothing. This is the leak the assertion below exists to catch"""

    def __init__(self, fitted=None):
        self.fitted = fitted

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.fitted.transform(X)


def assert_no_leakage(pipeline: Pipeline, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame,
                      n_numeric: int) -> None:
    """Check that the preprocessing only uses the training data. When fitted correctly the average of each training column should be roughly 0"""
    fitted = copy.deepcopy(pipeline).fit(X_train, y_train)
    pre = fitted.named_steps["pre"]
    train_means = np.asarray(pre.transform(X_train))[:, :n_numeric].mean(axis=0)
    test_means = np.asarray(pre.transform(X_test))[:, :n_numeric].mean(axis=0)
    assert np.allclose(train_means, 0.0, atol=1e-8), (
        "preprocessing leaks: the scaler was fitted on rows outside the training set "
        f"(largest training-column mean {np.abs(train_means).max():.2e})")
    assert np.abs(test_means).max() > 1e-8, "held-out rows average exactly 0: they were used to fit the scaler"


def _calibration_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted and observed churn within equal-sized probability bins."""
    bins = pd.qcut(p, n_bins, duplicates="drop")
    table = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin", observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return table


def evaluate(model, X: pd.DataFrame, y) -> dict[str, float]:
    """"Calculate the model's scores, including how well its predictions match actual churn rates. Returns prevalence, PR-AUC, ROC-AUC, Brier score, log loss, and the top-decile results.
    It also includes expected calibration error (how close predicted and actual churn rates are across 10 groups), plus the calibration intercept and slope. A perfectly calibrated model
    has an intercept of 0 and a slope of 1"""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    assert len(p) == len(y), "X and y must have the same number of rows"
    k = max(1, int(round(0.10 * len(y))))
    top = np.argsort(-p)[:k]
    table = _calibration_table(p, y)
    expected_calibration_error = float((table["n"] / table["n"].sum() * (table["predicted"] - table["observed"]).abs()).sum())
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    recal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    return {
        "prevalence": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "top_decile_rate": float(y[top].mean()),
        "top_decile_lift": float(y[top].mean() / y.mean()),
        "top_decile_recall": float(y[top].sum() / y.sum()),
        "ece": expected_calibration_error,
        "calibration_intercept": float(recal.intercept_[0]),
        "calibration_slope": float(recal.coef_[0, 0]),
    }


def targeting_value(model, X: pd.DataFrame, y, cost: float, depth: float, save_rate: float,
                    value_column: str = "monthly_spend", months: int = 12) -> float:
    """Estimate the revenue from giving discounts to the customers most likely to churn.

    Customers are ranked by their predicted chance of churning and the top `depth` share receive a discount. The `save_rate` is the share of those customers who would otherwise
    churn but are expected to stay. For each customer, the expected retained revenue is their predicted churn probability multiplied by the save rate and their annual value. The discount
    cost is then subtracted from the total"""

    assert 0 < depth <= 1, "depth is a share between 0 and 1"
    p = model.predict_proba(X)[:, 1]
    assert len(p) == len(y), "X and y must have the same number of rows"
    value = months * X[value_column].fillna(X[value_column].median()).to_numpy()
    k = max(1, int(round(depth * len(p))))
    top = np.argsort(-p)[:k]
    return float((p[top] * save_rate * value[top]).sum() - cost * k)


def make_demo_data(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """A small self-contained churn data set, so the module can demonstrate itself."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.gamma(3, 8, n).round(0),
        "logins_30d": rng.poisson(12, n).astype(float),
        "monthly_spend": rng.normal(50, 15, n).clip(5).round(2),
        "support_tickets": rng.poisson(1, n),
        "plan": rng.choice(["basic", "standard", "premium"], n),
    })
    logit = -1.0 + 0.4 * df.support_tickets - 0.04 * df.logins_30d - 0.01 * df.tenure_months
    df["churned"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df.loc[rng.uniform(size=n) < 0.05, "logins_30d"] = np.nan
    df.loc[rng.uniform(size=n) < 0.03, "plan"] = None
    return df


if __name__ == "__main__":
    NUMERIC = ["tenure_months", "logins_30d", "monthly_spend", "support_tickets"]
    CATEGORICAL = ["plan"]
    data = make_demo_data()
    X, y = data[NUMERIC + CATEGORICAL], data["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

    pipe = build_pipeline(NUMERIC, CATEGORICAL)
    assert_no_leakage(pipe, X_train, y_train, X_test, n_numeric=len(NUMERIC))
    print("leakage check passed for the pipeline")

    
    leaky_pre = _preprocessor(NUMERIC, CATEGORICAL).fit(pd.concat([X_train, X_test]))
    leaky = Pipeline([("pre", _FrozenPreprocessor(leaky_pre)), ("model", LogisticRegression(max_iter=1000))])
    try:
        assert_no_leakage(leaky, X_train, y_train, X_test, n_numeric=len(NUMERIC))
    except AssertionError as error:
        print("leakage check failed on the leaky version, as it should:", str(error)[:70], "...")
    else:
        raise SystemExit("the leakage assertion didn't catch the leaky pipeline")

    pipe.fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    print({name: round(value, 3) for name, value in metrics.items()})
    for depth in (0.1, 0.2, 0.5):
        print(f"depth {depth:.0%}: expected retained revenue {targeting_value(pipe, X_test, y_test, 15, depth, 0.3):,.0f}")
