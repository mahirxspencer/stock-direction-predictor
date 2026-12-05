from typing import NotRequired, TypedDict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config, storage

LABELS = [0, 1]


class ModelMetrics(TypedDict):
    """Metrics written for one model; ``roc_auc`` is absent/None when undefined."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: NotRequired[float | None]
    classification_report: str


def compute_metrics(model, X_test, y_test) -> tuple[ModelMetrics, np.ndarray]:
    """Score ``model`` without touching disk; returns its metrics and predictions.

    A test split that contains a single class cannot produce a ROC AUC; the
    metric is stored as ``None`` so the JSON stays spec-compliant.
    """
    y_pred = model.predict(X_test)
    metrics: ModelMetrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "classification_report": classification_report(
            y_test, y_pred, labels=LABELS, zero_division=0
        ),
    }

    if hasattr(model, "predict_proba"):
        if len(np.unique(y_test)) > 1:
            y_proba = model.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        else:
            metrics["roc_auc"] = None

    return metrics, y_pred


def save_evaluation(
    metrics: ModelMetrics, y_pred, y_test, model_name: str, ticker: str
) -> None:
    """Persist one model's metrics JSON and confusion matrix."""
    storage.atomic_write_json(config.metrics_path(ticker, model_name), metrics)
    save_confusion_matrix(y_test, y_pred, model_name, ticker)


def save_confusion_matrix(y_test, y_pred, model_name: str, ticker: str) -> None:
    # ``labels`` keeps the matrix 2x2 even when the split only contains one class,
    # so the Down/Up axes are never mislabelled.
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["Down", "Up"])
    ax.set_yticks([0, 1], labels=["Down", "Up"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    output_path = config.figure_dir(ticker) / f"{model_name}_confusion_matrix.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance(
    model, feature_columns: list[str], model_name: str, ticker: str
) -> None:
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[-15:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(feature_columns)[sorted_idx], importances[sorted_idx])
    ax.set_title(f"{model_name} Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    output_path = config.figure_dir(ticker) / f"{model_name}_feature_importance.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_strategy_chart(test_df, predictions, model_name: str, ticker: str) -> None:
    """
    Simple educational chart:
    - Buy-and-hold cumulative returns
    - Strategy returns where model is long only when it predicts up
    """
    if not {"date", "close"}.issubset(test_df.columns):
        raise ValueError(
            "Strategy chart needs 'date' and 'close' columns; "
            f"got {sorted(test_df.columns)}"
        )

    df = test_df.copy()
    df["prediction"] = predictions
    df["next_return"] = df["close"].pct_change().shift(-1)
    df["strategy_return"] = df["prediction"] * df["next_return"]

    df["buy_hold_cumulative"] = (1 + df["next_return"].fillna(0)).cumprod()
    df["strategy_cumulative"] = (1 + df["strategy_return"].fillna(0)).cumprod()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["date"], df["buy_hold_cumulative"], label="Buy and Hold")
    ax.plot(df["date"], df["strategy_cumulative"], label="Model Strategy")
    ax.set_title(f"{model_name} Strategy Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Growth")
    ax.legend()
    fig.tight_layout()
    output_path = config.figure_dir(ticker) / f"{model_name}_strategy_comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
