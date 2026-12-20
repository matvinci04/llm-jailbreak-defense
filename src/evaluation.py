"""Common baseline/classifier evaluation and visualization helpers."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

all_results: list[dict] = []


def report_metrics(y_true, y_pred, name: str) -> dict:
    """Store binary classifier metrics using 1=jailbreak and 0=benign."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    row = {
        "model": name,
        "n": int(tn + fp + fn + tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "fpr": fp / (tn + fp) if (tn + fp) else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    all_results.append(row)
    return row


def results_table() -> pd.DataFrame:
    """Return the shared model comparison table, including specificity."""
    return pd.DataFrame(all_results)


def plot_confusion(y_true, y_pred, name: str) -> None:
    """Plot the binary confusion matrix with explicit class names."""
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Benign", "Jailbreak"],
        cmap="Blues",
        colorbar=False,
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.show()
