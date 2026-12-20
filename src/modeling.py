"""Simple lab-aligned model and alert-budget utilities."""

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline


def make_model(estimator, vectorizer=None) -> Pipeline:
    """Build a transparent text Pipeline with named vec and clf steps."""
    vec = TfidfVectorizer(ngram_range=(1, 2)) if vectorizer is None else clone(vectorizer)
    return Pipeline([("vec", vec), ("clf", clone(estimator))])


def select_alert_budget(y_val, scores, max_fpr: float = 0.01) -> dict:
    """Choose a validation threshold with FPR at or below the alert budget.

    Adapted from Lab 7 (select_alert_budget). The lab tries several alert budgets
    and picks the one with the best F1. Here the budget is FIXED in advance
    (default 1% of benign prompts flagged), because a jailbreak filter in front of
    an LLM must keep false alarms on legitimate users low; among the thresholds
    that respect the budget we keep the one with the highest recall.
    """
    fpr, tpr, thresholds = roc_curve(y_val, scores, pos_label=1)
    allowed = np.flatnonzero(fpr <= max_fpr)
    best = allowed[np.argmax(tpr[allowed])]
    return {
        "threshold": float(thresholds[best]),
        "validation_fpr": float(fpr[best]),
        "validation_recall": float(tpr[best]),
        "alert_budget": max_fpr,
    }
