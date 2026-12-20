"""Dataset quality checks shared across A, B, C and D."""

import pandas as pd


def audit_dataset(df: pd.DataFrame, text_col: str, label_col: str, source: str) -> pd.Series:
    """Return a compact source-aware audit without displaying prompt text."""
    for col in (text_col, label_col):
        if col not in df.columns:
            raise KeyError(f"{source}: missing required column {col!r}")

    text = df[text_col].astype("string")
    labels = df[label_col].astype("string")
    empty = text.fillna("").str.strip().eq("")
    valid = pd.DataFrame({"text": text, "label": labels}).dropna(subset=["text", "label"])
    conflicting = (valid.groupby("text")["label"].nunique() > 1).sum()

    return pd.Series(
        {
            "source": source,
            "rows": len(df),
            "missing_text": int(text.isna().sum()),
            "missing_label": int(labels.isna().sum()),
            "empty_or_whitespace_text": int(empty.sum()),
            "exact_duplicate_texts": int(text.duplicated().sum()),
            "conflicting_label_text_groups": int(conflicting),
            "class_counts": labels.value_counts(dropna=False).to_dict(),
        }
    )
