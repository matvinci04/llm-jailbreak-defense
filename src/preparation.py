"""Shared A+B near-duplicate grouping and split creation."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from src.config import SEED


THRESHOLDS = (0.85, 0.90, 0.95)


def load_project_split(root: str | Path = ".") -> pd.DataFrame:
    """Load and validate the frozen A+B data, groups and split assignments."""
    root = Path(root)
    ab = pd.read_parquet(root / "data/processed/a_b_unified.parquet")
    split_ids = pd.read_csv(root / "shared/a_b_split_ids.csv")
    groups = pd.read_csv(root / "shared/a_b_groups_090.csv")

    required_columns = (
        ("A+B data", ab, {"orig_id", "text", "label", "source"}),
        ("Split manifest", split_ids, {"orig_id", "group_id", "split"}),
        ("0.90 group manifest", groups, {"orig_id", "group_id"}),
    )
    for name, frame, required in required_columns:
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{name}: missing values in required columns")
        if not frame["orig_id"].is_unique:
            raise ValueError(f"{name}: orig_id must be unique")

    if {"group_id", "split"}.intersection(ab.columns):
        raise ValueError("A+B data must not contain pre-existing group/split assignments")
    if not ab["text"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("A+B text must contain strings")
    if ab["text"].str.strip().eq("").any():
        raise ValueError("A+B data contains empty prompt text")
    if set(ab["label"]) != {"benign", "jailbreak"}:
        raise ValueError("A+B labels must be benign and jailbreak")
    if set(ab["source"]) != {"A", "B"}:
        raise ValueError("A+B sources must be A and B")

    data_ids = set(ab["orig_id"])
    if data_ids != set(split_ids["orig_id"]):
        raise ValueError("A+B data and split manifest must cover exactly the same IDs")
    if data_ids != set(groups["orig_id"]):
        raise ValueError("A+B data and 0.90 group manifest must cover exactly the same IDs")

    expected_counts = {"train": 3783, "validation": 1261, "test": 1262}
    if split_ids["split"].value_counts().to_dict() != expected_counts:
        raise ValueError(f"Split sizes do not match the frozen protocol: {expected_counts}")
    if not split_ids.groupby("group_id")["split"].nunique().eq(1).all():
        raise ValueError("A near-duplicate group appears in more than one split")

    group_check = split_ids[["orig_id", "group_id"]].merge(
        groups[["orig_id", "group_id"]],
        on="orig_id",
        validate="one_to_one",
        suffixes=("_split", "_090"),
    )
    if not group_check["group_id_split"].eq(group_check["group_id_090"]).all():
        raise ValueError("Split groups disagree with the approved 0.90 group manifest")

    ab_project = ab.merge(
        split_ids[["orig_id", "group_id", "split"]],
        on="orig_id",
        validate="one_to_one",
        sort=False,
    )
    if not ab_project.groupby("group_id")["label"].nunique().eq(1).all():
        raise ValueError("A near-duplicate group contains conflicting labels")
    return ab_project


def make_unified(a_df: pd.DataFrame, b_train: pd.DataFrame, b_test: pd.DataFrame) -> pd.DataFrame:
    """Standardize A and B into text, label, source and stable row IDs."""
    chunks = []
    for source, split, frame, text_col, label_col in (
        ("A", "test", a_df, "text", "label"),
        ("B", "train", b_train, "prompt", "type"),
        ("B", "test", b_test, "prompt", "type"),
    ):
        piece = pd.DataFrame({
            "text": frame[text_col].astype("string").to_numpy(),
            "label": frame[label_col].astype("string").str.lower().str.strip().to_numpy(),
            "source": source,
            "orig_id": [f"{source}-{split}-{j:06d}" for j in range(len(frame))],
        })
        chunks.append(piece)
    combined = pd.concat(chunks, ignore_index=True)
    if combined["text"].isna().any() or combined["text"].str.strip().eq("").any():
        raise ValueError("A/B contains empty text; review before splitting")
    if set(combined["label"].dropna().unique()) != {"benign", "jailbreak"}:
        raise ValueError(f"Unexpected labels: {combined['label'].value_counts().to_dict()}")
    if combined["orig_id"].duplicated().any():
        raise ValueError("orig_id must be unique")
    return combined[["text", "label", "source", "orig_id"]]


def near_duplicate_groups(df: pd.DataFrame, batch_size: int = 64):
    """Connect every A+B pair above each cosine threshold using sparse graphs."""
    # Use all texts only to detect leakage groups, never to train a predictive feature pipeline.
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, dtype=np.float32)
    x = vec.fit_transform(df["text"].astype(str))
    n = x.shape[0]
    min_threshold = min(THRESHOLDS)
    row_ids, col_ids, values = [], [], []

    # Dense similarity only for a small rectangular batch, NEVER an N x N dense matrix.
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        similarities = (x[start:end] @ x.T).toarray()
        for within_batch, global_i in enumerate(range(start, end)):
            right_half = similarities[within_batch, global_i + 1 :]
            matching = np.flatnonzero(right_half >= min_threshold)
            if matching.size:
                row_ids.extend([global_i] * len(matching))
                col_ids.extend((matching + global_i + 1).tolist())
                values.extend(right_half[matching].tolist())

    edge_rows = np.asarray(row_ids, dtype=np.int32)
    edge_cols = np.asarray(col_ids, dtype=np.int32)
    edge_values = np.asarray(values, dtype=np.float32)
    groups = {}
    summaries = []

    for threshold in THRESHOLDS:
        use = edge_values >= threshold
        graph = coo_matrix(
            (np.ones(int(use.sum()), dtype=np.uint8), (edge_rows[use], edge_cols[use])),
            shape=(n, n),
        ).tocsr()
        count, components = connected_components(graph, directed=False)
        col = f"group_{int(round(threshold * 100)):03d}"
        groups[col] = np.array([f"g{int(round(threshold * 100)):03d}-{i:06d}" for i in components])
        tmp = pd.DataFrame({"group": groups[col], "source": df["source"]})
        sizes = tmp.groupby("group").size()
        sources = tmp.groupby("group")["source"].nunique()
        summaries.append({
            "threshold": threshold,
            "groups": int(count),
            "non_singleton_groups": int((sizes > 1).sum()),
            "largest_group": int(sizes.max()),
            "cross_source_groups": int((sources > 1).sum()),
            "pairs_over_threshold": int(use.sum()),
        })

    return pd.DataFrame({"orig_id": df["orig_id"], **groups}), pd.DataFrame(summaries)


def make_group_splits(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Assign one group fold to test, one to validation, three to train.

    Folds are stratified on the label. Stratifying on source x label was tested
    (20 seeds) and gave no systematic improvement, because keeping near-duplicate
    groups intact dominates the balance. Source balance is checked instead in
    00_data_prep (B is ~20-23% of every split).

    The fold assignment depends on the scikit-learn version: the committed
    shared/a_b_split_ids.csv is the source of truth and must not be regenerated
    with a different version (see requirements.txt).
    """
    folds = np.full(len(df), -1, dtype=int)
    y = df["label"].map({"benign": 0, "jailbreak": 1}).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, heldout) in enumerate(splitter.split(df["text"], y, groups=groups)):
        folds[heldout] = fold
    if (folds < 0).any():
        raise AssertionError("Not all examples received a fold")
    splits = np.where(folds == 0, "test", np.where(folds == 1, "validation", "train"))
    result = pd.DataFrame({"orig_id": df["orig_id"], "group_id": groups, "split": splits})
    if result.groupby("group_id")["split"].nunique().max() != 1:
        raise AssertionError("Near-duplicate groups crossed split boundaries")
    return result
