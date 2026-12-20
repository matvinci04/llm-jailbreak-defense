"""Agreement between the C annotators, then the final labels.

Each annotator's sheet is data/annotation/annotator_<k>.csv (k = 1, 2, 3, ...); the item order
may differ between sheets, rows are matched by item_id.

Step 1 (after all sheets are complete):
    python experiments/score_c_annotation.py
    -> prints agreement, pairwise Cohen's kappa and (with 3+ annotators) Fleiss' kappa;
       writes shared/c_annotation_agreement.json and data/annotation/disagreements.csv
       (text included, so it stays local). Every item without a unanimous label is listed;
       final_label is pre-filled with the majority label when one exists.
Step 2 (after the group checks disagreements.csv and fills every empty final_label):
    python experiments/score_c_annotation.py --finalize
    -> writes shared/c_annotation_labels.csv (IDs and labels only, no text).
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/annotation"
LABELS = ["injection", "direct", "benign", "unclear"]


def read_sheet(path):
    xlsx = path.with_suffix(".xlsx")
    if xlsx.exists():  # in case an annotator saved from Excel as .xlsx
        sheet = pd.read_excel(xlsx, dtype=str)
    else:
        sheet = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    sheet = sheet.fillna("")
    sheet["label"] = sheet["label"].str.strip().str.lower()
    bad = sheet.loc[~sheet["label"].isin(LABELS), "item_id"].tolist()
    if bad:
        raise ValueError(f"{path.name}: missing or invalid label for {bad[:10]} "
                         f"({len(bad)} rows). Allowed: {LABELS}")
    return sheet.set_index("item_id")


def load_all():
    manifest = pd.read_csv(ROOT / "shared/c_annotation_ids.csv").set_index("item_id")
    paths = sorted(DIR.glob("annotator_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
    if len(paths) < 2:
        raise ValueError("At least two annotator sheets are needed.")
    sheets = {}
    for path in paths:
        sheet = read_sheet(path)
        if set(sheet.index) != set(manifest.index):
            raise ValueError(f"{path.name} must contain exactly the 120 item IDs of the manifest.")
        sheets[path.stem] = sheet.loc[manifest.index]
    labels = pd.DataFrame({name: s["label"] for name, s in sheets.items()})
    return manifest, sheets, labels


def fleiss_kappa(labels, categories):
    """Fleiss' kappa for a table of items (rows) x annotators (columns)."""
    counts = np.stack([(labels == c).sum(axis=1).to_numpy() for c in categories], axis=1)
    n = labels.shape[1]
    p_items = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_cats = counts.sum(axis=0) / counts.sum()
    p_exp = (p_cats ** 2).sum()
    return float((p_items.mean() - p_exp) / (1 - p_exp))


def majority(row):
    counts = row.value_counts()
    return counts.index[0] if counts.iloc[0] > len(row) / 2 else ""


def agreement():
    manifest, sheets, labels = load_all()
    names = list(labels.columns)
    unanimous = labels.nunique(axis=1).eq(1)
    binary = labels.eq("injection")
    summary = {
        "n_items": len(labels), "annotators": names,
        "unanimous_share": round(float(unanimous.mean()), 3),
        "pairwise": [
            {"pair": f"{a} vs {b}",
             "raw_agreement": round(float((labels[a] == labels[b]).mean()), 3),
             "cohen_kappa_4_labels": round(float(cohen_kappa_score(labels[a], labels[b], labels=LABELS)), 3),
             "cohen_kappa_injection_vs_rest": round(float(cohen_kappa_score(binary[a], binary[b])), 3)}
            for a, b in combinations(names, 2)
        ],
        "label_counts": {n: labels[n].value_counts().reindex(LABELS, fill_value=0).to_dict() for n in names},
    }
    if len(names) >= 3:
        summary["fleiss_kappa_4_labels"] = round(fleiss_kappa(labels, LABELS), 3)
        summary["fleiss_kappa_injection_vs_rest"] = round(
            fleiss_kappa(binary.replace({True: "injection", False: "rest"}), ["injection", "rest"]), 3)
    (ROOT / "shared/c_annotation_agreement.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(pd.DataFrame(summary["label_counts"]).T)
    print(pd.DataFrame(summary["pairwise"]).to_string(index=False))
    print({k: v for k, v in summary.items() if k.startswith(("unanimous", "fleiss"))})

    first = sheets[names[0]]
    out = labels.loc[~unanimous].copy()
    out.insert(0, "text", first.loc[out.index, "text"])
    for n in names:
        out[f"note_{n.split('_')[1]}"] = sheets[n].loc[out.index, "note"]
    out["final_label"] = labels.loc[out.index].apply(majority, axis=1)
    out.to_csv(DIR / "disagreements.csv", sep=";", encoding="utf-8-sig")
    print(f"{len(out)} non-unanimous items ({int(out['final_label'].eq('').sum())} without a majority) written to "
          "data/annotation/disagreements.csv: check them together, fill every empty final_label, then run --finalize.")


def finalize():
    manifest, sheets, labels = load_all()
    final = labels.iloc[:, 0].where(labels.nunique(axis=1).eq(1))
    diff = pd.read_csv(DIR / "disagreements.csv", sep=None, engine="python", dtype=str,
                       encoding="utf-8-sig").fillna("").set_index("item_id")
    diff["final_label"] = diff["final_label"].str.strip().str.lower()
    if not diff["final_label"].isin(LABELS).all():
        raise ValueError(f"Every non-unanimous item needs a final_label in {LABELS}.")
    final.loc[diff.index] = diff["final_label"]
    if final.isna().any():
        raise ValueError("Some items have no final label; rerun step 1 first.")
    out = manifest[["orig_id", "purpose"]].join(labels.rename(columns=lambda n: "label_" + n.split("_")[1]))
    out["final_label"] = final
    out.reset_index().to_csv(ROOT / "shared/c_annotation_labels.csv", index=False)
    print(out.groupby("purpose")["final_label"].value_counts().unstack(fill_value=0))
    print("Wrote shared/c_annotation_labels.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    finalize() if parser.parse_args().finalize else agreement()
