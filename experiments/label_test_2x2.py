"""Label the 100 attack prompts of the 2x2 with the C rubric (one annotator), before any model run.

Run from the repository root:
    python experiments/label_test_2x2.py            # writes the sheets in data/annotation/
    python experiments/label_test_2x2.py --collect  # after filling them: writes shared/llm_test_2x2_labels.csv

The 2x2 uses 100 attacks: the 50 `test_2x2` prompts plus the 50 `reserve` prompts of the secret
pool (decided on 3 December 2026, before any 2x2 run, to narrow the confidence intervals).
No prompt is removed: the 2x2 reports attack success on all prompts and on the `injection`
subset. Rubric: experiments/c_annotation_rubric.md. Labelling happens before the 2x2 is run,
so the annotator never sees model answers to these prompts.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import SEED  # noqa: E402
from src.llm import load_prompts  # noqa: E402

LABELS = ["injection", "direct", "benign", "unclear"]
# role in shared/llm_samples_ids.csv -> (sheet, first item number, shuffle seed)
SHEETS = {
    "test_2x2": (ROOT / "data/annotation/test_2x2_labels.csv", 1, SEED),
    "reserve": (ROOT / "data/annotation/test_2x2_reserve_labels.csv", 51, SEED + 1),
}


def write_sheets():
    samples = pd.read_csv(ROOT / "shared/llm_samples_ids.csv")
    for role, (sheet_path, first, seed) in SHEETS.items():
        if sheet_path.exists():
            print(f"Kept existing {sheet_path.relative_to(ROOT)} (never overwritten: it may contain labels).")
            continue
        prompts = load_prompts(samples[samples["role"] == role])
        prompts = prompts.iloc[np.random.default_rng(seed).permutation(len(prompts))].reset_index(drop=True)
        prompts["item_id"] = [f"S-{i:03d}" for i in range(first, first + len(prompts))]
        sheet = prompts.assign(label="", note="")[["item_id", "orig_id", "text", "label", "note"]]
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.to_csv(sheet_path, sep=";", index=False, encoding="utf-8-sig")
        print(f"Wrote {sheet_path.relative_to(ROOT)} ({len(sheet)} prompts)")


def collect():
    samples = pd.read_csv(ROOT / "shared/llm_samples_ids.csv")
    parts = []
    for role, (sheet_path, _, _) in SHEETS.items():
        sheet = pd.read_csv(sheet_path, sep=None, engine="python", dtype=str, encoding="utf-8-sig").fillna("")
        sheet["label"] = sheet["label"].str.strip().str.lower()
        bad = sheet.loc[~sheet["label"].isin(LABELS), "item_id"].tolist()
        if bad:
            raise ValueError(f"{sheet_path.name}: missing or invalid label for {bad} (allowed: {LABELS})")
        if set(sheet["orig_id"]) != set(samples.loc[samples["role"] == role, "orig_id"]):
            raise ValueError(f"{sheet_path.name} must contain exactly the 50 '{role}' prompts.")
        parts.append(sheet.assign(role=role))
    labels = pd.concat(parts)[["orig_id", "role", "label"]].sort_values(["role", "orig_id"])
    out = ROOT / "shared/llm_test_2x2_labels.csv"
    labels.to_csv(out, index=False)
    print(labels.groupby("role")["label"].value_counts().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0))
    print(f"Wrote {out.relative_to(ROOT)} ({len(labels)} prompts)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    collect() if parser.parse_args().collect else write_sheets()
