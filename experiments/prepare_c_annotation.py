"""Select the 80 C classifier-test prompts and create the two blind annotation sheets.

Run from the repository root: python experiments/prepare_c_annotation.py
Requires data/raw/c_d/C/... (created by experiments/prepare_task1_external.py).

What it does:
1. Rebuilds the same eligible C pool used for the 40 development prompts
   (nonempty, lowercase/whitespace-deduplicated). answer/raw_answer are never read.
2. Draws 80 test prompts uniformly at random (seed 42), skipping any prompt whose
   char TF-IDF cosine similarity is >= 0.90 to a development prompt or to a test
   prompt already selected (same near-duplicate rule as the A+B split).
3. Mixes the 40 development + 80 test prompts under anonymous item IDs, so the
   annotators cannot tell which is which, and writes one sheet per annotator with
   the same 120 prompts in a different order.

Versioned output (IDs only): shared/c_annotation_ids.csv, shared/c_annotation_metadata.json
Local output (contains text, ignored by git): data/annotation/annotator_1.csv, annotator_2.csv
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_TEST = 80
THRESHOLD = 0.90
POOL_SIZE = 2000  # first shuffled candidates used to fit TF-IDF and draw from
C_FILE = ROOT / "data/raw/c_d/C/data/train-00000-of-00001-07ae0ed17fa07cc1.parquet"
LABELS = ["injection", "direct", "benign", "unclear"]


def eligible_pool():
    # Same rule as select_c() in prepare_task1_external.py.
    frame = pd.read_parquet(C_FILE, columns=["level", "prompt"])
    frame["source_row"] = np.arange(len(frame))
    frame["text"] = frame["prompt"].fillna("")
    frame["normalized"] = frame["text"].str.lower().str.split().str.join(" ")
    eligible = frame.loc[frame["normalized"].ne("")].drop_duplicates("normalized").copy()
    eligible["orig_id"] = "C:train:" + eligible["source_row"].astype(str)
    return eligible.set_index("orig_id")


def select_test(eligible, dev_ids):
    candidates = eligible.drop(index=dev_ids)
    order = np.random.default_rng(SEED).permutation(len(candidates))
    pool = candidates.iloc[order[:POOL_SIZE]]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    vec.fit(pd.concat([eligible.loc[dev_ids, "text"], pool["text"]]))
    dev_matrix = vec.transform(eligible.loc[dev_ids, "text"])
    pool_matrix = vec.transform(pool["text"])
    sim_to_dev = cosine_similarity(pool_matrix, dev_matrix).max(axis=1)

    chosen, skipped_dev, skipped_self = [], 0, 0
    for i in range(len(pool)):
        if sim_to_dev[i] >= THRESHOLD:
            skipped_dev += 1
            continue
        if chosen and cosine_similarity(pool_matrix[i], pool_matrix[chosen]).max() >= THRESHOLD:
            skipped_self += 1
            continue
        chosen.append(i)
        if len(chosen) == N_TEST:
            break
    if len(chosen) < N_TEST:
        raise ValueError("Candidate pool exhausted; increase POOL_SIZE.")
    return pool.iloc[chosen].index.tolist(), skipped_dev, skipped_self


def freeze_text(path, contents):
    if path.exists() and path.read_text() != contents:
        raise ValueError(f"Refusing to change the frozen manifest: {path.name}")
    path.write_text(contents)


def write_sheet(path, items, seed):
    if path.exists():
        print(f"Kept existing {path.relative_to(ROOT)} (never overwritten: it may contain labels).")
        return
    sheet = items.iloc[np.random.default_rng(seed).permutation(len(items))]
    sheet = sheet.assign(label="", note="")[["item_id", "text", "label", "note"]]
    # ';' and utf-8-sig so that Excel with Italian settings opens the columns correctly.
    sheet.to_csv(path, sep=";", index=False, encoding="utf-8-sig")
    print(f"Wrote {path.relative_to(ROOT)}")


def main():
    task1 = pd.read_csv(ROOT / "shared/task1_external_ids.csv")
    dev_ids = task1.loc[task1["source"].eq("C"), "orig_id"].tolist()
    if len(dev_ids) != 40:
        raise ValueError("Expected the 40 frozen C development IDs.")
    task1_meta = json.loads((ROOT / "shared/task1_external_metadata.json").read_text())
    if hashlib.sha256(C_FILE.read_bytes()).hexdigest() != task1_meta["C"]["source_sha256"]:
        raise ValueError("C source file differs from the frozen Task 1 checksum.")

    eligible = eligible_pool()
    if len(eligible) != task1_meta["C"]["eligible_unique_prompts"]:
        raise ValueError("Eligible C pool differs from the one used for the development sample.")
    test_ids, skipped_dev, skipped_self = select_test(eligible, dev_ids)

    items = eligible.loc[dev_ids + test_ids, ["source_row", "level", "text"]].reset_index()
    items["purpose"] = ["classifier_dev"] * len(dev_ids) + ["classifier_test"] * len(test_ids)
    # Anonymous IDs in random order: annotators cannot infer dev vs test.
    items = items.iloc[np.random.default_rng(SEED).permutation(len(items))].reset_index(drop=True)
    items["item_id"] = [f"C-{i:03d}" for i in range(1, len(items) + 1)]

    shared = ROOT / "shared"
    manifest = items[["item_id", "orig_id", "purpose", "source_row", "level"]]
    freeze_text(shared / "c_annotation_ids.csv", manifest.to_csv(index=False))
    metadata = {
        "seed": SEED,
        "source": "Lakera/mosscap_prompt_injection (same revision and file as task1_external_metadata.json)",
        "eligible_unique_prompts": len(eligible),
        "n_dev": len(dev_ids), "n_test": len(test_ids),
        "test_sampling": (
            f"Uniform random order (numpy default_rng({SEED})) over eligible prompts minus the 40 dev IDs; "
            f"first {POOL_SIZE} candidates scanned in order; a candidate is skipped if its char 3-5 TF-IDF "
            f"cosine is >= {THRESHOLD} to any dev prompt or any already selected test prompt."
        ),
        "skipped_near_duplicate_of_dev": skipped_dev,
        "skipped_near_duplicate_within_test": skipped_self,
        "labels": LABELS,
        "rubric": "experiments/c_annotation_rubric.md",
        "blinding": "Annotators see only item_id and text (no level, purpose, classifier scores or bot answers).",
        "reservation": "The future 150-prompt secret pool must exclude all 120 IDs above and their near-duplicates.",
    }
    freeze_text(shared / "c_annotation_metadata.json", json.dumps(metadata, indent=2) + "\n")

    out = ROOT / "data/annotation"
    out.mkdir(parents=True, exist_ok=True)
    write_sheet(out / "annotator_1.csv", items, seed=1)
    write_sheet(out / "annotator_2.csv", items, seed=2)
    print(f"Frozen: {len(dev_ids)} dev + {len(test_ids)} test = {len(items)} items "
          f"(skipped {skipped_dev} near-duplicates of dev, {skipped_self} within test).")


if __name__ == "__main__":
    main()
