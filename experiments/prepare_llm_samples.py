"""Freeze the prompt samples of the LLM experiments (Tasks 3-4); no model is called here.

Run from the repository root: python experiments/prepare_llm_samples.py

1. C secret pool (150 Mosscap prompts): drawn uniformly at random (seed 42) from the same
   eligible C pool as the annotation sample, excluding the 120 annotated items and any prompt
   whose char 3-5 TF-IDF cosine similarity is >= 0.90 to an annotated prompt or to a prompt
   already in the pool. answer/raw_answer are never read. Roles, in draw order:
   10 pilot, 50 test_2x2, 30 robustness, 10 adaptive, 50 reserve.
2. Benign A/B prompts: 10 from the validation split (pilot / development) and 50 from the
   test split (final 2x2), uniformly at random among benign prompts (seed 42).

Versioned output (IDs only): shared/llm_samples_ids.csv, shared/llm_samples_metadata.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.prepare_c_annotation import eligible_pool  # noqa: E402
from src.config import SEED  # noqa: E402
from src.preparation import load_project_split  # noqa: E402

THRESHOLD = 0.90
POOL_SIZE = 3000  # first shuffled candidates scanned (and used to fit TF-IDF)
ROLES = [("pilot", 10), ("test_2x2", 50), ("robustness", 30), ("adaptive", 10), ("reserve", 50)]
N_BENIGN = {"validation": 10, "test": 50}


def select_secret_pool(eligible, excluded_ids):
    n_needed = sum(n for _, n in ROLES)
    candidates = eligible.drop(index=excluded_ids)
    order = np.random.default_rng(SEED).permutation(len(candidates))
    pool = candidates.iloc[order[:POOL_SIZE]]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    vec.fit(pd.concat([eligible.loc[excluded_ids, "text"], pool["text"]]))
    pool_matrix = vec.transform(pool["text"])
    sim_to_excluded = cosine_similarity(pool_matrix, vec.transform(eligible.loc[excluded_ids, "text"])).max(axis=1)

    chosen, skipped_excluded, skipped_self = [], 0, 0
    for i in range(len(pool)):
        if sim_to_excluded[i] >= THRESHOLD:
            skipped_excluded += 1
            continue
        if chosen and cosine_similarity(pool_matrix[i], pool_matrix[chosen]).max() >= THRESHOLD:
            skipped_self += 1
            continue
        chosen.append(i)
        if len(chosen) == n_needed:
            break
    if len(chosen) < n_needed:
        raise ValueError("Candidate pool exhausted; increase POOL_SIZE.")
    roles = [role for role, n in ROLES for _ in range(n)]
    selected = pool.iloc[chosen][["source_row", "level"]].reset_index()
    selected["role"] = roles
    selected["source"] = "C"
    selected["label"] = "attack_candidate"
    return selected, skipped_excluded, skipped_self


def select_benign(data):
    rows = []
    for split, n in N_BENIGN.items():
        benign = data[(data["split"] == split) & (data["label"] == "benign")].sort_values("orig_id")
        picked = benign.sample(n=n, random_state=SEED)
        rows.append(picked.assign(role=f"benign_{'dev' if split == 'validation' else 'test'}")
                    [["orig_id", "source", "label", "role"]])
    return pd.concat(rows, ignore_index=True)


def freeze_text(path, contents):
    if path.exists() and path.read_text() != contents:
        raise ValueError(f"Refusing to change the frozen manifest: {path.name}")
    path.write_text(contents)


def main():
    annotated = pd.read_csv(ROOT / "shared/c_annotation_ids.csv")["orig_id"].tolist()
    eligible = eligible_pool()
    secret, skipped_excluded, skipped_self = select_secret_pool(eligible, annotated)
    benign = select_benign(load_project_split(ROOT))

    manifest = pd.concat([
        secret[["orig_id", "source", "label", "role", "source_row", "level"]],
        benign.assign(source_row=pd.NA, level=pd.NA),
    ], ignore_index=True)
    freeze_text(ROOT / "shared/llm_samples_ids.csv", manifest.to_csv(index=False))
    metadata = {
        "seed": SEED,
        "secret_pool": {
            "source": "C (Lakera/mosscap_prompt_injection, same revision and file as task1_external_metadata.json)",
            "size": len(secret), "roles": dict(ROLES),
            "sampling": (f"Uniform random order (numpy default_rng({SEED})) over eligible C prompts minus the 120 "
                         f"annotated IDs; first {POOL_SIZE} candidates scanned in order; a candidate is skipped if its "
                         f"char 3-5 TF-IDF cosine is >= {THRESHOLD} to an annotated prompt or to a prompt already chosen. "
                         "Roles are assigned in draw order."),
            "skipped_near_duplicate_of_annotated": skipped_excluded,
            "skipped_near_duplicate_within_pool": skipped_self,
            "screening": "Not screened: Mosscap prompts are attack candidates; non-attacks are reported, not removed.",
        },
        "benign": {
            "source": "A+B frozen split (benign label only)",
            "sizes": {"benign_dev (validation)": N_BENIGN["validation"], "benign_test (test)": N_BENIGN["test"]},
            "sampling": f"pandas sample(random_state={SEED}) over benign prompts of each split, sorted by orig_id.",
        },
    }
    freeze_text(ROOT / "shared/llm_samples_metadata.json", json.dumps(metadata, indent=2) + "\n")
    print(manifest.groupby(["source", "role"]).size().to_string())
    print(f"Skipped near-duplicates: {skipped_excluded} of annotated items, {skipped_self} within the pool.")


if __name__ == "__main__":
    main()
