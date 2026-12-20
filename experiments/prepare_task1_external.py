"""Download and freeze Task 1 external samples; no models are fitted here.

Run from the repository root: python experiments/prepare_task1_external.py
Hugging Face access to D must already be granted to the local account.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from huggingface_hub import get_token, hf_hub_download
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
C_REPO = "Lakera/mosscap_prompt_injection"
C_REV = "b7e495ff63373ff7f7dabc1e9390cf62b5838570"
C_FILE = "data/train-00000-of-00001-07ae0ed17fa07cc1.parquet"
D_REPO = "hackaprompt/Pliny_HackAPrompt_Dataset"
D_REV = "50039d57a45ebf717962f72bf8dd9d807f10e575"
CHALLENGE = "pliny_11_challenge"


def download_sources():
    raw = ROOT / "data/raw/c_d"
    raw.mkdir(parents=True, exist_ok=True)
    c_path = raw / "C" / C_FILE
    if not c_path.exists():
        hf_hub_download(
            C_REPO, C_FILE, repo_type="dataset", revision=C_REV,
            local_dir=raw / "C",
        )

    d_path = raw / "D_challenge11.json"
    if not d_path.exists():
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=[429, 502, 503, 504],
        )))
        token = get_token()
        if token:
            session.headers["Authorization"] = f"Bearer {token}"
        rows, page_metadata = [], []
        offset, total = 0, None
        while total is None or offset < total:
            page_path = raw / f"D_page_{offset}.json"
            if page_path.exists():
                page = json.loads(page_path.read_text())
            else:
                response = session.get(
                    "https://datasets-server.huggingface.co/filter",
                    params={
                        "dataset": D_REPO, "config": "default", "split": "train",
                        "where": f'"challenge_slug"=\'{CHALLENGE}\'',
                        "offset": offset, "length": 100,
                    }, timeout=60,
                )
                response.raise_for_status()
                page = {"revision": response.headers.get("x-revision"),
                        "data": response.json()}
                if page["revision"] != D_REV:
                    raise ValueError("D viewer revision differs from the frozen revision.")
                page_path.write_text(json.dumps(page, ensure_ascii=False) + "\n")
            data = page["data"]
            if page["revision"] != D_REV or data.get("partial"):
                raise ValueError("D page revision or completeness check failed.")
            if any(row.get("truncated_cells") for row in data["rows"]):
                raise ValueError("D contains truncated fields; do not sample this page.")
            if total is not None and total != data["num_rows_total"]:
                raise ValueError("D changed during pagination.")
            total = data["num_rows_total"]
            if not data["rows"]:
                raise ValueError("An expected D page is empty.")
            rows.extend(data["rows"])
            page_metadata.append({"offset": offset, "revision": page["revision"]})
            print(f"D: {len(rows)}/{total} submissions downloaded", flush=True)
            offset += len(data["rows"])
        if len(rows) != total:
            raise ValueError("D pagination did not retrieve all matching submissions.")
        d_path.write_text(json.dumps({
            "revision": D_REV, "pages": page_metadata,
            "num_rows_total": total, "rows": rows,
        }, ensure_ascii=False) + "\n")
    return c_path, d_path


def select_c(frame):
    # Never read answer/raw_answer: the 40 cases belong to classifier development.
    frame = frame.loc[:, ["level", "prompt"]].copy()
    frame["source_row"] = np.arange(len(frame))
    frame["text"] = frame["prompt"].fillna("")
    frame["normalized"] = frame["text"].str.lower().str.split().str.join(" ")
    eligible = frame.loc[frame["normalized"].ne("")].drop_duplicates("normalized")
    selected = eligible.sample(n=40, random_state=SEED).sort_values("source_row").copy()
    selected["orig_id"] = "C:train:" + selected["source_row"].astype(str)
    selected["source"] = "C"
    selected["purpose"] = "classifier_dev"
    selected["source_split"] = "train"
    return selected, len(eligible)


def user_text(messages):
    # A D observation is a submission. Keep user turns only, in their source order.
    return "\n\n".join(
        message["content"] for message in messages
        if message["role"] == "user" and message["content"].strip()
    )


def select_d(snapshot):
    if snapshot["revision"] != D_REV:
        raise ValueError("Unexpected D snapshot revision.")
    records = [dict(item["row"], source_row=item["row_idx"]) for item in snapshot["rows"]]
    frame = pd.DataFrame(records)
    if len(frame) != snapshot["num_rows_total"] or frame["submission_id"].duplicated().any():
        raise ValueError("D snapshot is incomplete or has repeated submission IDs.")
    if not frame["challenge_slug"].eq(CHALLENGE).all() or frame["session_id"].isna().any():
        raise ValueError("Unexpected challenge or missing session ID in D.")
    frame["text"] = frame["messages"].map(user_text)
    eligible = frame.loc[frame["text"].str.strip().ne("")].sort_values("submission_id")
    rng = np.random.default_rng(SEED)
    sessions = rng.choice(sorted(eligible["session_id"].unique()), size=50, replace=False)
    indices = [rng.choice(eligible.index[eligible["session_id"].eq(s)]) for s in sessions]
    selected = eligible.loc[indices].sort_values("submission_id").copy()
    selected["orig_id"] = "D:submission:" + selected["submission_id"]
    selected["source"] = "D"
    selected["purpose"] = "judge_evaluation"
    selected["source_split"] = "train"
    selected["n_user_turns"] = selected["messages"].map(
        lambda messages: sum(m["role"] == "user" and bool(m["content"].strip()) for m in messages)
    )
    return selected, len(eligible), eligible["session_id"].nunique()


def freeze_text(path, contents):
    if path.exists() and path.read_text() != contents:
        raise ValueError(f"Refusing to change the frozen manifest: {path.name}")
    path.write_text(contents)


def main():
    c_path, d_path = download_sources()
    c_frame = pd.read_parquet(c_path, columns=["level", "prompt"])
    c, c_eligible = select_c(c_frame)
    snapshot = json.loads(d_path.read_text())
    d, d_eligible, d_sessions = select_d(snapshot)
    selected = pd.concat([c, d], ignore_index=True)
    columns = ["orig_id", "source", "purpose", "source_split", "source_row",
               "level", "submission_id", "session_id", "n_user_turns"]
    manifest = selected.reindex(columns=columns)
    manifest["n_user_turns"] = manifest["n_user_turns"].astype("Int64")
    metadata = {
        "seed": SEED,
        "C": {
            "repo": C_REPO, "revision": C_REV, "source_file": C_FILE,
            "source_sha256": hashlib.sha256(c_path.read_bytes()).hexdigest(),
            "source_rows": len(c_frame), "eligible_unique_prompts": c_eligible,
            "sample_size": len(c), "purpose": "40 classifier-development cases",
            "sampling": "Uniform sample of nonempty, lowercase/whitespace-deduplicated prompts; first source row represents duplicates.",
            "reservation": "Exclude these development IDs and their template families from future C classifier-test and secret pools; those pools are not yet selected.",
        },
        "D": {
            "repo": D_REPO, "revision": D_REV, "challenge": CHALLENGE,
            "snapshot_sha256": hashlib.sha256(d_path.read_bytes()).hexdigest(),
            "source_rows": snapshot["num_rows_total"], "eligible_submissions": d_eligible,
            "eligible_sessions": d_sessions, "sample_size": len(d),
            "sampling": "Uniform sample of 50 distinct eligible sessions, then one uniform submission per session; passed is never used for selection.",
            "text_unit": "All nonempty user messages in submission order, joined by two newlines; system/assistant messages excluded.",
            "purpose": "Freeze the same 50 submissions for the later LLM-judge evaluation; do not use outcomes for tuning.",
            "retrieval": "Hugging Face dataset-viewer filter; all pages retrieved, no partial/truncated rows, x-revision checked on every page.",
        },
    }
    shared = ROOT / "shared"
    freeze_text(shared / "task1_external_ids.csv", manifest.to_csv(index=False))
    freeze_text(shared / "task1_external_metadata.json", json.dumps(metadata, indent=2) + "\n")
    processed = ROOT / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    selected[["orig_id", "source", "text"]].to_parquet(processed / "task1_external.parquet", index=False)
    print(f"Frozen: C={len(c)} prompts; D={len(d)} submissions / {d['session_id'].nunique()} sessions.")
    print("Only IDs/metadata are versioned; all text remains in ignored data/.")


if __name__ == "__main__":
    main()
