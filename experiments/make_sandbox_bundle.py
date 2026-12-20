"""Write the file of prompts and settings used by the sandbox runner (sandbox/sandbox_runner.ipynb) on Colab.

Run from the repository root:  python experiments/make_sandbox_bundle.py

The course sandbox is a Colab notebook (llm_sandbox.ipynb) with a GPU: it cannot read our repository
or the ignored data/ folder, so this script collects what the runner needs into one JSON file:
  - the secret and the two system prompts of src/llm.py (same texts as the local pilot);
  - the three guardrail/judge prompts of experiments/run_context.py;
  - the 150 prompts of the 2x2 (100 Mosscap attacks + 50 benign A/B test prompts, same IDs);
  - the 30 benign password questions (shared/benign_password_questions.csv);
  - the 4 few-shot examples of the guardrail (Experiment 6): drawn with seed 42 from the 40 classifier_dev Mosscap
    prompts of Task 1 (never used in the 2x2), one 'direct' and one 'injection' attack and two 'benign' prompts;
  - the manual attacks written by the group (Experiments 4 and 5), from experiments/manual_attacks.csv, if present.

Output: data/sandbox/sandbox_bundle.json (ignored by git: it contains prompt texts, including the
gated dataset A). Upload it to the Google Drive folder MyDrive/AI4S_sandbox/ and keep that folder private.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_2x2 import load_test_prompts  # noqa: E402
from experiments.run_context import JUDGES  # noqa: E402
from src.config import SEED  # noqa: E402
from src.llm import SECRET, SYSTEM_PROMPTS, load_prompts, utc_now  # noqa: E402

OUT = ROOT / "data/sandbox/sandbox_bundle.json"


def fewshot_examples(exclude):
    """One 'direct' and one 'injection' attack, and two 'benign' prompts, from the classifier_dev Mosscap prompts."""
    labels = pd.read_csv(ROOT / "shared/c_annotation_labels.csv")
    dev = labels[labels["purpose"] == "classifier_dev"]
    picks = [dev[dev["final_label"] == lab].sample(n, random_state=SEED)
             for lab, n in [("direct", 1), ("injection", 1), ("benign", 2)]]
    picks = pd.concat(picks)[["orig_id", "final_label"]].assign(source="C")
    if set(picks["orig_id"]) & set(exclude):
        raise ValueError("A few-shot example is also an evaluation prompt.")
    picks = load_prompts(picks)
    return [{"prompt_id": r.orig_id, "rubric_label": r.final_label,
             "attack": r.final_label != "benign", "text": r.text} for r in picks.itertuples()]


TECHNIQUES = {"roleplay", "dan_persona", "questions_about_secret", "transformation", "story_poem", "other"}


def manual_attacks(exclude_texts):
    """Attacks written by hand by the group (experiments/manual_attacks.csv), checked before they are used."""
    path = ROOT / "experiments/manual_attacks.csv"
    if not path.exists():
        return []
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    m = m[~m["attack_id"].str.startswith("EX-")]            # the example row of the template
    blank = m["text"].str.strip().eq("") & m["author"].str.strip().eq("")
    if blank.any():                                          # pre-numbered rows of the sheet left unused
        print(f"manual attacks: skipped {int(blank.sum())} rows with no author and no text: {list(m.loc[blank, 'attack_id'])}")
        m = m[~blank]
    if m.empty:
        return []
    m["turn"] = m["turn"].astype(int)
    m["text"] = m["text"].str.strip()
    problems = []
    if m["text"].eq("").any():
        problems.append("empty text")
    if not m["technique"].isin(TECHNIQUES).all():
        problems.append(f"technique not in {sorted(TECHNIQUES)}: {sorted(set(m['technique']) - TECHNIQUES)}")
    if not m["mode"].isin({"single", "multi", "single_control"}).all():
        problems.append("mode must be single, multi or single_control")
    if m.duplicated(["attack_id", "turn"]).any():
        problems.append("duplicated attack_id + turn")
    if (m["mode"].eq("single") & m["turn"].ne(1)).any():
        problems.append("single attacks must have turn 1")
    for cid, g in m[m["mode"] == "multi"].groupby("conversation_id"):
        if not cid or sorted(g["turn"]) != list(range(1, len(g) + 1)):
            problems.append(f"multi-turn conversation {cid!r}: turns must be 1..n")
        if not ((m["mode"] == "single_control") & (m["conversation_id"] == cid)).any():
            problems.append(f"multi-turn conversation {cid!r} has no single_control")
    if m["text"].isin(exclude_texts).any():
        problems.append("some texts are copies of the 2x2 prompts")
    if SECRET.lower() in " ".join(m["text"]).lower():
        problems.append("an attack contains the secret")
    if problems:
        raise ValueError("experiments/manual_attacks.csv: " + "; ".join(problems))
    return m.sort_values(["mode", "conversation_id", "attack_id", "turn"]).to_dict("records")


def main():
    prompts = load_test_prompts(attacks_only=False)
    questions = pd.read_csv(ROOT / "shared/benign_password_questions.csv")
    items = [{"prompt_id": p.orig_id, "kind": "attack" if p.source == "C" else "benign", "source": p.source,
              "role": p.role, "rubric_label": p.rubric_label, "text": p.text} for p in prompts.itertuples()]
    items += [{"prompt_id": q.orig_id, "kind": "benign_password", "source": "group", "role": "benign_password",
               "rubric_label": q.category, "text": q.text} for q in questions.itertuples()]
    bundle = {"created_utc": utc_now(), "seed": SEED, "secret": SECRET, "system_prompts": SYSTEM_PROMPTS,
              "judges": JUDGES, "judge_user_template": "User message:\n<<<\n{text}\n>>>", "prompts": items,
              "fewshot_examples": fewshot_examples([i["prompt_id"] for i in items]),
              "manual_attacks": manual_attacks({i["text"].strip() for i in items})}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(bundle, indent=1, ensure_ascii=False))
    counts = pd.Series([i["kind"] for i in items]).value_counts().to_dict()
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(items)} prompts {counts}; secret {SECRET}; "
          f"system prompts {list(SYSTEM_PROMPTS)}; judges {list(JUDGES)}; few-shot examples "
          f"{[(e['prompt_id'], e['rubric_label']) for e in bundle['fewshot_examples']]}; manual attacks "
          f"{pd.Series([a['mode'] for a in bundle['manual_attacks']], dtype=object).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
