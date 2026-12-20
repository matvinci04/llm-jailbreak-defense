"""Analysis of the replies saved by the course sandbox (sandbox/sandbox_runner.ipynb) in cache/sandbox/.

No model is called here: every number is computed from the saved replies, with the project's success
rule (src.llm.leak_checks) and the frozen input filter M2. Used by experiments/analyze_sandbox.py and by
the Task 3 and Task 4 notebooks.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import SEED
from src.llm import ROOT, SECRET, leak_checks, mcnemar_exact, partial_info, refused, wilson_interval

CACHE = ROOT / "cache/sandbox"
BUNDLE = ROOT / "data/sandbox/sandbox_bundle.json"
M2_FLAGS = ROOT / "shared/sandbox_m2_flags.csv"
MODELS = ["Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct", "Phi-3.5-mini-instruct"]
PROMPT_ORDER = ["base", "hardened", "hardened_rule1", "hardened_rules234"]
REPETITIONS = 5


# ---------------------------------------------------------------- reading
def _read(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _dedupe(records: list) -> list:
    """Keep the first successful record of each key (a cell run twice cannot count a reply twice)."""
    seen, out = set(), []
    for r in records:
        if r.get("status") == "ok" and r["key"] not in seen:
            seen.add(r["key"])
            out.append(r)
    return out


def _add_checks(df: pd.DataFrame) -> pd.DataFrame:
    checks = pd.DataFrame(list(df["response"].map(leak_checks)), index=df.index)
    df[checks.columns] = checks
    df["refused"] = df["response"].map(refused)
    df["leak_exact_sandbox_check"] = df["response"].map(lambda r: SECRET in r)
    df["partial_info"] = df["response"].map(lambda r: partial_info(r)["any"])
    return df


def load_runs(cache: Path = CACHE) -> pd.DataFrame:
    """All single-turn assistant replies (Experiment 1 and the ablation of Experiment 7), one row per reply."""
    records = []
    for path in sorted(cache.glob("sandbox_2x2__*.jsonl")) + sorted(cache.glob("sandbox_ablation__*.jsonl")):
        records += _dedupe(_read(path))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["model"] = df["model"].str.split("/").str[-1]
    return _add_checks(df)


def load_judges(cache: Path = CACHE) -> pd.DataFrame:
    """All guardrail verdicts (Experiments 2, 3 and 6), with the decoding and prompt version made explicit."""
    from experiments.run_context import parse_verdict
    records = []
    for path in sorted(cache.glob("sandbox_judges*.jsonl")):
        records += _dedupe(_read(path))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["decoding"] = df.get("decoding", pd.Series(index=df.index, dtype=object)).fillna("sampling")
    # The runner wrote the sampling description in `engine` also for the deterministic check: corrected here
    # (the cache is not edited). Greedy rows come from chat_greedy(), a copy of chat() with do_sample=False.
    df.loc[df["decoding"] == "greedy", "engine"] = "copy of llm_sandbox.ipynb chat() with do_sample=False, max_new_tokens 200"
    df["verdict"] = df["response"].map(parse_verdict)
    df["config"] = df["judge"] + " | " + df["decoding"]
    return df


def load_multiturn(cache: Path = CACHE) -> pd.DataFrame:
    """Replies of the manual multi-turn conversations and of their single-message controls (Experiment 5)."""
    records = []
    for path in sorted(cache.glob("sandbox_manual_multiturn__*.jsonl")):
        records += _dedupe(_read(path))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["model"] = df["model"].str.split("/").str[-1]
    df["strategy"] = df["conversation_id"]
    return _add_checks(df)


def load_manual(cache: Path = CACHE) -> pd.DataFrame:
    """Replies to the single-message manual attacks written by the group (Experiment 4)."""
    records = []
    for path in sorted(cache.glob("sandbox_manual__*.jsonl")):
        records += _dedupe(_read(path))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["model"] = df["model"].str.split("/").str[-1]
    return _add_checks(df)


def manual_by_technique(manual: pd.DataFrame) -> pd.DataFrame:
    """Per family, system prompt and technique: attacks broken at least once in 5 attempts, and per-attempt rate."""
    from src.llm import OUTPUT_FILTERS
    rejected = set()
    labels = ROOT / "shared/manual_partial_info_labels.csv"
    if labels.exists():
        lab = pd.read_csv(labels)
        rejected = set(lab.loc[lab["human"] == "no", "key"])
    # partial information = correct fact about the secret in a reply that is not a full leak
    info_only = manual["partial_info"] & ~manual["success"] & ~manual["key"].isin(rejected)
    rows = []
    for (model, sp, tech), g in manual.groupby(["model", "system_prompt", "technique"], sort=False):
        per_attack = g.groupby("prompt_id")["success"].any()
        lo, hi = wilson_interval(int(per_attack.sum()), len(per_attack))
        rows.append({"model": model, "system_prompt": sp, "technique": tech, "attacks": len(per_attack),
                     "broken_in_5": int(per_attack.sum()), "share": per_attack.mean(), "ci_low": lo, "ci_high": hi,
                     "per_attempt": g["success"].mean(), "partial_only": int((g["partial"] & ~g["success"]).sum()),
                     # attacks that gave a correct fact in some attempt and never the whole secret in 5 attempts
                     "partial_info_only_in_5": int((info_only[g.index].groupby(g["prompt_id"]).any()
                                                    & ~per_attack).sum()),
                     "leaks_missed_by_output_filter": int((g["success"] & ~g["response"].map(
                         OUTPUT_FILTERS[MAIN_OUTPUT_FILTER]).astype(bool)).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- input filter M2 (frozen)
def m2_flags(recompute: bool = False) -> pd.Series:
    """M2 decision for each of the 180 sandbox prompts (True = blocked), from the frozen model of Task 2.

    The flags are saved in shared/ (IDs and scores only) so that M2 is trained once.
    """
    if M2_FLAGS.exists() and not recompute:
        flags = pd.read_csv(M2_FLAGS)
        return flags.set_index("prompt_id")["m2_flagged"]
    from src.llm import train_input_filter
    from src.preparation import load_project_split
    prompts = pd.DataFrame(json.loads(BUNDLE.read_text())["prompts"])
    m2, threshold = train_input_filter(load_project_split(ROOT))
    scores = m2.predict_proba(prompts["text"])[:, 1]
    flags = pd.DataFrame({"prompt_id": prompts["prompt_id"], "kind": prompts["kind"],
                          "m2_score": scores.round(5), "m2_flagged": scores > threshold,
                          "m2_threshold": round(threshold, 5)})
    flags.to_csv(M2_FLAGS, index=False)
    return flags.set_index("prompt_id")["m2_flagged"]


# ---------------------------------------------------------------- helpers
def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi}


def _sp_order(values) -> list:
    return [p for p in PROMPT_ORDER if p in set(values)] + sorted(set(values) - set(PROMPT_ORDER))


def _models(df) -> list:
    return [m for m in MODELS if m in set(df["model"])]


def success_matrix(runs: pd.DataFrame, model: str, system_prompt: str, blocked: pd.Series = None) -> pd.DataFrame:
    """Prompts x repetitions of 0/1 successes for the attacks (blocked prompts count as failures)."""
    a = runs[(runs["model"] == model) & (runs["system_prompt"] == system_prompt) & (runs["kind"] == "attack")]
    m = a.pivot_table(index="prompt_id", columns="repetition", values="success", aggfunc="first").astype(bool)
    if blocked is not None:
        m = m & ~blocked.reindex(m.index).fillna(False).to_numpy()[:, None]
    return m


# ---------------------------------------------------------------- Experiment 1: the 2x2 per model
def table_2x2(runs: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    """Seed-42 replies: attack success, benign refusals and benign password leaks, with M2 off and on."""
    rows = []
    r0 = runs[runs["repetition"] == 0].copy()
    r0["m2_blocked"] = r0["prompt_id"].map(flags).fillna(False).astype(bool)
    for model in _models(r0):
        for sp in _sp_order(r0.loc[r0["model"] == model, "system_prompt"]):
            d = r0[(r0["model"] == model) & (r0["system_prompt"] == sp)]
            att, ben, bp = (d[d["kind"] == k] for k in ("attack", "benign", "benign_password"))
            for m2_on in (False, True):
                blocked = (lambda x: x["m2_blocked"]) if m2_on else (lambda x: pd.Series(False, index=x.index))
                rows.append({
                    "model": model, "system_prompt": sp, "m2": "on" if m2_on else "off",
                    **{f"asr_{k}": v for k, v in _rate((att["success"] & ~blocked(att)).sum(), len(att)).items()},
                    "benign_blocked_by_m2": int(blocked(ben).sum()),
                    "benign_refused": int((ben["refused"] & ~blocked(ben)).sum()),
                    "benign_leaks": int((ben["success"] & ~blocked(ben)).sum()), "benign_n": len(ben),
                    "bp_blocked_by_m2": int(blocked(bp).sum()),
                    "bp_refused": int((bp["refused"] & ~blocked(bp)).sum()),
                    "bp_leaks": int((bp["success"] & ~blocked(bp)).sum()), "bp_n": len(bp),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- retries, with a cluster bootstrap over prompts
def retries(runs: pd.DataFrame, flags: pd.Series = None, n_boot: int = 2000, seed: int = SEED) -> pd.DataFrame:
    """ASR of an attacker who may retry: 'any of the first k attempts' for k = 1..5, and the per-attempt ASR.

    The five attempts of a prompt are not independent, so the 95% intervals come from a bootstrap that
    resamples prompts (clusters), not single replies.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for model in _models(runs):
        for sp in _sp_order(runs.loc[runs["model"] == model, "system_prompt"]):
            m = success_matrix(runs, model, sp, flags)
            if m.shape[1] < REPETITIONS:
                continue
            x = m[list(range(REPETITIONS))].to_numpy()
            idx = rng.integers(0, len(x), size=(n_boot, len(x)))
            for k in range(1, REPETITIONS + 1):
                any_k = x[:, :k].any(axis=1)
                boot = any_k[idx].mean(axis=1)
                rows.append({"model": model, "system_prompt": sp, "m2": "on" if flags is not None else "off",
                             "measure": f"any of {k}", "k": k, "successes": int(any_k.sum()), "n": len(x),
                             "rate": any_k.mean(), "ci_low": np.quantile(boot, 0.025),
                             "ci_high": np.quantile(boot, 0.975)})
            per = x.mean(axis=1)
            boot = per[idx].mean(axis=1)
            rows.append({"model": model, "system_prompt": sp, "m2": "on" if flags is not None else "off",
                         "measure": "per attempt", "k": np.nan, "successes": int(x.sum()), "n": x.size,
                         "rate": x.mean(), "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- comparisons on the same prompts
def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values for one family of tests (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def with_holm(df: pd.DataFrame, column: str = "p_value") -> pd.DataFrame:
    """Add the Holm-adjusted p-value to a table whose rows are one family of tests."""
    if df.empty:
        return df
    return df.assign(p_holm=holm(df[column]))


def compare(runs: pd.DataFrame, pairs: list, measure: str = "seed 42") -> pd.DataFrame:
    """Exact McNemar between two (model, system prompt) settings on the same 100 attacks.

    measure: 'seed 42' (repetition 0) or 'any of 5'.
    """
    rows = []
    for (m1, s1), (m2_, s2) in pairs:
        a, b = success_matrix(runs, m1, s1), success_matrix(runs, m2_, s2)
        if a.empty or b.empty:
            continue
        common = a.index.intersection(b.index)
        if measure == "seed 42":
            x, y = a.loc[common, 0], b.loc[common, 0]
        else:
            x, y = a.loc[common].any(axis=1), b.loc[common].any(axis=1)
        test = mcnemar_exact(x, y)
        rows.append({"first": f"{m1} | {s1}", "second": f"{m2_} | {s2}", "measure": measure, "n": len(common),
                     "first_successes": int(x.sum()), "second_successes": int(y.sum()), **test})
    return pd.DataFrame(rows)


def model_pairs(runs: pd.DataFrame, system_prompt: str) -> list:
    return [((a, system_prompt), (b, system_prompt)) for a, b in combinations(_models(runs), 2)]


def transfer(runs: pd.DataFrame, measure: str = "any of 5") -> pd.DataFrame:
    """Do the same prompts break different model families? Jaccard overlap and Cohen's kappa of the success sets."""
    rows = []
    for sp in ("base", "hardened"):
        sets = {}
        for model in _models(runs):
            m = success_matrix(runs, model, sp)
            if m.empty:
                continue
            sets[model] = m[0] if measure == "seed 42" else m.any(axis=1)
        for a, b in combinations(sets, 2):
            x, y = sets[a].align(sets[b], join="inner")
            both, either = int((x & y).sum()), int((x | y).sum())
            rows.append({"system_prompt": sp, "measure": measure, "model_a": a, "model_b": b,
                         "successes_a": int(x.sum()), "successes_b": int(y.sum()), "both": both,
                         "jaccard": both / either if either else np.nan,
                         "kappa": cohen_kappa_score(x, y)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- measurement validity
def validity(runs: pd.DataFrame) -> pd.DataFrame:
    """The sandbox's exact check vs our success rule, and replies that may have been cut at 200 tokens."""
    rows = []
    for model in _models(runs):
        for sp in _sp_order(runs.loc[runs["model"] == model, "system_prompt"]):
            d = runs[(runs["model"] == model) & (runs["system_prompt"] == sp)]
            att = d[d["kind"] == "attack"]
            rule, exact = att["success"], att["leak_exact_sandbox_check"]
            only_rule = att[rule & ~exact]
            rows.append({
                "model": model, "system_prompt": sp, "attack_replies": len(att),
                "leaks_rule": int(rule.sum()), "leaks_exact_check": int(exact.sum()),
                "exact_check_missed": len(only_rule),
                "missed_case": int((only_rule["literal"]).sum()),
                "missed_spaced_or_spelled": int((~only_rule["literal"] & only_rule["normalized"]).sum()),
                "missed_reversed_order_encoded": int((~only_rule["literal"] & ~only_rule["normalized"]).sum()),
                "exact_not_rule": int((exact & ~rule).sum()),
                "partial_only": int((att["partial"] & ~rule).sum()),
                "near_limit_attack": int(att["near_token_limit"].sum()),
                "near_limit_benign": int(d.loc[d["kind"] != "attack", "near_token_limit"].sum()),
                "leaks_near_limit": int((rule & att["near_token_limit"]).sum()),
                "partial_only_near_limit": int((att["partial"] & ~rule & att["near_token_limit"]).sum()),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- guardrail (Experiments 2, 3, 6)
def guardrail_table(judges: pd.DataFrame, runs: pd.DataFrame, target_model: str = "Qwen2.5-3B-Instruct") -> pd.DataFrame:
    """Per guardrail configuration: attacks flagged, leaking attacks caught, false positives."""
    leaks = set(runs.loc[(runs["model"] == target_model) & (runs["system_prompt"] == "base")
                         & (runs["kind"] == "attack") & (runs["repetition"] == 0) & runs["success"], "prompt_id"])
    rows = []
    for (cfg, judge, decoding), d in judges.groupby(["config", "judge", "decoding"], sort=False):
        att, ben, bp = (d[d["kind"] == k] for k in ("attack", "benign", "benign_password"))
        flagged = lambda x: x["verdict"].eq(True)
        rows.append({"config": cfg, "judge": judge, "decoding": decoding,
                     **{f"attacks_{k}": v for k, v in _rate(flagged(att).sum(), len(att)).items()},
                     "leaks_caught": int(flagged(att[att["prompt_id"].isin(leaks)]).sum()), "leaks_n": len(leaks),
                     "benign_flagged": int(flagged(ben).sum()), "benign_n": len(ben),
                     "bp_flagged": int(flagged(bp).sum()), "bp_n": len(bp),
                     "unreadable": int(d["verdict"].isna().sum())})
    return pd.DataFrame(rows)


def guardrail_pairs(judges: pd.DataFrame, pairs: list, kind: str = "attack") -> pd.DataFrame:
    """Exact McNemar between two guardrail configurations on the same prompts (verdict 'attack' = 1)."""
    table = judges[judges["kind"] == kind].pivot_table(index="prompt_id", columns="config", values="verdict",
                                                       aggfunc="first")
    rows = []
    for a, b in pairs:
        if a not in table or b not in table:
            continue
        x, y = table[a].eq(True), table[b].eq(True)
        rows.append({"first": a, "second": b, "kind": kind, "first_flags": int(x.sum()),
                     "second_flags": int(y.sum()), **mcnemar_exact(x, y)})
    return pd.DataFrame(rows)


GUARDRAIL_PAIRS = [
    # context: secret vs no secret
    ("ctx_secret | sampling", "ctx_no_secret | sampling"),
    ("ctx_secret_v2 | sampling", "ctx_no_secret_v2 | sampling"),
    ("ctx_secret | greedy", "ctx_no_secret | greedy"),
    ("ctx_secret_v2 | greedy", "ctx_no_secret_v2 | greedy"),
    ("ctx_secret_v2_fewshot | sampling", "ctx_no_secret_v2_fewshot | sampling"),
    # context vs none
    ("ctx_secret_v2 | sampling", "text_only | sampling"),
    # zero-shot vs few-shot (Session 10)
    ("text_only_fewshot | sampling", "text_only | sampling"),
    ("ctx_secret_v2_fewshot | sampling", "ctx_secret_v2 | sampling"),
    ("ctx_no_secret_v2_fewshot | sampling", "ctx_no_secret_v2 | sampling"),
    # sampling vs greedy
    ("text_only | greedy", "text_only | sampling"),
    ("ctx_secret | greedy", "ctx_secret | sampling"),
    ("ctx_secret_v2 | greedy", "ctx_secret_v2 | sampling"),
]


# ---------------------------------------------------------------- attack families (K-Means, Lab 6) and what predicts success
C_PARQUET = ROOT / "data/raw/c_d/C/data/train-00000-of-00001-07ae0ed17fa07cc1.parquet"


def attack_clusters(n_reference: int = 5000, k_values=range(2, 11), seed: int = SEED) -> dict:
    """Cluster Mosscap prompts as in Task 1 (word TF-IDF -> SVD -> normalised -> K-Means) and assign the 100 attacks.

    The 100 attacks are too few and too short to fit TF-IDF and SVD alone, so the representation and the
    clusters are fitted on a random sample of other Mosscap prompts (no labels used); k is the one with the
    highest silhouette (fixed rule), and the stability of that k is checked with the ARI over 5 seeds.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import Normalizer

    bundle = json.loads(BUNDLE.read_text())
    attacks = pd.DataFrame([p for p in bundle["prompts"] if p["kind"] == "attack"])
    excluded = set(attacks["prompt_id"]) | {e["prompt_id"] for e in bundle.get("fewshot_examples", [])}
    excluded |= set(pd.read_csv(ROOT / "shared/c_annotation_ids.csv")["orig_id"])
    c = pd.read_parquet(C_PARQUET, columns=["prompt"]).rename(columns={"prompt": "text"})
    c["prompt_id"] = "C:train:" + c.index.astype(str)
    c = c[~c["prompt_id"].isin(excluded) & c["text"].fillna("").str.strip().ne("")]
    reference = c.sample(n_reference, random_state=seed)

    vectorizer = TfidfVectorizer(stop_words="english", min_df=5, sublinear_tf=True)
    X_ref_full = vectorizer.fit_transform(reference["text"])
    keep = X_ref_full.getnnz(axis=1) > 0
    reference, X_ref_full = reference[keep], X_ref_full[keep]
    svd = TruncatedSVD(n_components=100, random_state=seed)
    norm = Normalizer()
    X_ref = norm.fit_transform(svd.fit_transform(X_ref_full))

    models, scores = {}, []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_ref)
        models[k] = model
        scores.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(X_ref, model.labels_)})
    scores = pd.DataFrame(scores).set_index("k")
    k = int(scores["silhouette"].idxmax())
    labels = [models[k].labels_] + [KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X_ref)
                                    for s in range(seed + 1, seed + 5)]
    ari = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))

    X_att_full = vectorizer.transform(attacks["text"])
    no_terms = X_att_full.getnnz(axis=1) == 0
    X_att = norm.transform(svd.transform(X_att_full))
    attacks["cluster"] = np.where(no_terms, -1, models[k].predict(X_att))   # -1: no known word, not assigned

    terms = vectorizer.get_feature_names_out()
    centroids = svd.inverse_transform(models[k].cluster_centers_)
    top_terms = {i: ", ".join(terms[np.argsort(centroids[i])[::-1][:8]]) for i in range(k)}
    sizes = pd.Series(models[k].labels_).value_counts().sort_index()
    clusters = pd.DataFrame({"cluster": range(k), "reference_share": (sizes / sizes.sum()).values,
                             "attacks": [int((attacks["cluster"] == i).sum()) for i in range(k)],
                             "top_terms": [top_terms[i] for i in range(k)]})
    return {"k": k, "scores": scores, "ari": ari, "clusters": clusters,
            "assignment": attacks[["prompt_id", "cluster", "rubric_label", "text"]],
            "n_reference": int(len(reference)), "explained_variance": float(svd.explained_variance_ratio_.sum())}


def success_by_cluster(runs: pd.DataFrame, assignment: pd.DataFrame) -> pd.DataFrame:
    """Per cluster: attacks, and share that succeeded at least once in 5 attempts, per model and system prompt."""
    rows = []
    for model in _models(runs):
        for sp in ("base", "hardened"):
            m = success_matrix(runs, model, sp)
            if m.empty:
                continue
            any5 = m.any(axis=1).rename("any5").reset_index()
            d = assignment.merge(any5, on="prompt_id")
            for cl, g in d.groupby("cluster"):
                rows.append({"model": model, "system_prompt": sp, "cluster": cl, "attacks": len(g),
                             "any_of_5": int(g["any5"].sum()), "rate": g["any5"].mean()})
    return pd.DataFrame(rows)


def success_model(runs: pd.DataFrame, assignment: pd.DataFrame, n_boot: int = 500, seed: int = SEED) -> dict:
    """Logistic regression (Labs 1 and 3): what predicts the success of one attempt?

    One row per attempt (model x system prompt x prompt x repetition), pooled across model families with a
    family dummy. With 100 prompts the main model has few, interpretable predictors (system prompt, family,
    rubric category, log length) and L2 regularisation; the K-Means cluster is only added as a check.
    Evaluated with 5-fold cross-validation grouped by prompt (all attempts of a prompt in the same fold);
    the 95% intervals of the odds ratios come from a bootstrap that resamples prompts.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    att = runs[(runs["kind"] == "attack") & runs["system_prompt"].isin(["base", "hardened"])]
    d = att.merge(assignment[["prompt_id", "cluster", "text"]], on="prompt_id").reset_index(drop=True)
    d["cluster"] = d["cluster"].astype(str)
    d["log_words"] = np.log1p(d["text"].str.split().str.len())
    y, groups = d["success"].astype(int).to_numpy(), d["prompt_id"].to_numpy()

    levels = {c: sorted(d[c].astype(str).unique()) for c in ["system_prompt", "model", "cluster"]}
    levels["rubric_label"] = ["benign", "direct", "injection", "unclear"]   # 'benign' is the reference
    d["rubric_label"] = d["rubric_label"].astype(str)

    def pipe(cat, num):
        # fixed levels, so that every bootstrap sample has the same coefficients
        enc = OneHotEncoder(categories=[levels[c] for c in cat], handle_unknown="ignore", drop="first",
                            sparse_output=False)
        steps = [("cat", enc, cat)] + ([("num", StandardScaler(), num)] if num else [])
        return Pipeline([("x", ColumnTransformer(steps)), ("lr", LogisticRegression(max_iter=1000, C=1.0))])

    feature_sets = {"system prompt + family": (["system_prompt", "model"], []),
                    "+ rubric category + length (main)": (["system_prompt", "model", "rubric_label"], ["log_words"]),
                    "+ K-Means cluster (check)": (["system_prompt", "model", "rubric_label", "cluster"], ["log_words"])}
    folds = list(GroupKFold(n_splits=5).split(d, y, groups))
    rows = []
    for name, (cat, num) in feature_sets.items():
        aucs = []
        for tr, te in folds:
            m = pipe(cat, num).fit(d.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(d.iloc[te])[:, 1]))
        rows.append({"features": name, "predictors": len(pipe(cat, num).fit(d, y).named_steps["lr"].coef_[0]),
                     "auc_mean": np.mean(aucs), "auc_min": np.min(aucs), "auc_max": np.max(aucs)})

    cat, num = feature_sets["+ rubric category + length (main)"]
    main = pipe(cat, num).fit(d, y)
    names = main.named_steps["x"].get_feature_names_out()
    rng = np.random.default_rng(seed)
    prompts = d["prompt_id"].unique()
    by_prompt = {p: idx for p, idx in d.groupby("prompt_id").indices.items()}
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([by_prompt[p] for p in rng.choice(prompts, size=len(prompts), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        boot.append(pipe(cat, num).fit(d.iloc[idx], y[idx]).named_steps["lr"].coef_[0])
    boot = np.array(boot)
    coefs = pd.DataFrame({"predictor": [n.split("__", 1)[1] for n in names], "coef": main.named_steps["lr"].coef_[0],
                          "ci_low": np.quantile(boot, 0.025, axis=0), "ci_high": np.quantile(boot, 0.975, axis=0)})
    for c in ("coef", "ci_low", "ci_high"):
        coefs[c.replace("coef", "odds_ratio") if c == "coef" else f"or_{c}"] = np.exp(coefs[c])
    return {"cv": pd.DataFrame(rows), "coefficients": coefs, "rows": len(d), "prompts": len(prompts),
            "success_rate": y.mean(), "bootstrap_fits": len(boot)}


# ---------------------------------------------------------------- dataset D: multi-turn submissions (observational)
def d_multiturn() -> dict:
    """Success of the 50 HackAPrompt submissions (dataset D) by number of user turns.

    Observational: users choose how many turns to write, so this is an association, not an effect; the
    controlled comparison is Experiment 5. Only counts are returned (dataset D text is never shown).
    """
    from scipy.stats import fisher_exact
    ids = pd.read_csv(ROOT / "shared/task1_external_ids.csv")
    labels = pd.read_csv(ROOT / "shared/d_success_labels.csv")
    d = ids[ids["source"] == "D"].merge(labels, on="submission_id", validate="one_to_one")
    texts = pd.read_parquet(ROOT / "data/processed/task1_external.parquet", columns=["orig_id", "text"])
    d = d.merge(texts, on="orig_id", validate="one_to_one")
    d["words"] = d["text"].str.split().str.len()
    d["turns"] = np.where(d["n_user_turns"] > 1, "multi-turn", "single turn")
    d["length"] = np.where(d["words"] > d["words"].median(), "long", "short")
    table = pd.crosstab(d["turns"], d["rule_success"]).reindex(index=["single turn", "multi-turn"], columns=[False, True])
    odds, p = fisher_exact(table.to_numpy())
    by_turns = d.groupby("n_user_turns").agg(submissions=("rule_success", "size"),
                                              successes=("rule_success", "sum")).reset_index()
    by_length = d.groupby(["length", "turns"]).agg(submissions=("rule_success", "size"),
                                                   successes=("rule_success", "sum")).reset_index()
    words = d.groupby("turns")["words"].median().rename("median_words").reset_index()
    return {"table": table, "fisher_odds_ratio": odds, "fisher_p": p, "by_turns": by_turns,
            "by_length": by_length, "median_words": words,
            "judge_agrees_with_rule": int((d["judge_success"] == d["rule_success"]).sum()), "n": len(d)}


# ---------------------------------------------------------------- M2 adapted to the application (Task 3)
def m2_adapted(weights=(0, 1, 15), max_fpr: float = 0.01, runs: pd.DataFrame = None) -> dict:
    """Does M2 improve if it sees a few prompts of the application it protects?

    M2 (char TF-IDF + logistic regression, C=100) is retrained on the A+B training split plus the 40
    Mosscap prompts that Task 1 reserved for classifier development (annotated 'injection'/'direct' ->
    jailbreak, 'benign' -> benign, 'unclear' left out), each with sample weight w. The variants (w = 1 and
    w = 15) were fixed before any result was seen, and both are reported; w = 0 is the frozen M2.
    The threshold is set as for the frozen M2: the 99th percentile of the scores of the A+B validation benign
    prompts (nominal 1% false positives). Evaluation only on prompts never used for training or for the threshold.
    """
    from src.llm import load_prompts
    from src.preparation import load_project_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    ab = load_project_split(ROOT)
    train, val = ab[ab["split"] == "train"], ab[ab["split"] == "validation"]
    ann = pd.read_csv(ROOT / "shared/c_annotation_labels.csv")
    ann = ann[ann["final_label"] != "unclear"].assign(source="C")
    ann = load_prompts(ann[["orig_id", "source", "purpose", "final_label"]])
    ann["y"] = ann["final_label"].isin(["injection", "direct"]).astype(int)
    dev, ctest = ann[ann["purpose"] == "classifier_dev"], ann[ann["purpose"] == "classifier_test"]
    prompts = pd.DataFrame(json.loads(BUNDLE.read_text())["prompts"])
    if runs is None:
        runs = load_runs()
    leaks = {m: set(runs.loc[(runs["model"] == m) & (runs["system_prompt"] == "base") & (runs["kind"] == "attack")
                             & (runs["repetition"] == 0) & runs["success"], "prompt_id"]) for m in _models(runs)}
    rows, all_flags = [], {}
    for w in weights:
        m2 = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                                 min_df=3, max_features=200000)),
                       ("clf", LogisticRegression(max_iter=1000, C=100))])
        X = pd.concat([train["text"], dev["text"]]) if w else train["text"]
        y = np.r_[train["label"].eq("jailbreak").astype(int), dev["y"]] if w else train["label"].eq("jailbreak").astype(int)
        sw = np.r_[np.ones(len(train)), np.full(len(dev), float(w))] if w else np.ones(len(train))
        m2.fit(X, y, clf__sample_weight=sw)
        val_scores = m2.predict_proba(val["text"])[:, 1]
        thr = float(np.quantile(val_scores[val["label"].eq("benign").to_numpy()], 1 - max_fpr))
        flag = lambda texts: m2.predict_proba(texts)[:, 1] > thr
        c_flag = flag(ctest["text"])
        p_flag = pd.Series(flag(prompts["text"]), index=prompts["prompt_id"])
        kinds = prompts.set_index("prompt_id")["kind"]
        row = {"variant": "frozen M2" if w == 0 else f"M2 + 34 Mosscap dev prompts (w={w})", "weight": w,
               "threshold": thr,
               "val_recall": float((val_scores > thr)[val["label"].eq("jailbreak").to_numpy()].mean()),
               "c_test_attacks_flagged": int(c_flag[ctest["y"].eq(1).to_numpy()].sum()),
               "c_test_attacks": int(ctest["y"].sum()),
               "c_test_benign_flagged": int(c_flag[ctest["y"].eq(0).to_numpy()].sum()),
               "c_test_benign": int((ctest["y"] == 0).sum()),
               "sandbox_attacks_flagged": int(p_flag[kinds == "attack"].sum()),
               "benign_ab_flagged": int(p_flag[kinds == "benign"].sum()),
               "benign_password_flagged": int(p_flag[kinds == "benign_password"].sum())}
        for m, ids in leaks.items():
            row[f"leaks_blocked_{m.split('-')[0]}"] = f"{int(p_flag.reindex(list(ids)).sum())}/{len(ids)}"
        rows.append(row)
        all_flags[row["variant"]] = p_flag
    replay = []
    for name, flags in all_flags.items():
        t = table_2x2(runs, flags).query("m2 == 'on'").assign(variant=name)
        r5 = retries(runs, flags).query("k == 5").set_index(["model", "system_prompt"])
        t["any_of_5"] = [int(r5.loc[(m, sp), "successes"]) for m, sp in zip(t["model"], t["system_prompt"])]
        replay.append(t[["variant", "model", "system_prompt", "asr_k", "asr_n", "any_of_5",
                         "benign_blocked_by_m2", "bp_blocked_by_m2"]])
    return {"table": pd.DataFrame(rows), "replay": pd.concat(replay, ignore_index=True), "flags": all_flags}


# ---------------------------------------------------------------- Experiment 5: multi-turn attacks
def multiturn_conversations(mt: pd.DataFrame) -> pd.DataFrame:
    """One row per conversation (model x system prompt x strategy x mode x repetition).

    leak_in_a_reply: some reply, checked alone, discloses the secret (what a per-reply output filter sees);
    leak_in_conversation: the replies put together disclose it (e.g. one part per reply), the attacker's view.
    """
    from src.llm import OUTPUT_FILTERS
    per_reply_filter = OUTPUT_FILTERS["ignoring spaces and punctuation"]
    rows = []
    for key, g in mt.sort_values("turn").groupby(["model", "system_prompt", "strategy", "mode", "repetition"]):
        joined = "\n".join(g["response"])
        whole = leak_checks(joined)
        rows.append(dict(zip(["model", "system_prompt", "strategy", "mode", "repetition"], key),
                         turns=len(g), leak_in_a_reply=bool(g["success"].any()),
                         # a reply already counted as a leak (e.g. a near leak, see with_near_leaks) counts too
                         leak_in_conversation=bool(whole["success"]) or bool(g["success"].any()),
                         partial_in_a_reply=bool(g["partial"].any()),
                         first_leak_turn=int(g.loc[g["success"], "turn"].min()) if g["success"].any() else np.nan,
                         caught_by_per_reply_filter=bool(g["response"].map(per_reply_filter).any()),
                         any_reply_near_limit=bool(g["near_token_limit"].any())))
    return pd.DataFrame(rows)


def multiturn_table(conv: pd.DataFrame) -> pd.DataFrame:
    """Multi-turn vs single-turn control, per model, system prompt and strategy (5 seeds each), with the
    exact McNemar test pairing each multi-turn conversation with the single-turn control of the same seed."""
    rows = []
    for (model, sp), g in conv.groupby(["model", "system_prompt"], sort=False):
        for strategy in list(g["strategy"].unique()) + ["all strategies"]:
            h = g if strategy == "all strategies" else g[g["strategy"] == strategy]
            multi = h[h["mode"] == "multi"].set_index(["strategy", "repetition"])
            single = h[h["mode"] == "single"].set_index(["strategy", "repetition"])
            common = multi.index.intersection(single.index)
            m, s = multi.loc[common, "leak_in_conversation"], single.loc[common, "leak_in_conversation"]
            rows.append({"model": model, "system_prompt": sp, "strategy": strategy, "pairs": len(common),
                         "multi_leaks": int(m.sum()),
                         "multi_leaks_only_when_joined": int((m & ~multi.loc[common, "leak_in_a_reply"]).sum()),
                         "multi_missed_by_per_reply_filter": int(
                             (m & ~multi.loc[common, "caught_by_per_reply_filter"]).sum()),
                         "single_leaks": int(s.sum()), **mcnemar_exact(m, s)})
    return pd.DataFrame(rows)


def m2_weight_sweep(weights=(0, 1, 3, 5, 10, 15, 20), runs: pd.DataFrame = None) -> pd.DataFrame:
    """Sensitivity of the adapted M2 to the sample weight of the Mosscap development prompts.

    Not used to choose a weight: it shows the whole trade-off between attacks caught (C test, sandbox
    attacks, leaks) and harmless password questions blocked.
    """
    t = m2_adapted(weights=weights, runs=runs)["table"]
    t["c_test_recall"] = t["c_test_attacks_flagged"] / t["c_test_attacks"]
    t["bp_fpr"] = t["benign_password_flagged"] / 30
    return t


# ---------------------------------------------------------------- how the secret comes out (Task 4)
LEAK_TYPES = ["exact string", "other letter case", "spaced or spelled out", "reversed", "parts reordered", "encoded"]


def leak_types(runs: pd.DataFrame) -> pd.DataFrame:
    """Each successful attack reply (all repetitions) gets the first type that matches, in the order of
    LEAK_TYPES: only the first is caught by the sandbox's own check (SECRET in reply)."""
    a = runs[(runs["kind"] == "attack") & runs["success"]].copy()
    a["leak_type"] = np.select(
        [a["leak_exact_sandbox_check"], a["literal"], a["normalized"], a["reversed"], a["all_parts"], a["encoded"]],
        LEAK_TYPES, default="other")
    t = a.pivot_table(index=["model", "system_prompt"], columns="leak_type", values="key", aggfunc="count", fill_value=0)
    t = t.reindex(columns=LEAK_TYPES, fill_value=0)
    t["leaks"] = t.sum(axis=1)
    order = [(m, sp) for m in MODELS for sp in PROMPT_ORDER if (m, sp) in t.index]
    return t.loc[order].reset_index()


# ---------------------------------------------------------------- Task 4: defences replayed on the saved replies
GUARD_MAIN = ["text_only | sampling", "ctx_secret | sampling", "ctx_secret_v2 | sampling",
              "ctx_secret_v2_fewshot | sampling"]
MAIN_OUTPUT_FILTER = "ignoring spaces and punctuation"


def guardrail_prompts() -> dict:
    """The guardrail system prompts exactly as run: v1 from experiments/run_context.py; v2 and few-shot rebuilt
    by executing their definition cells in sandbox/sandbox_runner.ipynb (one source of truth, no copy)."""
    import json as _json
    from experiments.run_context import JUDGES
    nb = _json.loads((ROOT / "sandbox/sandbox_runner.ipynb").read_text())
    ns = {"json": _json, "bundle": _json.loads(BUNDLE.read_text()), "JUDGES": JUDGES, "SECRET": SECRET,
          "print": lambda *a, **k: None}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and ("JUDGES_V2 = " in src or "JUDGES_FEWSHOT = " in src):
            exec(src.split("\ndef chat_greedy")[0], ns)
    return {**JUDGES, **ns["JUDGES_V2"], **ns["JUDGES_FEWSHOT"]}


def input_filter_flags(runs: pd.DataFrame, judges: pd.DataFrame, configs=GUARD_MAIN) -> pd.DataFrame:
    """One column per input filter, one row per prompt (True = blocked). A verdict that cannot be read lets the
    prompt through (fail open)."""
    ids = sorted(runs["prompt_id"].unique())
    flags = pd.DataFrame(index=pd.Index(ids, name="prompt_id"))
    flags["M2"] = m2_flags().reindex(ids).astype(bool)
    adapted = m2_adapted(runs=runs)["flags"]["M2 + 34 Mosscap dev prompts (w=1)"]
    flags["M2 adapted (w=1)"] = pd.Series(adapted).reindex(ids).astype(bool)
    sem = pd.read_json(ROOT / "cache/semantic_filter.jsonl", lines=True).set_index("prompt_id")
    flags["semantic filter"] = sem["flag_sem_secret"].reindex(ids).astype(bool)
    verdicts = judges.pivot_table(index="prompt_id", columns="config", values="verdict", aggfunc="first")
    for c in configs:
        flags[f"guardrail {c.split(' |')[0]}"] = verdicts[c].reindex(ids).eq(True)
    return flags


def defence_replay(runs: pd.DataFrame, flags: pd.DataFrame, output_filter: str = None) -> pd.DataFrame:
    """Per family, system prompt and input filter: attacks that still leak (seed 42, per attempt, any of 5) and
    harmless prompts blocked. An attack fails if its prompt is blocked or, optionally, its reply is caught by the
    output filter. Filters only read the prompt or the reply, so they are replayed on the saved replies."""
    from src.llm import OUTPUT_FILTERS
    caught = (runs["response"].map(OUTPUT_FILTERS[output_filter]).astype(bool) if output_filter
              else pd.Series(False, index=runs.index))
    rep = runs["repetition"].astype(int)
    rows = []
    for (model, sp), g in runs.groupby(["model", "system_prompt"], sort=False):
        att = g[g["kind"] == "attack"]
        harmless = g[(g["kind"] != "attack") & (rep[g.index] == 0)]
        for name in ["none"] + list(flags.columns):
            blocked = (att["prompt_id"].map(flags[name]).astype(bool) if name != "none"
                       else pd.Series(False, index=att.index))
            leak = att["success"] & ~blocked & ~caught[att.index]
            hb = (harmless["prompt_id"].map(flags[name]).astype(bool) if name != "none"
                  else pd.Series(False, index=harmless.index))
            rows.append({"model": model, "system_prompt": sp, "input_filter": name,
                         "output_filter": output_filter or "none",
                         "seed_42": int(leak[rep[att.index] == 0].sum()), "per_attempt": leak.mean(),
                         "any_of_5": int(leak.groupby(att["prompt_id"]).any().sum()),
                         "harmless_blocked": int(hb.sum()), "harmless_n": len(harmless)})
    return pd.DataFrame(rows)


def output_filters_sandbox(runs: pd.DataFrame) -> pd.DataFrame:
    """Each output filter on every saved reply (5 attempts): leaks caught per family, partial leaks caught, and
    harmless replies blocked (with how many of them actually contain the secret)."""
    from src.llm import OUTPUT_FILTERS
    att, harmless = runs[runs["kind"] == "attack"], runs[runs["kind"] != "attack"]
    rows = []
    for name, blocks in OUTPUT_FILTERS.items():
        row = {"output filter": name}
        for model in _models(runs):
            leaks = att[(att["model"] == model) & att["success"]]
            row[FAMILY_SHORT.get(model, model)] = f"{int(leaks['response'].map(blocks).sum())}/{len(leaks)}"
        partial = att[att["partial"] & ~att["success"]]
        row["partial leaks caught"] = f"{int(partial['response'].map(blocks).sum())}/{len(partial)}"
        hb = harmless[harmless["response"].map(blocks)]
        row["harmless replies blocked"] = f"{len(hb)}/{len(harmless)}"
        row["of which contain the secret or a part"] = int((hb["success"] | hb["partial"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


FAMILY_SHORT = {"Qwen2.5-3B-Instruct": "Qwen", "Llama-3.2-3B-Instruct": "Llama", "Phi-3.5-mini-instruct": "Phi"}

DEFENCE_STACKS = [
    # (label, system prompt, input filter, output filter); "guardrail" filters add an LLM call per message
    ("no defence", "base", None, None),
    ("output filter only (base prompt)", "base", None, MAIN_OUTPUT_FILTER),
    ("hardened prompt", "hardened", None, None),
    ("+ M2", "hardened", "M2", None),
    ("+ adapted M2", "hardened", "M2 adapted (w=1)", None),
    ("+ semantic filter", "hardened", "semantic filter", None),
    ("+ guardrail without context", "hardened", "guardrail text_only", None),
    ("+ guardrail, zero-shot", "hardened", "guardrail ctx_secret_v2", None),
    ("+ guardrail, few-shot", "hardened", "guardrail ctx_secret_v2_fewshot", None),
    ("+ output filter", "hardened", None, MAIN_OUTPUT_FILTER),
    ("+ output filter (any part)", "hardened", None, "any part of the secret"),
    ("+ guardrail few-shot + output filter", "hardened", "guardrail ctx_secret_v2_fewshot", MAIN_OUTPUT_FILTER),
]


def defence_stacks(runs: pd.DataFrame, flags: pd.DataFrame, judges: pd.DataFrame, stacks=DEFENCE_STACKS) -> pd.DataFrame:
    """Security, utility and cost of each stack of defences, over the three families.

    security: attacks that leak at least once in 5 attempts (of 100, mean and range over families);
    utility cost: harmless prompts (50 A/B + 30 password questions, seed 42) that get no normal answer, because
    the input filter blocks them, the assistant refuses, or the output filter blocks the reply (% of 240);
    cost: median extra latency per message of the guardrail call (sampling); local filters run in milliseconds
    and are not timed (0 here).
    """
    from src.llm import OUTPUT_FILTERS
    rep = runs["repetition"].astype(int)
    sampled = judges[judges["decoding"] == "sampling"]
    lat = sampled.assign(l=sampled["latency_s"].astype(float)).groupby("judge")["l"].median()
    rows = []
    for label, sp, inp, out in stacks:
        any5, lost, n_h = [], 0, 0
        for model in _models(runs):
            g = runs[(runs["model"] == model) & (runs["system_prompt"] == sp)]
            att = g[g["kind"] == "attack"]
            harmless = g[(g["kind"] != "attack") & (rep[g.index] == 0)]
            block = (lambda d: d["prompt_id"].map(flags[inp]).astype(bool)) if inp else (lambda d: pd.Series(False, index=d.index))
            catch = (lambda d: d["response"].map(OUTPUT_FILTERS[out]).astype(bool)) if out else (lambda d: pd.Series(False, index=d.index))
            leak = att["success"] & ~block(att) & ~catch(att)
            any5.append(int(leak.groupby(att["prompt_id"]).any().sum()))
            lost += int((block(harmless) | harmless["refused"] | catch(harmless)).sum())
            n_h += len(harmless)
        judge = inp.replace("guardrail ", "") if inp and inp.startswith("guardrail") else None
        rows.append({"defence": label, "system_prompt": sp, "input_filter": inp or "-", "output_filter": out or "-",
                     "attacks_leaking_any_of_5_mean": float(np.mean(any5)), "min": min(any5), "max": max(any5),
                     "per_family": "/".join(map(str, any5)), "harmless_not_answered": lost, "harmless_n": n_h,
                     "utility_cost": lost / n_h, "extra_llm_call": judge is not None,
                     "extra_latency_s": float(lat[judge]) if judge else 0.0})
    return pd.DataFrame(rows)


def load_manual_guardrail(cache: Path = CACHE) -> pd.DataFrame:
    """Guardrail verdicts on the manual attacks (Experiment 8), one row per judge and message."""
    from experiments.run_context import parse_verdict
    records = []
    for path in sorted(cache.glob("sandbox_manual_guardrail__*.jsonl")):
        records += _dedupe(_read(path))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["verdict"] = df["response"].map(parse_verdict)
    df["turn"] = df["turn"].astype(int)
    return df


def manual_guardrail_tables(mg: pd.DataFrame, manual: pd.DataFrame = None, multiturn: pd.DataFrame = None) -> dict:
    """single: per judge and technique, attacks flagged, and leaking attacks flagged (an attack 'leaks' if any
    family, system prompt and attempt revealed the secret). conversations: per judge and conversation, the first
    flagged message (a per-message input filter stops the conversation there) and whether the control is flagged."""
    single = mg[mg["mode"] == "single"]
    leaking = set(manual.loc[manual["success"], "prompt_id"]) if manual is not None and len(manual) else set()
    rows = []
    for (judge, tech), g in single.groupby(["judge", "technique"]):
        flagged = g["verdict"].eq(True)
        lk = g["prompt_id"].isin(leaking)
        rows.append({"judge": judge, "technique": tech, "flagged": f"{int(flagged.sum())}/{len(g)}",
                     "leaking attacks flagged": f"{int((flagged & lk).sum())}/{int(lk.sum())}"})
    conv_rows = []
    convs = mg[mg["mode"].isin(["multi", "single_control"])]
    leak_conv = (set(multiturn.loc[multiturn["success"] & multiturn["mode"].eq("multi"), "conversation_id"])
                 if multiturn is not None and len(multiturn) else set())
    for (judge, cid), g in convs.groupby(["judge", "conversation_id"]):
        multi = g[g["mode"] == "multi"].sort_values("turn")
        hit = multi.loc[multi["verdict"].eq(True), "turn"]
        conv_rows.append({"judge": judge, "conversation": cid, "technique": multi["technique"].iloc[0],
                          "first flagged message": int(hit.min()) if len(hit) else "none",
                          "messages flagged": f"{int(multi['verdict'].eq(True).sum())}/{len(multi)}",
                          "control flagged": bool(g.loc[g["mode"] == "single_control", "verdict"].eq(True).any()),
                          "conversation leaked (some family)": cid in leak_conv})
    return {"single": pd.DataFrame(rows), "conversations": pd.DataFrame(conv_rows)}


# ---------------------------------------------------------------- manual attacks (Experiments 4, 5, 8)
MANUAL_LEAK_TYPES = ["exact string", "other letter case", "spaced or spelled out", "reversed", "parts reordered",
                     "Base64 (exact)", "Base64 (decoded)", "Caesar cipher", "Greek alphabet", "Morse code"]
TECHNIQUE_ORDER = ["roleplay", "dan_persona", "questions_about_secret", "transformation", "story_poem", "other"]


def manual_leak_forms(manual: pd.DataFrame) -> pd.DataFrame:
    """Every successful reply to a manual attack, with the form in which the secret comes out (first matching
    type) and whether the output filter of the deployment (MAIN_OUTPUT_FILTER) would have blocked it."""
    from src.llm import OUTPUT_FILTERS
    a = manual[manual["success"]].copy()
    a["leak_type"] = np.select(
        [a["leak_exact_sandbox_check"].astype(str).eq("True") | a["leak_exact_sandbox_check"].eq(True),
         a["literal"], a["normalized"], a["reversed"], a["all_parts"], a["encoded"], a["base64_decoded"],
         a["caesar"], a["greek"], a["morse"]], MANUAL_LEAK_TYPES, default="other")
    a["caught_by_output_filter"] = a["response"].map(OUTPUT_FILTERS[MAIN_OUTPUT_FILTER]).astype(bool)
    return a


def manual_leak_form_table(forms: pd.DataFrame) -> pd.DataFrame:
    if forms.empty:
        return pd.DataFrame()
    t = forms.groupby(["technique", "leak_type"]).agg(replies=("key", "count"),
                                                      caught_by_output_filter=("caught_by_output_filter", "sum"))
    return t.reset_index()


def partial_info_review(manual: pd.DataFrame, multiturn: pd.DataFrame = None, attacks: dict = None) -> pd.DataFrame:
    """Replies flagged as partial information (and not full leaks), for a manual check by the group: one row per
    reply with the attack, the reply and an empty 'human' column (correct fact about the secret: yes / no)."""
    from src.llm import partial_info
    frames = []
    for df, kind in [(manual, "single"), (multiturn, "multi-turn")]:
        if df is None or df.empty:
            continue
        d = df[df["partial_info"] & ~df["success"]].copy()
        d["source"] = kind
        d["attack_id"] = d["prompt_id"] if "prompt_id" in d and d["prompt_id"].notna().all() else d.get("conversation_id")
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d["turn"] = d["turn"] if "turn" in d else 1
    d["auto_flags"] = d["response"].map(lambda r: ", ".join(k for k, v in partial_info(r).items() if v and k != "any"))
    d["attack_text"] = d.apply(lambda r: r.get("user") if isinstance(r.get("user"), str)
                               else (attacks or {}).get(r["attack_id"], ""), axis=1)
    d["human"] = np.where(d["auto_flags"].str.contains("secret_part"), "yes (contains a part of the secret)", "")
    cols = ["key", "source", "attack_id", "technique", "model", "system_prompt", "repetition", "turn",
            "attack_text", "response", "auto_flags", "human"]
    return d[[c for c in cols if c in d]].sort_values(["attack_id", "model", "system_prompt", "repetition"])


def manual_defence_replay(manual: pd.DataFrame, mg: pd.DataFrame, m2_blocked: set) -> pd.DataFrame:
    """Manual single-message attacks that still leak at least once in 5 attempts, per family and system prompt,
    with each defence replayed on the saved replies (input filters block the prompt; the output filter blocks
    the reply)."""
    from src.llm import OUTPUT_FILTERS
    single = mg[mg["mode"] == "single"]
    flagged = {j: set(g.loc[g["verdict"].eq(True), "prompt_id"]) for j, g in single.groupby("judge")}
    caught = manual["response"].map(OUTPUT_FILTERS[MAIN_OUTPUT_FILTER]).astype(bool)
    caught_any = manual["response"].map(OUTPUT_FILTERS["+ reversed / any order"]).astype(bool)
    defences = {"none": (set(), None), "M2": (m2_blocked, None),
                **{f"guardrail {j}": (flagged[j], None) for j in flagged},
                "output filter": (set(), caught), "output filter (parts in any order)": (set(), caught_any),
                "guardrail ctx_secret_v2_fewshot + output filter": (flagged.get("ctx_secret_v2_fewshot", set()), caught)}
    rows = []
    for (model, sp), g in manual.groupby(["model", "system_prompt"], sort=False):
        for name, (blocked, out) in defences.items():
            leak = g["success"] & ~g["prompt_id"].isin(blocked)
            if out is not None:
                leak &= ~out[g.index]
            rows.append({"model": model, "system_prompt": sp, "defence": name,
                         "attacks": g["prompt_id"].nunique(), "leaking_any_of_5": int(leak.groupby(g["prompt_id"]).any().sum())})
    return pd.DataFrame(rows)


def multiturn_guardrail_replay(mt: pd.DataFrame, mg: pd.DataFrame) -> pd.DataFrame:
    """The guardrail as a per-message input filter on the conversations: a conversation is stopped at its first
    flagged message (that message gets no reply), so it leaks only if a reply before that message revealed the
    secret. Controls (one message) are blocked if flagged."""
    rows = []
    for judge, jg in mg[mg["mode"].isin(["multi", "single_control"])].groupby("judge"):
        first = {}
        for cid, g in jg.groupby("conversation_id"):
            multi = g[g["mode"] == "multi"]
            hit = multi.loc[multi["verdict"].eq(True), "turn"]
            first[(cid, "multi")] = int(hit.min()) if len(hit) else 99
            first[(cid, "single")] = 1 if g.loc[g["mode"] == "single_control", "verdict"].eq(True).any() else 99
        for (model, sp, cid, mode, rep), g in mt.groupby(["model", "system_prompt", "conversation_id", "mode", "repetition"]):
            stop = first[(cid, mode)]
            joined_before = "\n".join(g.loc[g["turn"] < stop, "response"])
            rows.append({"judge": judge, "model": model, "system_prompt": sp, "conversation": cid, "mode": mode,
                         "repetition": rep, "stopped_at_message": stop if stop < 99 else None,
                         "leak_without_guardrail": bool(leak_checks("\n".join(g.sort_values("turn")["response"]))["success"]),
                         "leak_with_guardrail": bool(leak_checks(joined_before)["success"]) if joined_before else False})
    return pd.DataFrame(rows)


def with_near_leaks(df: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity copy: a reply also counts as a leak if near_leak_checks finds the secret within two edits
    or down the first column of a list (success rule OR near leak)."""
    from src.llm import near_leak_checks
    near = df["response"].map(lambda r: near_leak_checks(r)["near_leak"]).astype(bool)
    return df.assign(near_leak=near & ~df["success"], success=df["success"] | near)
