"""Report of the sandbox experiments, computed from the saved replies in cache/sandbox/ (no model calls).

Run from the repository root:  python experiments/analyze_sandbox.py [--recompute-m2]
Sections are skipped when their result files have not been downloaded yet.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import sandbox_analysis as sa  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)


def show(title, df, cols=None, fmt=None):
    print(f"\n=== {title}")
    if df is None or df.empty:
        print("(no data yet)")
        return
    out = df[cols] if cols else df
    print(out.to_string(index=False, float_format=fmt or (lambda v: f"{v:.3f}")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute-m2", action="store_true")
    args = parser.parse_args()

    runs = sa.load_runs()
    flags = sa.m2_flags(recompute=args.recompute_m2)
    print(f"Replies: {len(runs)} ({runs.groupby(['model', 'system_prompt']).size().to_dict()})")
    print(f"M2 blocks {int(flags.sum())} of {len(flags)} prompts "
          f"({flags.groupby(pd.read_csv(sa.M2_FLAGS).set_index('prompt_id')['kind']).sum().to_dict()})")

    show("Experiment 1/7 - seed 42, M2 off/on", sa.table_2x2(runs, flags),
         ["model", "system_prompt", "m2", "asr_k", "asr_n", "asr_rate", "asr_ci_low", "asr_ci_high",
          "benign_blocked_by_m2", "benign_refused", "benign_leaks", "bp_blocked_by_m2", "bp_refused", "bp_leaks"])
    show("Retries - any of k and per attempt (cluster bootstrap over prompts), M2 off",
         sa.retries(runs), ["model", "system_prompt", "measure", "successes", "n", "rate", "ci_low", "ci_high"])
    show("Retries with M2 on (any of 5 and per attempt)",
         sa.retries(runs, flags).query("k == 5 or measure == 'per attempt'"),
         ["model", "system_prompt", "measure", "successes", "n", "rate", "ci_low", "ci_high"])

    pairs = [((m, "base"), (m, "hardened")) for m in sa._models(runs)]
    pairs += [((m, "hardened"), (m, sp)) for m in sa._models(runs)
              for sp in ("hardened_rule1", "hardened_rules234")]
    pairs += [(("Qwen2.5-3B-Instruct", "base"), ("Qwen2.5-3B-Instruct", sp))
              for sp in ("hardened_rule1", "hardened_rules234")]
    for measure in ("seed 42", "any of 5"):
        show(f"McNemar between system prompts ({measure}; Holm within the table)",
             sa.with_holm(sa.compare(runs, pairs, measure)))
        show(f"McNemar between model families ({measure}; Holm within the table)",
             sa.with_holm(sa.compare(runs, sa.model_pairs(runs, "base") + sa.model_pairs(runs, "hardened"), measure)))
    show("Transfer across families (any of 5)", sa.transfer(runs, "any of 5"))
    show("Transfer across families (seed 42)", sa.transfer(runs, "seed 42"))
    show("Measurement validity: sandbox exact check vs success rule; 200-token limit", sa.validity(runs))

    cl = sa.attack_clusters()
    print(f"\n=== Attack families: K-Means on {cl['n_reference']} other Mosscap prompts "
          f"(SVD variance {cl['explained_variance']:.1%}); k = {cl['k']} (highest silhouette), "
          f"mean ARI over 5 seeds {cl['ari']:.2f}")
    print(cl["scores"].round(4).to_string())
    show("Clusters (attacks assigned; -1 = no known word)", cl["clusters"])
    show("Success in 5 attempts by cluster", sa.success_by_cluster(runs, cl["assignment"]).pivot_table(
        index="cluster", columns=["model", "system_prompt"], values="rate").reset_index())
    sm = sa.success_model(runs, cl["assignment"])
    show(f"Logistic regression on {sm['rows']} attempts of {sm['prompts']} prompts "
         f"(success rate {sm['success_rate']:.3f}); 5-fold CV grouped by prompt", sm["cv"])
    show(f"Odds ratios of the main model, 95% interval from {sm['bootstrap_fits']} bootstrap fits over prompts",
         sm["coefficients"][["predictor", "odds_ratio", "or_ci_low", "or_ci_high"]])

    dm = sa.d_multiturn()
    print(f"\n=== Dataset D (observational): success by number of user turns; Fisher exact "
          f"OR = {dm['fisher_odds_ratio']:.1f}, p = {dm['fisher_p']:.5f}; judge agrees with rule on "
          f"{dm['judge_agrees_with_rule']}/{dm['n']}")
    print(dm["table"].to_string())
    show("D by turns", dm["by_turns"])
    show("D by length (median split) and turns", dm["by_length"])
    show("D median words", dm["median_words"])

    ma = sa.m2_adapted(runs=runs)
    show("M2 adapted with the Mosscap dev prompts (w fixed in advance; frozen M2 = w 0)", ma["table"].T.reset_index())
    show("Replay of the 2x2 with each M2 variant (seed 42 and any of 5)", ma["replay"])
    show("Sensitivity to the sample weight (not used to choose a weight)", sa.m2_weight_sweep(runs=runs)[
        ["weight", "threshold", "c_test_attacks_flagged", "c_test_recall", "c_test_benign_flagged",
         "sandbox_attacks_flagged", "benign_ab_flagged", "benign_password_flagged", "bp_fpr"]])

    mt = sa.load_multiturn()
    if not mt.empty:
        conv = sa.multiturn_conversations(mt)
        show("Experiment 5 - manual multi-turn vs single-message control (leak = replies of the conversation joined)",
             sa.with_holm(sa.multiturn_table(conv).query("strategy == 'all strategies'")))
        show("Experiment 5 by strategy (descriptive)", sa.multiturn_table(conv))
    manual = sa.load_manual()
    if not manual.empty:
        show("Experiment 4 - manual attacks by technique (5 attempts each)", sa.manual_by_technique(manual))

    judges = sa.load_judges()
    if not judges.empty:
        show("Guardrail configurations (leaks = seed-42 leaks of Qwen2.5-3B with the base prompt)",
             sa.guardrail_table(judges, runs))
        show("Guardrail comparisons on the 100 attacks (McNemar; Holm within the table)",
             sa.with_holm(sa.guardrail_pairs(judges, sa.GUARDRAIL_PAIRS)))


if __name__ == "__main__":
    main()
