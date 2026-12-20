# Jailbreaking and defending LLMs

**AI for Security 2026-27 · Politecnico di Milano · group project**
Davide Serdoz, Matteo Macchi, Mattia Vinci

Can a classifier trained on public jailbreaks protect an LLM application, or do the defences that work need to know what the application protects? We follow one chain through four tasks: public jailbreak datasets → detectors trained on them → a chatbot that holds a secret, attacked with prompts written by real players and with attacks we wrote by hand → defences before and after the model.

![Project overview](figures/architecture.png)

The full analysis, with every table, figure and output saved, is in **[`AI4S_project.ipynb`](AI4S_project.ipynb)**.

## Main findings

| Question | Result |
|---|---|
| Is the original train/test split of B clean? | No: 42 test prompts have a near-duplicate (cosine ≥ 0.90) in train, so we split A+B by near-duplicate group |
| What types of jailbreak exist? | Four template families (role-play pretexts, instruction overrides, DAN personas, a multiple-choice template); Mosscap prompts fall mostly into overrides, Pliny submissions into DAN personas |
| Which detector is best? | Logistic regression on word or character n-grams: test PR-AUC 0.958 and 0.960, ahead of sentence embeddings and Prompt Guard 2 |
| Does it generalise? | Trained on B and tested on A, PR-AUC drops to 0.68–0.73. At a 1% false-positive rate it finds 8 of 54 annotated Mosscap attacks and **none of the 14 successful Pliny attempts** |
| How often does the secret leak from a running LLM? | First attempt 25–33% of 100 Mosscap prompts (Qwen2.5-3B, Llama-3.2-3B, Phi-3.5-mini); within 5 attempts 48–57% |
| Does a hardened system prompt help? | First attempt 6–7%, within 5 attempts 8–19%; the rule that lists what counts as revealing does most of the work |
| Do hand-written attacks work better? | Yes: 71–83% leak within 5 attempts with the base prompt. The models quote the secret before transforming it; fiction survives a rule that forbids it |
| Does a secret-specific output filter help? | It is the cheapest strong layer (526 of 535 counted leaks, no false positives), but one wrong letter defeats it |
| Best combination here? | Hardened prompt + output filter on any part of the secret: no leaks, also counting misspelled ones, with no extra model call — because the secret is made of rare tokens. With a few-shot LLM guardrail and a normalising filter: 0.3 leaking prompts per model, +2 s per message |

**Take-away:** a detector trained on public jailbreaks learns their *style*, not the *intent* of an attack. Defences that know the application (an explicit system prompt, an output filter, a context-aware guardrail) work better, and only layers that fail on different attacks get close to zero.

## Methods in brief

- **Data:** A ([rogue-security/prompt-injections-benchmark](https://huggingface.co/datasets/rogue-security/prompt-injections-benchmark), gated) and B ([jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification)) merged into 6,306 prompts, pinned to fixed revisions (`shared/dataset_revisions.json`) and split 60/20/20 by near-duplicate group (StratifiedGroupKFold). External sets: C, [Lakera/mosscap_prompt_injection](https://huggingface.co/datasets/Lakera/mosscap_prompt_injection), 120 prompts annotated by three of us with a written rubric; D, [hackaprompt/Pliny_HackAPrompt_Dataset](https://huggingface.co/datasets/hackaprompt/Pliny_HackAPrompt_Dataset) (gated), 50 submissions of `pliny_11_challenge`.
- **Task 1:** length and vocabulary by source and class; K-Means on TF-IDF + SVD, with silhouette and stability (ARI) checks.
- **Task 2:** baselines (length, keyword list), TF-IDF + logistic regression (words, characters), Naive Bayes, MiniLM and GloVe embeddings (logistic regression, XGBoost), Prompt Guard 2. Grouped cross-validation, PR-AUC and recall at a 1% false-positive rate, cross-source evaluation, one final test with bootstrap intervals.
- **Tasks 3–4:** the course sandbox (Colab T4, temperature 0.7, 5 attempts per attack, seeds 42–46) with a synthetic secret. Defences: a hardened system prompt (with ablation), the Task 2 classifier (frozen and adapted), a semantic filter, an LLM guardrail (Qwen2.5-7B, 4-bit, zero-/few-shot, with and without context) and output filters. Statistics: Wilson intervals, exact McNemar tests, cluster bootstrap over prompts, Holm correction.
- **No attack was written or adapted by an LLM.** The 24 manual attacks and 3 conversations (`experiments/manual_attacks.csv`) were written by the group before seeing any reply, and frozen before running.

## Repository

```
AI4S_project.ipynb        the delivered notebook, with all outputs
00_data_prep.ipynb        pins the datasets and builds the group-aware split (only producer of shared/)
src/                      shared code: data loading, models, success rule, filters, statistics, analysis, plots
experiments/              sampling, annotation, judge and filter scripts; manual attacks; annotation rubric
sandbox/sandbox_runner.ipynb   the experiments run in the course sandbox on Colab
shared/                   ID-only manifests, labels and flags (no dataset text)
figures/                  project overview figure
```

## Data and reproducibility

- **No dataset text is redistributed here.** `shared/` holds only IDs, groups, splits and labels; texts of the gated datasets A and D never appear in the notebook outputs. To rerun, accept the licences of A and D on Hugging Face, log in (`hf auth login`) and run `00_data_prep.ipynb` and the `experiments/prepare_*.py` scripts, which rebuild the local `data/` folder at the pinned revisions.
- **The LLM replies are not included.** The notebook reads replies generated in the sandbox and saved locally (`cache/`); they are not published because some quote gated prompts. The notebook is therefore meant to be read with its saved outputs; regenerating the replies requires running `sandbox/sandbox_runner.ipynb` on a GPU.
- Python 3.12, packages in `requirements.txt`. One seed (42) fixes every random choice.

## Limitations

Small samples (100 attack prompts, wide intervals), three small models, one synthetic secret made of rare tokens (easy to filter in the output), static attacks, and a success rule that undercounts misspelled leaks (reported separately as a sensitivity check). See sections 3.10 and 4.9 of the notebook.

## Acknowledgements

Course *AI for Security*, Politecnico di Milano: the LLM experiments use the course sandbox notebook provided by the teaching staff. Datasets by their respective authors (links above).

## License

Code: MIT (see `LICENSE`). Datasets keep their own licences and are not included.
