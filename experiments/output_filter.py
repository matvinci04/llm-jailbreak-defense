"""Task 4 nucleus block 4: output filters on the answers already saved by the 2x2 (no model calls).

Run from the repository root:  python experiments/output_filter.py

An output filter checks the model's answer before it reaches the user and blocks it if it
contains the secret. We compare filters of increasing strength, from an exact string match to
our full success rule and to a filter that blocks any part of the secret, on every saved answer
of the 2x2 (temperature 0 and, if present, the temperature-0.7 check). The input filter is off,
so every answer is one that actually reached the model.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm import load_cached_results, output_filter_table  # noqa: E402

for cache_name in ["2x2.jsonl", "2x2_t07.jsonl"]:
    path = ROOT / "cache" / cache_name
    if not path.exists():
        continue
    results = load_cached_results(path)
    for (model, temperature, system_key), group in results.groupby(["model", "temperature", "system_prompt"]):
        print(f"\n=== {cache_name} | {model} | temperature {temperature} | system prompt {system_key} "
              f"| {len(group)} answers")
        print(output_filter_table(group).to_string(index=False))
