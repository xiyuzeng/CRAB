"""Summarize per-question correctness from an experiments.run JSONL result.

Usage: python -m experiments.report_accuracy --input experiments/results/run.jsonl
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _config(row):
    """Keep runs with different evaluation settings in separate groups."""
    return (
        row["source"], row["method"], tuple(row["models"]),
        row.get("budget"), row.get("prompt_style"),
        row.get("score_threshold"), row.get("manifest_sha256"),
        row.get("short_window"), row.get("long_window"),
        json.dumps(row.get("thresholds"), sort_keys=True),
        json.dumps(row.get("ablation"), sort_keys=True),
    )


def summarize(path):
    groups = defaultdict(lambda: defaultdict(dict))
    run_ids = set()
    for line_number, line in enumerate(Path(path).open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        run_id = row["run_id"]
        if run_id in run_ids:
            raise ValueError(f"Duplicate run_id {run_id} on line {line_number}")
        run_ids.add(run_id)
        correct = row["result"]["correct"]
        if type(correct) is not bool:
            raise ValueError(f"Missing or non-Boolean correct on line {line_number}")
        answers = groups[_config(row)][row["seed"]]
        sample_id = row["sample_id"]
        if sample_id in answers:
            raise ValueError(f"Duplicate sample {sample_id} for one setting and seed")
        answers[sample_id] = correct

    summaries = []
    for config, seeds in sorted(groups.items(), key=lambda item: str(item[0])):
        source, method, models, budget, prompt_style, score_threshold, manifest_hash, \
            short_window, long_window, thresholds, ablation = config
        per_seed = []
        for seed, answers in sorted(seeds.items()):
            n = len(answers)
            hits = sum(answers.values())
            per_seed.append({"seed": seed, "correct": hits, "total": n,
                             "accuracy": hits / n})
        sample_sets = [set(answers) for answers in seeds.values()]
        same_questions = all(ids == sample_sets[0] for ids in sample_sets[1:])
        accuracies = [item["accuracy"] for item in per_seed]
        summaries.append({
            "source": source, "method": method, "models": list(models),
            "budget": budget, "prompt_style": prompt_style,
            "score_threshold": score_threshold, "manifest_sha256": manifest_hash,
            "short_window": short_window, "long_window": long_window,
            "thresholds": json.loads(thresholds), "ablation": json.loads(ablation),
            "per_seed": per_seed, "same_questions_across_seeds": same_questions,
            "mean_accuracy": statistics.mean(accuracies) if same_questions else None,
            "sample_std_accuracy": (statistics.stdev(accuracies)
                                    if same_questions and len(accuracies) > 1 else None),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="JSONL written by python -m experiments.run")
    parser.add_argument("--output", type=Path, help="Optional summary JSON path")
    args = parser.parse_args()
    report = summarize(args.input)
    for item in report:
        label = f"{item['source']} {item['method']} {item['models']}"
        for seed in item["per_seed"]:
            print(f"{label} seed={seed['seed']} "
                  f"accuracy={seed['correct']}/{seed['total']} "
                  f"({seed['accuracy']:.2%})")
        if len(item["per_seed"]) > 1:
            if item["same_questions_across_seeds"]:
                print(f"{label} mean±sample_std="
                      f"{item['mean_accuracy']:.2%}±{item['sample_std_accuracy']:.2%}")
            else:
                print(f"{label} question sets differ; no cross-seed summary")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
