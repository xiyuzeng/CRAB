"""HotpotQA prompt and diagnostic metrics for native SAFE runs.

The prompt never uses the reference answer.  Metrics are recorded alongside the
existing strict checker so a new run cannot silently change the old score.
"""

import re
import string
import argparse
import json
from collections import Counter
from pathlib import Path


PROMPT_STYLE = "hotpot_concise_v1"


def hotpot_prompt(question, context):
    return (
        "Answer the multi-hop question using the context below. Find the relevant "
        "facts across passages, then give a brief explanation (at most three sentences). "
        "Do not repeat the context. End with one short final answer on its own line "
        "in the exact form \\boxed{answer}.\n"
        f"Question: {question}\nContext:\n{context}\nAnswer:"
    )


def normalize_answer(value):
    """HotpotQA/SQuAD-style normalization for English answer scoring."""
    value = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def hotpot_scores(prediction, reference):
    pred = normalize_answer(prediction)
    gold = normalize_answer(reference)
    em = float(pred == gold)
    pred_tokens, gold_tokens = pred.split(), gold.split()
    if not pred_tokens or not gold_tokens:
        return em, float(pred_tokens == gold_tokens)
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if not common:
        return em, 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return em, 2 * precision * recall / (precision + recall)


def extract_choice(output):
    """Read the final A-D choice from the official SAFE CoT prompt."""
    patterns = (
        r"\\boxed\s*\{\s*([A-D])\s*\}",
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s*\(?\s*([A-D])\s*\)?(?=\W|$)",
        r"(?:^|\n)\s*\(?([A-D])\)?\s*[.。]?\s*$",
    )
    matches = [match for pattern in patterns for match in re.finditer(
        pattern, output, re.IGNORECASE | re.MULTILINE)]
    return max(matches, key=lambda match: match.start()).group(1).upper() if matches else ""


def answer_diagnostics(output, answer, reference, context, num_tokens, budget):
    em, f1 = hotpot_scores(answer, reference)
    return {
        "hotpot_em": em,
        "hotpot_f1": f1,
        "has_boxed_answer": bool(re.search(r"\\boxed\s*\{", output)),
        "budget_reached": num_tokens >= budget,
        "reference_literal_in_context": (
            bool(normalize_answer(reference))
            and normalize_answer(reference) in normalize_answer(context)
        ),
    }


def report(manifest_path, result_paths):
    manifest = {
        row["sample_id"]: row
        for row in (json.loads(line) for line in Path(manifest_path).read_text(
            encoding="utf-8").splitlines() if line.strip())
    }
    summaries = []
    for result_path in result_paths:
        rows = [json.loads(line) for line in Path(result_path).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate sample IDs in {result_path}")
        total = len(rows)
        if not total:
            raise ValueError(f"Empty result file: {result_path}")
        scores = []
        for row in rows:
            source = manifest[row["sample_id"]]
            result = row["result"]
            scores.append({
                "strict_correct": bool(result["correct"]),
                **answer_diagnostics(
                    result["output"], result.get("boxed_content", ""),
                    source["ground_truth"], source.get("content", ""),
                    result["num_tokens"], row["budget"]),
            })
        summaries.append({
            "result": str(result_path),
            "rows": total,
            "strict_correct": sum(item["strict_correct"] for item in scores),
            "strict_accuracy": sum(item["strict_correct"] for item in scores) / total,
            "hotpot_em": sum(item["hotpot_em"] for item in scores) / total,
            "hotpot_f1": sum(item["hotpot_f1"] for item in scores) / total,
            "without_box": sum(not item["has_boxed_answer"] for item in scores),
            "budget_reached": sum(item["budget_reached"] for item in scores),
            "reference_literal_in_context": sum(
                item["reference_literal_in_context"] for item in scores),
        })
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("results", nargs="+")
    args = parser.parse_args()
    print(json.dumps(report(args.manifest, args.results), indent=2))
