"""Paired CRA experiment runner. Run as python -m experiments.run from src."""

import argparse
import csv
import fcntl
import functools
import hashlib
import json
import random
import tracemalloc
from pathlib import Path

import numpy as np

from utils.FFT_detector import DualWindowDetector
from utils.check_answer import check_answer
from utils.experiment_prompt import prompt
from utils.model_app_prompt import prompt as model_app_prompt


def _unified_boxed_prompt(question, source, content=""):
    box = chr(92) + "boxed{X}"
    return (
        "You are given a question and context. Reason through it step by step.\n"
        "On the final line, write only the final answer in the form " + box
        + ", where X is the actual answer text, not a placeholder. "
        "Do not include XML tags or an explanation on the final line.\n"
        f"Question: {question}\nContext: {content}\nAnswer:\n"
    )


METHODS = {
    "ptoco": "get_response_parrallel",
    "ptoco_fb": "get_response_parrallel_fb",
    "gac": "generate_response_gac",
    "gac_fb": "generate_response_gac_fb",
    "unite": "generate_response_unite",
    "unite_fb": "generate_response_unite_fb",
    "safe": "generate_response_safe",
    "safe_fb": "generate_response_safe_fb",
}
DEFAULT_METHODS = ("single", "vote", "ptoco", "ptoco_fb", "gac", "gac_fb",
                   "unite", "unite_fb", "safe", "safe_fb")
SEEDS = (42, 635647, 278838)
CSV_FIELDS = ["idx", "source", "question", "gt", "is_correct", "output",
              "token_cost", "content", "is_rep", "run_id", "sample_id",
              "seed", "method", "models", "budget", "score_threshold",
              "short_window", "long_window",
              "boxed_content", "normal_termination", "stop_reason",
              "final_output_tokens", "discarded_decision_steps",
              "model_completion_tokens", "model_request_count", "end_to_end_ms",
              "observed_token_cost", "token_cost_source", "timeout_seconds",
              "detector_timeout_trigger", "baseline_soft_timeout_s", "baseline_hard_timeout_s",
              "http_completion_request_count", "aux_http_request_count",
              "probability_retry_count", "unscored_prefix_tokens",
              "detector_ms", "branch_selection_ms", "embedding_ms",
              "branch_non_embedding_ms", "branch_stack_update_ms",
              "rollback_context_ms", "rollback_context_count",
              "detector_state_peak_bytes", "branch_stack_peak_bytes",
              "branch_stack_peak_items", "overhead_measurement_ms",
              "client_peak_tracemalloc_bytes"]


def read_unique(path, key):
    seen, records = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        identity = key(row)
        if identity in seen:
            raise ValueError(f"Duplicate ID {identity} in {path}")
        seen.add(identity)
        records.append(row)
    return records


def _vote(outputs, models):
    answers = [str(result.get("boxed_content") or "").strip().casefold()
               for result in outputs]
    nonempty = [answer for answer in answers if answer]
    if not nonempty:
        return "", 0
    counts = {answer: nonempty.count(answer) for answer in nonempty}
    winner = max(counts, key=lambda answer: (counts[answer], -answers.index(answer)))
    position = answers.index(winner)
    return outputs[position].get("boxed_content", ""), models[position]


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _run_one(handler, method, models, sample, seed, budget, thresholds, ablation,
             score_threshold=0.90, short_window=10, long_window=20,
             baseline_soft_timeout_s=300, baseline_hard_timeout_s=600,
             prompt_style="canonical"):
    _seed(seed)
    source = sample["source"]
    messages = sample.get("messages")
    if prompt_style == "unified_boxed" and method in {"gac", "gac_fb"}:
        handler.experiment_prompt = _unified_boxed_prompt(
            sample["question"], source, sample.get("content", ""))
    elif prompt_style == "model_app" and method in {"gac", "gac_fb"}:
        handler.experiment_prompt = None
    elif prompt_style == "model_app" and method in {"safe", "safe_fb"}:
        handler.experiment_prompt = model_app_prompt(
            sample["question"], source, sample.get("content", ""))
    elif messages is not None:
        if (len(messages) != 1 or messages[0].get("role") != "user"
                or not isinstance(messages[0].get("content"), str)):
            raise ValueError("Remote SAFE benchmark requires one user prompt")
        handler.experiment_prompt = messages[0]["content"]
    else:
        handler.experiment_prompt = prompt(sample["question"], source,
                                           sample.get("content", ""))
    handler.strict_requests = True
    handler.experiment_generation_settings = (
        {"seed": seed, "top_p": 0.95, "repeat_penalty": 1.1}
        if method.startswith("safe") else
        {"temperature": 1.0, "top_p": 0.95, "top_k": 10,
         "repeat_penalty": 1.1, "seed": seed})
    if hasattr(handler, "configure_experiment"):
        handler.configure_experiment(budget, method in {"single", "vote"})
    handler.baseline_timeout_policy = (
        {"soft_seconds": baseline_soft_timeout_s,
         "hard_seconds": baseline_hard_timeout_s} if method == "gac" else None)
    handler.det = DualWindowDetector(long_size=long_window, short_size=short_window,
                                     var_thr=thresholds["variance"],
                                     ac_thr=thresholds["autocorrelation"],
                                     mode=ablation.get("detector", "both"))
    handler.crab_config = {"candidate_utility": ablation.get("candidate_utility", True),
                           "temporal_decay": ablation.get("temporal_decay", True)}
    question, content = sample["question"], sample.get("content", "")
    tracemalloc.start()
    try:
        if method == "single":
            result = handler.get_response(models[0], question, source, content)
        elif method == "vote":
            outputs = [handler.get_response(model, question, source, content)
                       for model in models]
            answer, leader = _vote(outputs, models)
            result = {"output": "", "boxed_content": answer,
                      "vote_leader": leader, "member_results": outputs,
                      "is_rep": all(row.get("is_rep", True) for row in outputs),
                      "stop_reason": "eos" if any(not row.get("is_rep", True)
                                                  for row in outputs) else "no_eos",
                      "model_completion_tokens": sum(row.get("model_completion_tokens", 0)
                                                     for row in outputs),
                      "model_request_count": sum(row.get("model_request_count", 0)
                                                 for row in outputs),
                      "http_completion_request_count": sum(
                          row.get("http_completion_request_count", 0) for row in outputs),
                      "aux_http_request_count": {kind: sum(
                          row.get("aux_http_request_count", {}).get(kind, 0)
                          for row in outputs) for kind in ("template", "tokenize", "detokenize")},
                      "end_to_end_ms": sum(row.get("end_to_end_ms", 0)
                                           for row in outputs)}
        else:
            kwargs = {"is_random": ablation.get("random", False)} if method.endswith("_fb") else {}
            result = getattr(handler, METHODS[method])(models, question, source, content,
                                                        **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        handler.experiment_prompt = None
        handler.experiment_generation_settings = None
    result["client_peak_tracemalloc_bytes"] = peak
    if (method.startswith("safe") and prompt_style != "model_app" and
            source in {"arc", "mmlu", "mmlu_redux"}):
        from experiments.safe_native_eval import extract_choice
        result["boxed_content"] = extract_choice(result.get("output", ""))
    if method in {"safe", "safe_fb", "gac", "gac_fb"} and prompt_style in {"model_app", "unified_boxed"}:
        result["answer_extractor"] = "models.model_app.extract"
    result["correct"] = bool(check_answer(result.get("boxed_content", ""),
                                          sample["ground_truth"],
                                          threshold=score_threshold))
    return result


def _lock_output(function):
    """Serialize resumable writers targeting the same JSONL output."""
    @functools.wraps(function)
    def wrapped(manifest, output, *args, **kwargs):
        lock_path = Path(str(output) + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            try:
                return function(manifest, output, *args, **kwargs)
            finally:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    return wrapped


@_lock_output
def run(manifest, output, methods=DEFAULT_METHODS, groups=((0, 1),),
        seeds=SEEDS, budget=5000, thresholds=None, ablation=None, limit=None,
        handler_factory=None, score_threshold=0.90,
        short_window=10, long_window=20,
        baseline_soft_timeout_s=300, baseline_hard_timeout_s=600,
        prompt_style="canonical", reuse_existing=False):
    if prompt_style not in {"canonical", "model_app", "unified_boxed"}:
        raise ValueError(f"Unknown prompt style: {prompt_style}")
    if handler_factory is None:
        from models.model_app import MultiModelHandler
        handler_factory = MultiModelHandler
    manifest, output = Path(manifest), Path(output)
    samples = read_unique(manifest, lambda row: row["sample_id"])
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if limit is not None:
        samples = samples[:limit]
    thresholds = thresholds or {"variance": 0.12, "autocorrelation": 0.55}
    ablation = ablation or {}
    if not (isinstance(short_window, int) and isinstance(long_window, int) and
            2 <= short_window < long_window):
        raise ValueError("Require integer detector windows with 2 <= short < long")
    if (thresholds.get("short_window", 10) != short_window or
            thresholds.get("long_window", 20) != long_window):
        raise ValueError("Detector thresholds were calibrated for different window sizes")
    if (baseline_soft_timeout_s <= 0 or
            baseline_hard_timeout_s <= baseline_soft_timeout_s):
        raise ValueError("Baseline hard timeout must exceed the positive soft timeout")
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = (read_unique(output, lambda row: row["run_id"])
                if output.exists() else [])
    done = {row["run_id"] for row in existing}
    csv_path = output.with_suffix(".csv")
    # Rebuild the readable mirror from the authoritative JSONL on resume.
    # A crash between the two writes cannot leave permanent duplicate CSV rows.
    export_csv(output, csv_path, manifest)
    sample_positions = {sample["sample_id"]: index
                        for index, sample in enumerate(samples)}
    expected = []
    for sample in samples:
        for seed in seeds:
            for group in groups:
                for method in methods:
                    model_groups = [(model,) for model in group] if method == "single" else [group]
                    for models in model_groups:
                        if method.startswith("fusionroute"):
                            continue  # No trained router: no numerical result.
                        if method not in METHODS and method not in {"single", "vote"}:
                            raise ValueError(f"Unknown method {method}")
                        key_parts = [sample["sample_id"], seed, method, models,
                                     ablation, budget, thresholds, manifest_hash,
                                     score_threshold]
                        if (short_window, long_window) != (10, 20):
                            key_parts.append(["detector_windows", short_window, long_window])
                        if method == "gac":
                            key_parts.append(["baseline_timeout", baseline_soft_timeout_s,
                                              baseline_hard_timeout_s])
                        if prompt_style != "canonical" and not reuse_existing:
                            key_parts.append(["prompt_style", prompt_style])
                        key = json.dumps(key_parts, sort_keys=True)
                        run_id = hashlib.sha256(key.encode()).hexdigest()[:24]
                        expected.append((run_id, sample, seed, method, tuple(models)))
    handler = None
    with output.open("a", encoding="utf-8") as stream, \
            csv_path.open("a", encoding="utf-8", newline="") as csv_stream:
        csv_writer = csv.DictWriter(csv_stream, fieldnames=CSV_FIELDS)
        for run_id, sample, seed, method, models in expected:
            if run_id in done:
                continue
            print(f"RUN_START source={sample['source']} method={method} "
                  f"completed={len(done)}/{len(expected)} "
                  f"sample_id={sample['sample_id']}", flush=True)
            if handler is None:
                handler = handler_factory()
            effective_score_threshold = (0.75 if sample["source"] == "hotpot_qa"
                                         else score_threshold)
            result = _run_one(handler, method, models, sample, seed, budget,
                              thresholds, ablation, effective_score_threshold,
                              short_window, long_window,
                              baseline_soft_timeout_s, baseline_hard_timeout_s,
                              prompt_style)
            row = {"run_id": run_id, "sample_id": sample["sample_id"],
                   "source": sample["source"], "question": sample["question"],
                   "content": sample.get("content", ""),
                   "idx": sample_positions[sample["sample_id"]],
                   "seed": seed, "method": method,
                   "models": list(models), "budget": budget, "ablation": ablation,
                   "manifest_sha256": manifest_hash,
                   "thresholds": thresholds, "ground_truth": sample["ground_truth"],
                   "score_threshold": effective_score_threshold,
                   "run_id_score_threshold": score_threshold,
                   "prompt_style": prompt_style,
                   "prompt_sha256": (hashlib.sha256(_unified_boxed_prompt(sample["question"], sample["source"], sample.get("content", "")).encode()).hexdigest() if prompt_style == "unified_boxed" else None),
                   "scoring_policy": (("safe_extract_check_v2" if method.startswith("safe")
                                       else "gac_extract_check_v3_final_tag")
                                      if prompt_style in {"model_app", "unified_boxed"} and
                                      method in {"safe", "safe_fb", "gac", "gac_fb"}
                                      else None),
                   "short_window": short_window, "long_window": long_window,
                   "baseline_soft_timeout_s": baseline_soft_timeout_s if method == "gac" else None,
                   "baseline_hard_timeout_s": baseline_hard_timeout_s if method == "gac" else None,
                   "result": result}
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            stream.flush()
            csv_writer.writerow(_csv_row(row))
            csv_stream.flush()
            done.add(run_id)
            print(f"RUN_DONE source={sample['source']} method={method} "
                  f"completed={len(done)}/{len(expected)} "
                  f"tokens={result.get('token_cost')} "
                  f"requests={result.get('model_request_count')} "
                  f"stop={result.get('stop_reason')} "
                  f"correct={result.get('correct')}", flush=True)
    return len(done)


def _csv_row(row, samples=None):
    sample = (samples or {}).get(row["sample_id"], {})
    result = row["result"]
    data = {"idx": row.get("idx", sample.get("idx")),
            "source": row["source"],
            "question": row.get("question", sample.get("question", "")),
            "gt": row.get("ground_truth", sample.get("ground_truth", "")),
            "is_correct": result.get("correct"),
            "output": result.get("output", ""),
            "token_cost": result.get("token_cost"),
            "content": row.get("content", sample.get("content", "")),
            "is_rep": result.get("is_rep"),
            "run_id": row["run_id"], "sample_id": row["sample_id"],
            "seed": row["seed"], "method": row["method"],
            "models": json.dumps(row["models"]),
            "budget": row.get("budget"),
            "score_threshold": row.get("score_threshold")}
    data["short_window"] = row.get("short_window", 10)
    data["long_window"] = row.get("long_window", 20)
    data["baseline_soft_timeout_s"] = row.get("baseline_soft_timeout_s")
    data["baseline_hard_timeout_s"] = row.get("baseline_hard_timeout_s")
    for field in CSV_FIELDS:
        if field not in data:
            value = result.get(field)
            data[field] = (json.dumps(value, ensure_ascii=False)
                           if isinstance(value, (dict, list)) else value)
    return data


def export_csv(input_path, output_path, manifest=None):
    input_path = Path(input_path)
    rows = (read_unique(input_path, lambda row: row["run_id"])
            if input_path.exists() else [])
    samples = {}
    if manifest is not None:
        for index, sample in enumerate(read_unique(manifest, lambda row: row["sample_id"])):
            samples[sample["sample_id"]] = {**sample, "idx": index}
    with Path(output_path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(_csv_row(row, samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--groups", default="0,1")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--prompt-style", choices=("canonical", "model_app", "unified_boxed"),
                        default="canonical")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Keep completed rows in this checkpoint when changing prompts")
    parser.add_argument("--score-threshold", type=float, default=0.90)
    parser.add_argument("--short-window", type=int, default=10)
    parser.add_argument("--long-window", type=int, default=20)
    parser.add_argument("--baseline-soft-timeout-s", type=int, default=300)
    parser.add_argument("--baseline-hard-timeout-s", type=int, default=600)
    parser.add_argument("--thresholds", help="JSON file produced on independent calibration split")
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--ablation", default="{}", help="JSON options")
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    methods = tuple(options.methods.split(","))
    if any(method.endswith("_fb") for method in methods) and not options.thresholds and not options.allow_provisional:
        parser.error("Feedback runs require --thresholds from calibration (or --allow-provisional for smoke tests)")
    thresholds = json.loads(Path(options.thresholds).read_text()) if options.thresholds else None
    count = run(options.manifest, options.output, methods,
                tuple(tuple(map(int, group.split(","))) for group in options.groups.split(";")),
                tuple(map(int, options.seeds.split(","))), options.budget,
                thresholds, json.loads(options.ablation), options.limit,
                score_threshold=options.score_threshold,
                short_window=options.short_window, long_window=options.long_window,
                baseline_soft_timeout_s=options.baseline_soft_timeout_s,
                baseline_hard_timeout_s=options.baseline_hard_timeout_s,
                prompt_style=options.prompt_style,
                reuse_existing=options.reuse_existing)
    export_csv(options.output, Path(options.output).with_suffix(".csv"), options.manifest)
    print(f"Completed rows: {count}")
