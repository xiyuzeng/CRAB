"""Fit detector thresholds using only held-out calibration manifest runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.run import read_unique
from utils.FFT_detector import DualWindowDetector


def _fires(values, variance, autocorrelation, short_window=10, long_window=20):
    detector = DualWindowDetector(long_window, short_window, variance, autocorrelation)
    for index, value in enumerate(values, 1):
        if detector.update(float(value), index)[0]:
            return True
    return False


def calibrate(manifest, results, output, short_window=10, long_window=20):
    if not (isinstance(short_window, int) and isinstance(long_window, int) and
            2 <= short_window < long_window):
        raise ValueError("Require integer detector windows with 2 <= short < long")
    samples = {row["sample_id"] for row in read_unique(manifest, lambda r: r["sample_id"])}
    if "calibration" not in Path(manifest).stem:
        raise ValueError("Threshold fitting requires a calibration manifest")
    runs = read_unique(results, lambda r: r["run_id"])
    examples = []
    for run in runs:
        if run["sample_id"] not in samples or run["method"] not in {"ptoco", "gac", "unite", "safe"}:
            continue
        values = run["result"].get("confidence") or []
        if values:
            examples.append((values, bool(run["result"].get("is_rep"))))
    if not examples or len({label for _, label in examples}) != 2:
        raise ValueError("Need both EOS and non-EOS calibration examples")
    candidates = []
    for variance in np.linspace(0.005, 0.12, 12):
        for autocorrelation in np.linspace(0.3, 0.8, 11):
            hits = [(int(_fires(values, variance, autocorrelation,
                                short_window, long_window)), int(label))
                    for values, label in examples]
            positives = sum(label for _, label in hits)
            negatives = len(hits) - positives
            sensitivity = sum(pred and label for pred, label in hits) / positives
            specificity = sum(not pred and not label for pred, label in hits) / negatives
            candidates.append(((sensitivity + specificity) / 2, variance, autocorrelation,
                               sensitivity, specificity))
    score, variance, autocorrelation, sensitivity, specificity = max(
        candidates, key=lambda item: (item[0], -item[1], -item[2]))
    calibration = {"variance": float(variance), "autocorrelation": float(autocorrelation),
                   "short_window": short_window, "long_window": long_window,
                   "balanced_accuracy": float(score), "sensitivity": float(sensitivity),
                   "specificity": float(specificity), "n": len(examples),
                   "label": "EOS/nontermination proxy", "manifest": str(manifest)}
    Path(output).write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return calibration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--short-window", type=int, default=10)
    parser.add_argument("--long-window", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.manifest, args.results, args.output,
                               args.short_window, args.long_window), indent=2))
