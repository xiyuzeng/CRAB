"""Shared CRAB candidate utility and rollback priority for all decoders."""

import math
import random
import time

import numpy as np


def _similarity(handler, a, b):
    def embedding(text):
        start = time.perf_counter()
        try:
            return handler.call_embedding(text)
        finally:
            trace = getattr(handler, "_active_trace", None)
            if trace is not None:
                trace.embedding_seconds += time.perf_counter() - start

    try:
        x = np.asarray(embedding(a), dtype=float).reshape(-1)
        y = np.asarray(embedding(b), dtype=float).reshape(-1)
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        if denom > 0:
            return float(np.clip((np.dot(x, y) / denom + 1) / 2, 0, 1))
    except Exception:
        if getattr(handler, "strict_requests", False):
            raise
    return 0.5


def candidate_utility(handler, results, exclude_models, current_token, current_prob,
                      detector_info=None, random_mode=False, use_utility=True):
    """Higher score means more divergence with a smaller probability gap."""
    excluded = ({exclude_models} if isinstance(exclude_models, int)
                else set(exclude_models or []))
    candidates = []
    for model_index, values in results.items():
        if model_index in excluded:
            continue
        if isinstance(values, dict):
            values = values.items()
        for token, probability in values:
            if not token or not isinstance(probability, (int, float)) or probability <= 0:
                continue
            if token == current_token or token.strip() == current_token.strip():
                continue
            if token.startswith(current_token) or current_token.startswith(token):
                continue
            candidates.append((model_index, token, float(probability)))
    if not candidates:
        return 0.0, "", None, {}
    if random_mode:
        model_index, token, probability = random.choice(candidates)
        return probability, token, model_index, {"mode": "random", "candidate_prob": probability}
    info = detector_info or {}
    auto = float(info.get("autocorrelation_value") or 0)
    variance = info.get("variance_short", info.get("var_short"))
    variance = float(variance) if variance is not None else float("inf")
    sigmoid = lambda x: 1 / (1 + math.exp(-max(-50, min(50, x))))
    risk = math.sqrt(sigmoid(8 * (auto - 0.55)) *
                     (sigmoid(8 * (0.12 - variance)) if math.isfinite(variance) else 0)) * 4
    semantic_weight = math.tanh(risk) if detector_info else 0.5
    scored = []
    for model_index, token, probability in candidates:
        similarity = _similarity(handler, current_token, token) if use_utility else 0.5
        gap = abs(probability - current_prob)
        score = (1 / (semantic_weight * similarity +
                      (1 - semantic_weight) * gap + 0.01)) if use_utility else probability
        scored.append((score, model_index, token, probability, similarity, gap))
    score, model_index, token, probability, similarity, gap = max(scored)
    return score, token, model_index, {
        "mode": "utility" if use_utility else "probability_only",
        "candidate_prob": probability, "current_prob": current_prob,
        "semantic_similarity": similarity, "probability_gap": gap,
        "repeat_risk": risk, "semantic_weight": semantic_weight,
        "utility": score,
    }


def branch_priority(fallback_stack, current_step, last_fallback_step=0,
                    random_mode=False, temporal_decay=True):
    available = [branch for branch in fallback_stack
                 if not branch.get("is_visit") and
                 abs(branch["length"] - last_fallback_step) > 10]
    if not available:
        return None, {}
    if random_mode:
        branch = random.choice(available)
        return branch, {"mode": "random", "rollback_distance": current_step - branch["length"]}
    best, best_priority, best_meta = None, -float("inf"), {}
    for branch in available:
        distance = max(0, current_step - branch["length"])
        decay = (0.8 + 0.2 * math.exp(-math.log(2) * distance / 300)) if temporal_decay else 1.0
        priority = float(branch["score"]) * decay
        branch["cur_score"] = priority
        if priority > best_priority:
            best, best_priority = branch, priority
            best_meta = {"mode": "utility", "rollback_distance": distance,
                         "temporal_decay": decay, "priority": priority,
                         "candidate_utility": branch["score"]}
    return best, best_meta


def choose_and_record(handler, results, exclude_models, current_token, current_prob,
                      detector_info=None, random_mode=False):
    start = time.perf_counter()
    config = getattr(handler, "crab_config", {})
    score, token, model, meta = candidate_utility(
        handler, results, exclude_models, current_token, current_prob,
        detector_info, random_mode,
        config.get("candidate_utility", True))
    trace = getattr(handler, "_active_trace", None)
    if trace is not None:
        trace.branch_seconds += time.perf_counter() - start
        trace.events.append({"event": "candidate", **meta})
    handler._last_branch_meta = meta
    return score, token, model


def select_and_record(handler, fallback_stack, current_step, last_fallback_step,
                      random_mode=False):
    start = time.perf_counter()
    config = getattr(handler, "crab_config", {})
    selected, meta = branch_priority(
        fallback_stack, current_step, last_fallback_step,
        random_mode, config.get("temporal_decay", True))
    trace = getattr(handler, "_active_trace", None)
    if trace is not None:
        trace.branch_seconds += time.perf_counter() - start
        if selected is not None:
            trace.events.append({"event": "rollback", **meta})
    handler._last_rollback_meta = meta
    return selected
