"""Per-run inference accounting; safe for parallel per-model completion calls."""

import functools
import sys
import threading
import time
from collections import deque


def retained_size_bytes(value):
    """Size Python objects retained by one CRAB state, counting shared objects once."""
    seen = set()

    def size(item):
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        total = sys.getsizeof(item)
        if isinstance(item, dict):
            return total + sum(size(key) + size(child) for key, child in item.items())
        if isinstance(item, (list, tuple, set, frozenset, deque)):
            return total + sum(size(child) for child in item)
        return total

    return size(value)


class GenerationTrace:
    def __init__(self, model_choice):
        self.model_choice = list(model_choice) if isinstance(model_choice, (list, tuple)) else [model_choice]
        self.started = time.perf_counter()
        self.lock = threading.Lock()
        self.calls = 0
        self.http_requests = 0
        self.aux_requests = {}
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.prompt_count_known = True
        self.completion_sources = set()
        self.detector_seconds = 0.0
        self.branch_seconds = 0.0
        self.embedding_seconds = 0.0
        self.rollback_context_seconds = 0.0
        self.stack_update_seconds = 0.0
        self.overhead_measurement_seconds = 0.0
        self.detector_state_peak_bytes = 0
        self.branch_stack_peak_bytes = 0
        self.branch_stack_peak_items = 0
        self.rollback_context_count = 0
        self.discarded_decision_steps = 0
        self.by_model = {}
        self.events = []
        self.probability_retry_count = 0
        self.unscored_prefix_tokens = 0

    def note_detector_state(self, detector):
        start = time.perf_counter()
        fields = (detector.short_window, detector.long_window,
                  detector.var_history, detector.auto_history,
                  detector.detect_positions)
        self.detector_state_peak_bytes = max(
            self.detector_state_peak_bytes, retained_size_bytes(fields))
        self.overhead_measurement_seconds += time.perf_counter() - start

    def note_branch_stack(self, stack):
        start = time.perf_counter()
        self.branch_stack_peak_items = max(self.branch_stack_peak_items, len(stack))
        self.branch_stack_peak_bytes = max(
            self.branch_stack_peak_bytes, retained_size_bytes(stack))
        self.overhead_measurement_seconds += time.perf_counter() - start

    def add_http_request(self):
        with self.lock:
            self.http_requests += 1

    def add_aux_request(self, kind):
        with self.lock:
            self.aux_requests[kind] = self.aux_requests.get(kind, 0) + 1

    def add_discarded_steps(self, count):
        with self.lock:
            self.discarded_decision_steps += max(0, int(count))

    def add_completion(self, local_index, result, elapsed):
        timings = result.get("timings") or {}
        predicted = timings.get("predicted_n")
        source = "server_timings"
        if predicted is None:
            predicted = len(result.get("completion_probabilities") or [])
            source = "completion_probabilities"
        predicted = int(predicted) + int(result.get("retry_completion_tokens") or 0)
        prompt = timings.get("prompt_n")
        retry_prompt = result.get("retry_prompt_tokens", 0)
        prompt = (int(prompt) + int(retry_prompt) if prompt is not None and
                  retry_prompt is not None else None)
        with self.lock:
            self.calls += 1
            self.completion_tokens += predicted
            self.completion_sources.add(source)
            self.probability_retry_count += int(result.get("probability_retry_count") or 0)
            self.unscored_prefix_tokens += int(result.get("unscored_prefix_tokens") or 0)
            if prompt is None:
                self.prompt_count_known = False
            else:
                self.prompt_tokens += prompt
            model_id = self.model_choice[local_index] if 0 <= local_index < len(self.model_choice) else local_index
            row = self.by_model.setdefault(str(model_id), {"calls": 0, "completion_tokens": 0})
            row["calls"] += 1
            row["completion_tokens"] += predicted
            self.events.append({"model_id": model_id, "completion_tokens": predicted,
                                "prompt_tokens": prompt,
                                "probability_retry_count": int(result.get("probability_retry_count") or 0),
                                "unscored_prefix_tokens": int(result.get("unscored_prefix_tokens") or 0),
                                "elapsed_ms": round(elapsed * 1000, 3), "source": source})

    def finish(self, result, handler=None):
        if not isinstance(result, dict):
            return result
        result = dict(result)
        confidence = result.get("confidence")
        final_steps = len(confidence) if isinstance(confidence, list) else None
        output = result.get("output")
        final_tokens = None
        final_source = "unavailable"
        if isinstance(output, str) and handler is not None:
            try:
                info = handler.data[self.model_choice[0]]
                url = info["model_url"]
                if isinstance(url, list):
                    url = url[0]
                tokens = handler.call_tokenizer(output, url)
                if tokens or not output:
                    final_tokens = len(tokens)
                    final_source = "model_tokenizer"
            except Exception:
                pass
        result["final_output_tokens"] = final_tokens
        result["final_output_tokens_source"] = final_source
        # A wall-time-censored Baseline may assign 5000 for analysis. Keep the
        # actual number of attempted decoding steps separate from that cap.
        attempted = result.get("observed_token_cost", result.get("token_cost"))
        if not isinstance(attempted, int):
            attempted = None
        result["final_output_steps"] = final_steps
        result["attempted_decision_steps"] = attempted
        result["discarded_decision_steps"] = self.discarded_decision_steps
        result["discarded_decision_steps_source"] = "rollback_events"
        result["model_completion_tokens"] = self.completion_tokens
        result["model_completion_source"] = sorted(self.completion_sources)
        result["model_prompt_tokens"] = self.prompt_tokens if self.prompt_count_known else None
        result["model_request_count"] = self.calls
        result["http_completion_request_count"] = self.http_requests
        result["aux_http_request_count"] = dict(self.aux_requests)
        result["model_usage"] = self.by_model
        result["model_call_events"] = self.events
        result["probability_retry_count"] = self.probability_retry_count
        result["unscored_prefix_tokens"] = self.unscored_prefix_tokens
        result["end_to_end_ms"] = round((time.perf_counter() - self.started) * 1000, 3)
        result["detector_ms"] = round(self.detector_seconds * 1000, 3)
        result["branch_selection_ms"] = round(self.branch_seconds * 1000, 3)
        result["embedding_ms"] = round(self.embedding_seconds * 1000, 3)
        result["branch_non_embedding_ms"] = round(
            max(0.0, self.branch_seconds - self.embedding_seconds) * 1000, 3)
        result["rollback_context_ms"] = round(self.rollback_context_seconds * 1000, 3)
        result["branch_stack_update_ms"] = round(self.stack_update_seconds * 1000, 3)
        result["rollback_context_count"] = self.rollback_context_count
        result["detector_state_peak_bytes"] = self.detector_state_peak_bytes
        result["branch_stack_peak_bytes"] = self.branch_stack_peak_bytes
        result["branch_stack_peak_items"] = self.branch_stack_peak_items
        result["overhead_measurement_ms"] = round(self.overhead_measurement_seconds * 1000, 3)
        result.setdefault("stop_reason", "eos" if result.get("is_rep") is False else "no_eos")
        result["normal_termination"] = result["stop_reason"] == "eos"
        # Legacy is_rep is retained for existing scripts, but it is an EOS proxy.
        result["is_rep"] = not result["normal_termination"]
        return result


def trace_generation(function):
    @functools.wraps(function)
    def wrapped(self, model_choice, *args, **kwargs):
        previous = getattr(self, "_active_trace", None)
        if previous is not None:
            return function(self, model_choice, *args, **kwargs)
        trace = GenerationTrace(model_choice)
        self._active_trace = trace
        try:
            return trace.finish(function(self, model_choice, *args, **kwargs), self)
        finally:
            self._active_trace = None
    return wrapped


def timed_detector(detector, trace, *args):
    start = time.perf_counter()
    try:
        return detector.update(*args)
    finally:
        if trace is not None:
            trace.detector_seconds += time.perf_counter() - start
            trace.note_detector_state(detector)
