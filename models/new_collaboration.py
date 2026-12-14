"""FusionRoute and SAFE inference adapters for MultiModelHandler.

FusionRoute needs a separately trained router. SAFE uses the existing llama.cpp
completion/tokenization APIs; its top-k probability alignment is by token text.
"""

import codecs
import math
import random
import time
from concurrent.futures import as_completed

from models.model_app import args, extract
from utils.cra_branch import choose_and_record, select_and_record
from utils.experiment_trace import timed_detector
from utils.experiment_prompt import prompt as _prompt


EOS = {"<end>", "<end_of_turn>", "<|end_of_text|>"}


def _model_url(info):
    url = info["model_url"]
    return url[0] if isinstance(url, list) else url


def _probs(result):
    values = result.get("prediction_values") or []
    if not values or not isinstance(values[0], list):
        raise RuntimeError("Model server did not return next-token probabilities")
    return {str(token): float(prob) for token, prob in values[0]
            if token and isinstance(prob, (int, float)) and prob > 0}


def _call(handler, index, text, info, params):
    _, result = handler.call_app(index, text, info, params)
    return _probs(result), result


def _token_pieces(handler, text, info):
    """Return complete UTF-8 token pieces and their last raw token positions."""
    tokens = handler.call_tokenizer(text, _model_url(info))
    if not tokens:
        raise RuntimeError("SAFE requires a working /tokenize endpoint")
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    pieces, pending = [], ""
    try:
        for position, token in enumerate(tokens):
            piece = token.get("piece") if isinstance(token, dict) else None
            if isinstance(piece, str):
                raw = piece.encode("utf-8")
            elif isinstance(piece, list) and all(isinstance(value, int) and
                                                 0 <= value <= 255 for value in piece):
                raw = bytes(piece)
            else:
                raise ValueError("Token piece is unavailable")
            pending += decoder.decode(raw)
            # A token with pending bytes is not a valid text boundary.
            if not decoder.getstate()[0] and pending:
                pieces.append((pending, position))
                pending = ""
        pending += decoder.decode(b"", final=True)
        if pending:
            pieces.append((pending, len(tokens) - 1))
        if "".join(piece for piece, _ in pieces) == text:
            return pieces
    except (UnicodeError, ValueError):
        pass

    # Some tokenizers expose display pieces. Use complete detokenizations,
    # skipping prefixes that end in the middle of a UTF-8 character.
    ids = [token.get("id") if isinstance(token, dict) else token for token in tokens]
    if any(token_id is None for token_id in ids):
        raise RuntimeError("Cannot decode SAFE token pieces without token IDs")
    pieces, previous = [], ""
    for end in range(1, len(ids) + 1):
        decoded = handler.call_detokenizer(ids[:end], _model_url(info))
        if not isinstance(decoded, str):
            raise RuntimeError("Cannot decode SAFE token pieces")
        if "\ufffd" in decoded and "\ufffd" not in text:
            continue
        if not decoded.startswith(previous):
            raise RuntimeError("Non-prefix token decoding is unsupported by SAFE adapter")
        if decoded != previous:
            pieces.append((decoded[len(previous):], end - 1))
        previous = decoded
    if previous != text:
        raise RuntimeError("SAFE drafter text differs from decoded token pieces")
    return pieces


def _scored_draft_text(result, text):
    # A completion ending mid-UTF-8 can expose a replacement character for
    # an unscored final ID. Keep only the complete, scored visible prefix.
    if not isinstance(text, str) or not text.endswith("�"):
        return text
    steps = result.get("completion_probabilities") or []
    raw = [step.get("bytes") for step in steps]
    if not raw or not all(isinstance(value, list) for value in raw):
        return text
    try:
        scored = b"".join(bytes(value) for value in raw).decode("utf-8")
    except (UnicodeError, ValueError):
        return text
    if scored == text.rstrip("�"):
        print(f"SAFE_TRIM_UNSCORED_UTF8 chars={len(text) - len(scored)}", flush=True)
        return scored
    return text


def _generated_pieces(result, text, handler=None, info=None):
    """Decode the sampled native IDs without retokenizing the drafter output."""
    ids = result.get("tokens") or []
    probabilities = result.get("completion_probabilities") or []
    if len(ids) != len(probabilities):
        # Scored probability steps can span multiple native IDs when the
        # server joins a split UTF-8 character. Align their decoded prefixes.
        if handler is None or info is None:
            raise RuntimeError("SAFE needs a detokenizer for mismatched native IDs")
        raw_steps = [step.get("bytes") for step in probabilities]
        if not raw_steps or not all(isinstance(raw, list) for raw in raw_steps):
            raise RuntimeError("SAFE draft probability steps lack token bytes")
        try:
            scored_text = b"".join(bytes(raw) for raw in raw_steps).decode("utf-8")
        except (UnicodeError, ValueError) as error:
            raise RuntimeError("SAFE draft probability bytes are invalid") from error
        if scored_text != text:
            raise RuntimeError(
                f"SAFE scored bytes differ from draft text: "
                f"ids={len(ids)}, steps={len(probabilities)}, "
                f"scored={scored_text[:80]!r}, text={text[:80]!r}")
        url = _model_url(info)
        native_prefixes = [handler.call_detokenizer(ids[:end], url)
                           for end in range(1, len(ids) + 1)]
        if native_prefixes[-1] != text:
            matches = [end for end, decoded in enumerate(native_prefixes, 1)
                       if decoded == text]
            if len(matches) != 1:
                raise RuntimeError(
                    f"SAFE native IDs differ from draft text: "
                    f"ids={len(ids)}, steps={len(probabilities)}, "
                    f"native={native_prefixes[-1][:80]!r}, text={text[:80]!r}, "
                    f"matching_prefixes={matches!r}")
            ids = ids[:matches[0]]
            native_prefixes = native_prefixes[:matches[0]]
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        pieces, pending, complete, start_id = [], "", "", 0
        for position, raw in enumerate(raw_steps):
            pending += decoder.decode(bytes(raw))
            if not pending or decoder.getstate()[0]:
                continue
            target = complete + pending
            for end in range(start_id + 1, len(ids) + 1):
                if native_prefixes[end - 1] == target:
                    pieces.append((pending, position, ids[start_id:end]))
                    complete, pending, start_id = target, "", end
                    break
        if pending or complete != text or start_id != len(ids):
            raise RuntimeError(
                f"SAFE native ID alignment failed: ids={len(ids)}, "
                f"steps={len(probabilities)}, complete={complete[:80]!r}, "
                f"text={text[:80]!r}, used_ids={start_id}")
        print(f"SAFE_NATIVE_ALIGNMENT ids={len(ids)} "
              f"steps={len(probabilities)} pieces={len(pieces)}", flush=True)
        return pieces
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    pieces, pending, start = [], "", 0
    for position, (token_id, step) in enumerate(zip(ids, probabilities)):
        raw = step.get("bytes")
        if not isinstance(token_id, int) or not isinstance(raw, list):
            raise RuntimeError("SAFE draft response lacks native token bytes")
        pending += decoder.decode(bytes(raw))
        if pending and not decoder.getstate()[0]:
            pieces.append((pending, position, ids[start:position + 1]))
            pending, start = "", position + 1
    if decoder.getstate()[0] or pending or "".join(piece for piece, _, _ in pieces) != text:
        raise RuntimeError("SAFE draft text differs from native sampled token IDs")
    return pieces


def _boundary_aligned(handler, full_text, prefix, info):
    """Check whether prefix is a token boundary in verifier's full lookahead."""
    if not prefix:
        return True
    decoded = ""
    for piece, _ in _token_pieces(handler, full_text, info):
        decoded += piece
        if decoded == prefix:
            return True
        if len(decoded) >= len(prefix):
            return False
    return False


def _safe_reject(token, draft_probs, verifier_probs):
    """The two-model rejection condition in official SAFE/GaC."""
    draft_prob = draft_probs.get(token, 0.0)
    verifier_prob = verifier_probs.get(token, 0.0)
    return (draft_prob < 0.5 and draft_prob + verifier_prob < 1.0
            and max(verifier_probs, key=verifier_probs.get) != token)


def _safe_ensemble(draft_probs, verifier_probs, sharpen_type="geom"):
    """Merge aligned token distributions as in SAFE's get_ensemble_token."""
    scores = {token: draft_probs.get(token, 0.0) + verifier_probs.get(token, 0.0)
              for token in draft_probs.keys() | verifier_probs.keys()}
    if max(scores.values()) < 1.0:
        if sharpen_type == "geom":
            scores = {token: math.sqrt(draft_probs.get(token, 0.0) *
                                       verifier_probs.get(token, 0.0))
                      for token in scores}
            if not any(scores.values()):
                raise RuntimeError("SAFE verifier and drafter have no aligned probability mass")
        elif sharpen_type == "heur":
            original = scores.copy()
            draft_top = sorted(draft_probs, key=draft_probs.get, reverse=True)[:10]
            verifier_top = sorted(verifier_probs, key=verifier_probs.get, reverse=True)[:10]
            candidates = set(draft_top) | set(verifier_top)
            for token in draft_top:
                if original.get(token, 0.0) <= 0.2 or token == " ":
                    continue
                scores[token] += sum(original[other] for other in candidates
                                     if other != token and other.startswith(token))
        else:
            raise ValueError("SAFE sharpening must be 'geom' or 'heur'")
    return max(scores, key=scores.get), scores


def _safe_chunk(handler, infos, templates, texts, answer, draft_ids,
                remaining, drafter, lookahead, sharpen_type):
    verifier = 1 - drafter
    params = dict(args, n_predict=min(lookahead, remaining),
                  max_tokens=min(lookahead, remaining), temperature=0, top_k=0,
                  post_sampling_probs=False, n_probs=2048)
    native_prompt = ([templates[drafter]] + draft_ids if draft_ids
                     else templates[drafter])
    draft_probs, draft_result = _call(handler, drafter, native_prompt, infos[drafter], params)
    sample = draft_result.get("sample_result") or []
    draft_text = sample[0] if isinstance(sample, list) and sample else sample
    draft_text = _scored_draft_text(draft_result, draft_text)
    if not isinstance(draft_text, str) or not draft_text:
        token = max(draft_probs, key=draft_probs.get)
        return [(token, draft_probs[token], drafter, {}, [])], 1
    pieces = _generated_pieces(draft_result, draft_text, handler, infos[drafter])[:remaining]
    if not pieces:
        raise RuntimeError("SAFE drafter produced no decoded tokens")
    accepted = ""
    accepted_ids = []
    output = []
    calls = 1
    verifier_boundaries = {""}
    decoded = ""
    for piece, _ in _token_pieces(handler, answer + draft_text, infos[verifier]):
        decoded += piece
        verifier_boundaries.add(decoded)
    draft_steps = draft_result.get("prediction_values") or []
    for token, position, native_ids in pieces:
        if token in EOS:
            output.append((token, 1.0, drafter, {}, []))
            break
        # The official verifier retokenizes the complete speculative sequence.
        aligned = answer + accepted in verifier_boundaries
        if not aligned:
            step_distribution = (dict(draft_steps[position]) if position < len(draft_steps)
                                 and isinstance(draft_steps[position], list) else {})
            output.append((token, step_distribution.get(token, 0.0), drafter,
                           {}, native_ids))
            accepted += token
            accepted_ids.extend(native_ids)
            continue
        draft_distribution = (dict(draft_steps[position]) if position < len(draft_steps)
                              and isinstance(draft_steps[position], list) else {})
        local_texts = [text + accepted for text in texts]
        verify_params = dict(args, n_predict=1, max_tokens=1, temperature=0,
                             top_k=0, post_sampling_probs=False, n_probs=2048)
        if not draft_distribution or token not in draft_distribution:
            draft_distribution, _ = _call(handler, drafter,
                                          [templates[drafter]] + draft_ids + accepted_ids,
                                          infos[drafter], verify_params)
            calls += 1
        verifier_distribution, _ = _call(handler, verifier, local_texts[verifier],
                                          infos[verifier], verify_params)
        calls += 1
        distributions = {drafter: draft_distribution,
                         verifier: verifier_distribution}
        draft_prob = distributions[drafter].get(token, 0.0)
        verifier_prob = distributions[verifier].get(token, 0.0)
        if not _safe_reject(token, distributions[drafter], distributions[verifier]):
            chosen = token
            score = (draft_prob + verifier_prob) / 2
            leader = drafter
        else:
            chosen, scores = _safe_ensemble(distributions[drafter],
                                            distributions[verifier], sharpen_type)
            score = scores[chosen] / 2
            leader = max(distributions, key=lambda i: distributions[i].get(chosen, 0.0))
        if chosen == token:
            chosen_ids = native_ids
        elif chosen in EOS:
            chosen_ids = []
        else:
            chosen_tokens = handler.call_tokenizer(chosen, _model_url(infos[drafter]))
            chosen_ids = [entry["id"] for entry in chosen_tokens]
            if not chosen_ids:
                raise RuntimeError("SAFE could not map ensemble token to drafter IDs")
        output.append((chosen, score, leader, distributions, chosen_ids))
        accepted += chosen
        accepted_ids.extend(chosen_ids)
        if chosen != token or chosen in EOS:
            break  # Discard the remaining draft and resynchronize all contexts.
    return output, calls


def _fusion_step(handler, infos, texts, router, model_choice, feedback):
    routed = router(texts, model_choice)
    if not isinstance(routed, dict):
        raise ValueError("FusionRoute router must return a dict")
    weights = routed.get("route_weights")
    logits = routed.get("complementary_log_probs")
    if not isinstance(weights, (list, tuple)) or len(weights) != len(infos):
        raise ValueError("FusionRoute router must return one route weight per expert")
    if not isinstance(logits, dict) or not logits:
        raise ValueError("FusionRoute router must return complementary_log_probs")
    if not all(isinstance(w, (int, float)) and math.isfinite(w) for w in weights):
        raise ValueError("FusionRoute route weights must be finite numbers")
    leader = max(range(len(infos)), key=lambda i: weights[i])
    params = dict(args, n_predict=1, max_tokens=1, temperature=0, top_k=0,
                  n_probs=args.get("n_probs", 50257))
    expert, _ = _call(handler, leader, texts[leader], infos[leader], params)
    candidates = {token: math.log(prob) + float(logits[token])
                  for token, prob in expert.items() if token in logits and
                  isinstance(logits[token], (int, float)) and math.isfinite(logits[token])}
    if not candidates:
        raise RuntimeError("Router and selected expert have no common token; check tokenizer compatibility")
    token = max(candidates, key=candidates.get)
    best = candidates[token]
    score = 1.0 / sum(math.exp(value - best) for value in candidates.values())
    distributions = {leader: expert}
    calls = 2  # Router and selected expert.
    if feedback:
        futures = {handler.executor.submit(_call, handler, i, texts[i], infos[i],
                                            params): i for i in range(len(infos)) if i != leader}
        for future in as_completed(futures):
            distributions[futures[future]], _ = future.result()
            calls += 1
    return token, score, leader, distributions, calls


def run(handler, method, model_choice, question, source="gsm8k", content="",
        feedback=False, router=None, drafter=0, lookahead=5,
        sharpening_threshold=0.1, max_tokens=None, is_random=False,
        safe_sharpen_type="geom"):
    """Run one method; feedback adds repeat detection and trajectory redirect."""
    if not model_choice:
        raise ValueError("model_choice must contain at least one model")
    if method == "fusionroute" and not callable(router):
        raise ValueError("FusionRoute requires a trained router callback; set fusion_router or pass router")
    if method == "safe" and (not isinstance(drafter, int) or drafter not in range(len(model_choice))):
        raise ValueError("drafter is an index into model_choice")
    if method == "safe" and len(model_choice) != 2:
        raise ValueError("Official SAFE/GaC requires one drafter and one verifier")
    if lookahead < 1:
        raise ValueError("lookahead must be positive")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    infos = [handler.data[i] for i in model_choice]
    handler.models_info = infos
    prompt = getattr(handler, "experiment_prompt", None) or _prompt(question, source, content)
    templates = [handler.call_template(prompt, info) for info in infos]
    if any(not template for template in templates):
        raise RuntimeError("A model prompt template could not be built")
    limit = max_tokens if max_tokens is not None else args.get("max_tokens", 2048)
    answer = ""
    draft_ids = []
    confidence, leaders, chosen_tokens, checkpoints = [], [], [], []
    token_cost = 0
    model_call_count = 0
    started_at = time.monotonic()
    redirects = 0
    max_redirects = 15
    if method == "safe" or feedback:
        handler.det.reset()
    last_redirect = 0
    stopped_by_eos = False
    repeat_exhausted = False
    repeat_strikes = 0
    repeat_after_5m = False
    repeat_events = []
    detector_unconfirmed_count = 0
    while len(chosen_tokens) < limit:
        texts = [template + answer for template in templates]
        remaining = limit - len(chosen_tokens)
        if method == "safe":
            chunk, calls = _safe_chunk(handler, infos, templates, texts, answer,
                                       draft_ids, remaining, drafter, lookahead,
                                       safe_sharpen_type)
        else:
            token, probability, leader, distributions, calls = _fusion_step(
                handler, infos, texts, router, model_choice, feedback)
            chunk = [(token, probability, leader, distributions, [])]
        model_call_count += calls
        ended = False
        for token, probability, leader, distributions, native_ids in chunk:
            token_cost += 1
            if token in EOS:
                stopped_by_eos = True
                ended = True
                break
            if not token:
                raise RuntimeError("Collaboration selected an empty token")
            prefix = answer
            answer += token
            if method == "safe":
                draft_ids.extend(native_ids)
            chosen_tokens.append(token)
            if len(chosen_tokens) % 25 == 0:
                print(f"SAFE_PROGRESS source={source} method={method} "
                      f"tokens={len(chosen_tokens)}/{limit} "
                      f"requests={model_call_count} "
                      f"elapsed_s={time.monotonic() - started_at:.1f}",
                      flush=True)
            confidence.append(probability)
            leaders.append(model_choice[leader])
            if method == "safe" and not feedback:
                repeated, detection = timed_detector(
                    handler.det, getattr(handler, "_active_trace", None),
                    probability, len(chosen_tokens), 0)
                if repeated:
                    span = answer[-32:]
                    if len(span) < 32 or span not in answer[:-32]:
                        detector_unconfirmed_count += 1
                        handler.det.reset()
                    else:
                        elapsed_s = time.monotonic() - started_at
                        repeat_events.append({"token_idx": len(chosen_tokens),
                                              "pattern": detection.get("pattern"),
                                              "elapsed_s": round(elapsed_s, 3)})
                        print(f"SAFE_REPEAT source={source} "
                              f"token={len(chosen_tokens)} "
                              f"pattern={detection.get('pattern')} "
                              f"elapsed_s={elapsed_s:.1f}", flush=True)
                        if elapsed_s >= 300:
                            repeat_after_5m = True
                            ended = True
                            break
            if feedback:
                # Store an alternative from a different expert before any repeat is seen.
                if distributions and (not checkpoints or len(chosen_tokens) - checkpoints[-1]["length"] >= 5):
                    candidate_distributions = {
                        index: dict(sorted(values.items(),
                                           key=lambda item: item[1], reverse=True)[:4])
                        for index, values in distributions.items()
                    }
                    score, alt_token, alt_leader = choose_and_record(
                        handler, candidate_distributions, leader, token, probability,
                        random_mode=is_random)
                    if alt_token:
                        checkpoints.append({"prefix": prefix, "answer": prefix,
                                            "token": alt_token, "length": len(chosen_tokens),
                                            "leader": alt_leader,
                                            "prob": handler._last_branch_meta.get("candidate_prob", probability),
                                            "score": score, "is_visit": False,
                                            "utility_components": handler._last_branch_meta})
                    checkpoints = checkpoints[-50:]
                repeated, info = timed_detector(
                    handler.det, getattr(handler, "_active_trace", None),
                    probability, len(chosen_tokens), last_redirect)
                if repeated:
                    selected = select_and_record(handler, checkpoints,
                                                 len(chosen_tokens), last_redirect,
                                                 is_random)
                    if selected is not None and redirects < max_redirects:
                        selected["is_visit"] = True
                        trace = getattr(handler, "_active_trace", None)
                        if trace is not None:
                            trace.add_discarded_steps(
                                len(chosen_tokens) - (selected["length"] - 1))
                        answer = selected["prefix"] + selected["token"]
                        if method == "safe":
                            draft_ids = [entry["id"] for entry in
                                         handler.call_tokenizer(answer, _model_url(infos[drafter]))]
                        chosen_tokens = chosen_tokens[:selected["length"] - 1] + [selected["token"]]
                        confidence = confidence[:selected["length"] - 1] + [selected["prob"]]
                        leaders = leaders[:selected["length"] - 1] + [model_choice[selected["leader"]]]
                        last_redirect = selected["length"]
                        redirects += 1
                        checkpoints = [c for c in checkpoints if c["length"] <= selected["length"]]
                        repeat_strikes = 0
                        handler.det.reset()
                        break
                    repeat_strikes += 1
                    handler.det.reset()
                    if redirects >= max_redirects or repeat_strikes >= 2:
                        repeat_exhausted = True
                        ended = True
                        break
            if len(chosen_tokens) >= limit:
                break
        if ended or (chunk and chunk[-1][0] in EOS):
            break
    boxed = extract(answer, source=source) or ""
    return {"model_id": model_choice,
            "model_name": "||".join(info["model_name"] for info in infos),
            "safe_algorithm": ("experimental_gac_api_approx" if method == "safe" else None),
            "safe_probability_top_n": (2048 if method == "safe" else None),
            "safe_fb_candidate_top_n": (4 if method == "safe" and feedback else None),
            "repeat_events": repeat_events,
            "detector_unconfirmed_count": detector_unconfirmed_count,
            "repeat_timeout_seconds": (300 if method == "safe" and not feedback else None),
            "output": answer, "boxed_content": boxed,
            "think_content": answer.replace(boxed, "").strip(),
            "confidence": confidence, "leader": leaders,
            "token_cost": token_cost, "model_call_count": model_call_count,
            "is_rep": not stopped_by_eos,
            "stop_reason": "eos" if stopped_by_eos else
            ("repeat_after_5m" if repeat_after_5m else
             ("fallback_exhausted" if repeat_exhausted else "budget")),
            "fallback_stack_size": len(checkpoints), "redirect_count": redirects}
