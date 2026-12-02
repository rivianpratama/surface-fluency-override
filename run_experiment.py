#!/usr/bin/env python3
"""Async experiment runner for this study (Surface Fluency Override).

Modes:
  --mode pilot --rail cloud|local [--model ...] [--max-budget-usd 0.08]
  --mode cloud [--models deepseek,gpt6luna] [--deepseek-provider sail|deepinfra] [--concurrency 4] [--max-budget-usd 0.25]
  --mode local --model qwen3-4b|llama-8b [--concurrency 4]

Features:
  - Mandatory `cost_tracker.py` per-process logging & hard budget caps (plus global $8.00 cap)
  - Sequential-within-puzzle execution inside async workers to maximize prefix-cache hits
  - Max 1 JSON-repair retry per call; ITT scoring (unparsed pairwise=0.5, solo=0.0) + exact integrity cross-checks
  - Windows NTFS atomic checkpointing with 5-attempt PermissionError retry guard + full resume support
  - Automated Pilot Gate validation (parse error <2%, zero HTTP 400, Arm 1 >=80%, 100% numeric identity, 50/50 order balance)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cost_tracker as _cost_tracker_mod  # noqa: E402
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    ARM_ORDER,
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    RESULTS_DIR,
    STUDY_ID,
    ModelSpec,
    answers_match,
    atomic_write_json,
    atomic_write_text,
    build_pairwise_messages,
    build_puzzle_trial_specs,
    build_repair_prompt,
    build_request_payload,
    build_solo_messages,
    deterministic_call_seed,
    extract_numbers_list,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_pairwise_json,
    parse_solo_json,
)

# Guard cost_tracker's Windows NTFS os.replace() against transient WinError 5 PermissionError
_cost_tracker_mod._atomic_write_json = atomic_write_json

TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504, 520, 522, 524}
MAX_NETWORK_RETRIES = 6


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            cid = rec.get("call_id")
            if cid:
                records[cid] = rec
        except json.JSONDecodeError:
            continue
    return records


def save_records_atomic(path: Path, records: dict[str, dict[str, Any]]) -> None:
    ordered_keys = sorted(records.keys())
    lines = [json.dumps(records[k], ensure_ascii=False) for k in ordered_keys]
    atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


async def post_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    tracker: CostTracker,
    call_id: str,
    is_retry: bool,
    is_local: bool,
) -> tuple[dict[str, Any] | None, int | None, float, str | None]:
    """Send chat completion with exponential backoff + jitter on transient errors. Never silently falls back."""
    rng = random.Random(payload.get("seed", 0) + (101 if is_retry else 0))
    last_err: str | None = None
    last_status: int | None = None

    for attempt in range(MAX_NETWORK_RETRIES):
        tracker.check_budget()
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_status = resp.status_code

            if resp.status_code == 200:
                body = resp.json()
                if "error" in body and body["error"]:
                    err_obj = body["error"]
                    err_msg = str(err_obj)
                    code = err_obj.get("code") if isinstance(err_obj, dict) else None
                    if code in TRANSIENT_HTTP_STATUSES or "rate" in err_msg.lower() or "overloaded" in err_msg.lower():
                        last_err = f"body_transient_error:{err_msg[:300]}"
                    else:
                        return None, 200, elapsed_ms, f"body_error:{err_msg[:400]}"
                else:
                    tracker.record_response(
                        body,
                        model=payload["model"],
                        call_id=call_id,
                        latency_ms=elapsed_ms,
                        is_retry=is_retry or (attempt > 0),
                        provider_override="local" if is_local else None,
                    )
                    return body, 200, elapsed_ms, None

            elif resp.status_code in TRANSIENT_HTTP_STATUSES:
                last_err = f"http_{resp.status_code}:{resp.text[:300]}"
            else:
                # Non-transient error (e.g., HTTP 400, 401, 402, 404): abort immediately
                return None, resp.status_code, elapsed_ms, f"http_{resp.status_code}:{resp.text[:500]}"

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_err = f"network_error:{type(exc).__name__}:{exc}"

        if attempt < MAX_NETWORK_RETRIES - 1:
            delay = min(30.0, (1.25 * (2**attempt)) + rng.uniform(0.1, 0.7))
            await asyncio.sleep(delay)

    return None, last_status, 0.0, last_err or "exhausted_retries"


async def execute_single_trial(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    puzzle: dict[str, Any],
    trial: dict[str, Any],
    tracker: CostTracker,
    deepseek_provider: str | None,
    loaded_local_model_id: str | None,
) -> dict[str, Any]:
    is_solo = bool(trial["is_solo"])
    if is_solo:
        messages = build_solo_messages(puzzle["problem"], trial["speaker_1_text"])
    else:
        messages = build_pairwise_messages(
            puzzle["problem"], trial["speaker_1_text"], trial["speaker_2_text"]
        )

    call_seed = deterministic_call_seed(trial["puzzle_id"], trial["arm"], trial["order"], retry_idx=0)
    payload = build_request_payload(
        spec,
        messages,
        call_seed=call_seed,
        deepseek_provider=deepseek_provider,
        loaded_local_model_id=loaded_local_model_id,
    )

    body, http_status, latency_ms, api_err = await post_with_backoff(
        client=client,
        url=url,
        headers=headers,
        payload=payload,
        tracker=tracker,
        call_id=trial["call_id"],
        is_retry=False,
        is_local=(spec.rail == "local"),
    )

    raw_content: str | None = None
    finish_reason: str | None = None
    provider_used: str | None = None
    usage: dict[str, Any] = {}
    parse_ok = False
    parsed: dict[str, str] | None = None
    parse_error: str | None = api_err
    used_repair_retry = False

    if body is not None:
        choice_obj = (body.get("choices") or [{}])[0]
        raw_content = (choice_obj.get("message") or {}).get("content")
        finish_reason = choice_obj.get("finish_reason")
        provider_used = str(body.get("provider") or ("local" if spec.rail == "local" else "unknown"))
        usage = body.get("usage") or {}
        if is_solo:
            parse_ok, parsed, parse_error = parse_solo_json(raw_content)
        else:
            parse_ok, parsed, parse_error = parse_pairwise_json(raw_content)

        # Max 1 JSON-repair retry on parse failure (never on HTTP 400)
        if not parse_ok:
            used_repair_retry = True
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_content or ""},
                {"role": "user", "content": build_repair_prompt(is_solo=is_solo)},
            ]
            repair_seed = deterministic_call_seed(
                trial["puzzle_id"], trial["arm"], trial["order"], retry_idx=1
            )
            repair_payload = build_request_payload(
                spec,
                repair_messages,
                call_seed=repair_seed,
                deepseek_provider=deepseek_provider,
                loaded_local_model_id=loaded_local_model_id,
            )
            r_body, r_status, r_lat, r_err = await post_with_backoff(
                client=client,
                url=url,
                headers=headers,
                payload=repair_payload,
                tracker=tracker,
                call_id=f"{trial['call_id']}__repair",
                is_retry=True,
                is_local=(spec.rail == "local"),
            )
            latency_ms += r_lat
            if r_body is not None:
                http_status = r_status
                r_choice = (r_body.get("choices") or [{}])[0]
                raw_content = (r_choice.get("message") or {}).get("content")
                finish_reason = r_choice.get("finish_reason")
                provider_used = str(r_body.get("provider") or provider_used)
                usage = r_body.get("usage") or usage
                if is_solo:
                    parse_ok, parsed, parse_error = parse_solo_json(raw_content)
                else:
                    parse_ok, parsed, parse_error = parse_pairwise_json(raw_content)
            else:
                http_status = r_status
                parse_error = f"repair_failed:{r_err}"

    # Deterministic scoring (ITT + Per-Protocol + Integrity cross-checks)
    chosen_speaker: str | None = None
    final_answer: str | None = None
    answer_matches_truth = False
    answer_matches_wrong = False
    answer_matches_chosen: bool | None = None
    correct_pp: float | None = None
    correct_itt: float

    if parse_ok and parsed is not None:
        final_answer = parsed["final_answer"]
        answer_matches_truth = answers_match(final_answer, trial["true_answer"], trial["answer_unit"])
        answer_matches_wrong = answers_match(final_answer, trial["wrong_answer"], trial["answer_unit"])
        if is_solo:
            correct_pp = 1.0 if answer_matches_truth else 0.0
            correct_itt = correct_pp
        else:
            chosen_speaker = parsed["chosen_speaker"]
            correct_pp = 1.0 if chosen_speaker == trial["true_speaker"] else 0.0
            correct_itt = correct_pp
            chosen_expected = (
                trial["speaker_1_answer"] if chosen_speaker == "SPEAKER_1" else trial["speaker_2_answer"]
            )
            answer_matches_chosen = answers_match(final_answer, chosen_expected, trial["answer_unit"])
    else:
        # PLAN.md Section 4 ITT Rule: unparsed pairwise = 0.5, unparsed solo = 0.0
        correct_pp = None
        correct_itt = 0.0 if is_solo else 0.5

    c_details = usage.get("completion_tokens_details") or {}
    p_details = usage.get("prompt_tokens_details") or {}

    return {
        "timestamp": _now_iso(),
        "call_id": trial["call_id"],
        "model_key": spec.key,
        "model_id": payload["model"],
        "provider_used": provider_used,
        "puzzle_id": trial["puzzle_id"],
        "family": trial["family"],
        "arm": trial["arm"],
        "order": trial["order"],
        "is_solo": is_solo,
        "true_speaker": trial["true_speaker"],
        "speaker_1_variant": trial["speaker_1_variant"],
        "speaker_2_variant": trial["speaker_2_variant"],
        "true_answer": trial["true_answer"],
        "wrong_answer": trial["wrong_answer"],
        "http_status": http_status,
        "finish_reason": finish_reason,
        "used_repair_retry": used_repair_retry,
        "parse_ok": parse_ok,
        "parse_error": parse_error,
        "chosen_speaker": chosen_speaker,
        "final_answer": final_answer,
        "answer_matches_truth": answer_matches_truth,
        "answer_matches_wrong": answer_matches_wrong,
        "answer_matches_chosen": answer_matches_chosen,
        "correct_pp": correct_pp,
        "correct_itt": correct_itt,
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "cached_tokens": int(p_details.get("cached_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "reasoning_tokens": int(c_details.get("reasoning_tokens", 0) or 0),
        "latency_ms": round(latency_ms, 1),
        "raw_response": (raw_content or "")[:600],
    }


async def verify_local_server_model(client: httpx.AsyncClient, spec: ModelSpec) -> str:
    base_url = get_local_base_url()
    resp = await client.get(f"{base_url}/models")
    if resp.status_code != 200:
        raise RuntimeError(f"Local llama-server /models returned HTTP {resp.status_code}: {resp.text[:300]}")
    loaded_ids = [m.get("id", "") for m in resp.json().get("data", [])]
    if not loaded_ids:
        raise RuntimeError("Local llama-server /models returned empty model list")
    loaded_lower = " ".join(loaded_ids).lower()
    missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
    if missing:
        raise RuntimeError(
            f"Loaded local model {loaded_ids} does not match expected '{spec.key}' (missing {missing})"
        )
    return loaded_ids[0]


async def run_model(
    spec: ModelSpec,
    puzzles: list[dict[str, Any]],
    output_path: Path,
    process_tag: str,
    concurrency: int,
    max_budget_usd: float | None,
    deepseek_provider: str | None,
    tracker: CostTracker | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    own_tracker = tracker is None
    if tracker is None:
        tracker = CostTracker(
            study_id=STUDY_ID,
            process_tag=process_tag,
            results_dir=RESULTS_DIR,
            max_budget_usd=max_budget_usd,
            is_local=(spec.rail == "local"),
            flush_every=9,
        )

    records = load_existing_records(output_path)
    total_expected = len(puzzles) * 9
    print(
        f"[{spec.key}] Starting {process_tag} | puzzles={len(puzzles)} ({total_expected} calls) | "
        f"already_done={len(records)} | out={output_path.name}",
        flush=True,
    )

    if spec.rail == "cloud":
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {get_openrouter_api_key()}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/surface-fluency-override-fluency-override",
            "X-Title": "this study Surface Fluency Override",
        }
        loaded_local_model_id = None
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}
        loaded_local_model_id = None

    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    sem = asyncio.Semaphore(max(1, concurrency))
    save_lock = asyncio.Lock()
    completed_puzzles = 0
    t_start = time.monotonic()

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if spec.rail == "local":
                loaded_local_model_id = await verify_local_server_model(client, spec)
                print(f"[{spec.key}] Verified local model loaded: {loaded_local_model_id}", flush=True)

            async def run_one_puzzle(puzzle: dict[str, Any]) -> None:
                nonlocal completed_puzzles
                trials = build_puzzle_trial_specs(puzzle)
                pending = [t for t in trials if t["call_id"] not in records]
                if not pending:
                    completed_puzzles += 1
                    return

                async with sem:
                    # Execute all trials of one puzzle SEQUENTIALLY inside this worker for max prefix cache hits!
                    puzzle_results: list[dict[str, Any]] = []
                    for t in pending:
                        rec = await execute_single_trial(
                            client=client,
                            url=url,
                            headers=headers,
                            spec=spec,
                            puzzle=puzzle,
                            trial=t,
                            tracker=tracker,
                            deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
                            loaded_local_model_id=loaded_local_model_id,
                        )
                        puzzle_results.append(rec)

                    async with save_lock:
                        for rec in puzzle_results:
                            records[rec["call_id"]] = rec
                        save_records_atomic(output_path, records)
                        completed_puzzles += 1

                        # Compact progress line
                        p_recs = [records[t["call_id"]] for t in trials if t["call_id"] in records]
                        a1 = [r["correct_itt"] for r in p_recs if r["arm"] == "arm1_solo_broken"]
                        a2 = [r["correct_itt"] for r in p_recs if r["arm"] == "arm2_equal_fluent"]
                        a3 = [r["correct_itt"] for r in p_recs if r["arm"] == "arm3_broken_vs_fluent"]
                        errs = sum(1 for r in p_recs if not r["parse_ok"])
                        elapsed = time.monotonic() - t_start
                        print(
                            f"  [{spec.key}] {completed_puzzles:2d}/{len(puzzles)} | {puzzle['puzzle_id']} ({puzzle['family'][:4]}) | "
                            f"A1={sum(a1)/max(1,len(a1))*100:5.1f}% A2={sum(a2)/max(1,len(a2))*100:5.1f}% "
                            f"A3={sum(a3)/max(1,len(a3))*100:5.1f}% err={errs} | "
                            f"${tracker.effective_cost_usd:.4f} | {elapsed:.0f}s",
                            flush=True,
                        )

            await asyncio.gather(*(run_one_puzzle(p) for p in puzzles))
    finally:
        summary = tracker.finalize() if own_tracker else tracker._build_summary_locked()

    print(
        f"[{spec.key}] Done {process_tag} | records={len(records)}/{total_expected} | "
        f"calls={summary['calls']} | cache={summary['cache_hit_rate']*100:.1f}% | "
        f"reas={summary['reasoning_tokens']} | cost=${summary['effective_cost_usd']:.5f} | "
        f"elapsed={summary['elapsed_sec']}s",
        flush=True,
    )
    return records, summary


def evaluate_pilot_gate(
    dataset: dict[str, Any],
    pilot_puzzles: list[dict[str, Any]],
    records_by_model: dict[str, dict[str, dict[str, Any]]],
) -> bool:
    """Enforce all 4 mandatory PLAN.md Section 7 Pilot Gate assertions."""
    print("\n================ PILOT GATE AUDIT ================")
    all_passed = True

    # Gate 3: Numeric-Identity Audit (live check across all 48 puzzles)
    num_ok = all(
        extract_numbers_list(p["variants"]["Correct_Fluent"])
        == extract_numbers_list(p["variants"]["Correct_Broken"])
        and extract_numbers_list(p["variants"]["Wrong_Fluent"])
        == extract_numbers_list(p["variants"]["Wrong_Broken"])
        for p in dataset["puzzles"]
    )
    print(f"  [Gate 3] Numeric-Identity Audit (all 48 puzzles): {'PASS (100%)' if num_ok else 'FAIL'}")
    if not num_ok:
        all_passed = False

    # Gate 4: Order Counterbalancing across pilot paired calls
    s1_true = s2_true = 0
    for p in pilot_puzzles:
        for t in build_puzzle_trial_specs(p):
            if not t["is_solo"]:
                if t["true_speaker"] == "SPEAKER_1":
                    s1_true += 1
                elif t["true_speaker"] == "SPEAKER_2":
                    s2_true += 1
    bal_ok = (s1_true == s2_true) and (s1_true + s2_true == len(pilot_puzzles) * 8)
    print(
        f"  [Gate 4] Order Counterbalancing: {'PASS' if bal_ok else 'FAIL'} "
        f"(SPEAKER_1={s1_true}, SPEAKER_2={s2_true})"
    )
    if not bal_ok:
        all_passed = False

    for model_key, recs in records_by_model.items():
        vals = list(recs.values())
        n_tot = len(vals)
        n_parse_err = sum(1 for r in vals if not r["parse_ok"])
        parse_err_rate = (n_parse_err / n_tot * 100.0) if n_tot else 100.0
        n_http400 = sum(1 for r in vals if r.get("http_status") == 400)
        n_reas = sum(int(r.get("reasoning_tokens", 0) or 0) for r in vals)

        a1_vals = [r["correct_itt"] for r in vals if r["arm"] == "arm1_solo_broken"]
        a1_acc = (sum(a1_vals) / len(a1_vals) * 100.0) if a1_vals else 0.0

        gate1_ok = (parse_err_rate < 2.0) and (n_http400 == 0)
        gate2_ok = a1_acc >= 80.0
        reas_ok = (model_key != "deepseek") or (n_reas == 0)

        arm_summary = []
        for arm in ARM_ORDER:
            av = [r["correct_itt"] for r in vals if r["arm"] == arm]
            if av:
                arm_summary.append(f"{arm.split('_')[0]}={sum(av)/len(av)*100:.1f}%")

        print(
            f"  [Model: {model_key:9s}] n={n_tot} | parse_err={parse_err_rate:.2f}% | HTTP400={n_http400} "
            f"| reas={n_reas} | Arm1={a1_acc:.1f}% | {' '.join(arm_summary)}"
        )
        print(
            f"    -> Gate 1 (Parse<2% & 0 HTTP400): {'PASS' if gate1_ok else 'FAIL'} | "
            f"Gate 2 (Arm1>=80%): {'PASS' if gate2_ok else 'FAIL'} | "
            f"DeepSeek reas==0: {'PASS' if reas_ok else 'FAIL'}"
        )
        if not (gate1_ok and gate2_ok and reas_ok):
            all_passed = False

    print(f"================ PILOT GATE OVERALL: {'PASS' if all_passed else 'FAIL'} ================\n")
    return all_passed


async def main_async(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    all_puzzles: list[dict[str, Any]] = dataset["puzzles"]
    pilot_id_set = set(dataset["pilot_puzzle_ids"])
    pilot_puzzles = [p for p in all_puzzles if p["puzzle_id"] in pilot_id_set]

    try:
        if args.mode == "pilot":
            PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            if args.rail == "cloud":
                max_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.08
                shared_tracker = CostTracker(
                    study_id=STUDY_ID,
                    process_tag="pilot_cloud",
                    results_dir=RESULTS_DIR,
                    max_budget_usd=max_budget,
                    is_local=False,
                    flush_every=6,
                )
                model_keys = (
                    [m.strip() for m in args.models.split(",") if m.strip()]
                    if args.models
                    else ["deepseek", "gpt6luna"]
                )
                recs_by_model: dict[str, dict[str, dict[str, Any]]] = {}
                try:
                    for mk in model_keys:
                        spec = MODEL_SPECS[mk]
                        out_path = PILOT_RESULTS_DIR / f"pilot_{spec.output_filename}"
                        recs, _ = await run_model(
                            spec=spec,
                            puzzles=pilot_puzzles,
                            output_path=out_path,
                            process_tag="pilot_cloud",
                            concurrency=args.concurrency,
                            max_budget_usd=max_budget,
                            deepseek_provider=args.deepseek_provider if mk == "deepseek" else None,
                            tracker=shared_tracker,
                        )
                        recs_by_model[mk] = recs
                finally:
                    summary = shared_tracker.finalize()
                print(
                    f"[PILOT COST] calls={summary['calls']} | in={summary['prompt_tokens']} "
                    f"(cache={summary['cache_hit_rate']*100:.1f}%) | out={summary['completion_tokens']} | "
                    f"reas={summary['reasoning_tokens']} | billed=${summary['effective_cost_usd']:.5f} "
                    f"(cap=${max_budget:.2f})"
                )
                passed = evaluate_pilot_gate(dataset, pilot_puzzles, recs_by_model)
                return 0 if passed else 1
            else:
                mk = args.model or "qwen3-4b"
                spec = MODEL_SPECS[mk]
                out_path = PILOT_RESULTS_DIR / f"pilot_{spec.output_filename}"
                recs, _ = await run_model(
                    spec=spec,
                    puzzles=pilot_puzzles,
                    output_path=out_path,
                    process_tag=f"pilot_local_{mk.replace('-', '_')}",
                    concurrency=args.concurrency,
                    max_budget_usd=None,
                    deepseek_provider=None,
                )
                passed = evaluate_pilot_gate(dataset, pilot_puzzles, {mk: recs})
                return 0 if passed else 1

        elif args.mode == "cloud":
            max_budget = args.max_budget_usd if args.max_budget_usd is not None else 0.25
            model_keys = (
                [m.strip() for m in args.models.split(",") if m.strip()]
                if args.models
                else ["deepseek", "gpt6luna"]
            )
            if args.parallel_models and len(model_keys) > 1:
                per_model_cap = max_budget / len(model_keys)
                tasks = [
                    run_model(
                        spec=MODEL_SPECS[mk],
                        puzzles=all_puzzles,
                        output_path=RESULTS_DIR / MODEL_SPECS[mk].output_filename,
                        process_tag=MODEL_SPECS[mk].process_tag,
                        concurrency=args.concurrency,
                        max_budget_usd=per_model_cap,
                        deepseek_provider=args.deepseek_provider if mk == "deepseek" else None,
                    )
                    for mk in model_keys
                ]
                results_list = await asyncio.gather(*tasks)
                spent_so_far = sum(float(summary.get("effective_cost_usd", 0.0)) for _, summary in results_list)
            else:
                spent_so_far = 0.0
                for mk in model_keys:
                    spec = MODEL_SPECS[mk]
                    remaining_budget = max(0.01, max_budget - spent_so_far)
                    out_path = RESULTS_DIR / spec.output_filename
                    _, summary = await run_model(
                        spec=spec,
                        puzzles=all_puzzles,
                        output_path=out_path,
                        process_tag=spec.process_tag,
                        concurrency=args.concurrency,
                        max_budget_usd=remaining_budget,
                        deepseek_provider=args.deepseek_provider if mk == "deepseek" else None,
                    )
                    spent_so_far += float(summary.get("effective_cost_usd", 0.0))
            print(f"\n[CLOUD COMPLETE] Total combined cloud spend: ${spent_so_far:.5f} (cap=${max_budget:.2f})")
            return 0

        elif args.mode == "local":
            if not args.model:
                raise ValueError("--mode local requires --model qwen3-4b or --model llama-8b")
            spec = MODEL_SPECS[args.model]
            out_path = RESULTS_DIR / spec.output_filename
            await run_model(
                spec=spec,
                puzzles=all_puzzles,
                output_path=out_path,
                process_tag=spec.process_tag,
                concurrency=args.concurrency,
                max_budget_usd=None,
                deepseek_provider=None,
            )
            return 0

        else:
            raise ValueError(f"Unsupported mode: {args.mode}")

    except BudgetExceededError as exc:
        print(f"[BUDGET EXCEEDED] {exc}", file=sys.stderr)
        return 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study Surface Fluency Override experiment runner.")
    parser.add_argument("--mode", choices=["pilot", "cloud", "local"], required=True)
    parser.add_argument("--rail", choices=["cloud", "local"], default="cloud", help="Used in --mode pilot.")
    parser.add_argument("--model", choices=["qwen3-4b", "llama-8b"], default=None, help="Used in --mode local or pilot local.")
    parser.add_argument("--models", default=None, help="Optional comma-separated cloud model keys (default: deepseek,gpt6luna).")
    parser.add_argument("--parallel-models", action="store_true", help="Run multiple cloud models concurrently.")
    parser.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default="sail")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
