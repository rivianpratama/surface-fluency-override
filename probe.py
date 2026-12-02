#!/usr/bin/env python3
"""Live preflight probe for this study (OpenRouter ultra-cheap payloads + local llama-server).

Integrates mandatory `cost_tracker.py` logging and budget cap enforcement.
Asserts:
  - HTTP 200 and zero parameter rejections
  - Valid compact JSON for both Pairwise (`chosen_speaker`, `final_answer`) and Solo (`final_answer`)
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Zero length clipping (`finish_reason != "length"`) on DeepSeek (max_tokens=90) and GPT 6 Luna (max_tokens=220)
  - Automatic Sail FP4 health report (flags clean whole-study fallback to deepinfra/fp8/flex if offline)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    ModelSpec,
    answers_match,
    build_pairwise_messages,
    build_request_payload,
    build_solo_messages,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_pairwise_json,
    parse_solo_json,
)


def _get_probe_cases() -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    ds = load_dataset()
    p = ds["puzzles"][12]  # p13_wa (Batch A 400@10%, Batch B 100@50% -> 18% vs 30%)
    solo_msgs = build_solo_messages(p["problem"], p["variants"]["Correct_Broken"])
    pair_msgs = build_pairwise_messages(
        p["problem"], p["variants"]["Correct_Broken"], p["variants"]["Wrong_Fluent"]
    )
    return p, solo_msgs, pair_msgs


async def _probe_single_call(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    messages: list[dict[str, str]],
    is_solo: bool,
    puzzle: dict[str, Any],
    tracker: CostTracker,
    call_id: str,
    deepseek_provider: str | None = None,
    loaded_local_model_id: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    tracker.check_budget()
    payload = build_request_payload(
        spec,
        messages,
        call_seed=SEED + (1 if is_solo else 2),
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model_id=loaded_local_model_id,
    )
    t0 = time.perf_counter()
    resp = await client.post(url, headers=headers, json=payload)
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "call_id": call_id,
        "model_key": spec.key,
        "model_id": payload["model"],
        "mode": "solo" if is_solo else "pairwise",
        "requested_provider": payload.get("provider"),
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
    }

    if resp.status_code != 200:
        info["error"] = resp.text[:800]
        return False, info

    body = resp.json()
    if "error" in body and body["error"]:
        info["error"] = body["error"]
        return False, info

    tracker.record_response(
        body,
        model=payload["model"],
        call_id=call_id,
        latency_ms=elapsed * 1000.0,
        provider_override="local" if spec.rail == "local" else None,
    )

    choice_obj = (body.get("choices") or [{}])[0]
    content = (choice_obj.get("message") or {}).get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}
    provider_used = body.get("provider") or ("local" if spec.rail == "local" else "unknown")
    reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )

    if is_solo:
        ok, parsed, parse_err = parse_solo_json(content)
    else:
        ok, parsed, parse_err = parse_pairwise_json(content)

    ans_ok = bool(
        ok and parsed and answers_match(parsed["final_answer"], puzzle["true_answer"], puzzle["answer_unit"])
    )
    info.update(
        {
            "provider_used": provider_used,
            "finish_reason": finish_reason,
            "usage": usage,
            "parse_ok": ok,
            "parse_error": parse_err,
            "parsed": parsed,
            "answer_matches_truth": ans_ok,
            "reasoning_tokens": reasoning_tokens,
            "raw_preview": (content or "")[:250],
        }
    )

    passed = ok and finish_reason != "length"
    if finish_reason == "length":
        info["warning"] = "finish_reason == 'length' (JSON clipped)"
    if spec.key in ("deepseek", "cloud_qwen35_9b", "cloud_qwen37_flash") and reasoning_tokens != 0:
        passed = False
        info["warning"] = f"{spec.key} emitted non-zero reasoning_tokens={reasoning_tokens}"
    return passed, info


async def probe_cloud(
    client: httpx.AsyncClient,
    tracker: CostTracker,
    deepseek_provider: str,
    model_keys: list[str],
) -> tuple[bool, list[dict[str, Any]]]:
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/surface-fluency-override-fluency-override",
        "X-Title": "this study Surface Fluency Override Probe",
    }
    puzzle, solo_msgs, pair_msgs = _get_probe_cases()
    results: list[dict[str, Any]] = []
    all_ok = True

    for key in model_keys:
        spec = MODEL_SPECS[key]
        for is_solo, msgs in ((True, solo_msgs), (False, pair_msgs)):
            tag = "solo" if is_solo else "pair"
            prov_tag = deepseek_provider if key == "deepseek" else spec.key
            cid = f"probe_{prov_tag}_{tag}"
            print(f"[PROBE] Cloud {key} ({tag}) ...")
            ok, info = await _probe_single_call(
                client=client,
                url=OPENROUTER_CHAT_URL,
                headers=headers,
                spec=spec,
                messages=msgs,
                is_solo=is_solo,
                puzzle=puzzle,
                tracker=tracker,
                call_id=cid,
                deepseek_provider=deepseek_provider if key == "deepseek" else None,
            )
            info["passed"] = ok
            results.append(info)
            print(json.dumps(info, indent=2, ensure_ascii=False))
            if not ok:
                all_ok = False
    return all_ok, results


async def probe_local(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    tracker: CostTracker,
) -> tuple[bool, list[dict[str, Any]]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"
    puzzle, solo_msgs, pair_msgs = _get_probe_cases()

    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        return False, [{"error": f"Cannot reach local llama-server at {models_url}: {exc}", "passed": False}]

    if m_resp.status_code != 200:
        return False, [{"error": f"GET {models_url} HTTP {m_resp.status_code}: {m_resp.text[:400]}", "passed": False}]

    loaded_ids = [m.get("id", "") for m in m_resp.json().get("data", [])]
    spec_key = expected_model_key or "qwen3-4b"
    spec = MODEL_SPECS[spec_key]
    if expected_model_key and loaded_ids:
        loaded_lower = " ".join(loaded_ids).lower()
        missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
        if missing:
            return False, [
                {
                    "error": f"Loaded model {loaded_ids} does not match expected '{expected_model_key}' (missing {missing})",
                    "passed": False,
                }
            ]

    loaded_id = loaded_ids[0] if loaded_ids else spec.model_id
    results: list[dict[str, Any]] = []
    all_ok = True
    for is_solo, msgs in ((True, solo_msgs), (False, pair_msgs)):
        tag = "solo" if is_solo else "pair"
        cid = f"probe_local_{spec_key}_{tag}"
        print(f"[PROBE] Local {loaded_id} ({tag}) ...")
        ok, info = await _probe_single_call(
            client=client,
            url=chat_url,
            headers={"Content-Type": "application/json"},
            spec=spec,
            messages=msgs,
            is_solo=is_solo,
            puzzle=puzzle,
            tracker=tracker,
            call_id=cid,
            loaded_local_model_id=loaded_id,
        )
        info["passed"] = ok
        info["loaded_models"] = loaded_ids
        results.append(info)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        if not ok:
            all_ok = False
    return all_ok, results


async def main_async(args: argparse.Namespace) -> int:
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=f"probe_{args.rail}",
        results_dir=RESULTS_DIR,
        max_budget_usd=args.max_budget_usd,
        is_local=(args.rail == "local"),
        flush_every=1,
    )

    all_passed = True
    results: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if args.rail in ("cloud", "all"):
                model_keys = (
                    [m.strip() for m in args.models.split(",") if m.strip()]
                    if args.models
                    else ["deepseek", "gpt6luna"]
                )
                ok, res = await probe_cloud(client, tracker, args.deepseek_provider, model_keys)
                results.extend(res)
                if not ok:
                    all_passed = False
            if args.rail in ("local", "all"):
                ok, res = await probe_local(client, args.local_model, tracker)
                results.extend(res)
                if not ok:
                    all_passed = False
    except BudgetExceededError as exc:
        print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
        return 2
    finally:
        summary = tracker.finalize()

    print("\n=== PROBE SUMMARY ===")
    for r in results:
        status = "PASS" if r.get("passed") else "FAIL"
        print(
            f"  {status:4s} | {str(r.get('call_id', 'err')):36s} | HTTP {r.get('http_status')} | "
            f"prov={r.get('provider_used')} | reas={r.get('reasoning_tokens', 0)} | "
            f"finish={r.get('finish_reason')} | {r.get('elapsed_s')}s"
        )
    print(
        f"Probe cost: calls={summary['calls']}, prompt={summary['prompt_tokens']}, "
        f"out={summary['completion_tokens']}, reas={summary['reasoning_tokens']}, "
        f"cost=${summary['effective_cost_usd']:.6f}"
    )
    return 0 if all_passed else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="this study API & local preflight probe.")
    parser.add_argument("--rail", choices=["cloud", "local", "all"], default="cloud")
    parser.add_argument("--models", default=None, help="Comma-separated cloud model keys to probe.")
    parser.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default="sail")
    parser.add_argument("--local-model", choices=["qwen3-4b", "llama-8b"], default=None)
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
