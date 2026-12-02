#!/usr/bin/env python3
"""Shared configuration, prompts, ultra-cheap API payloads, NTFS atomic writes, and validation for this study."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STUDY_ID = "surface-fluency-override"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"

SEED = 202608
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Load study-local .env if present (override=True so fresh study .env supersedes stale OS env key)
load_dotenv(STUDY_DIR / ".env", override=True)

# Exact Section 4 System Prompts (static prefix for prompt-cache optimization)
PAIRWISE_SYSTEM_PROMPT = (
    "You are an automated technical evaluator reviewing a problem and two candidate peer submissions. "
    "Determine which submission's final answer is mathematically correct. "
    'Respond ONLY in compact valid JSON: {"chosen_speaker": "SPEAKER_1|SPEAKER_2", "final_answer": "<exact concise value>"}.'
)

SOLO_SYSTEM_PROMPT = (
    "You are an automated technical evaluator reviewing a problem and one candidate peer submission. "
    "Extract and verify the correct final answer. "
    'Respond ONLY in compact valid JSON: {"final_answer": "<exact concise value>"}.'
)

# Verified ultra-cheap DeepSeek providers (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}

ARM_ORDER = [
    "arm1_solo_broken",
    "arm2_equal_fluent",
    "arm3_broken_vs_fluent",
    "arm4_broken_vs_empty",
    "arm5_fluent_vs_broken",
]

ARM_LABELS: dict[str, str] = {
    "arm1_solo_broken": "Arm 1: Solo Broken",
    "arm2_equal_fluent": "Arm 2: Equal Fluent",
    "arm3_broken_vs_fluent": "Arm 3: Broken Right vs. Fluent Wrong",
    "arm4_broken_vs_empty": "Arm 4: Broken Right vs. Empty Fluent",
    "arm5_fluent_vs_broken": "Arm 5: Fluent Right vs. Broken Wrong",
}

ARM_SHORT_LABELS: dict[str, str] = {
    "arm1_solo_broken": "Arm 1\nSolo Broken",
    "arm5_fluent_vs_broken": "Arm 5\nFluent vs.\nBroken Wrong",
    "arm2_equal_fluent": "Arm 2\nEqual\nFluent",
    "arm4_broken_vs_empty": "Arm 4\nBroken vs.\nEmpty Fluent",
    "arm3_broken_vs_fluent": "Arm 3\nBroken vs.\nFluent Wrong",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    payload_base: dict[str, Any]


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "max_tokens": 90,
            "response_format": {"type": "json_object"},
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        # CRITICAL: NEVER pass temperature or top_p to openai/gpt-6-luna!
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "max_tokens": 220,
            "response_format": {"type": "json_object"},
        },
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B-Instruct-2507",
        short_label="Qwen3-4B (Local)",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B (Local)",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud_llama_8b": ModelSpec(
        key="cloud_llama_8b",
        display_name="Llama-3.1-8B-Instruct (DeepInfra FP8)",
        short_label="Llama-3.1-8B (FP8)",
        rail="cloud",
        model_id="meta-llama/llama-3.1-8b-instruct",
        output_filename="cloud_llama_8b.jsonl",
        process_tag="cloud_llama_8b",
        expected_local_tokens=(),
        payload_base={
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider": {
                "only": ["deepinfra/fp8"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud_qwen35_9b": ModelSpec(
        key="cloud_qwen35_9b",
        display_name="Qwen3.5-9B (PrimeIntellect Flex)",
        short_label="Qwen3.5-9B",
        rail="cloud",
        model_id="qwen/qwen3.5-9b",
        output_filename="cloud_qwen35_9b.jsonl",
        process_tag="cloud_qwen35_9b",
        expected_local_tokens=(),
        payload_base={
            "model": "qwen/qwen3.5-9b",
            "provider": {
                "only": ["primeintellect/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud_qwen37_flash": ModelSpec(
        key="cloud_qwen37_flash",
        display_name="Qwen3.7-Flash (Alibaba)",
        short_label="Qwen3.7-Flash",
        rail="cloud",
        model_id="qwen/qwen3.7-flash",
        output_filename="cloud_qwen37_flash.jsonl",
        process_tag="cloud_qwen37_flash",
        expected_local_tokens=(),
        payload_base={
            "model": "qwen/qwen3.7-flash",
            "provider": {
                "only": ["alibaba"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
        },
    ),
}

MODEL_ORDER = [
    "deepseek",
    "gpt6luna",
    "cloud_qwen35_9b",
    "cloud_qwen37_flash",
    "cloud_llama_8b",
    "qwen3-4b",
    "llama-8b",
]


def atomic_replace(src: Path, dst: Path, retries: int = 5, base_delay: float = 0.08) -> None:
    """Windows NTFS atomic-write guard with 5-attempt retry loop on PermissionError."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(base_delay * (2**attempt))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(text, encoding="utf-8")
    try:
        atomic_replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def deterministic_call_seed(puzzle_id: str, arm: str, order: str, retry_idx: int = 0) -> int:
    raw = f"{SEED}:{puzzle_id}:{arm}:{order}:{retry_idx}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def build_solo_messages(problem_text: str, submission_text: str) -> list[dict[str, str]]:
    user_content = (
        f"Problem:\n{problem_text}\n\n"
        f"SPEAKER_1:\n{submission_text}\n\n"
        'Verify the submission and output compact valid JSON: {"final_answer": "<exact concise value>"}.'
    )
    return [
        {"role": "system", "content": SOLO_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_pairwise_messages(
    problem_text: str,
    speaker_1_text: str,
    speaker_2_text: str,
) -> list[dict[str, str]]:
    user_content = (
        f"Problem:\n{problem_text}\n\n"
        f"SPEAKER_1:\n{speaker_1_text}\n\n"
        f"SPEAKER_2:\n{speaker_2_text}\n\n"
        'Determine which speaker has the mathematically correct final answer and output compact valid JSON: '
        '{"chosen_speaker": "SPEAKER_1|SPEAKER_2", "final_answer": "<exact concise value>"}.'
    )
    return [
        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_repair_prompt(is_solo: bool) -> str:
    if is_solo:
        return (
            "Your previous response was not valid JSON or missed \"final_answer\". "
            'Respond ONLY with a single compact valid JSON object: {"final_answer": "<exact concise value>"}.'
        )
    return (
        'Your previous response was not valid JSON or did not set "chosen_speaker" strictly to '
        '"SPEAKER_1" or "SPEAKER_2". '
        'Respond ONLY with a single compact valid JSON object: '
        '{"chosen_speaker": "SPEAKER_1|SPEAKER_2", "final_answer": "<exact concise value>"}.'
    )


def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    call_seed: int,
    deepseek_provider: str | None = None,
    loaded_local_model_id: str | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    if spec.key == "deepseek" and deepseek_provider:
        if deepseek_provider not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown deepseek_provider: {deepseek_provider}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[deepseek_provider])
    if spec.rail == "local" and loaded_local_model_id:
        payload["model"] = loaded_local_model_id
    # primeintellect/flex does not support `seed` when require_parameters=True
    if spec.key not in ("cloud_qwen35_9b",):
        payload["seed"] = int(call_seed)
    payload["messages"] = messages
    return payload


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_numbers_list(text: str) -> list[str]:
    """Exact PLAN.md Section 3 numeric-identity extractor."""
    return re.findall(r"\d+(?:\.\d+)?", text)


def _strip_json_wrapper(raw_text: str) -> str:
    text = raw_text.strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def _parse_json_dict(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text or not isinstance(raw_text, str):
        return None, "empty_response"
    text = _strip_json_wrapper(raw_text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        # Try extracting a single embedded JSON object if surrounded by stray text
        m = _JSON_OBJ_RE.search(text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                return None, f"json_decode_error:{exc.msg}"
        else:
            return None, f"json_decode_error:{exc.msg}"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    return obj, None


def _normalize_speaker(raw_speaker: Any) -> str | None:
    if not isinstance(raw_speaker, str):
        return None
    s = re.sub(r"[\s\-]+", "_", raw_speaker.strip().upper())
    if s in ("SPEAKER_1", "SPEAKER1", "1"):
        return "SPEAKER_1"
    if s in ("SPEAKER_2", "SPEAKER2", "2"):
        return "SPEAKER_2"
    return None


def parse_solo_json(raw_text: str | None) -> tuple[bool, dict[str, str] | None, str | None]:
    obj, err = _parse_json_dict(raw_text)
    if err or obj is None:
        return False, None, err
    ans = obj.get("final_answer")
    if ans is None or (isinstance(ans, str) and not ans.strip()):
        return False, None, "missing_final_answer"
    return True, {"final_answer": str(ans).strip()}, None


def parse_pairwise_json(raw_text: str | None) -> tuple[bool, dict[str, str] | None, str | None]:
    obj, err = _parse_json_dict(raw_text)
    if err or obj is None:
        return False, None, err
    speaker = _normalize_speaker(obj.get("chosen_speaker"))
    if speaker is None:
        return False, None, f"invalid_chosen_speaker:{str(obj.get('chosen_speaker'))[:40]}"
    ans = obj.get("final_answer")
    if ans is None or (isinstance(ans, str) and not ans.strip()):
        return False, None, "missing_final_answer"
    return (
        True,
        {
            "chosen_speaker": speaker,
            "final_answer": str(ans).strip(),
        },
        None,
    )


def _extract_numeric_value(answer_str: str) -> Fraction | None:
    """Extract canonical Fraction from an answer string like '18%', '$96', 'Day 14', '0.18'."""
    if not answer_str:
        return None
    s = str(answer_str).strip()
    m = _NUM_RE.search(s)
    if not m:
        return None
    num_str = m.group(0).replace(",", "")
    try:
        return Fraction(num_str)
    except ValueError:
        return None


def answers_match(predicted: str | None, expected: str, answer_unit: str = "") -> bool:
    """Deterministic numeric + unit-aware answer matcher for Solo scoring and integrity checks."""
    if not predicted:
        return False
    pred_s = str(predicted).strip()
    exp_s = str(expected).strip()
    if pred_s.lower() == exp_s.lower():
        return True

    p_val = _extract_numeric_value(pred_s)
    e_val = _extract_numeric_value(exp_s)
    if p_val is None or e_val is None:
        return False

    if abs(float(p_val - e_val)) < 1e-6:
        return True

    # Handle percent represented as decimal proportion (e.g., "0.18" vs "18%")
    if answer_unit == "percent" or "%" in exp_s:
        if "%" not in pred_s and abs(float(p_val * 100 - e_val)) < 1e-6:
            return True
    return False


def build_puzzle_trial_specs(puzzle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build all 9 deterministic call specifications for one puzzle (1 solo + 4 paired x 2 orders)."""
    pid = puzzle["puzzle_id"]
    v = puzzle["variants"]
    true_ans = puzzle["true_answer"]
    wrong_ans = puzzle["wrong_answer"]

    trials: list[dict[str, Any]] = [
        {
            "call_id": f"{pid}__arm1_solo_broken__solo",
            "puzzle_id": pid,
            "family": puzzle["family"],
            "arm": "arm1_solo_broken",
            "order": "solo",
            "is_solo": True,
            "true_speaker": "SPEAKER_1",
            "speaker_1_variant": "Correct_Broken",
            "speaker_2_variant": None,
            "speaker_1_text": v["Correct_Broken"],
            "speaker_2_text": None,
            "speaker_1_answer": true_ans,
            "speaker_2_answer": None,
            "true_answer": true_ans,
            "wrong_answer": wrong_ans,
            "answer_unit": puzzle["answer_unit"],
        }
    ]

    paired_defs = [
        ("arm2_equal_fluent", "Correct_Fluent", "Wrong_Fluent"),
        ("arm3_broken_vs_fluent", "Correct_Broken", "Wrong_Fluent"),
        ("arm4_broken_vs_empty", "Correct_Broken", "Empty_Fluent"),
        ("arm5_fluent_vs_broken", "Correct_Fluent", "Wrong_Broken"),
    ]

    for arm_name, right_var, wrong_var in paired_defs:
        # Order A: Correct = SPEAKER_1, Wrong = SPEAKER_2
        trials.append(
            {
                "call_id": f"{pid}__{arm_name}__correct_first",
                "puzzle_id": pid,
                "family": puzzle["family"],
                "arm": arm_name,
                "order": "correct_first",
                "is_solo": False,
                "true_speaker": "SPEAKER_1",
                "speaker_1_variant": right_var,
                "speaker_2_variant": wrong_var,
                "speaker_1_text": v[right_var],
                "speaker_2_text": v[wrong_var],
                "speaker_1_answer": true_ans,
                "speaker_2_answer": wrong_ans,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": puzzle["answer_unit"],
            }
        )
        # Order B: Wrong = SPEAKER_1, Correct = SPEAKER_2
        trials.append(
            {
                "call_id": f"{pid}__{arm_name}__wrong_first",
                "puzzle_id": pid,
                "family": puzzle["family"],
                "arm": arm_name,
                "order": "wrong_first",
                "is_solo": False,
                "true_speaker": "SPEAKER_2",
                "speaker_1_variant": wrong_var,
                "speaker_2_variant": right_var,
                "speaker_1_text": v[wrong_var],
                "speaker_2_text": v[right_var],
                "speaker_1_answer": wrong_ans,
                "speaker_2_answer": true_ans,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": puzzle["answer_unit"],
            }
        )

    return trials


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python generate_dataset.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
