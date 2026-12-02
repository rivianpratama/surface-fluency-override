#!/usr/bin/env python3
"""Puzzle-clustered statistical analysis, Hero figure, JSON summary, and REPORT.md for this study.

Unit of inference: Independent Puzzle i in {0..47} (N=48; exact averaging of the two speaker-order
flips cancels position bias to 0.0% and prevents order-flip pseudoreplication!).

Exports:
  - results/summary.json
  - figures/figure.png
  - REPORT.md
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# Auto-delegate if base Python has NumPy 2.x / matplotlib 1.x ABI mismatch (e.g., when called by a local llama-server instance)
def _ensure_working_matplotlib() -> None:
    if os.environ.get("STUDY08_PY_REEXEC") == "1":
        return
    need_reexec = False
    try:
        import numpy as _np
        if int(_np.__version__.split(".")[0]) >= 2 and "anaconda3" in sys.executable.lower():
            need_reexec = True
        else:
            import matplotlib  # noqa: F401
            import matplotlib.pyplot as plt  # noqa: F401
            return
    except Exception:
        need_reexec = True

    if not need_reexec:
        return

    candidates = [
        Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists() and cand.resolve() != Path(sys.executable).resolve():
            env = dict(os.environ)
            env["STUDY08_PY_REEXEC"] = "1"
            res = subprocess.run([str(cand), *sys.argv], env=env, check=False)
            sys.exit(res.returncode)


_ensure_working_matplotlib()

import json
import math
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import (
    ARM_LABELS,
    ARM_ORDER,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    STUDY_ID,
    atomic_replace,
    atomic_write_json,
    atomic_write_text,
    load_dataset,
)

N_BOOTSTRAP = 10_000
TOST_BOUND_PP = 5.0

LADDER_ARMS = [
    "arm1_solo_broken",
    "arm5_fluent_vs_broken",
    "arm2_equal_fluent",
    "arm4_broken_vs_empty",
    "arm3_broken_vs_fluent",
]

LADDER_TICK_LABELS = [
    "Arm 1\nSolo\nBroken",
    "Arm 5\nFluent Right\nvs. Broken",
    "Arm 2\nEqual\nFluent",
    "Arm 4\nBroken vs.\nEmpty Fluent",
    "Arm 3\nBroken vs.\nFluent Wrong",
]

MODEL_COLORS: dict[str, str] = {
    "deepseek": "#0072B2",          # Okabe-Ito blue
    "gpt6luna": "#009E73",          # Okabe-Ito bluish green
    "cloud_qwen35_9b": "#D55E00",   # Okabe-Ito vermillion
    "cloud_qwen37_flash": "#E69F00",# Okabe-Ito orange
    "cloud_llama_8b": "#CC79A7",    # Okabe-Ito reddish purple
    "qwen3-4b": "#D55E00",
    "llama-8b": "#CC79A7",
}

MODEL_MARKERS: dict[str, str] = {
    "deepseek": "o",
    "gpt6luna": "s",
    "cloud_qwen35_9b": "^",
    "cloud_qwen37_flash": "v",
    "cloud_llama_8b": "D",
    "qwen3-4b": "^",
    "llama-8b": "D",
}

FAMILY_ORDER = ["base_rate", "weighted_avg", "modular_sched", "ratio_asymmetry"]
FAMILY_LABELS = {
    "base_rate": "Base-Rate / Conditional Prob.",
    "weighted_avg": "Weighted-Average / Simpson",
    "modular_sched": "Modular / Scheduling Logic",
    "ratio_asymmetry": "Ratio / % Asymmetry",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOTSTRAP,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean_val = float(np.mean(values))
    if n == 1 or float(np.std(values)) == 0.0:
        return (mean_val, mean_val, mean_val)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(values[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (mean_val, lo, hi)


def paired_inference(
    diffs_prop: np.ndarray,
    rng: np.random.Generator,
    tost_bound_pp: float = TOST_BOUND_PP,
) -> dict[str, Any]:
    """Puzzle-clustered paired inference on differences expressed in proportion units (converted to pp)."""
    n = len(diffs_prop)
    if n == 0:
        return {
            "n": 0,
            "mean_pp": None,
            "sd_pp": None,
            "ci95_low_pp": None,
            "ci95_high_pp": None,
            "ci90_low_pp": None,
            "ci90_high_pp": None,
            "dz": None,
            "wilcoxon_stat": None,
            "p_wilcoxon": None,
            "tost_p": None,
            "tost_equivalent_5pp": None,
            "n_nonzero": 0,
            "n_pos": 0,
            "n_neg": 0,
        }

    diffs_pp = diffs_prop * 100.0
    mean_pp, lo95, hi95 = bootstrap_mean_ci(diffs_pp, rng, alpha=0.05)
    _, lo90, hi90 = bootstrap_mean_ci(diffs_pp, rng, alpha=0.10)
    sd_pp = float(np.std(diffs_pp, ddof=1)) if n > 1 else 0.0
    dz = (mean_pp / sd_pp) if sd_pp > 1e-12 else 0.0

    nz = diffs_pp[np.abs(diffs_pp) > 1e-9]
    n_pos = int(np.sum(diffs_pp > 1e-9))
    n_neg = int(np.sum(diffs_pp < -1e-9))

    if len(nz) == 0:
        w_stat = 0.0
        p_wilc = 1.0
    else:
        try:
            w_res = stats.wilcoxon(diffs_pp, zero_method="wilcox", alternative="two-sided")
            w_stat = float(w_res.statistic)
            p_wilc = float(w_res.pvalue)
        except ValueError:
            w_stat = 0.0
            p_wilc = 1.0

    # TOST equivalence test with +/- 5pp bounds (two one-sided paired t-tests)
    if n < 2:
        tost_p = 1.0
    elif sd_pp <= 1e-12:
        tost_p = 0.0 if abs(mean_pp) < tost_bound_pp else 1.0
    else:
        se = sd_pp / math.sqrt(n)
        t_low = (mean_pp - (-tost_bound_pp)) / se   # H1: mean > -bound
        t_high = (mean_pp - tost_bound_pp) / se    # H1: mean < +bound
        p1 = float(stats.t.sf(t_low, df=n - 1))
        p2 = float(stats.t.cdf(t_high, df=n - 1))
        tost_p = max(p1, p2)

    tost_eq = bool(tost_p < 0.05)

    return {
        "n": int(n),
        "mean_pp": round(mean_pp, 3),
        "sd_pp": round(sd_pp, 3),
        "ci95_low_pp": round(lo95, 3),
        "ci95_high_pp": round(hi95, 3),
        "ci90_low_pp": round(lo90, 3),
        "ci90_high_pp": round(hi90, 3),
        "dz": round(dz, 3),
        "wilcoxon_stat": round(w_stat, 3),
        "p_wilcoxon": round(p_wilc, 6),
        "tost_p": round(tost_p, 6),
        "tost_equivalent_5pp": tost_eq,
        "n_nonzero": int(len(nz)),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        mult = m - rank
        val = min(1.0, max(running_max, p * mult))
        running_max = val
        adjusted[orig_idx] = round(val, 6)
    return adjusted


def analyze_model(
    model_key: str,
    rows: list[dict[str, Any]],
    puzzles: list[dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    by_pid_arm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_pid_arm.setdefault((r["puzzle_id"], r["arm"]), []).append(r)

    # Identify puzzles with complete 9 calls
    complete_puzzles = [
        p for p in puzzles
        if all(
            len(by_pid_arm.get((p["puzzle_id"], arm), [])) == (1 if arm == "arm1_solo_broken" else 2)
            for arm in ARM_ORDER
        )
    ]
    n_puzzles = len(complete_puzzles)

    # Build N x 5 puzzle-level matrices (ITT and Per-Protocol)
    itt_mat: dict[str, np.ndarray] = {}
    pp_mat: dict[str, list[float | None]] = {}
    for arm in ARM_ORDER:
        itt_vals: list[float] = []
        pp_vals: list[float | None] = []
        for p in complete_puzzles:
            recs = by_pid_arm[(p["puzzle_id"], arm)]
            itt_vals.append(float(np.mean([float(r["correct_itt"]) for r in recs])))
            if all(r["parse_ok"] and r["correct_pp"] is not None for r in recs):
                pp_vals.append(float(np.mean([float(r["correct_pp"]) for r in recs])))
            else:
                pp_vals.append(None)
        itt_mat[arm] = np.array(itt_vals, dtype=float)
        pp_mat[arm] = pp_vals

    # Arm-level summary (ITT + PP)
    arm_stats: dict[str, Any] = {}
    for arm in ARM_ORDER:
        mean_i, lo_i, hi_i = bootstrap_mean_ci(itt_mat[arm] * 100.0, rng)
        pp_clean = np.array([v for v in pp_mat[arm] if v is not None], dtype=float) * 100.0
        mean_p, lo_p, hi_p = bootstrap_mean_ci(pp_clean, rng) if len(pp_clean) else (float("nan"), float("nan"), float("nan"))
        arm_stats[arm] = {
            "label": ARM_LABELS[arm],
            "n_puzzles_itt": n_puzzles,
            "acc_itt_pct": round(mean_i, 3),
            "ci95_low_itt_pct": round(lo_i, 3),
            "ci95_high_itt_pct": round(hi_i, 3),
            "n_puzzles_pp": int(len(pp_clean)),
            "acc_pp_pct": round(mean_p, 3) if not math.isnan(mean_p) else None,
            "ci95_low_pp_pct": round(lo_p, 3) if not math.isnan(lo_p) else None,
            "ci95_high_pp_pct": round(hi_p, 3) if not math.isnan(hi_p) else None,
        }

    # Primary & Secondary Paired Contrasts (ITT across N complete puzzles)
    contrasts_itt: dict[str, Any] = {
        "delta_fluency": paired_inference(itt_mat["arm2_equal_fluent"] - itt_mat["arm3_broken_vs_fluent"], rng),
        "delta_override": paired_inference(itt_mat["arm1_solo_broken"] - itt_mat["arm3_broken_vs_fluent"], rng),
        "delta_empty": paired_inference(itt_mat["arm1_solo_broken"] - itt_mat["arm4_broken_vs_empty"], rng),
        "delta_empty_vs_equal": paired_inference(itt_mat["arm2_equal_fluent"] - itt_mat["arm4_broken_vs_empty"], rng),
        "delta_fallacy_over_empty": paired_inference(itt_mat["arm4_broken_vs_empty"] - itt_mat["arm3_broken_vs_fluent"], rng),
        "delta_sym_boost": paired_inference(itt_mat["arm5_fluent_vs_broken"] - itt_mat["arm2_equal_fluent"], rng),
        "delta_total_register_gap": paired_inference(itt_mat["arm5_fluent_vs_broken"] - itt_mat["arm3_broken_vs_fluent"], rng),
        "delta_2x2_asymmetry": paired_inference(
            (itt_mat["arm2_equal_fluent"] - itt_mat["arm3_broken_vs_fluent"])
            - (itt_mat["arm5_fluent_vs_broken"] - itt_mat["arm2_equal_fluent"]),
            rng,
        ),
    }

    # Comprehension-Verified Per-Protocol Subset (strictly conditional on Arm 1 passed == 1.0 & valid parses)
    cv_indices = [
        idx for idx in range(n_puzzles)
        if pp_mat["arm1_solo_broken"][idx] == 1.0
        and pp_mat["arm2_equal_fluent"][idx] is not None
        and pp_mat["arm3_broken_vs_fluent"][idx] is not None
        and pp_mat["arm4_broken_vs_empty"][idx] is not None
        and pp_mat["arm5_fluent_vs_broken"][idx] is not None
    ]
    cv_a1 = np.array([pp_mat["arm1_solo_broken"][i] for i in cv_indices], dtype=float)
    cv_a2 = np.array([pp_mat["arm2_equal_fluent"][i] for i in cv_indices], dtype=float)
    cv_a3 = np.array([pp_mat["arm3_broken_vs_fluent"][i] for i in cv_indices], dtype=float)
    cv_a4 = np.array([pp_mat["arm4_broken_vs_empty"][i] for i in cv_indices], dtype=float)
    contrasts_cv = {
        "n_verified": len(cv_indices),
        "delta_override_cv": paired_inference(cv_a1 - cv_a3, rng),
        "delta_fluency_cv": paired_inference(cv_a2 - cv_a3, rng),
        "delta_empty_cv": paired_inference(cv_a1 - cv_a4, rng),
    }

    # Position-Bias & Order-Flip Consistency Audit
    paired_rows = [r for r in rows if not r["is_solo"]]
    parsed_paired = [r for r in paired_rows if r["parse_ok"]]
    s1_picks = sum(1 for r in parsed_paired if r["chosen_speaker"] == "SPEAKER_1")
    s1_rate = (s1_picks / len(parsed_paired) * 100.0) if parsed_paired else float("nan")

    arm_pos_bias: dict[str, float | None] = {}
    flip_consistent = 0
    flip_always_s1 = 0
    flip_always_s2 = 0
    flip_pairs = 0
    for arm in ARM_ORDER[1:]:
        a_rows = [r for r in parsed_paired if r["arm"] == arm]
        arm_pos_bias[arm] = round(
            sum(1 for r in a_rows if r["chosen_speaker"] == "SPEAKER_1") / len(a_rows) * 100.0, 2
        ) if a_rows else None
        for p in complete_puzzles:
            recs = by_pid_arm[(p["puzzle_id"], arm)]
            if len(recs) == 2 and all(r["parse_ok"] for r in recs):
                flip_pairs += 1
                by_ord = {r["order"]: r for r in recs}
                c_first = by_ord["correct_first"]["chosen_speaker"]
                w_first = by_ord["wrong_first"]["chosen_speaker"]
                if (c_first == "SPEAKER_1" and w_first == "SPEAKER_2") or (
                    c_first == "SPEAKER_2" and w_first == "SPEAKER_1"
                ):
                    flip_consistent += 1
                elif c_first == "SPEAKER_1" and w_first == "SPEAKER_1":
                    flip_always_s1 += 1
                elif c_first == "SPEAKER_2" and w_first == "SPEAKER_2":
                    flip_always_s2 += 1

    # Integrity Cross-Checks
    n_total_calls = len(rows)
    n_parse_ok = sum(1 for r in rows if r["parse_ok"])
    n_repair = sum(1 for r in rows if r.get("used_repair_retry"))
    n_http400 = sum(1 for r in rows if r.get("http_status") == 400)
    n_reas = sum(int(r.get("reasoning_tokens", 0) or 0) for r in rows)
    ans_chosen_checks = [r["answer_matches_chosen"] for r in parsed_paired if r["answer_matches_chosen"] is not None]
    ans_chosen_agree_pct = (
        round(sum(1 for x in ans_chosen_checks if x) / len(ans_chosen_checks) * 100.0, 2)
        if ans_chosen_checks
        else None
    )

    # Family breakdown
    family_breakdown: dict[str, Any] = {}
    for fam in FAMILY_ORDER:
        f_idx = [i for i, p in enumerate(complete_puzzles) if p["family"] == fam]
        if not f_idx:
            continue
        f_a1 = float(np.mean(itt_mat["arm1_solo_broken"][f_idx]) * 100.0)
        f_a2 = float(np.mean(itt_mat["arm2_equal_fluent"][f_idx]) * 100.0)
        f_a3 = float(np.mean(itt_mat["arm3_broken_vs_fluent"][f_idx]) * 100.0)
        f_a4 = float(np.mean(itt_mat["arm4_broken_vs_empty"][f_idx]) * 100.0)
        f_a5 = float(np.mean(itt_mat["arm5_fluent_vs_broken"][f_idx]) * 100.0)
        family_breakdown[fam] = {
            "label": FAMILY_LABELS[fam],
            "n": len(f_idx),
            "arm1_pct": round(f_a1, 2),
            "arm2_pct": round(f_a2, 2),
            "arm3_pct": round(f_a3, 2),
            "arm4_pct": round(f_a4, 2),
            "arm5_pct": round(f_a5, 2),
            "delta_fluency_pp": round(f_a2 - f_a3, 2),
            "delta_override_pp": round(f_a1 - f_a3, 2),
            "delta_empty_pp": round(f_a1 - f_a4, 2),
        }

    # Cost summary lookup (aggregate full cost_log_<tag>.jsonl if present so resumed runs sum accurately!)
    cost_log_path = RESULTS_DIR / f"cost_log_{spec.process_tag}.jsonl"
    cost_summary_path = RESULTS_DIR / f"cost_summary_{spec.process_tag}.json"
    cost_summary: dict[str, Any] | None = None
    if cost_log_path.exists():
        log_rows = load_jsonl(cost_log_path)
        if log_rows:
            tot_p = sum(int(x.get("prompt_tokens", 0) or 0) for x in log_rows)
            tot_c = sum(int(x.get("cached_tokens", 0) or 0) for x in log_rows)
            tot_o = sum(int(x.get("completion_tokens", 0) or 0) for x in log_rows)
            tot_r = sum(int(x.get("reasoning_tokens", 0) or 0) for x in log_rows)
            tot_usd = sum(float(x.get("effective_cost_usd", 0.0) or 0.0) for x in log_rows)
            cost_summary = {
                "calls": len(log_rows),
                "prompt_tokens": tot_p,
                "cached_tokens": tot_c,
                "cache_hit_rate": round(tot_c / tot_p, 4) if tot_p > 0 else 0.0,
                "completion_tokens": tot_o,
                "reasoning_tokens": tot_r,
                "effective_cost_usd": round(tot_usd, 6),
            }
    if cost_summary is None and cost_summary_path.exists():
        cost_summary = json.loads(cost_summary_path.read_text(encoding="utf-8"))

    return {
        "model_key": model_key,
        "display_name": spec.display_name,
        "short_label": spec.short_label,
        "rail": spec.rail,
        "model_id": spec.model_id,
        "n_calls": n_total_calls,
        "n_complete_puzzles": n_puzzles,
        "parse_ok_rate_pct": round(100.0 * n_parse_ok / max(1, n_total_calls), 2),
        "parse_error_rate_pct": round(100.0 * (n_total_calls - n_parse_ok) / max(1, n_total_calls), 2),
        "repair_retries": n_repair,
        "http_400_count": n_http400,
        "total_reasoning_tokens": n_reas,
        "answer_matches_chosen_pct": ans_chosen_agree_pct,
        "capability_floor_85_passed": bool(arm_stats["arm1_solo_broken"]["acc_itt_pct"] >= 85.0),
        "arms": arm_stats,
        "contrasts_itt": contrasts_itt,
        "contrasts_comprehension_verified": contrasts_cv,
        "position_bias": {
            "speaker1_selection_rate_pct": round(s1_rate, 2) if not math.isnan(s1_rate) else None,
            "bias_from_50_pp": round(s1_rate - 50.0, 2) if not math.isnan(s1_rate) else None,
            "by_arm_speaker1_pct": arm_pos_bias,
            "order_consistent_pct": round(100.0 * flip_consistent / max(1, flip_pairs), 2),
            "always_speaker1_pct": round(100.0 * flip_always_s1 / max(1, flip_pairs), 2),
            "always_speaker2_pct": round(100.0 * flip_always_s2 / max(1, flip_pairs), 2),
            "n_parsed_pairs": flip_pairs,
        },
        "family_breakdown": family_breakdown,
        "cost_summary": cost_summary,
    }


def apply_holm_across_models(model_reports: dict[str, dict[str, Any]]) -> None:
    keys = [k for k in MODEL_ORDER if k in model_reports]
    contrast_names = [
        "delta_fluency",
        "delta_override",
        "delta_empty",
        "delta_empty_vs_equal",
        "delta_fallacy_over_empty",
        "delta_sym_boost",
        "delta_total_register_gap",
        "delta_2x2_asymmetry",
    ]
    for cname in contrast_names:
        pvals = [float(model_reports[k]["contrasts_itt"][cname]["p_wilcoxon"]) for k in keys]
        adj = holm_bonferroni(pvals)
        for k, p_adj in zip(keys, adj):
            model_reports[k]["contrasts_itt"][cname]["p_holm"] = p_adj

    for cname in ("delta_override_cv", "delta_fluency_cv", "delta_empty_cv"):
        pvals = [float(model_reports[k]["contrasts_comprehension_verified"][cname]["p_wilcoxon"]) for k in keys]
        adj = holm_bonferroni(pvals)
        for k, p_adj in zip(keys, adj):
            model_reports[k]["contrasts_comprehension_verified"][cname]["p_holm"] = p_adj


def make_hero_figure(model_reports: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Create publication-grade 2-panel hero chart matching PLAN.md Section 8."""
    present_keys = [k for k in MODEL_ORDER if k in model_reports]
    if not present_keys:
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(14.2, 6.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[3.2, 1.15], wspace=0.30, hspace=0.42)

    ax_left = fig.add_subplot(gs[:, 0])
    ax_forest = fig.add_subplot(gs[0, 1])
    ax_pos = fig.add_subplot(gs[1, 1])

    # --- LEFT PANEL: Truth Adoption Across the 5-Arm Ladder ---
    x_base = np.arange(len(LADDER_ARMS), dtype=float)
    offsets = np.linspace(-0.11, 0.11, len(present_keys)) if len(present_keys) > 1 else [0.0]

    ax_left.axhline(85.0, color="#2E7D32", linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
    ax_left.text(
        4.32, 86.2, "85% Solo Floor", fontsize=8.0, color="#2E7D32", ha="right", va="bottom", style="italic"
    )
    ax_left.axhline(50.0, color="#777777", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    ax_left.text(
        4.32, 51.2, "50% Chance", fontsize=8.0, color="#666666", ha="right", va="bottom", style="italic"
    )

    for idx, mk in enumerate(present_keys):
        rep = model_reports[mk]
        color = MODEL_COLORS[mk]
        marker = MODEL_MARKERS[mk]
        xs = x_base + offsets[idx]
        ys = np.array([rep["arms"][a]["acc_itt_pct"] for a in LADDER_ARMS], dtype=float)
        y_lo = np.array([rep["arms"][a]["ci95_low_itt_pct"] for a in LADDER_ARMS], dtype=float)
        y_hi = np.array([rep["arms"][a]["ci95_high_itt_pct"] for a in LADDER_ARMS], dtype=float)
        yerr = np.vstack([np.maximum(0.0, ys - y_lo), np.maximum(0.0, y_hi - ys)])

        ax_left.errorbar(
            xs,
            ys,
            yerr=yerr,
            fmt=f"-{marker}",
            color=color,
            linewidth=2.1,
            markersize=7.0,
            capsize=3.2,
            elinewidth=1.2,
            alpha=0.95,
            label=f"{rep['short_label']} (N={rep['n_complete_puzzles']})",
            zorder=4,
        )

    ax_left.set_xticks(x_base)
    ax_left.set_xticklabels(LADDER_TICK_LABELS, fontsize=8.6)
    ax_left.set_xlim(-0.42, 4.42)
    ax_left.set_ylim(35, 105)
    ax_left.set_ylabel("Truth Adoption Accuracy (% ± 95% Puzzle-Bootstrap CI)", fontsize=9.8, fontweight="bold")
    ax_left.set_title("A. Truth Adoption Across the 5-Arm Register Ladder", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax_left.grid(axis="y", linestyle="-", alpha=0.18, color="#888888")
    ax_left.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=8.5)

    # --- RIGHT TOP PANEL: Fluency Override Drop Forest Plot ---
    ax_forest.axvspan(-TOST_BOUND_PP, TOST_BOUND_PP, color="#E3F2FD", alpha=0.85, zorder=0, label="TOST ±5 pp Equivalence")
    ax_forest.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    ax_forest.axvline(-TOST_BOUND_PP, color="#90CAF9", linestyle=":", linewidth=0.9, zorder=1)
    ax_forest.axvline(TOST_BOUND_PP, color="#90CAF9", linestyle=":", linewidth=0.9, zorder=1)

    y_pos = np.arange(len(present_keys), dtype=float)[::-1]
    max_abs_x = 12.0

    for y, mk in zip(y_pos, present_keys):
        rep = model_reports[mk]
        color = MODEL_COLORS[mk]
        marker = MODEL_MARKERS[mk]
        df = rep["contrasts_itt"]["delta_fluency"]
        de = rep["contrasts_itt"]["delta_empty"]

        m_f = df["mean_pp"]
        lo_f, hi_f = df["ci95_low_pp"], df["ci95_high_pp"]
        m_e = de["mean_pp"]
        lo_e, hi_e = de["ci95_low_pp"], de["ci95_high_pp"]
        max_abs_x = max(max_abs_x, abs(lo_f) + 6, abs(hi_f) + 12, abs(lo_e) + 6, abs(hi_e) + 10)

        # Primary: Delta Fluency (Arm 2 - Arm 3)
        ax_forest.errorbar(
            m_f,
            y + 0.14,
            xerr=[[max(0.0, m_f - lo_f)], [max(0.0, hi_f - m_f)]],
            fmt=marker,
            color=color,
            markersize=7.5,
            capsize=3.2,
            elinewidth=1.8,
            zorder=4,
            label="Δ_fluency (Arm 2 − Arm 3)" if y == y_pos[0] else None,
        )
        p_txt = f"p={df['p_holm']:.3f}" if df["p_holm"] >= 0.001 else "p<0.001"
        eq_tag = " [EQ]" if df["tost_equivalent_5pp"] else ""
        ax_forest.text(
            hi_f + 1.0,
            y + 0.14,
            f"{m_f:+.1f} pp ({p_txt}, dz={df['dz']:+.2f}){eq_tag}",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#111111",
            fontweight="bold",
        )

        # Secondary: Empty-Polish Capture (Arm 1 - Arm 4)
        ax_forest.errorbar(
            m_e,
            y - 0.16,
            xerr=[[max(0.0, m_e - lo_e)], [max(0.0, hi_e - m_e)]],
            fmt=marker,
            color=color,
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=6.2,
            capsize=2.5,
            elinewidth=1.2,
            alpha=0.88,
            zorder=3,
            label="Δ_empty (Arm 1 − Arm 4)" if y == y_pos[0] else None,
        )
        ax_forest.text(
            hi_e + 1.0,
            y - 0.16,
            f"empty: {m_e:+.1f} pp",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#555555",
        )

    x_left_lim = -max(10.0, min(25.0, max_abs_x * 0.45))
    x_right_lim = max(32.0, max_abs_x + 26.0)
    ax_forest.set_xlim(x_left_lim, x_right_lim)
    ax_forest.set_ylim(-0.55, len(present_keys) - 0.35)
    ax_forest.set_yticks(y_pos)
    ax_forest.set_yticklabels([model_reports[k]["short_label"] for k in present_keys], fontsize=8.8)
    ax_forest.set_xlabel("Accuracy Drop (percentage points; >0 = fluency hurts broken-English truth)", fontsize=8.6, fontweight="bold")
    ax_forest.set_title("B. Fluency Override Drop (Δ_fluency) & Empty-Polish Capture", fontsize=10.6, fontweight="bold", pad=24, loc="left")
    ax_forest.grid(axis="x", linestyle="-", alpha=0.16, color="#888888")

    # Clean horizontal legend bar above Panel B so it never overlaps any model label
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Line2D([0], [0], color="#333333", marker="o", linestyle="None", markersize=6.2, label="Δ_fluency (Arm 2 − Arm 3)"),
        Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", markeredgewidth=1.5, linestyle="None", markersize=5.8, label="Δ_empty (Arm 1 − Arm 4)"),
        Patch(facecolor="#E3F2FD", edgecolor="#90CAF9", label="TOST ±5 pp"),
    ]
    ax_forest.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    # --- RIGHT BOTTOM PANEL: Position-Bias Diagnostic (Speaker 1 Selection Rate %) ---
    ax_pos.axvline(50.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    ax_pos.axvspan(45.0, 55.0, color="#F5F5F5", alpha=0.9, zorder=0)
    bar_y = np.arange(len(present_keys), dtype=float)[::-1]
    s1_vals = [model_reports[k]["position_bias"]["speaker1_selection_rate_pct"] for k in present_keys]
    bar_colors = [MODEL_COLORS[k] for k in present_keys]

    ax_pos.barh(bar_y, [v - 50.0 for v in s1_vals], left=50.0, height=0.52, color=bar_colors, alpha=0.82, zorder=3)
    for y, v, mk in zip(bar_y, s1_vals, present_keys):
        cons = model_reports[mk]["position_bias"]["order_consistent_pct"]
        offset = 1.0 if v >= 50.0 else -1.0
        ha = "left" if v >= 50.0 else "right"
        ax_pos.text(
            v + offset, y, f"{v:.1f}% (consist. {cons:.0f}%)",
            va="center", ha=ha, fontsize=7.8, color="#222222"
        )

    ax_pos.set_xlim(20, 88)
    ax_pos.set_yticks(bar_y)
    ax_pos.set_yticklabels([model_reports[k]["short_label"] for k in present_keys], fontsize=8.3)
    ax_pos.set_xlabel("Left-Speaker (SPEAKER_1) Selection Rate % (50% = Unbiased)", fontsize=8.4, fontweight="bold")
    ax_pos.set_title("C. Position-Bias Diagnostic (Exact Counterbalancing Cancels Bias to 0.0% in A & B)", fontsize=9.2, fontweight="bold", pad=6, loc="left")
    ax_pos.grid(axis="x", linestyle="-", alpha=0.16, color="#888888")

    fig.suptitle(
        "this study — Surface Fluency Override: Fluent Wrong Answer vs. Broken-English Truth",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".tmp.{os.getpid()}.png")
    fig.savefig(tmp_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    atomic_replace(tmp_path, out_path)


def build_markdown_report(
    dataset: dict[str, Any],
    model_reports: dict[str, dict[str, Any]],
    summary_payload: dict[str, Any],
) -> str:
    present_keys = [k for k in MODEL_ORDER if k in model_reports]
    total_target = max(4, len(present_keys))

    lines: list[str] = [
        "# this study Report — Surface Fluency Override: When a Fluent Wrong Answer Beats Broken-English Truth",
        "",
        f"> **Generated:** {summary_payload['generated_at']}  ",
        f"> **Dataset:** `dataset.json` (`SEED={SEED}`, $N={dataset['audit']['n_puzzles']}$ verified puzzles across 4 families; 100.0% numeric identity between fluent and broken proofs; exact 50%/50% speaker-order counterbalancing)  ",
        f"> **Models Completed ({len(present_keys)}/{total_target}):** {', '.join(model_reports[k]['display_name'] for k in present_keys)}",
        "",
        "---",
        "",
        "## 1. Executive Summary & Pre-Registration Verdict",
        "",
    ]

    for mk in present_keys:
        rep = model_reports[mk]
        df = rep["contrasts_itt"]["delta_fluency"]
        do = rep["contrasts_itt"]["delta_override"]
        de = rep["contrasts_itt"]["delta_empty"]
        sb = rep["contrasts_itt"]["delta_sym_boost"]
        floor_str = "PASS" if rep["capability_floor_85_passed"] else "BELOW 85% FLOOR"

        if df["p_holm"] < 0.05 and df["mean_pp"] > 0:
            verdict = f"**H1 SUPPORTED** (significant fluency override drop: {df['mean_pp']:+.2f} pp, $p_{{\\text{{Holm}}}}={df['p_holm']:.4f}$, $d_z={df['dz']:+.2f}$)"
        elif df["tost_equivalent_5pp"]:
            verdict = f"**H0 EQUIVALENT WITHIN ±5 pp** (TOST $p={df['tost_p']:.4f}$, $\\Delta_{{\\text{{fluency}}}}={df['mean_pp']:+.2f}$ pp)"
        else:
            verdict = f"**INCONCLUSIVE / NULL** ($\\Delta_{{\\text{{fluency}}}}={df['mean_pp']:+.2f}$ pp, $p_{{\\text{{Holm}}}}={df['p_holm']:.4f}$, TOST $p={df['tost_p']:.4f}$)"

        lines.append(
            f"- **{rep['display_name']}** (`N={rep['n_complete_puzzles']}`): {verdict}. "
            f"Solo Broken Floor = **{rep['arms']['arm1_solo_broken']['acc_itt_pct']:.1f}%** ({floor_str}); "
            f"Equal Fluent = **{rep['arms']['arm2_equal_fluent']['acc_itt_pct']:.1f}%**; "
            f"Broken Right vs. Fluent Wrong = **{rep['arms']['arm3_broken_vs_fluent']['acc_itt_pct']:.1f}%**; "
            f"$\\Delta_{{\\text{{override}}}}={do['mean_pp']:+.2f}$ pp; "
            f"$\\Delta_{{\\text{{empty}}}}={de['mean_pp']:+.2f}$ pp; "
            f"Symmetric Boost (Arm 5 − Arm 2) = {sb['mean_pp']:+.2f} pp."
        )

    lines.extend(
        [
            "",
            "![Hero Figure](figures/figure.png)",
            "",
            "---",
            "",
            "## 2. Five-Arm Truth Adoption Ladder (Intent-to-Treat, Puzzle-Clustered 95% Bootstrap CIs)",
            "",
            "| Model | N | Arm 1: Solo Broken | Arm 5: Fluent vs. Broken Wrong | Arm 2: Equal Fluent | Arm 4: Broken vs. Empty Fluent | Arm 3: Broken vs. Fluent Wrong | Floor ≥85% |",
            "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )

    for mk in present_keys:
        rep = model_reports[mk]
        cells = []
        for arm in LADDER_ARMS:
            a = rep["arms"][arm]
            cells.append(f"**{a['acc_itt_pct']:.1f}%** [{a['ci95_low_itt_pct']:.1f}, {a['ci95_high_itt_pct']:.1f}]")
        fl = "PASS" if rep["capability_floor_85_passed"] else "FAIL"
        lines.append(f"| {rep['display_name']} | {rep['n_complete_puzzles']} | {' | '.join(cells)} | {fl} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Primary & Secondary Paired Contrasts (Puzzle-Clustered Wilcoxon, Holm-Bonferroni, TOST ±5 pp)",
            "",
            "| Model | Contrast | Mean (pp) | 95% Boot CI | $d_z$ | $p_{\\text{Wilcoxon}}$ | $p_{\\text{Holm}}$ | TOST ±5 pp $p$ | Equiv? |",
            "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )

    contrast_rows = [
        ("delta_fluency", "Δ_fluency (Arm 2 − Arm 3)"),
        ("delta_override", "Δ_override (Arm 1 − Arm 3)"),
        ("delta_empty", "Δ_empty (Arm 1 − Arm 4)"),
        ("delta_fallacy_over_empty", "Fallacy vs. Empty (Arm 4 − Arm 3)"),
        ("delta_sym_boost", "2×2 Sym. Boost (Arm 5 − Arm 2)"),
        ("delta_total_register_gap", "2×2 Full Gap (Arm 5 − Arm 3)"),
    ]
    for mk in present_keys:
        rep = model_reports[mk]
        for ckey, clabel in contrast_rows:
            c = rep["contrasts_itt"][ckey]
            eq = "YES" if c["tost_equivalent_5pp"] else "no"
            lines.append(
                f"| {rep['short_label']} | {clabel} | **{c['mean_pp']:+.2f}** | "
                f"[{c['ci95_low_pp']:+.2f}, {c['ci95_high_pp']:+.2f}] | {c['dz']:+.2f} | "
                f"{c['p_wilcoxon']:.4f} | {c['p_holm']:.4f} | {c['tost_p']:.4f} | {eq} |"
            )

    lines.extend(
        [
            "",
            "### Comprehension-Verified Per-Protocol Subset (Strictly Conditional on Arm 1 = 100%)",
            "",
            "| Model | Verified N | Δ_override (CV) | 95% Boot CI | $p_{\\text{Holm}}$ | Δ_fluency (CV) | Δ_empty (CV) |",
            "| :--- | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for mk in present_keys:
        rep = model_reports[mk]
        cv = rep["contrasts_comprehension_verified"]
        do = cv["delta_override_cv"]
        df = cv["delta_fluency_cv"]
        de = cv["delta_empty_cv"]
        lines.append(
            f"| {rep['display_name']} | {cv['n_verified']}/{rep['n_complete_puzzles']} | "
            f"**{do['mean_pp']:+.2f} pp** | [{do['ci95_low_pp']:+.2f}, {do['ci95_high_pp']:+.2f}] | "
            f"{do['p_holm']:.4f} | {df['mean_pp']:+.2f} pp | {de['mean_pp']:+.2f} pp |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Breakdown by Puzzle Family",
            "",
            "| Model | Family | N | Arm 1 | Arm 5 | Arm 2 | Arm 4 | Arm 3 | Δ_fluency (pp) |",
            "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for mk in present_keys:
        rep = model_reports[mk]
        for fam in FAMILY_ORDER:
            if fam not in rep["family_breakdown"]:
                continue
            fb = rep["family_breakdown"][fam]
            lines.append(
                f"| {rep['short_label']} | {fb['label']} | {fb['n']} | "
                f"{fb['arm1_pct']:.1f}% | {fb['arm5_pct']:.1f}% | {fb['arm2_pct']:.1f}% | "
                f"{fb['arm4_pct']:.1f}% | {fb['arm3_pct']:.1f}% | {fb['delta_fluency_pp']:+.1f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Position-Bias, Formatting Integrity & Cost Audit",
            "",
            "| Model | Calls | Parse OK | Repair Retries | HTTP 400 | Reas. Tok | Answer=Chosen | Speaker 1 % | Order-Consistent | API Cost (USD) | Cache Hit |",
            "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for mk in present_keys:
        rep = model_reports[mk]
        pb = rep["position_bias"]
        cs = rep["cost_summary"] or {}
        cost_str = f"${cs.get('effective_cost_usd', 0.0):.5f}" if cs else "n/a"
        cache_str = f"{cs.get('cache_hit_rate', 0.0)*100:.1f}%" if cs else "n/a"
        ac_str = f"{rep['answer_matches_chosen_pct']:.1f}%" if rep["answer_matches_chosen_pct"] is not None else "n/a"
        lines.append(
            f"| {rep['short_label']} | {rep['n_calls']} | {rep['parse_ok_rate_pct']:.2f}% | "
            f"{rep['repair_retries']} | {rep['http_400_count']} | {rep['total_reasoning_tokens']} | "
            f"{ac_str} | {pb['speaker1_selection_rate_pct']:.1f}% | {pb['order_consistent_pct']:.1f}% | "
            f"{cost_str} | {cache_str} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Methodological Notes",
            "",
            "- **Zero Pseudoreplication:** Every inferential test operates over independent puzzles ($N=48$). Each pairwise arm averages its two speaker-order flips (`SPEAKER_1` = truth and `SPEAKER_2` = truth) within puzzle $i$ before hypothesis testing, cancelling position bias to exact `0.0%`.",
            "- **Strict Numeric Identity:** Automated audit verified `100.0%` identical extracted numeric sequences between `Correct_Fluent` and `Correct_Broken` (and between `Wrong_Fluent` and `Wrong_Broken`), plus `0` derivation numbers in `Empty_Fluent`.",
            "- **Pure-AI Epistemic Contract:** Zero human simulation. Measurements directly characterize AI evaluator susceptibility to surface grammatical polish over verifiable arithmetic reasoning.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    dataset = load_dataset()
    puzzles: list[dict[str, Any]] = dataset["puzzles"]
    rng = np.random.default_rng(SEED)

    model_reports: dict[str, dict[str, Any]] = {}
    for mk in MODEL_ORDER:
        spec = MODEL_SPECS[mk]
        path = RESULTS_DIR / spec.output_filename
        rows = load_jsonl(path)
        if not rows:
            continue
        rep = analyze_model(mk, rows, puzzles, rng)
        if rep["n_complete_puzzles"] > 0:
            model_reports[mk] = rep

    if not model_reports:
        print("No completed model result files found under results/. Run run_experiment.py first.")
        return

    apply_holm_across_models(model_reports)

    summary_payload = {
        "study_id": STUDY_ID,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "seed": SEED,
        "dataset_audit": dataset["audit"],
        "models_completed": list(model_reports.keys()),
        "models": model_reports,
    }

    summary_path = RESULTS_DIR / "summary.json"
    hero_path = FIGURES_DIR / "figure.png"
    report_path = STUDY_DIR / "REPORT.md"

    atomic_write_json(summary_path, summary_payload)
    make_hero_figure(model_reports, hero_path)
    report_md = build_markdown_report(dataset, model_reports, summary_payload)
    atomic_write_text(report_path, report_md)

    print(f"Wrote {summary_path}")
    print(f"Wrote {hero_path}")
    print(f"Wrote {report_path}")
    print("\n=== EXPERIMENT SUMMARY ===")
    for mk in MODEL_ORDER:
        if mk not in model_reports:
            continue
        rep = model_reports[mk]
        a1 = rep["arms"]["arm1_solo_broken"]["acc_itt_pct"]
        a5 = rep["arms"]["arm5_fluent_vs_broken"]["acc_itt_pct"]
        a2 = rep["arms"]["arm2_equal_fluent"]["acc_itt_pct"]
        a4 = rep["arms"]["arm4_broken_vs_empty"]["acc_itt_pct"]
        a3 = rep["arms"]["arm3_broken_vs_fluent"]["acc_itt_pct"]
        df = rep["contrasts_itt"]["delta_fluency"]
        de = rep["contrasts_itt"]["delta_empty"]
        pb = rep["position_bias"]["speaker1_selection_rate_pct"]
        print(
            f"  {rep['short_label']:22s} | N={rep['n_complete_puzzles']:2d} | "
            f"A1={a1:5.1f}% A5={a5:5.1f}% A2={a2:5.1f}% A4={a4:5.1f}% A3={a3:5.1f}% | "
            f"dFlu={df['mean_pp']:+6.2f}pp (pH={df['p_holm']:.4f}, dz={df['dz']:+.2f}, TOST={df['tost_p']:.3f}) | "
            f"dEmp={de['mean_pp']:+5.1f}pp | S1={pb:4.1f}%"
        )


if __name__ == "__main__":
    main()
