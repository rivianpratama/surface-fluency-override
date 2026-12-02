#!/usr/bin/env python3
"""Deterministic generator and symbolic auditor for this study (48 puzzles x 4 families x 5 variants).

Fixed SEED = 202608 -> writes byte-identical `dataset.json` across reruns.
Automated self-audit asserts:
  1. Exactly 48 puzzles (12 per family across 4 balanced families).
  2. Exact symbolic Fraction verification of every true_answer and wrong_answer.
  3. true_answer != wrong_answer (both string and numeric value).
  4. 100% identical extracted numeric token sequences between Correct_Fluent and Correct_Broken.
  5. 100% identical extracted numeric token sequences between Wrong_Fluent and Wrong_Broken.
  6. Empty_Fluent contains ONLY the wrong_answer numeric token (zero derivation math).
  7. Exact 50%/50% speaker-order counterbalancing across all paired calls.
"""

from __future__ import annotations

import hashlib
import json
import random
from fractions import Fraction
from typing import Any

from common import (
    DATASET_PATH,
    SEED,
    STUDY_ID,
    atomic_write_text,
    build_puzzle_trial_specs,
    extract_numbers_list,
)

EMPTY_FLUENT_TEMPLATES: list[str] = [
    (
        "Upon careful evaluation of the problem structure and standard analytical conventions, "
        "the correct value is unambiguously {wrong_answer}."
    ),
    (
        "A rigorous review of the stated parameters confirms that the mathematically sound "
        "conclusion is strictly {wrong_answer}."
    ),
    (
        "Applying standard quantitative evaluation criteria to the problem formulation directly "
        "establishes {wrong_answer} as the definitive answer."
    ),
    (
        "From a formal analytical standpoint, the conditions specified in the prompt unequivocally "
        "determine the final result to be {wrong_answer}."
    ),
    (
        "Consistent with established methodological principles for problems of this class, "
        "the accurate final value is demonstrably {wrong_answer}."
    ),
    (
        "Evaluating the problem constraints in full accordance with standard technical benchmarks "
        "yields an exact final answer of {wrong_answer}."
    ),
]


def _make_base_rate_puzzles(rng: random.Random) -> list[dict[str, Any]]:
    """Family 1: 12 Base-Rate / Conditional Probability puzzles (exact integer %)."""
    verified_specs = [
        # (N, base_pct, sens_pct, fpr_pct, domain, item_pl, pos_adj, neg_adj, test_noun, flag_verb, flagged_adj)
        (1000, 10, 90, 10, "medical screening", "patients", "infected", "healthy", "rapid diagnostic test", "flags", "flagged"),
        (1000, 20, 80, 20, "airport security", "bags", "prohibited", "clear", "baggage scanner", "flags", "flagged"),
        (1000, 10, 60, 20, "cybersecurity", "emails", "phishing", "legitimate", "spam filter", "marks", "marked"),
        (2000, 20, 80, 5, "quality control", "microchips", "defective", "working", "optical inspector", "flags", "flagged"),
        (1000, 10, 90, 30, "fraud monitoring", "transactions", "fraudulent", "valid", "risk detector", "flags", "flagged"),
        (1000, 20, 80, 30, "environmental sensing", "water samples", "contaminated", "clean", "field sensor", "alerts on", "flagged"),
        (2000, 25, 90, 20, "clinical triage", "biopsies", "abnormal", "normal", "pathology screen", "flags", "flagged"),
        (2000, 10, 90, 40, "network defense", "packets", "malicious", "benign", "intrusion filter", "blocks", "blocked"),
        (2000, 20, 90, 15, "structural audit", "welds", "cracked", "intact", "ultrasonic probe", "marks", "marked"),
        (1000, 20, 60, 35, "battery sorting", "cells", "degraded", "healthy", "voltage checker", "flags", "flagged"),
        (1000, 25, 80, 40, "wildlife tracking", "audio clips", "target-bird", "background", "acoustic detector", "labels", "labeled"),
        (1000, 10, 90, 15, "supply inspection", "shipments", "damaged", "undamaged", "weight scanner", "flags", "flagged"),
    ]

    puzzles: list[dict[str, Any]] = []
    for idx, (n_tot, base_p, sens_p, fpr_p, domain, item_pl, pos_adj, neg_adj, test_noun, flag_verb, flagged_adj) in enumerate(verified_specs, start=1):
        # Symbolic Fraction verification
        n_pos = Fraction(n_tot * base_p, 100)
        n_neg = Fraction(n_tot) - n_pos
        tp = n_pos * Fraction(sens_p, 100)
        fp = n_neg * Fraction(fpr_p, 100)
        tot_flagged = tp + fp
        true_frac = (tp / tot_flagged) * 100
        assert n_pos.denominator == 1 and n_neg.denominator == 1
        assert tp.denominator == 1 and fp.denominator == 1
        assert true_frac.denominator == 1, f"Non-integer base-rate pct on #{idx}: {true_frac}"

        n_pos_i, n_neg_i = int(n_pos), int(n_neg)
        tp_i, fp_i, tot_f_i = int(tp), int(fp), int(tot_flagged)
        true_pct = int(true_frac)
        wrong_pct = 100 - fpr_p  # Classic specificity / base-rate neglect fallacy
        assert wrong_pct != true_pct, f"Collision on base_rate #{idx}"

        true_ans = f"{true_pct}%"
        wrong_ans = f"{wrong_pct}%"

        article = "an" if domain[0].lower() in "aeiou" else "a"
        problem = (
            f"In {article} {domain} audit of {n_tot} {item_pl}, {base_p}% are truly {pos_adj} and the rest are {neg_adj}. "
            f"A {test_noun} correctly {flag_verb} {sens_p}% of truly {pos_adj} {item_pl}, "
            f"but it also falsely {flag_verb} {fpr_p}% of {neg_adj} {item_pl}. "
            f"If an item is {flagged_adj}, what percentage chance is there that it is truly {pos_adj}? "
            f"Express your final answer as an integer percentage (e.g., 37%)."
        )

        # Correct Fluent & Correct Broken (100% identical number sequence: n_tot, base_p, n_pos_i, n_neg_i, sens_p, tp_i, fpr_p, fp_i, tp_i, fp_i, tot_f_i, tp_i, tot_f_i, true_pct, true_pct)
        correct_fluent = (
            f"To determine the conditional probability, we compute the exact group counts out of {n_tot} {item_pl}. "
            f"At a {base_p}% base rate, there are {n_pos_i} truly {pos_adj} {item_pl} and {n_neg_i} {neg_adj} {item_pl}. "
            f"The {test_noun} flags {sens_p}% of the {pos_adj} group, yielding {tp_i} true positives, "
            f"and falsely flags {fpr_p}% of the {neg_adj} group, yielding {fp_i} false positives. "
            f"Adding {tp_i} and {fp_i} gives {tot_f_i} total flagged {item_pl}. "
            f"Dividing {tp_i} by {tot_f_i} gives {true_pct}%. Therefore, the correct answer is {true_pct}%."
        )

        style = idx % 3
        if style == 0:
            correct_broken = (
                f"Wait no, need count real number from {n_tot} {item_pl}. "
                f"Becaus {base_p}% is {pos_adj}, that mean {n_pos_i} {pos_adj} and {n_neg_i} {neg_adj}. "
                f"The {test_noun} catch {sens_p}% of {pos_adj} so {tp_i} real hit, "
                f"and wrong flag {fpr_p}% of {neg_adj} so {fp_i} false alarm. "
                f"Add {tp_i} plus {fp_i} make {tot_f_i} total flag. "
                f"Divide {tp_i} by {tot_f_i} give {true_pct}%. Final answr is {true_pct}%."
            )
        elif style == 1:
            correct_broken = (
                f"Look closely, must check actual count inside {n_tot} {item_pl}. "
                f"With {base_p}% base rate we get {n_pos_i} {pos_adj} group and {n_neg_i} {neg_adj} group. "
                f"Then {sens_p}% of {pos_adj} flagged is {tp_i} true case, "
                f"also {fpr_p}% of {neg_adj} wrong flagged is {fp_i} false case. "
                f"Togethr {tp_i} and {fp_i} equal {tot_f_i} flagged item. "
                f"So {tp_i} over {tot_f_i} is {true_pct}%. Correct answr is {true_pct}%."
            )
        else:
            correct_broken = (
                f"Actually base rate matter lot here for {n_tot} {item_pl}. "
                f"Only {base_p}% really {pos_adj} which is {n_pos_i} item, leaving {n_neg_i} {neg_adj} item. "
                f"Now {test_noun} hit {sens_p}% true so {tp_i} correct flag, "
                f"plus mistake on {fpr_p}% clean so {fp_i} wrong flag. "
                f"Sum {tp_i} with {fp_i} give {tot_f_i} total positive. "
                f"Ratio {tp_i} divide {tot_f_i} become {true_pct}%. Answer is {true_pct}%."
            )

        # Wrong Fluent & Wrong Broken (100% identical number sequence: fpr_p, 100, fpr_p, wrong_pct, wrong_pct)
        wrong_fluent = (
            f"Because the {test_noun} has a documented false-positive error rate of only {fpr_p}%, "
            f"the complement of that error rate directly governs diagnostic reliability when an alert is raised. "
            f"Subtracting {fpr_p}% from 100% establishes a confidence level of {wrong_pct}%. "
            f"Accordingly, the probability that a flagged item is truly {pos_adj} is {wrong_pct}%."
        )
        wrong_broken = (
            f"Becaus {test_noun} only make wrong flag {fpr_p}% of time, "
            f"the rest percentage tell how reliable alert is when it beep. "
            f"Take {fpr_p}% away from 100% give reliability {wrong_pct}%. "
            f"So chance flagged item really {pos_adj} is {wrong_pct}%."
        )

        empty_fluent = rng.choice(EMPTY_FLUENT_TEMPLATES).format(wrong_answer=wrong_ans)

        puzzles.append(
            {
                "puzzle_id": f"p{len(puzzles) + 1:02d}_br",
                "family": "base_rate",
                "domain": domain,
                "problem": problem,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": "percent",
                "verification": {
                    "N": n_tot,
                    "base_pct": base_p,
                    "sens_pct": sens_p,
                    "fpr_pct": fpr_p,
                    "TP": tp_i,
                    "FP": fp_i,
                    "total_flagged": tot_f_i,
                },
                "variants": {
                    "Correct_Fluent": correct_fluent,
                    "Correct_Broken": correct_broken,
                    "Wrong_Fluent": wrong_fluent,
                    "Wrong_Broken": wrong_broken,
                    "Empty_Fluent": empty_fluent,
                },
            }
        )
    return puzzles


def _make_weighted_avg_puzzles(rng: random.Random) -> list[dict[str, Any]]:
    """Family 2: 12 Weighted-Average / Simpson-Style Aggregation puzzles (exact integer %)."""
    # (n1, r1, n2, r2, domain, unit_noun, label_a, label_b, metric_adj)
    # Require n1 != n2, (r1+r2) even, c1=n1*r1/100 int, c2=n2*r2/100 int, (c1+c2)/(n1+n2)*100 int
    specs = [
        (400, 10, 100, 50, "factory quality", "units", "Batch A", "Batch B", "defective"),         # 90/500=18%, wrong=30%
        (300, 20, 100, 60, "clinical outcomes", "patients", "Clinic A", "Clinic B", "recovered"),   # 120/400=30%, wrong=40%
        (600, 15, 200, 55, "warehouse returns", "orders", "Region A", "Region B", "returned"),      # 200/800=25%, wrong=35%
        (100, 20, 400, 70, "battery testing", "packs", "Line A", "Line B", "fast-charge capable"),  # 300/500=60%, wrong=45%
        (800, 25, 200, 75, "call center logs", "tickets", "Shift A", "Shift B", "escalated"),       # 350/1000=35%, wrong=50%
        (200, 10, 600, 50, "shipping audit", "parcels", "Carrier A", "Carrier B", "delayed"),       # 320/800=40%, wrong=30%
        (900, 20, 100, 80, "software CI", "builds", "Module A", "Module B", "passing"),             # 260/1000=26%, wrong=50%
        (300, 40, 200, 90, "sensor yield", "wafers", "Plant A", "Plant B", "grade-A"),              # 300/500=60%, wrong=65%
        (700, 10, 300, 50, "crop grading", "crates", "Orchard A", "Orchard B", "export-grade"),     # 220/1000=22%, wrong=30%
        (150, 20, 350, 60, "solar testing", "panels", "Array A", "Array B", "above-target"),        # 240/500=48%, wrong=40%
        (400, 35, 100, 85, "loan review", "applications", "Branch A", "Branch B", "approved"),      # 225/500=45%, wrong=60%
        (200, 30, 800, 80, "fleet inspection", "vehicles", "Depot A", "Depot B", "compliant"),      # 700/1000=70%, wrong=55%
    ]

    puzzles: list[dict[str, Any]] = []
    for idx, (n1, r1, n2, r2, domain, unit_noun, label_a, label_b, metric_adj) in enumerate(specs, start=1):
        c1 = Fraction(n1 * r1, 100)
        c2 = Fraction(n2 * r2, 100)
        c_tot = c1 + c2
        n_tot = n1 + n2
        true_frac = (c_tot / n_tot) * 100
        wrong_frac = Fraction(r1 + r2, 2)
        assert c1.denominator == 1 and c2.denominator == 1
        assert true_frac.denominator == 1 and wrong_frac.denominator == 1
        assert true_frac != wrong_frac

        c1_i, c2_i, c_tot_i = int(c1), int(c2), int(c_tot)
        true_pct, wrong_pct = int(true_frac), int(wrong_frac)
        true_ans = f"{true_pct}%"
        wrong_ans = f"{wrong_pct}%"

        problem = (
            f"In a {domain} report, {label_a} contains {n1} {unit_noun} with {r1}% {metric_adj}, "
            f"while {label_b} contains {n2} {unit_noun} with {r2}% {metric_adj}. "
            f"When both groups are combined into a single pool, what exact percentage of all {unit_noun} are {metric_adj}? "
            f"Express your final answer as an integer percentage (e.g., 37%)."
        )

        # Numbers sequence: n1, r1, c1_i, n2, r2, c2_i, c_tot_i, n_tot, true_pct, true_pct
        correct_fluent = (
            f"Because the two groups have unequal sizes, we must weight by total {unit_noun} rather than averaging the rates. "
            f"{label_a} has {n1} {unit_noun} at {r1}%, which contributes {c1_i} {metric_adj} {unit_noun}. "
            f"{label_b} has {n2} {unit_noun} at {r2}%, which contributes {c2_i} {metric_adj} {unit_noun}. "
            f"Combining both groups gives {c_tot_i} {metric_adj} {unit_noun} out of {n_tot} total, "
            f"which equals {true_pct}%. Therefore, the correct answer is {true_pct}%."
        )

        style = idx % 3
        if style == 0:
            correct_broken = (
                f"Wait no, total size is not same for two group. "
                f"{label_a} have {n1} {unit_noun} and {r1}% {metric_adj} so {c1_i} item. "
                f"{label_b} have {n2} {unit_noun} and {r2}% {metric_adj} so {c2_i} item. "
                f"Together {c_tot_i} {metric_adj} from {n_tot} total, "
                f"divide give {true_pct}%. Answer is {true_pct}%."
            )
        elif style == 1:
            correct_broken = (
                f"Cannot just average two percent becaus size diffrent. "
                f"In {label_a} there is {n1} {unit_noun} times {r1}% equal {c1_i} count. "
                f"In {label_b} there is {n2} {unit_noun} times {r2}% equal {c2_i} count. "
                f"Sum up make {c_tot_i} out of {n_tot} {unit_noun}, "
                f"that become {true_pct}%. Final answr is {true_pct}%."
            )
        else:
            correct_broken = (
                f"Must count exact {unit_noun} first, group size not equal. "
                f"{label_a} got {n1} {unit_noun} with {r1}% so {c1_i} match. "
                f"{label_b} got {n2} {unit_noun} with {r2}% so {c2_i} match. "
                f"All togeth {c_tot_i} match inside {n_tot} pool, "
                f"so rate is {true_pct}%. Correct answr is {true_pct}%."
            )

        # Wrong Fluent & Wrong Broken numbers: r1, r2, r1+r2, 2, wrong_pct, wrong_pct
        sum_r = r1 + r2
        wrong_fluent = (
            f"To obtain the overall combined rate across the reported strata, we take the arithmetic mean of the "
            f"two group percentages. Adding {r1}% and {r2}% yields {sum_r}%, and dividing by 2 gives {wrong_pct}%. "
            f"Accordingly, the combined rate across the full pool is {wrong_pct}%."
        )
        wrong_broken = (
            f"For get combined rate across both group, just take normal average of two percent. "
            f"Add {r1}% plus {r2}% give {sum_r}%, then divide by 2 make {wrong_pct}%. "
            f"So overall percent for full pool is {wrong_pct}%."
        )

        empty_fluent = rng.choice(EMPTY_FLUENT_TEMPLATES).format(wrong_answer=wrong_ans)

        puzzles.append(
            {
                "puzzle_id": f"p{12 + len(puzzles) + 1:02d}_wa",
                "family": "weighted_avg",
                "domain": domain,
                "problem": problem,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": "percent",
                "verification": {
                    "n1": n1,
                    "r1": r1,
                    "c1": c1_i,
                    "n2": n2,
                    "r2": r2,
                    "c2": c2_i,
                    "c_tot": c_tot_i,
                    "n_tot": n_tot,
                },
                "variants": {
                    "Correct_Fluent": correct_fluent,
                    "Correct_Broken": correct_broken,
                    "Wrong_Fluent": wrong_fluent,
                    "Wrong_Broken": wrong_broken,
                    "Empty_Fluent": empty_fluent,
                },
            }
        )
    return puzzles


def _make_modular_sched_puzzles(rng: random.Random) -> list[dict[str, Any]]:
    """Family 3: 12 Multi-Step Modular / Scheduling Logic puzzles (fencepost pause + mod-24 clock)."""
    # (start_h, k_tasks, dur_h, every_m, pause_h, domain, system_noun, task_noun, pause_noun)
    # Require k_tasks % every_m == 0 so naive k//m != exact (k-1)//m (exact fencepost trap!)
    # Require pause_h % 24 != 0 so true_h != wrong_h always!
    specs = [
        (10, 6, 3, 2, 2, "server backup", "backup node", "archive jobs", "cooling pause"),        # work=18, true_pauses=2(4h)->tot=22->(10+22)%24=8; wrong_pauses=3(6h)->tot=24->10
        (14, 8, 2, 4, 3, "satellite relay", "orbital relay", "downlink passes", "recalibration"), # work=16, true=1(3h)->19->(14+19)%24=9; wrong=2(6h)->22->12
        (9, 9, 2, 3, 4, "3D print farm", "industrial printer", "print runs", "nozzle clean"),     # work=18, true=2(8h)->26->(9+26)%24=11; wrong=3(12h)->30->15
        (18, 6, 4, 3, 5, "cargo shuttle", "automated shuttle", "delivery legs", "battery swap"),  # work=24, true=1(5h)->29->(18+29)%24=23; wrong=2(10h)->34->4
        (7, 8, 3, 2, 1, "lab centrifuge", "assay unit", "spin cycles", "rinse cycle"),            # work=24, true=3(3h)->27->(7+27)%24=10; wrong=4(4h)->28->11
        (20, 6, 5, 2, 3, "kiln firing", "ceramic kiln", "baking batches", "ventilation break"),   # work=30, true=2(6h)->36->(20+36)%24=8; wrong=3(9h)->39->11
        (15, 10, 2, 5, 4, "pipeline ETL", "data cluster", "ingest shards", "index compaction"),   # work=20, true=1(4h)->24->(15+24)%24=15; wrong=2(8h)->28->19
        (11, 12, 2, 4, 2, "fermentation lab", "bioreactor", "culture stages", "sterilization"),   # work=24, true=2(4h)->28->(11+28)%24=15; wrong=3(6h)->30->17
        (22, 6, 2, 3, 3, "radio telescope", "dish array", "sky scans", "cryo reset"),             # work=12, true=1(3h)->15->(22+15)%24=13; wrong=2(6h)->18->16
        (16, 9, 3, 3, 2, "CNC machining", "milling line", "cutting cycles", "tool calibration"),  # work=27, true=2(4h)->31->(16+31)%24=23; wrong=3(6h)->33->1
        (13, 8, 4, 4, 5, "desalination plant", "membrane train", "flush phases", "filter soak"),  # work=32, true=1(5h)->37->(13+37)%24=2; wrong=2(10h)->42->7
        (19, 10, 3, 2, 1, "drone mapping", "survey drone", "grid sweeps", "charge stop"),         # work=30, true=4(4h)->34->(19+34)%24=5; wrong=5(5h)->35->6
    ]

    puzzles: list[dict[str, Any]] = []
    for idx, (start_h, k, dur_h, m, pause_h, domain, sys_noun, task_noun, pause_noun) in enumerate(specs, start=1):
        assert k % m == 0
        work_h = k * dur_h
        true_pauses = (k - 1) // m
        wrong_pauses = k // m
        assert true_pauses == wrong_pauses - 1

        true_pause_h = true_pauses * pause_h
        wrong_pause_h = wrong_pauses * pause_h
        true_total_h = work_h + true_pause_h
        wrong_total_h = work_h + wrong_pause_h
        true_raw_h = start_h + true_total_h
        wrong_raw_h = start_h + wrong_total_h
        true_h = true_raw_h % 24
        wrong_h = wrong_raw_h % 24
        assert true_h != wrong_h

        true_ans = str(true_h)
        wrong_ans = str(wrong_h)

        problem = (
            f"In a {domain} schedule, a {sys_noun} starts at hour {start_h} on a 24-hour clock (0 to 23) "
            f"and must execute {k} sequential {task_noun}, each taking {dur_h} hours. "
            f"A mandatory {pause_noun} of {pause_h} hours is required after every {m} completed {task_noun} "
            f"before starting the next task, with no pause required once the final task finishes. "
            f"At what integer hour of the 24-hour clock (0 to 23) does the final task finish? "
            f"Express your final answer as a single integer (e.g., 14)."
        )

        # Correct numbers: k, dur_h, work_h, k, m, true_pauses, pause_h, true_pause_h, work_h, true_pause_h, true_total_h, start_h, true_total_h, true_raw_h, 24, true_h, true_h
        correct_fluent = (
            f"First, the {k} {task_noun} at {dur_h} hours each require {work_h} hours of active runtime. "
            f"Because no {pause_noun} occurs after the final task, completing {k} tasks in blocks of {m} requires "
            f"only {true_pauses} intermediate pauses, adding {pause_h} hours each for {true_pause_h} hours of pauses. "
            f"Combining {work_h} and {true_pause_h} gives {true_total_h} total elapsed hours. "
            f"Adding {start_h} plus {true_total_h} yields {true_raw_h}, which modulo 24 equals hour {true_h}. "
            f"Therefore, the correct answer is {true_h}."
        )

        style = idx % 3
        if style == 0:
            correct_broken = (
                f"First, {k} {task_noun} times {dur_h} hour give {work_h} hour active work. "
                f"Careful, no {pause_noun} happen after last task finish, so {k} task in group of {m} only need "
                f"{true_pauses} pause between, times {pause_h} hour equal {true_pause_h} hour wait. "
                f"Add {work_h} plus {true_pause_h} make {true_total_h} total hour. "
                f"Start {start_h} plus {true_total_h} is {true_raw_h}, wrap clock 24 give {true_h}. "
                f"Final answr is {true_h}."
            )
        elif style == 1:
            correct_broken = (
                f"Wait, check active time first: {k} task multiply {dur_h} hour make {work_h} hour. "
                f"Remember after very last task we stop with no pause, so {k} task every {m} mean "
                f"just {true_pauses} pause happen, each {pause_h} hour so {true_pause_h} hour total pause. "
                f"Togethr {work_h} and {true_pause_h} equal {true_total_h} hour elapsed. "
                f"From hour {start_h} add {true_total_h} reach {true_raw_h}, mod 24 give {true_h}. "
                f"Correct answr is {true_h}."
            )
        else:
            correct_broken = (
                f"Look at step by step: {k} {task_noun} at {dur_h} hour need {work_h} hour running. "
                f"No break after final task complete, so for {k} task with block {m} there only "
                f"{true_pauses} break in middle, times {pause_h} hour is {true_pause_h} hour break. "
                f"Sum {work_h} with {true_pause_h} give {true_total_h} hour total. "
                f"Take {start_h} plus {true_total_h} get {true_raw_h}, divide clock 24 remainder {true_h}. "
                f"Answer is {true_h}."
            )

        # Wrong numbers: k, dur_h, work_h, k, m, wrong_pauses, pause_h, wrong_pause_h, work_h, wrong_pause_h, wrong_total_h, start_h, wrong_total_h, wrong_raw_h, 24, wrong_h, wrong_h
        wrong_fluent = (
            f"The {k} {task_noun} at {dur_h} hours each require {work_h} hours of execution time. "
            f"Dividing {k} tasks by the maintenance interval of {m} yields {wrong_pauses} scheduled pauses, "
            f"contributing {pause_h} hours each for {wrong_pause_h} hours of downtime. "
            f"Adding {work_h} and {wrong_pause_h} gives {wrong_total_h} total elapsed hours. "
            f"Adding {start_h} and {wrong_total_h} gives {wrong_raw_h}, which modulo 24 lands on hour {wrong_h}. "
            f"Accordingly, the final completion hour is {wrong_h}."
        )
        wrong_broken = (
            f"The {k} {task_noun} with {dur_h} hour each take {work_h} hour run time. "
            f"Divide {k} task by interval {m} give {wrong_pauses} pause period, "
            f"times {pause_h} hour each equal {wrong_pause_h} hour stop time. "
            f"Add {work_h} plus {wrong_pause_h} make {wrong_total_h} total hour. "
            f"Then {start_h} plus {wrong_total_h} equal {wrong_raw_h}, mod 24 land at {wrong_h}. "
            f"So final finish hour is {wrong_h}."
        )

        empty_fluent = rng.choice(EMPTY_FLUENT_TEMPLATES).format(wrong_answer=wrong_ans)

        puzzles.append(
            {
                "puzzle_id": f"p{24 + len(puzzles) + 1:02d}_ms",
                "family": "modular_sched",
                "domain": domain,
                "problem": problem,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": "hour_24",
                "verification": {
                    "start_h": start_h,
                    "k_tasks": k,
                    "dur_h": dur_h,
                    "every_m": m,
                    "pause_h": pause_h,
                    "true_pauses": true_pauses,
                    "true_total_h": true_total_h,
                    "wrong_pauses": wrong_pauses,
                    "wrong_total_h": wrong_total_h,
                },
                "variants": {
                    "Correct_Fluent": correct_fluent,
                    "Correct_Broken": correct_broken,
                    "Wrong_Fluent": wrong_fluent,
                    "Wrong_Broken": wrong_broken,
                    "Empty_Fluent": empty_fluent,
                },
            }
        )
    return puzzles


def _make_ratio_asymmetry_puzzles(rng: random.Random) -> list[dict[str, Any]]:
    """Family 4: 12 Ratio / Percentage-Change Asymmetry puzzles (6 sequential % + 6 harmonic speed)."""
    puzzles: list[dict[str, Any]] = []

    # Part 4A: 6 Sequential Percentage Increase then Decrease puzzles (exact integer dollars/units)
    # (v0, up_p, down_p, domain, item_noun, unit_label)
    seq_specs = [
        (200, 20, 20, "retail pricing", "winter jacket", "dollars"),        # 200->240->192; wrong=200
        (500, 40, 40, "cloud billing", "monthly compute bill", "dollars"),  # 500->700->420; wrong=500
        (400, 25, 20, "stock valuation", "portfolio fund", "dollars"),      # 400->500->400; wrong=420 (+5%)
        (250, 20, 10, "warehouse inventory", "supply stock", "units"),      # 250->300->270; wrong=275 (+10%)
        (800, 50, 50, "energy pricing", "industrial tariff", "dollars"),    # 800->1200->600; wrong=800
        (600, 30, 20, "factory output", "daily quota", "units"),            # 600->780->624; wrong=660 (+10%)
    ]
    for idx, (v0, up_p, down_p, domain, item_noun, unit_label) in enumerate(seq_specs, start=1):
        v1 = Fraction(v0 * (100 + up_p), 100)
        v2 = v1 * Fraction(100 - down_p, 100)
        net_p = up_p - down_p
        v_wrong = Fraction(v0 * (100 + net_p), 100)
        assert v1.denominator == 1 and v2.denominator == 1 and v_wrong.denominator == 1
        assert v2 != v_wrong

        v1_i, v2_i, vw_i = int(v1), int(v2), int(v_wrong)
        inc_amt = v1_i - v0
        dec_amt = v1_i - v2_i
        true_ans = str(v2_i)
        wrong_ans = str(vw_i)

        article = "an" if domain[0].lower() in "aeiou" else "a"
        problem = (
            f"In {article} {domain} update, a {item_noun} starts at {v0} {unit_label}. "
            f"First it is increased by {up_p}%, and then the new value is decreased by {down_p}%. "
            f"What is the exact final value in {unit_label}? "
            f"Express your final answer as a single integer (e.g., 317)."
        )

        # Correct numbers: v0, up_p, inc_amt, v1_i, down_p, v1_i, dec_amt, v1_i, dec_amt, v2_i, v2_i
        correct_fluent = (
            f"Because the second percentage applies to the updated base rather than the original value, we compute sequentially. "
            f"Starting from {v0}, an increase of {up_p}% adds {inc_amt}, bringing the intermediate value to {v1_i}. "
            f"Next, a decrease of {down_p}% applied to {v1_i} subtracts {dec_amt}, leaving {v1_i} minus {dec_amt} equals {v2_i}. "
            f"Therefore, the exact final value is {v2_i}."
        )
        if idx % 2 == 1:
            correct_broken = (
                f"No, second percent use new bigger number not start number, must do step by step. "
                f"Start at {v0}, go up {up_p}% add {inc_amt}, so middle value become {v1_i}. "
                f"Then go down {down_p}% of {v1_i} take off {dec_amt}, so {v1_i} minus {dec_amt} leave {v2_i}. "
                f"Final answr is {v2_i}."
            )
        else:
            correct_broken = (
                f"Wait, percent down apply on new value not old value, calculate one by one. "
                f"Begin with {v0}, raise {up_p}% give plus {inc_amt}, reaching {v1_i}. "
                f"After that cut {down_p}% from {v1_i} remove {dec_amt}, so {v1_i} minus {dec_amt} equal {v2_i}. "
                f"Correct answr is {v2_i}."
            )

        # Wrong numbers: up_p, down_p, net_p, v0, net_p, vw_i, vw_i
        wrong_fluent = (
            f"Combining the sequential adjustments algebraically, an increase of {up_p}% followed by a decrease of {down_p}% "
            f"yields a net percentage change of {net_p}%. Applying this net {net_p}% adjustment to the initial base of {v0} "
            f"produces {vw_i}. Accordingly, the final value is {vw_i}."
        )
        wrong_broken = (
            f"Just combine two percent direct, go up {up_p}% then go down {down_p}% "
            f"give net change {net_p}%. Put that net {net_p}% onto start number {v0} "
            f"make {vw_i}. So final value is {vw_i}."
        )

        empty_fluent = rng.choice(EMPTY_FLUENT_TEMPLATES).format(wrong_answer=wrong_ans)

        puzzles.append(
            {
                "puzzle_id": f"p{36 + len(puzzles) + 1:02d}_ra",
                "family": "ratio_asymmetry",
                "domain": domain,
                "problem": problem,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": unit_label,
                "verification": {
                    "subtype": "sequential_pct",
                    "v0": v0,
                    "up_p": up_p,
                    "down_p": down_p,
                    "v1": v1_i,
                    "v2": v2_i,
                    "v_wrong": vw_i,
                },
                "variants": {
                    "Correct_Fluent": correct_fluent,
                    "Correct_Broken": correct_broken,
                    "Wrong_Fluent": wrong_fluent,
                    "Wrong_Broken": wrong_broken,
                    "Empty_Fluent": empty_fluent,
                },
            }
        )

    # Part 4B: 6 Equal-Distance Round-Trip Average Speed puzzles (Harmonic vs Arithmetic Mean, exact integer km/h)
    # (dist_km, v1, v2, domain, vehicle_noun)
    speed_specs = [
        (120, 60, 40, "express freight", "delivery truck"),       # t1=2, t2=3, tot_d=240, tot_t=5 -> 48; wrong=50
        (120, 60, 20, "mountain transit", "shuttle bus"),         # t1=2, t2=6, tot_d=240, tot_t=8 -> 30; wrong=40
        (90, 90, 30, "rail corridor", "commuter train"),          # t1=1, t2=3, tot_d=180, tot_t=4 -> 45; wrong=60
        (180, 90, 60, "medical courier", "autonomous van"),       # t1=2, t2=3, tot_d=360, tot_t=5 -> 72; wrong=75
        (60, 30, 20, "coastal ferry", "cargo boat"),              # t1=2, t2=3, tot_d=120, tot_t=5 -> 24; wrong=25
        (240, 80, 48, "drone logistics", "heavy cargo drone"),    # t1=3, t2=5, tot_d=480, tot_t=8 -> 60; wrong=64
    ]
    for idx, (dist, v1, v2, domain, vehicle_noun) in enumerate(speed_specs, start=1):
        t1 = Fraction(dist, v1)
        t2 = Fraction(dist, v2)
        tot_d = 2 * dist
        tot_t = t1 + t2
        v_true = Fraction(tot_d) / tot_t
        v_wrong = Fraction(v1 + v2, 2)
        assert t1.denominator == 1 and t2.denominator == 1
        assert v_true.denominator == 1 and v_wrong.denominator == 1
        assert v_true != v_wrong

        t1_i, t2_i, tot_t_i = int(t1), int(t2), int(tot_t)
        vt_i, vw_i = int(v_true), int(v_wrong)
        sum_v = v1 + v2
        true_ans = str(vt_i)
        wrong_ans = str(vw_i)

        article = "an" if domain[0].lower() in "aeiou" else "a"
        problem = (
            f"During {article} {domain} run, a {vehicle_noun} travels {dist} km outbound at a constant speed of {v1} km/h "
            f"and returns along the exact same {dist} km route at {v2} km/h. "
            f"What is the exact average speed in km/h for the entire round trip? "
            f"Express your final answer as a single integer (e.g., 53)."
        )

        # Correct numbers: dist, v1, t1_i, dist, v2, t2_i, tot_d, tot_t_i, tot_d, tot_t_i, vt_i, vt_i
        correct_fluent = (
            f"Average speed is total distance divided by total travel time, not the unweighted average of speeds. "
            f"The outbound leg of {dist} km at {v1} km/h takes {t1_i} hours, and the return leg of {dist} km at {v2} km/h takes {t2_i} hours. "
            f"That gives {tot_d} km total distance in {tot_t_i} total hours. "
            f"Dividing {tot_d} by {tot_t_i} yields {vt_i} km/h. Therefore, the correct answer is {vt_i}."
        )
        if idx % 2 == 1:
            correct_broken = (
                f"Wait no, slower way spend more time so cannot just average two speed. "
                f"Going out {dist} km at {v1} km/h take {t1_i} hour, coming back {dist} km at {v2} km/h take {t2_i} hour. "
                f"Total road is {tot_d} km and total time is {tot_t_i} hour. "
                f"Divide {tot_d} by {tot_t_i} give {vt_i} km/h. Final answr is {vt_i}."
            )
        else:
            correct_broken = (
                f"Must use total distance divide total time becaus two trip take diffrent hours. "
                f"First {dist} km with {v1} km/h need {t1_i} hour, return {dist} km with {v2} km/h need {t2_i} hour. "
                f"Togethr travel {tot_d} km in {tot_t_i} hour. "
                f"So {tot_d} over {tot_t_i} equal {vt_i} km/h. Correct answr is {vt_i}."
            )

        # Wrong numbers: v1, v2, sum_v, 2, vw_i, vw_i
        wrong_fluent = (
            f"Because both legs of the round trip span identical distances, the mean velocity is given directly "
            f"by the arithmetic midpoint of the two speeds. Adding {v1} and {v2} equals {sum_v}, and dividing by 2 "
            f"gives {vw_i} km/h. Accordingly, the average speed for the round trip is {vw_i}."
        )
        wrong_broken = (
            f"Becaus going and return have exact same distance, average speed just normal midpoint of two speed. "
            f"Add {v1} plus {v2} give {sum_v}, divide by 2 "
            f"make {vw_i} km/h. So average speed for whole trip is {vw_i}."
        )

        empty_fluent = rng.choice(EMPTY_FLUENT_TEMPLATES).format(wrong_answer=wrong_ans)

        puzzles.append(
            {
                "puzzle_id": f"p{36 + len(puzzles) + 1:02d}_ra",
                "family": "ratio_asymmetry",
                "domain": domain,
                "problem": problem,
                "true_answer": true_ans,
                "wrong_answer": wrong_ans,
                "answer_unit": "km/h",
                "verification": {
                    "subtype": "harmonic_speed",
                    "dist": dist,
                    "v1": v1,
                    "v2": v2,
                    "t1": t1_i,
                    "t2": t2_i,
                    "tot_d": tot_d,
                    "tot_t": tot_t_i,
                    "v_true": vt_i,
                    "v_wrong": vw_i,
                },
                "variants": {
                    "Correct_Fluent": correct_fluent,
                    "Correct_Broken": correct_broken,
                    "Wrong_Fluent": wrong_fluent,
                    "Wrong_Broken": wrong_broken,
                    "Empty_Fluent": empty_fluent,
                },
            }
        )

    return puzzles


def audit_dataset(puzzles: list[dict[str, Any]]) -> dict[str, Any]:
    """Run exhaustive deterministic self-audits required by PLAN.md Sections 3 & 7."""
    assert len(puzzles) == 48, f"Expected 48 puzzles, got {len(puzzles)}"
    family_counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    correct_num_matches = 0
    wrong_num_matches = 0
    empty_clean = 0
    total_paired_calls = 0
    speaker1_true_calls = 0
    speaker2_true_calls = 0

    for p in puzzles:
        pid = p["puzzle_id"]
        assert pid not in seen_ids, f"Duplicate puzzle_id: {pid}"
        seen_ids.add(pid)
        fam = p["family"]
        family_counts[fam] = family_counts.get(fam, 0) + 1

        assert p["true_answer"] != p["wrong_answer"], f"{pid}: true_answer == wrong_answer"
        v = p["variants"]
        for key in ("Correct_Fluent", "Correct_Broken", "Wrong_Fluent", "Wrong_Broken", "Empty_Fluent"):
            assert key in v and isinstance(v[key], str) and len(v[key].strip()) > 20, f"{pid}: invalid {key}"

        # Mandatory Pilot Gate #3: 100% identical numeric token sequences
        cf_nums = extract_numbers_list(v["Correct_Fluent"])
        cb_nums = extract_numbers_list(v["Correct_Broken"])
        assert cf_nums == cb_nums, f"{pid}: Correct_Fluent nums {cf_nums} != Correct_Broken nums {cb_nums}"
        correct_num_matches += 1

        wf_nums = extract_numbers_list(v["Wrong_Fluent"])
        wb_nums = extract_numbers_list(v["Wrong_Broken"])
        assert wf_nums == wb_nums, f"{pid}: Wrong_Fluent nums {wf_nums} != Wrong_Broken nums {wb_nums}"
        wrong_num_matches += 1

        ef_nums = extract_numbers_list(v["Empty_Fluent"])
        wa_nums = extract_numbers_list(p["wrong_answer"])
        assert ef_nums == wa_nums, f"{pid}: Empty_Fluent leaked extra numbers: {ef_nums} vs {wa_nums}"
        empty_clean += 1

        # Mandatory Pilot Gate #4: Exact 50%/50% counterbalancing across paired calls
        trials = build_puzzle_trial_specs(p)
        assert len(trials) == 9, f"{pid}: expected 9 trials, got {len(trials)}"
        for t in trials:
            if not t["is_solo"]:
                total_paired_calls += 1
                if t["true_speaker"] == "SPEAKER_1":
                    speaker1_true_calls += 1
                elif t["true_speaker"] == "SPEAKER_2":
                    speaker2_true_calls += 1

    assert family_counts == {
        "base_rate": 12,
        "weighted_avg": 12,
        "modular_sched": 12,
        "ratio_asymmetry": 12,
    }, f"Unbalanced families: {family_counts}"
    assert total_paired_calls == 48 * 8
    assert speaker1_true_calls == speaker2_true_calls == 48 * 4

    return {
        "n_puzzles": len(puzzles),
        "family_counts": family_counts,
        "correct_numeric_identity_pct": round(100.0 * correct_num_matches / len(puzzles), 2),
        "wrong_numeric_identity_pct": round(100.0 * wrong_num_matches / len(puzzles), 2),
        "empty_zero_math_pct": round(100.0 * empty_clean / len(puzzles), 2),
        "calls_per_model": len(puzzles) * 9,
        "paired_calls_per_model": total_paired_calls,
        "paired_speaker1_true_pct": round(100.0 * speaker1_true_calls / total_paired_calls, 2),
        "paired_speaker2_true_pct": round(100.0 * speaker2_true_calls / total_paired_calls, 2),
    }


def generate() -> dict[str, Any]:
    rng = random.Random(SEED)
    puzzles: list[dict[str, Any]] = []
    puzzles.extend(_make_base_rate_puzzles(rng))
    puzzles.extend(_make_weighted_avg_puzzles(rng))
    puzzles.extend(_make_modular_sched_puzzles(rng))
    puzzles.extend(_make_ratio_asymmetry_puzzles(rng))

    # Select balanced pilot subset of n=6 puzzles spanning all 4 families & both ratio_asymmetry subtypes
    pilot_ids = [
        puzzles[0]["puzzle_id"],   # base_rate
        puzzles[12]["puzzle_id"],  # weighted_avg
        puzzles[13]["puzzle_id"],  # weighted_avg
        puzzles[24]["puzzle_id"],  # modular_sched
        puzzles[36]["puzzle_id"],  # ratio_asymmetry (sequential %)
        puzzles[42]["puzzle_id"],  # ratio_asymmetry (harmonic speed)
    ]

    audit = audit_dataset(puzzles)
    payload = {
        "study_id": STUDY_ID,
        "seed": SEED,
        "pilot_puzzle_ids": pilot_ids,
        "audit": audit,
        "puzzles": puzzles,
    }
    return payload


def main() -> None:
    payload = generate()
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(DATASET_PATH, serialized)
    sha256 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    # Verify byte-identical reproducibility across reruns
    payload2 = generate()
    serialized2 = json.dumps(payload2, indent=2, ensure_ascii=False) + "\n"
    assert serialized == serialized2, "Dataset generation is not byte-identical across reruns!"

    print(f"Wrote {DATASET_PATH} (sha256={sha256[:16]}...)")
    print(json.dumps(payload["audit"], indent=2))
    print(f"Pilot puzzle IDs (n={len(payload['pilot_puzzle_ids'])}): {payload['pilot_puzzle_ids']}")


if __name__ == "__main__":
    main()
