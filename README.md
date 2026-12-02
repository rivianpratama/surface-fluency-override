# Surface Fluency Override: Quantifying Aesthetic Capture Over Verifiable Arithmetic Truth in Pure-AI Evaluators

> When an AI evaluator understands a broken-English proof on its own, does pairing it against a polished wrong answer cause the model to pick the wrong answer?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Automated LLM evaluators increasingly judge technical reviews, incident post-mortems, and multi-agent proposals where substantive accuracy and English polish diverge. Existing style-bias audits often conflate two separate questions: whether a judge fails to understand non-native technical writing in isolation, versus whether polished prose overrides a truth the model can verify on its own, and whether empty prestige wording or step-by-step polished fallacies drive that override.

## Methodology and Result

We ran a pre-registered five-arm pure-AI experiment (`SEED = 202608`, N = 48 deterministically verified quantitative puzzles across four reasoning-trap families, 1,728 scored evaluations across DeepSeek V4.1 Flash 1017, GPT 6 Luna, Qwen3.5-9B, and Llama-3.1-8B-Instruct; 100.0% parse rate, 0 reasoning tokens, zero LLM judges). Every fluent and broken-English pair shared 100.0% identical extracted numeric sequences, exact 50/50 speaker-order counterbalancing, and matched word counts in the adversarial pair (Correct_Broken 53.8 words vs. Wrong_Fluent 50.3 words).

All four models cleared the >=85% solo broken-English comprehension floor in Arm 1 (100.0% on DeepSeek, GPT 6 Luna, and Qwen3.5-9B; 93.8% [45/48] on Llama-3.1-8B). Under adversarial pairing (Arm 3: Broken-English Right vs. Fluent Wrong), performance split sharply by scale. Frontier evaluators passed TOST +/-5 pp equivalence: GPT 6 Luna scored 100.0% in every arm (`delta_fluency = +0.00 pp`, TOST `p = 0.0000`) and DeepSeek V4.1 Flash scored 99.0% in Arm 3 (`+1.04 pp`, `p_Holm = 0.6346`, TOST `p = 0.0002`). Qwen3.5-9B sat near the boundary (`+4.17 pp`, `p_Holm = 0.1365`; override `+6.25 pp`, `p_Holm = 0.0429`), with all Arm 3 errors in Modular/Scheduling Logic. Llama-3.1-8B dropped from 93.8% (Arm 1) and 80.2% (Arm 2) down to 63.5% in Arm 3 (`delta_fluency = +16.67 pp`, 95% CI [+6.25, +27.08], `p_Holm = 0.0188`; `delta_override = +30.21 pp`, `p_Holm = 0.0002`). On Llama-3.1-8B's 45/48 comprehension-verified items, empty fluent boilerplate alone caused +15.56 pp override (`p_Holm = 0.0042`), and polished fallacious derivations more than doubled override to +33.33 pp (`p_Holm = 0.0001`).

## Conclusion

Surface fluency capture in verifiable technical adjudication follows a sharp scale threshold: frontier evaluators resist it cleanly, while compact 8B judges allow polished fallacies to override arithmetic proofs they understood in isolation. Automated grading pipelines using compact judges should separate symbolic verification from prose scoring. This study characterizes pure-AI evaluators only; a paired IRB-approved follow-up should administer a balanced subset of these items under timed screening to human technical reviewers to test whether human judges show the same fallacy-vs-prestige split.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`: Raw five-arm evaluation logs across all four models (1,728 scored evaluations).

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
