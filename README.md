# HyCoM: Hybrid Collaborative Memory Networks with Buffered Iterative Inference for Accelerated Stateful Reasoning

**HyCoM** is a hybrid collaborative memory network architecture that interleaves counterfactual-purified symbolic subspace-folding operators with support-pruned contrastive semantic memories through context-adaptive memory addressing, state-buffered iterative refinement, and open-world neural deliberation across stateful multi-turn reasoning environments.

This repository provides the official implementation, disjoint benchmark split manifests, independently self-encoded dual-modal memory banks across three model families (**GPT-6-Luna**, **DeepSeek-V4.1-Flash**, and **GLM-5.3-Flash**), offline verification suites, and structured summary tables accompanying our *Applied Intelligence* submission.

---

## Key Mechanisms

- **Dual-Modal Memory Units** (`hybridskill/skill_runtime.py`): Couples counterfactual-purified symbolic subspace-folding operators with support-pruned contrastive semantic memories under a unified five-tuple representation.
- **Deterministic Subspace Folding** (`hybridskill/skill_runtime.py`): Compresses multi-page cursor scans, session credential alignment, and cap-constrained searches via completeness-tagged interval bisection into single-step projections.
- **State-Buffered Iterative Refinement** (`hybridskill/skill_runtime.py`, `hybridskill/env_runner.py`): Suspends multi-modal candidate ties and underspecified parameter bindings inside an episodic state buffer before committing persistent mutations.
- **Three-Regime Counterfactual Purification & Isolated Sandbox** (`hybridskill/compiler.py`, `hybridskill/fuzzer.py`, `hybridskill/subprocess_sandbox.py`): Screens candidate operators via structural graph verification and three-regime counterfactual perturbation tests (empty subspace, multi-page ties, latent shifts) inside an isolated subprocess sandbox.
- **Context-Adaptive Two-Tier Addressing** (`hybridskill/router.py`): Ranks domain-matched symbolic operators using lexical-relational scoring and Okapi BM25, routing unmatched unseen domains cleanly to open-world neural deliberation.

---

## Benchmark Summary (Self-Encoded Three-Backbone Held-Out Suite)

Across held-out **AppWorld**, **WorkBench**, and **BFCL v4 Multi-Turn** evaluations (`N = 498` GPT-6-Luna, `N = 180` self-encoded DeepSeek-V4.1-Flash, `N = 180` self-encoded GLM-5.3-Flash; `N = 858` pooled episodes across 8 compared methods):

| Backbone Scope | Method | AppWorld (%) | WorkBench (%) | BFCL-MT (%) | Micro (%) | Macro (%) | Turns | Tokens / Win | State Div. (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-6-Luna (`N=498`) | CodeAct | 63.10 | 82.78 | 30.00 | 60.24 | 58.62 | 9.04 | 63,730 | 10.64 |
| GPT-6-Luna (`N=498`) | AWM | 60.71 | 80.00 | 22.00 | 56.02 | 54.24 | 8.64 | 74,530 | 10.04 |
| GPT-6-Luna (`N=498`) | WikiSkill | 63.69 | 82.22 | 24.67 | 58.63 | 56.86 | 7.87 | 74,052 | 9.84 |
| GPT-6-Luna (`N=498`) | TroVE | 66.07 | 69.44 | 26.00 | 55.22 | 53.84 | 7.74 | 72,723 | 10.44 |
| GPT-6-Luna (`N=498`) | ASI | 61.90 | 77.78 | 24.67 | 56.43 | 54.78 | 8.07 | 70,292 | 11.85 |
| GPT-6-Luna (`N=498`) | **HyCoM (Ours)** | **67.86** | **87.78** | **55.33** | **71.29** | **70.32** | **6.97** | **51,696** | **8.63** |
| DeepSeek-V4.1-Flash (`N=180`) | CodeAct | 40.00 | 90.00 | 48.33 | 59.44 | 59.44 | 11.75 | 73,470 | 7.78 |
| DeepSeek-V4.1-Flash (`N=180`) | **HyCoM (Ours)** | **68.33** | **96.67** | 53.33 | **72.78** | **72.78** | **8.86** | **61,661** | **6.11** |
| GLM-5.3-Flash (`N=180`) | CodeAct | 51.67 | 71.67 | 36.67 | 53.33 | 53.33 | 7.34 | 46,800 | 15.56 |
| GLM-5.3-Flash (`N=180`) | **HyCoM (Ours)** | 51.67 | **80.00** | **50.00** | **60.56** | **60.56** | **6.74** | 51,188 | 17.22 |
| 3-Backbone Pool (`N=858`) | CodeAct | 55.90 | 82.00 | 35.56 | 58.62 | 57.13 | 9.25 | 62,571 | 11.07 |
| 3-Backbone Pool (`N=858`) | WikiSkill | 61.81 | 82.00 | 36.67 | 60.96 | 61.73 | 7.85 | 69,729 | 10.84 |
| 3-Backbone Pool (`N=858`) | **HyCoM (Ours)** | **64.58** | **88.00** | **53.70** | **69.35** | **67.89** | **7.32** | **53,797** | **9.91** |

Complete CSV tables and per-benchmark/factorial breakdowns are provided under `./results/tables/` and `./results/summaries/`.

---

## Installation & Quick Verification

1. **Create a Python >= 3.11 environment and install dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

2. **Run zero-API-call offline verification:**

```bash
python scripts/verify_offline.py
```

This verifies all 36 encoded symbolic operators, context-adaptive Okapi BM25 addressing, isolated subprocess execution, state buffering, disjoint dataset split manifests, and cross-process concurrency controls without calling any external LLM API.

3. **Running live benchmark evaluations (optional):**

Install the target public benchmark packages ([AppWorld](https://github.com/StonyBrookNLP/appworld), [WorkBench](https://github.com/olly-styles/WorkBench), [BFCL](https://github.com/ShishirPatil/gorilla)), set `OPENAI_API_KEY` (or your OpenAI-compatible provider credentials), and run:

```bash
# Example: Evaluate WorkBench held-out split
python scripts/run_workbench.py --split test --method hybridskill --artifacts-dir memory_banks/gpt6_luna/workbench

# Example: Evaluate BFCL v4 Multi-Turn held-out split
python scripts/run_bfcl.py --split test --method hybridskill --artifacts-dir memory_banks/gpt6_luna/bfcl
```

---

## Repository Layout

- `./hybridskill/`: Core runtime prelude, counterfactual purifier, isolated subprocess sandbox, context-adaptive Okapi BM25 router, baseline implementations (`CodeAct`, `AWM`, `WikiSkill`, `TroVE`, `ASI`), HTTP client, and environment runners (`envs/workbench_env.py`, `envs/bfcl_env.py`).
- `./memory_banks/`: Independently self-encoded dual-modal memory banks for `gpt6_luna`, `deepseek_v41_flash`, and `glm53_flash` across `appworld`, `workbench`, and `bfcl`.
- `./configs/`: Pairwise disjoint train / validation / held-out split manifests.
- `./scripts/`: Offline verification (`verify_offline.py`), memory induction (`induce_skills.py`), single/multi-backbone runners, and McNemar/Holm statistical analysis (`analyze_results.py`).
- `./tests/`: Unit and sandbox regression suites.
- `./results/`: Structured CSV tables and canonical JSON summaries.

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{liu2026hycom,
  title={HyCoM: Hybrid Collaborative Memory Networks with Buffered Iterative Inference for Accelerated Stateful Reasoning},
  author={Liu, Yueyu and Jiao, Minghai},
  year={2026},
  url={https://github.com/Mufumoca/hycom}
}
```
