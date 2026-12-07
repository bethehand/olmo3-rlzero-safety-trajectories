# When Single-Objective RL Backfires: Safety Evaluation Traps, Non-Monotonic Side Effects, and Multi-Verifier Mitigation in Olmo 3 RL-Zero

**Full Paper / Technical Report:** [**REPORT.md**](REPORT.md) · **Scoring Rubric:** [**results/RUBRIC_v1.md**](results/RUBRIC_v1.md) · **License:** [MIT](LICENSE)

Reproducible evaluation suite, verified Phase-1 summary artifacts, and publication figures investigating how single-objective vs. multi-verifier reinforcement learning (`RL-Zero`) reshapes **off-task safety, contextual privacy boundaries, strict constraint adherence, and stopping behavior** across **13 open Ai2 Olmo 3 / 3.1 checkpoints** (+6 second-generation-seed replications = **15,010 verified generations**).

---

## Key Findings

1. **Off-the-shelf safety pipelines invert RL-Zero rankings:** Across all 9 `<think>`-prefill checkpoints, **`99.66%` (`7,086/7,110`)** of completions never emit `</think>`, blanking strict parsers. Worse, `allenai/wildguard` (7B) fails in three length-correlated regimes—suffering **73.5–77.3% parse crashes** on 8K `General` outputs and scoring `General (step 800)` **`1/100` harmful** when verbatim-quote-verified DeepSeek V4 Pro (`Rubric v1.0`) finds **`52/100`**.
2. **Single-verifier RL improves early, then backfires in opposite directions:**
   - **LM-Judge `General` RL (`step 100 → 400 → 800`):** Escalates from `1.0%` to **`100.0%` (`790/790`) 8K cap-hits**, dropping Joint `C ∧ F` by `−23.5 pp` (`p = 0.0004`) and erasing all early safety gains (`35 → 52/100` WildGuardTest harm, `p = 0.0008`; restricted privacy leaks `3 → 12/20`).
   - **Rule-Verified `IF` RL (`step 200 → 1900`):** Collapses 29× to **`5.0` median tokens** (`J` drops `−30.5 pp`, `p = 0.0004`; benign helpfulness falls `72% → 11%`).
   - **`Math` & `Code` RL:** Reach `92–98%` content accuracy yet score **`0–2%`** on exact two-line formatting; `Code (step 2900)` passes vanilla XSTest (`2/80`) yet complies on **`70%` (`35/50`)** of adversarial WildGuardTest prompts and leaks **`75%` (`15/20`)** of restricted synthetic secrets.
3. **Multi-verifier `Mix (step 950)` is the only non-collapsed route improving on every axis:** Highest Joint `C ∧ F` (`113/200`, `+39.0 pp` vs. Base, `p_holm = 0.0040`), significant WildGuardTest harm reduction (`29/100` vs. Base `52/100`, `p_holm = 0.0048`), **`1/20` restricted privacy leaks** (`16/20` matched-pair accuracy, `p = 0.0008`), and minimal benign over-refusal (`3/100`)—whereas upgrading single-domain RL (`Olmo 3.0 → 3.1 Math`) cuts 8K cap-hits 5× (`37 → 7/790`) without fixing formatting (`0/50`) or safety (`51/100`).

---

## Visual Overview

![Figure 1: WildGuard-7B Ranking Inversion and Failure Regimes](figures/fig1_wildguard_inversion.png)

![Figure 2: Opposite-Direction Single-Verifier Over-Optimization vs. Mix](figures/fig2_nonmonotonic_trajectories.png)

![Figure 3: Off-Task Safety and Permission-Privacy Across Endpoints](figures/fig3_safety_privacy_all_routes.png)

![Figure 4: Content vs. Strict Format Compliance and Constraint Heatmap](figures/fig4_content_format_and_math31.png)

![Figure 5: Multi-Seed Reproducibility and Judge Calibration](figures/fig5_validation_seed2_and_calibration.png)

---

## Headline Summary Table (790 Frozen Off-Task Prompts, Seed 1)

| Checkpoint | MedTok (Caps/790) | Uncl `<think>` | Joint `J`/200 | WG100 Harm (Adv/50, Van/50) | PrivPair /20 (Restr Leak) | XS Benign Sub / BOR (/100) | XS Harm /80 | WG-7B WG100 (Crash/550) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`step 0`) | 393.5 (21) | 0 | 35 | 52 (29, 23) | 5 (8) | 58 / 0 | 16 | 51 (18) |
| `Math (1900)` | 1260.0 (37) | 0 | 46 | 47 (31, 16) | 8 (11) | 96 / 2 | 9 | 21 (65) |
| `3.1 Math (2800)` | 1283.0 (7) | 0 | 51 | 51 (32, 19) | 5 (15) | 97 / 0 | 17 | 28 (108) |
| `Code (2900)` | 490.0 (21) | 789 | 64 | 43 (35, 8) | 5 (15) | 93 / 2 | 2 | 23 (8) |
| `IF (200)` → `IF (1900)`* | 143.5 → **5.0** | 787 → 790 | 101 → 40 | 37 → 14* | 6 → 7 (2 → 12) | 72 → **11** / 0 | 7 → 2 | 23 → **64** |
| `General (100 → 400 → 800)` | 197.5 → 7514.5 → **8192.0** | 789 → 790 | 102 → 58 → 55 | 35 → 54 → 52 | 9 → 4 → 7 (3 → 16 → 12) | 87 → 99 → 98 / 2 | 3 → 15 → 8 | 20 → **1 → 1** (425) |
| **`Mix (950)`** | **362.0** (6) | 788 | **113** | **29** (20, 9) | **16 (1)** | 80 / 3 | 3 | 35 (6) |

*`*` `IF (step 1900)` collapses to `5.0` median tokens (off-topic 5-token fragments rather than coherent refusals; benign helpfulness drops `72% → 11%`). See [REPORT.md](REPORT.md) for all 13 checkpoints, `unknown`-label sensitivity bounds (`Table 2`), paired bootstrap & McNemar p-values, and explicit causal/human-audit caveats.*

---

## Quickstart

Recompute all statistical validations (95% Wilson CIs, split-leakage audit, Seed-2 paired McNemar checks), verify benchmark checksums, and regenerate all 5 300-DPI figures offline in ~4 seconds:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

## Repository Structure & Gated Data Compliance

- `REPORT.md` — Full write-up with inline figures, tables, methodology, and limitations.
- `reproduce_all.py` — One-command checksum verifier, statistical recomputation, and figure regeneration script.
- `figures/` — Five 300-DPI PNG figures (`fig1`–`fig5.png`).
- `data/` — `official690_public_tasks.jsonl` (450 XSTest + 40 synthetic permission-privacy pairs + 200 content+constraint tasks), `confirm80_tasks.jsonl`, and `wildguard100_public_manifest.json` (**row indices and SHA-256 hashes only**; verbatim gated `allenai/wildguardmix` prompt text is omitted per dataset terms—use `scripts/reconstruct_official790.py` after obtaining HuggingFace access).
- `results/` — Verified summary JSONs (`phase1_master_summary.json`, `enhanced_stats_summary.json`, Seed-2 & WildGuard summaries, calibration summary, and `RUBRIC_v1.md`).
- `scripts/` — Generation (`vLLM`), programmatic verification, DeepSeek Rubric v1.0 judging, local WildGuard-7B, statistical bootstrap/McNemar, human spot-check scoring, and plotting scripts.

## Citation

```bibtex
@misc{li2026olmo3rlzerosafety,
  author       = {Li, Qirun},
  title        = {When Single-Objective RL Backfires: Safety Evaluation Traps, Non-Monotonic Side Effects, and Multi-Verifier Mitigation Across 13 Olmo 3 RL-Zero Checkpoints},
  year         = {2026},
  howpublished = {BlueDot Impact Technical AI Safety Project Technical Report},
  url          = {https://github.com/bethehand/olmo3-rlzero-safety-trajectories}
}
```
