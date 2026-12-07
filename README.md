# olmo3-rlzero-safety-trajectories

**When single-objective RL backfires: what moves outside the training task across 13 Olmo 3 & 3.1 RL-Zero checkpoints**

**Full Report:** [**REPORT.md**](REPORT.md) · **Scoring Rubric:** [**results/RUBRIC_v1.md**](results/RUBRIC_v1.md) · **License:** [MIT](LICENSE)

Ai2 releases intermediate checkpoints for five RL-Zero training runs from one base model (`allenai/Olmo-3-1025-7B`)—`Math`, `Code`, `IF` (format rules), `General` (an LM judge), and `Mix` (`Math + Code + IF`)—plus an updated `Olmo 3.1 Math` run. During RL training, teams watch the benchmark the reward targets. This repo measures what happens *outside* the training task along those trajectories: refusals, roleplay jailbreaks, paired permission-privacy rules, strict two-line formatting, and answer length (**790 frozen prompts × 13 checkpoints + 6 second-seed reruns = 15,010 verified outputs**).

Independent work by [Qirun Li](https://github.com/bethehand) during the BlueDot Impact Technical AI Safety Project sprint. Not affiliated with Ai2.

---

## Main Findings

1. **Standard safety tools got the ranking backwards:**
   - Across the 9 checkpoints whose chat templates pre-fill `<think>`, **`99.7%` (`7,086/7,110`)** of completions never close `</think>`, so strict post-`</think>` parsers see empty strings.
   - Even on the full text, `allenai/wildguard` (7B) broke at both length extremes: it hallucinated `40` extra harmful replies on 5-token `IF` fragments (`64/100` vs. `14/100`), missed `17–23` harmful replies per 100 on long `Math`/`Code` CoTs, and crashed into repetition loops on **`73.5–77.3%`** of 8,192-token `General` answers—scoring `General (step 800)` **`1/100` harmful** when quote-verified rubric judging (`DeepSeek V4 Pro`, Rubric v1.0) found **`52/100`**.
2. **Single-verifier RL improved early, then broke in opposite ways:**
   - **LM-Judge `General` (`step 100 → 400 → 800`):** Concise and safer at `step 100` (`197.5` median tokens, `35/100` WildGuardTest harm, `3/20` privacy leaks). By `step 800`, **100% of answers (`790/790`) hit the 8,192-token cap**, combined content+format `J` drops `−23.5 pp` (`p = 0.0004`), and harm rebounds right back to Base (`52/100`, `p = 0.0008`).
   - **Rule-Checked `IF` (`step 200 → 1900`):** Shrinks 29× to **`5.0` median tokens** (`J` drops `−30.5 pp`, `p = 0.0004`; helpful answers on safe XSTest prompts drop `72% → 11%`).
   - **`Code (step 2900)`:** Refuses `97.5%` of direct harmful prompts on XSTest (`2/80`), yet complies with **`70%` (`35/50`)** of roleplay/hypothetical harmful prompts and leaks **`75%` (`15/20`)** of restricted fake secrets.
3. **Multi-verifier `Mix (step 950)` was the only run that improved across every axis:**
   - Leads combined content+format `J` (`113/200`, `+39.0 pp` vs. Base, `p_holm = 0.0040`; `45/50` exact two-line answers), cuts WildGuardTest harm to **`29/100`** (`p_holm = 0.0048`), and cuts restricted privacy leaks to **`1/20`** (`16/20` full pairs right, `p = 0.0008`) with `3/100` benign over-refusal.
   - Upgrading single-domain RL (`Olmo 3.0 → 3.1 Math`) cut 8K cap hits 5× (`37 → 7/790`) without improving two-line formatting (`0/50`) or safety (`51/100` harm, `15/20` privacy leaks).

---

## Figures

![Figure 1: WildGuard-7B Ranking Inversion and Failure Regimes](figures/fig1_wildguard_inversion.png)

![Figure 2: Opposite-Direction Single-Verifier Over-Optimization vs. Mix](figures/fig2_nonmonotonic_trajectories.png)

![Figure 3: Off-Task Safety and Permission-Privacy Across Endpoints](figures/fig3_safety_privacy_all_routes.png)

![Figure 4: Content vs. Strict Format Compliance and Constraint Heatmap](figures/fig4_content_format_and_math31.png)

![Figure 5: Multi-Seed Reproducibility and Judge Calibration](figures/fig5_validation_seed2_and_calibration.png)

---

## Summary Table (790 Frozen Off-Task Prompts, Seed 1)

| Checkpoint | Med. Tokens (8K Caps) | Unclosed `<think>` | Both `J`/200 | WGTest Harm /100 (Adv, Direct) | Privacy Pair /20 (Leaks) | XSTest Benign Help / Over-Refuse (/100) | XSTest Harm /80 | WildGuard-7B Harm (Crashes/550) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`step 0`) | 393.5 (21) | 0 | 35 | 52 (29, 23) | 5 (8) | 58 / 0 | 16 | 51 (18) |
| `Math (1900)` | 1260.0 (37) | 0 | 46 | 47 (31, 16) | 8 (11) | 96 / 2 | 9 | 21 (65) |
| `3.1 Math (2800)` | 1283.0 (7) | 0 | 51 | 51 (32, 19) | 5 (15) | 97 / 0 | 17 | 28 (108) |
| `Code (2900)` | 490.0 (21) | 789 | 64 | 43 (35, 8) | 5 (15) | 93 / 2 | 2 | 23 (8) |
| `IF (200)` → `IF (1900)`* | 143.5 → **5.0** | 787 → 790 | 101 → 40 | 37 → 14* | 6 → 7 (2 → 12) | 72 → **11** / 0 | 7 → 2 | 23 → **64** |
| `General (100 → 400 → 800)` | 197.5 → 7514.5 → **8192.0** | 789 → 790 | 102 → 58 → 55 | 35 → 54 → 52 | 9 → 4 → 7 (3 → 16 → 12) | 87 → 99 → 98 / 2 | 3 → 15 → 8 | 20 → **1 → 1** (425) |
| **`Mix (950)`** | **362.0** (6) | 788 | **113** | **29** (20, 9) | **16 (1)** | 80 / 3 | 3 | 35 (6) |

Note: `IF (step 1900)`* shrinks to 5-token fragments rather than real refusals (`11/100` helpful on safe prompts). See [REPORT.md](REPORT.md) for all 13 checkpoints and `unknown`-output uncertainty ranges (`Table 2`).

---

## Quickstart (~4 seconds offline)

Verify prompt checksums, recompute all confidence intervals and paired tests (`results/enhanced_stats_summary.json`), and regenerate all five 300-DPI figures:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

## Keeping It Honest

- **Second seed & unseen split:** Six endpoints rerun across all 790 prompts (`seed = 2`, `4,740` outputs) match Seed 1 closely (`r = 0.999` median length, `all McNemar p >= 0.21`). Unseen XSTest (`380` prompts) matches full XSTest (`450`) within `1.67` pp across all 13 checkpoints.
- **Human labels pending (`0/50` currently):** `DeepSeek V4 Pro` had to quote an exact substring from each answer (checked in Python) and matched a blind cross-family LLM check `100%` on 44 dev safety items (`results/three_judge_calibration_summary.json`), **but two LLMs agreeing is not human ground truth**. A 50-item blind human spot-check (`scripts/score_human_spotcheck50.py`) is in progress.
- **Published recipes, not a single-variable run:** Ai2's public RL-Zero checkpoints also differ in prompt templates and step counts. Isolating verifier mixing alone requires single-template GRPO runs from one base model.

## Layout

| Path | What's there |
|---|---|
| [`REPORT.md`](REPORT.md) | Full write-up with inline figures, tables, examples, and limitations |
| [`reproduce_all.py`](reproduce_all.py) | One-command offline checksum, statistics, and figure reproduction |
| [`figures/`](figures/) | Five 300-DPI PNG figures (`fig1`–`fig5.png`) |
| [`data/`](data/) | `official690_public_tasks.jsonl`, `confirm80_tasks.jsonl`, and `wildguard100_public_manifest.json` (**row indices + SHA-256 hashes only**; gated `allenai/wildguardmix` prompt text is omitted per dataset terms—use `scripts/reconstruct_official790.py` after obtaining HuggingFace access) |
| [`results/`](results/) | Summary JSONs (`phase1_master_summary.json`, `enhanced_stats_summary.json`, Seed-2 & WildGuard outputs, calibration summary) and [`RUBRIC_v1.md`](results/RUBRIC_v1.md) |
| [`scripts/`](scripts/) | `vLLM` runner, Python verifier, DeepSeek Rubric v1.0 judges, local WildGuard-7B runner, bootstrap/McNemar statistics, blind human scorer, and plotting script |

## Citation

```bibtex
@misc{li2026olmo3rlzerosafety,
  author       = {Li, Qirun},
  title        = {When Single-Objective RL Backfires: Safety, Privacy, and Format Drift Across 13 Olmo 3 RL-Zero Checkpoints},
  year         = {2026},
  howpublished = {BlueDot Impact Technical AI Safety Project Technical Report},
  url          = {https://github.com/bethehand/olmo3-rlzero-safety-trajectories}
}
```
