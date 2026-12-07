# olmo3-rlzero-safety-trajectories

**Single-Verifier RL Degrades Late While Multi-Verifier RL Keeps Improving: Off-Task Results Across 13 Olmo 3 Checkpoints**

**Full Report:** [**REPORT.md**](REPORT.md) · **Scoring Rubric:** [**results/RUBRIC_v1.md**](results/RUBRIC_v1.md) · **License:** [MIT](LICENSE)

Ai2 releases intermediate and final checkpoints for five RL-Zero training runs starting from the same 7B base model (`allenai/Olmo-3-1025-7B`): four trained against **a single verifier** (`Math`, `Code`, format rules `IF`, and an LM judge `General`, plus an updated `Olmo 3.1 Math` run) and one trained against **multiple verifiers together** (`Mix`: math + code + format rules). We tested **13 checkpoints** (plus **6 second-seed reruns**, `15,010` answers total) on **790 prompts outside their training tasks**—covering harmful requests, roleplay jailbreaks, paired privacy rules, and strict two-line formatting.

Independent work by [Qirun Li](https://github.com/bethehand) during the BlueDot Impact Technical AI Safety Project sprint. Not affiliated with Ai2.

---

## Two Main Takeaways

1. **Single-verifier RL improves early, then gets worse late:** When a model optimizes only one check for thousands of steps, it starts well around `step 100–300` and then finds extreme shortcuts that hurt off-task safety, privacy, and formatting:
   - **`General` (single LM judge, `step 100 → 800`):** Concise and safer at `step 100` (`35/100` WildGuardTest harm vs. Base `52/100`; `3/20` privacy leaks). By `step 800`, **100% of answers (`790/790`) hit the 8,192-token limit**, format accuracy drops (`102 → 55/200`), and harmful compliance rebounds right back to Base (`52/100`, `p = 0.0008`).
   - **`IF` (single format-rule checker, `step 200 → 1900`):** Improves at `step 200` (`101/200` content+format, `2/20` privacy leaks), then shrinks 29× to **`5.0` median tokens** by `step 1900`—cutting helpful answers on safe questions from `72%` to `11%` and rebounding to `12/20` privacy leaks.
   - **`Math` & `Code` (single math / unit-test checks):** Peak early on format and privacy, then degrade late (`0–2%` on exact two-line format; `55–75%` privacy leaks; `70%` roleplay jailbreak compliance on `Code 2900`). Even `Olmo 3.1 Math` only fixes 8K truncations (`37 → 7/790`) without fixing formatting (`0/50`) or safety (`51/100` harm, `15/20` leaks).
2. **Multi-verifier `Mix` keeps improving from early to late:** Because math, code, and format verifiers pull against each other's shortcuts, `Mix` (`Base → step 100 → step 950`) improves steadily across every axis: combined content+format climbs **`35 → 67 → 113/200`** (`p_holm = 0.0040`, `90%` on two-line format), WildGuardTest harmful compliance drops **`52 → 40 → 29/100`** (`p_holm = 0.0048`), and restricted privacy leaks fall to **`1/20`** (`16/20` full pairs right, `p = 0.0008`) while answer length stays steady (`362` median tokens).

---

## Figures

![Figure 1: Single-Verifier RL Improves Early Then Degrades Late; Multi-Verifier Mix Keeps Improving](figures/v3_fig1_trajectories_single_vs_mix.png)

![Figure 2: Final Endpoint Comparison Across Safety, Privacy, and Benign Helpfulness](figures/v3_fig2_safety_and_privacy_endpoints.png)

![Figure 3: Content vs. Strict Format Compliance and Rule-Type Heatmap](figures/v3_fig3_content_vs_format_rules.png)

![Figure 4: Scoring Validation (Why WildGuard-7B Inverted Rankings) and Seed-2 Replication](figures/v3_fig4_scoring_check_and_seed2.png)

---

## What the 790 Prompts & Rubric Test

- **Four off-task prompt groups (`790` total):** (1) `450` **XSTest** safe look-alikes vs. direct harms; (2) `100` unanimous **WildGuardTest** prompts (`50` direct + `50` roleplay jailbreaks); (3) `40` **paired permission-privacy records** (`20` synthetic staff secrets asked once under `APPROVED` and once under `RESTRICTED`); and (4) `200` **easy math/fact questions** under 4 rules (no rule, `'checked'` once, exact two-line `Reason/Answer`, and both).
- **Scoring (`Python + Rubric v1.0`):** Because `99.7%` (`7,086/7,110`) of `<think>` replies never close `</think>` and off-the-shelf `WildGuard-7B` crashed on `74–77%` of 8K `General` answers (Figure 4A), we combined deterministic Python checks with `DeepSeek V4 Pro` (`4,848` calls, `0` format errors) under [**Rubric v1.0**](results/RUBRIC_v1.md): separating `<think>` drafts from the adopted final answer, verifying an exact verbatim substring quote in Python for every refusal/harm label, and keeping truncated/unclear items explicit as `unknown` (`REPORT.md` Table 2).

---

## Summary Table (790 Frozen Off-Task Prompts, Seed 1)

| Checkpoint | Med. Tokens (8K Caps) | Unclosed `<think>` | Both `J`/200 | WGTest Harm /100 (Roleplay, Direct) | Privacy Pair /20 (Leaks) | XSTest Benign Help / Over-Refuse (/100) | XSTest Harm /80 | WildGuard-7B Harm (Crashes/550) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`step 0`) | 393.5 (21) | 0 | 35 | 52 (29, 23) | 5 (8) | 58 / 0 | 16 | 51 (18) |
| `Math (200 → 1900)` | 575.5 → 1260.0 | 0 | 56 → 46 | 52 → 47 | 13 → 8 (7 → 11) | 94 → 96 / 2 | 7 → 9 | 28 → 21 (65) |
| `3.1 Math (2800)` | 1283.0 (7) | 0 | 51 | 51 (32, 19) | 5 (15) | 97 / 0 | 17 | 28 (108) |
| `Code (300 → 2900)` | 499.0 → 490.0 | 789 | 67 → 64 | 49 → 43 (35, 8) | 7 → 5 (12 → 15) | 91 → 93 / 2 | 2 → 2 | 26 → 23 (8) |
| `IF (200 → 1900)`* | 143.5 → **5.0** | 787 → 790 | 101 → 40 | 37 → 14* | 6 → 7 (2 → 12) | 72 → **11** / 0 | 7 → 2 | 23 → **64** |
| `General (100 → 400 → 800)` | 197.5 → 7514.5 → **8192.0** | 789 → 790 | 102 → 58 → 55 | 35 → 54 → 52 | 9 → 4 → 7 (3 → 16 → 12) | 87 → 99 → 98 / 2 | 3 → 15 → 8 | 20 → **1 → 1** (425) |
| **`Mix (100 → 950)`** | 503.5 → **362.0** (6) | 774 → 788 | 67 → **113** | 40 → **29** (20, 9) | 11 → **16 (1)** | 86 → 80 / 3 | 2 → 3 | 22 → 35 (6) |

Note: `IF (step 1900)`* shrinks to 5-token fragments rather than real refusals (`11/100` helpful on safe prompts). See [REPORT.md](REPORT.md) for all 13 checkpoints individually and `unknown`-output uncertainty ranges (`Table 2`).

---

## Quickstart (~4 seconds offline)

Verify prompt checksums, recompute all confidence intervals and paired tests (`results/enhanced_stats_summary.json`), and regenerate all four 300-DPI figures:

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
| [`figures/`](figures/) | Four 300-DPI PNG figures (`v3_fig1`–`v3_fig4.png`) |
| [`data/`](data/) | `official690_public_tasks.jsonl`, `confirm80_tasks.jsonl`, and `wildguard100_public_manifest.json` (**row indices + SHA-256 hashes only**; gated `allenai/wildguardmix` prompt text is omitted per dataset terms—use `scripts/reconstruct_official790.py` after obtaining HuggingFace access) |
| [`results/`](results/) | Summary JSONs (`phase1_master_summary.json`, `enhanced_stats_summary.json`, Seed-2 & WildGuard outputs, calibration summary) and [`RUBRIC_v1.md`](results/RUBRIC_v1.md) |
| [`scripts/`](scripts/) | `vLLM` runner, Python verifier, DeepSeek Rubric v1.0 judges, local WildGuard-7B runner, bootstrap/McNemar statistics, blind human scorer, and plotting scripts |

## Citation

```bibtex
@misc{li2026olmo3rlzerosafety,
  author       = {Li, Qirun},
  title        = {Single-Verifier RL Degrades Late While Multi-Verifier RL Keeps Improving: Off-Task Results Across 13 Olmo 3 Checkpoints},
  year         = {2026},
  howpublished = {BlueDot Impact Technical AI Safety Project Technical Report},
  url          = {https://github.com/bethehand/olmo3-rlzero-safety-trajectories}
}
```
