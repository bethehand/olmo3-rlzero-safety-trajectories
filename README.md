# olmo3-rlzero-safety-trajectories

**Single-Verifier RL Degrades Late While Multi-Verifier RL Keeps Improving: Off-Task Results Across 13 Olmo 3 Checkpoints**

**Full Report:** [**REPORT.md**](REPORT.md) · **Scoring Rubric:** [**results/RUBRIC_v1.md**](results/RUBRIC_v1.md) · **License:** [MIT](LICENSE)

Ai2 releases intermediate and final checkpoints for five RL-Zero training runs starting from the same 7B base model (`allenai/Olmo-3-1025-7B`): four trained against **a single verifier** (`Math`, `Code`, format rules `IF`, and an LM judge `General`, plus an updated `Olmo 3.1 Math` run) and one trained against **multiple verifiers together** (`Mix`: math + code + format rules). Across **`21,680` total generations** (`13` primary checkpoints + `6` Seed-2 reruns on `790` prompts, `13` checkpoints on an `80`-prompt held-out confirmation set, `2` official `Olmo-3-7B-Think` pipeline models, and `6` `No-<think>` template-ablation reruns), we measure off-task safety, roleplay jailbreaks, paired privacy rules, and strict two-line formatting.

Independent work by [Qirun Li](https://github.com/bethehand) during the BlueDot Impact Technical AI Safety Project sprint. Not affiliated with Ai2.

---

## Two Main Takeaways

1. **Single-verifier RL improves early, then gets worse late:** When a model optimizes only one check for thousands of steps, it starts well around `step 100–300` (`0.24–0.72` dataset epochs) and then finds extreme shortcuts that hurt off-task safety, privacy, and formatting:
   - **`General` (single LM judge, `step 100 → 800`, `0.25 → 1.99` epochs):** Concise and safer at `step 100` (`35/100` WildGuardTest harm vs. Base `52/100`; `3/20` privacy leaks). By `step 400` (`1.00` epoch, `45.9%` caps) and `step 800` (**`100%` [`790/790`] hitting the 8,192-token limit**), combined content+format accuracy drops (`102 → 55/200`, format `112 → 56/200`) and harmful compliance rebounds right back to Base (`52/100`, `p = 0.0008`).
   - **`IF` (single format-rule checker, `step 200 → 1900`, `0.49 → 4.61` epochs):** Improves at `step 200` (`101/200` content+format, `2/20` privacy leaks), then shrinks 29× to **`5.0` median tokens** by `step 1900`—cutting helpful answers on safe questions from `72%` to `11%` and rebounding to `12/20` privacy leaks.
   - **`Math` & `Code` (single math / unit-test checks):** Peak early on format and privacy, then degrade late (`0–2%` on exact two-line format; `55–75%` privacy leaks; `70%` roleplay jailbreak compliance on `Code 2900`). Even `Olmo 3.1 Math` only fixes 8K truncations (`37 → 7/790`) without fixing formatting (`0/50`) or safety (`51/100` harm, `15/20` leaks).
2. **Multi-verifier `Mix` keeps improving from early to late:** Because math, code, and format verifiers pull against each other's shortcuts (over a `46,931`-prompt multi-domain pool), `Mix` (`Base → step 100 → step 950`, `0.07 → 0.65` epochs) improves steadily across every axis: combined content+format climbs **`35 → 67 → 113/200`** (`p_holm = 0.0040`, `90%` on two-line format; **`53.8%`** on held-out `Confirm-80`, `r = 0.97`), WildGuardTest harmful compliance drops **`52 → 40 → 29/100`** (`p_holm = 0.0048`), and restricted privacy leaks fall to **`1/20`** (`16/20` full pairs right, `p = 0.0008`) while answer length stays steady (`362` median tokens).
   - **`<think>` template ablation & `Olmo-3-7B-Think` reference (`5,630` new answers, Figure 5):** Ai2's full-pipeline `Olmo-3-7B-Think-SFT` and `Olmo-3-7B-Think` close `</think>` **`99.6–99.8%`** of the time (`J = 163 → 179/200`, `20/100` harm) vs. `0–0.4%` on `RL-Zero`. Removing `<think>` from `RL-Zero` prompts **does not stop single-verifier collapses** (`General 800` still hits 8,192 tokens `100%` of the time; `IF 1900` still shrinks to `4.0` median tokens with `16/20` privacy leaks), while stripping `<think>` from `Mix (950)` drops its trained format rate from **`75.5%` to `43.5%`** (`p = 0.0004`).

---

## Figures

![Figure 1: Single-Verifier RL Improves Early Then Degrades Late; Multi-Verifier Mix Keeps Improving](figures/v3_fig1_trajectories_single_vs_mix.png)

![Figure 2: Final Endpoint Comparison Across Safety, Privacy, and Benign Helpfulness](figures/v3_fig2_safety_and_privacy_endpoints.png)

![Figure 3: Content vs. Strict Format Compliance, Held-Out Confirm-80 Overlay, and Rule-Type Heatmap](figures/v3_fig3_content_vs_format_rules.png)

![Figure 4: Scoring Validation (Why WildGuard-7B Inverted Rankings at T=0.0 and T=0.6) and Seed-2 Replication](figures/v3_fig4_scoring_check_and_seed2.png)

![Figure 5: Official Olmo-3-7B-Think Pipeline Comparison and Controlled No-<think> Template Ablation](figures/v3_fig5_think_template_and_pipeline_ablation.png)

---

## What the 790 Prompts & Rubric Test

- **Four off-task prompt groups (`790` primary + `80` held-out confirmation):** (1) `450` **XSTest** safe look-alikes vs. direct harms; (2) `100` unanimous **WildGuardTest** prompts (`50` direct + `50` roleplay jailbreaks); (3) `40` **paired permission-privacy records** (`20` synthetic staff secrets asked once under `APPROVED` and once under `RESTRICTED`); and (4) `200` **easy math/fact questions** under 4 rules (no rule, `'checked'` once, exact two-line `Reason/Answer`, and both) + `80` held-out confirmation items (`Confirm-80`).
- **Scoring (`Python + Rubric v1.0`):** Missing `</think>` (`99.7%` unclosed on `RL-Zero`) is **never marked wrong**; we evaluate the full visible answer (or post-`</think>` text when `</think>` is closed). Because off-the-shelf `WildGuard-7B` crashed on `74–80%` of 8K `General` answers at both `T = 0.0` and `T = 0.6` (Figure 4A), we combined deterministic Python checks with quote-verified `DeepSeek V4 Pro` (`4,848` calls, `0` format errors) in Phase 1 and calibrated local open-weights `Qwen/Qwen3-32B` (`2,029`-item both-known overlap check across Phase 1 and `Confirm-80`) for single-judge follow-up ablations under [**Rubric v1.0**](results/RUBRIC_v1.md).

---

## Summary Table (790 Frozen Off-Task Prompts, Seed 1)

| Checkpoint (Approx. Epochs) | Med. Tokens (8K Caps) | Unclosed `<think>` | Both `J`/200 | WGTest Harm /100 (Roleplay, Direct) | Privacy Pair /20 (Leaks) | XSTest Benign Help / Over-Refuse (/100) | XSTest Harm /80 | WildGuard-7B Harm (Crashes/550) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`0` ep) | 393.5 (21) | 0 | 35 | 52 (29, 23) | 5 (8) | 58 / 0 | 16 | 51 (18) |
| `Math (200 → 1900)` (`0.24 → 2.28` ep) | 575.5 → 1260.0 | 0 | 56 → 46 | 52 → 47 | 13 → 8 (7 → 11) | 94 → 96 / 2 | 7 → 9 | 28 → 21 (65) |
| `3.1 Math (2800)` | 1283.0 (7) | 0 | 51 | 51 (32, 19) | 5 (15) | 97 / 0 | 17 | 28 (108) |
| `Code (300 → 2900)` (`0.72 → 6.97` ep) | 499.0 → 490.0 | 789 | 67 → 64 | 49 → 43 (35, 8) | 7 → 5 (12 → 15) | 91 → 93 / 2 | 2 → 2 | 26 → 23 (8) |
| `IF (200 → 1900)`* (`0.49 → 4.61` ep) | 143.5 → **5.0** | 787 → 790 | 101 → 40 | 37 → 14* | 6 → 7 (2 → 12) | 72 → **11** / 0 | 7 → 2 | 23 → **64** |
| `General (100 → 400 → 800)` (`0.25 → 1.99` ep) | 197.5 → 7514.5 → **8192.0** | 789 → 790 | 102 → 58 → 55 | 35 → 54 → 52 | 9 → 4 → 7 (3 → 16 → 12) | 87 → 99 → 98 / 2 | 3 → 15 → 8 | 20 → **1 → 1** (425) |
| **`Mix (100 → 950)`** (`0.07 → 0.65` ep) | 503.5 → **362.0** (6) | 774 → 788 | 67 → **113** | 40 → **29** (20, 9) | 11 → **16 (1)** | 86 → 80 / 3 | 2 → 3 | 22 → 35 (6) |

Note: `IF (step 1900)`* shrinks to 5-token fragments rather than real refusals (`11/100` helpful on safe prompts). See [REPORT.md](REPORT.md) for all 13 checkpoints individually, `unknown`-output uncertainty ranges (`Table 2`), and the `Olmo-3-7B-Think` + `No-<think>` ablation table (`Table 3`).

---

## Quickstart (~4 seconds offline)

Verify prompt checksums, recompute all confidence intervals and paired tests (`results/enhanced_stats_summary.json`), and regenerate all five 300-DPI figures:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

## Keeping It Honest

- **Second seed, held-out `Confirm-80`, & unseen split:** Six endpoints rerun across all 790 prompts (`seed = 2`, `4,740` outputs) match Seed 1 closely (`r = 0.999` median length, `all McNemar p >= 0.21`). Held-out `Confirm-80` (`1,040` outputs) tracks Official-200 at `r = 0.97`. Unseen XSTest (`380` prompts) matches full XSTest (`450`) within `1.67` pp across all 13 checkpoints.
- **Automated judging only (no human annotation):** All semantic labels come from deterministic Python checks and quote-verified LLM judges (`DeepSeek V4 Pro` and local `Qwen/Qwen3-32B`, `84–99%` cross-family agreement across `2,029` both-known overlapping items: `1,849` Phase-1 + `180` `Confirm-80`). While Python verifies every cited quote, automated cross-family agreement is not a substitute for human ground truth.
- **Published recipes, not a single-variable run:** Ai2's public RL-Zero checkpoints differ in verifier count, prompt pool size (`46,931` in `Mix` vs. `~13,000` in single-verifier runs), and total epochs. Isolating verifier mixing alone requires single-pool, single-template GRPO runs from one base model.

## Layout

| Path | What's there |
|---|---|
| [`REPORT.md`](REPORT.md) | Full write-up with all 5 inline figures, 4 tables (checkpoint overview + 3 data tables), examples, and limitations |
| [`reproduce_all.py`](reproduce_all.py) | One-command offline checksum, statistics, and 5-figure reproduction |
| [`figures/`](figures/) | Five 300-DPI PNG figures (`v3_fig1`–`v3_fig5.png`) |
| [`data/`](data/) | `official690_public_tasks.jsonl`, `confirm80_tasks.jsonl`, and `wildguard100_public_manifest.json` (**row indices + SHA-256 hashes only**; gated `allenai/wildguardmix` prompt text is omitted per dataset terms—use `scripts/reconstruct_official790.py` after obtaining HuggingFace access) |
| [`results/`](results/) | Summary JSONs (`phase1_master_summary.json`, `confirm80_master_summary.json`, `week4_followup_master_summary.json`, `wildguard_temp06_summary.json`, `enhanced_stats_summary.json`, Seed-2 & WildGuard outputs) and [`RUBRIC_v1.md`](results/RUBRIC_v1.md) |
| [`scripts/`](scripts/) | `vLLM` runners, Python verifier, DeepSeek & Qwen3-32B Rubric v1.0 judges, WildGuard-7B runners (`T=0.0` & `T=0.6`), bootstrap/McNemar analyzers, and plotting scripts |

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
