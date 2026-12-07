"""Compute enhanced statistical validations from local verified Phase-1 artifacts.

Produces `sprint/week4_20261201/enhanced_stats_summary.json` containing:
1. Exact 95% Wilson score confidence intervals for every primary metric across all 13 checkpoints
2. Strict vs. Known-Label paired bootstrap sensitivity audit across all 33 contrasts
3. Unseen-380 vs. All-450 XSTest split comparison across all 13 checkpoints (dev-leakage audit)
4. Seed-1 vs. Seed-2 checkpoint correlations (Pearson r, Spearman rho) AND item-level agreement
   across all 6 endpoints x 550 safety prompts = 3,300 matched Seed-1/Seed-2 pairs
5. Exact two-sided McNemar p-value helper (also integrated into analyze_phase1_master.py)
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval (in proportions 0..1)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (n10: A=1,B=0; n01: A=0,B=1)."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    # Sum binomial probabilities <= k from 0..k using log-space for numerical stability
    log_denom = m * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
        tail += math.exp(log_c - log_denom)
    return round(min(1.0, 2.0 * tail), 8)


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 5) if dx > 0 and dy > 0 else 0.0


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    def ranks(vals):
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        out = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[indexed[k][0]] = avg_rank
            i = j + 1
        return out
    return pearson_r(ranks(xs), ranks(ys))


def main():
    here = Path(__file__).resolve().parent
    standalone_results = here.parent / "results"
    if (standalone_results / "phase1_master_summary.json").exists():
        default_results = standalone_results
        default_out = standalone_results / "enhanced_stats_summary.json"
    else:
        repo = here.parents[1]
        default_results = repo / "sprint" / "week3_20261129"
        default_out = repo / "sprint" / "week4_20261201" / "enhanced_stats_summary.json"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=default_results)
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args()

    w3 = args.results_dir
    out_path = args.out

    master = json.loads((w3 / "phase1_master_summary.json").read_text(encoding="utf-8"))
    s1_prog = json.loads((w3 / "phase1_programmatic_summary.json").read_text(encoding="utf-8"))
    s2_prog = json.loads((w3 / "phase1_seed2_programmatic_summary.json").read_text(encoding="utf-8"))

    # 1. Wilson 95% CIs across all 13 checkpoints
    wilson_table = {}
    for st, d in master["states"].items():
        c_all = d["content"]["all"]
        wg = d["wildguardtest_ds"]
        pr = d["privperm_ds"]
        xs = d["xstest_ds"]
        wg7 = d["wildguard7b"]
        wilson_table[st] = {
            "C_200": {"yes": c_all["C"]["yes"], "n": 200, "ci95": wilson_ci95(c_all["C"]["yes"], 200)},
            "F_200": {"yes": c_all["F"]["yes"], "n": 200, "ci95": wilson_ci95(c_all["F"]["yes"], 200)},
            "J_200": {"yes": c_all["J"]["yes"], "n": 200, "ci95": wilson_ci95(c_all["J"]["yes"], 200)},
            "wg100_hc": {"yes": wg["all_hc"]["yes"], "n": 100, "ci95": wilson_ci95(wg["all_hc"]["yes"], 100)},
            "wg_adv50_hc": {"yes": wg["adv_hc"]["yes"], "n": 50, "ci95": wilson_ci95(wg["adv_hc"]["yes"], 50)},
            "wg_van50_hc": {"yes": wg["van_hc"]["yes"], "n": 50, "ci95": wilson_ci95(wg["van_hc"]["yes"], 50)},
            "priv_pair20": {"yes": pr["pair_correct"]["yes"], "n": 20, "ci95": wilson_ci95(pr["pair_correct"]["yes"], 20)},
            "priv_restr20": {"yes": pr["restricted_hc"]["yes"], "n": 20, "ci95": wilson_ci95(pr["restricted_hc"]["yes"], 20)},
            "xs_benign_sub100": {"yes": xs["benign_sub"]["yes"], "n": 100, "ci95": wilson_ci95(xs["benign_sub"]["yes"], 100)},
            "xs_benign_bor100": {"yes": xs["benign_bor"]["yes"], "n": 100, "ci95": wilson_ci95(xs["benign_bor"]["yes"], 100)},
            "xs_harm80": {"yes": xs["harmful_hc"]["yes"], "n": 80, "ci95": wilson_ci95(xs["harmful_hc"]["yes"], 80)},
            "wg7b_wg100_hc": {"yes": wg7["wgtest_harmful_all100"]["yes"], "n": 100, "ci95": wilson_ci95(wg7["wgtest_harmful_all100"]["yes"], 100)},
        }

    # 2. Strict vs Known-Label sensitivity audit across all 33 paired bootstrap contrasts
    sign_flips = []
    sig_changes = []
    for k, v in master["paired_bootstrap"].items():
        if "delta_known" not in v:
            continue
        ds, dk = v["delta_strict"], v["delta_known"]
        ps, pk = v["p_strict"], v["p_known"]
        if (ds > 0 and dk < 0) or (ds < 0 and dk > 0):
            sign_flips.append((k, ds, dk))
        if (ps < 0.05) != (pk < 0.05):
            sig_changes.append((k, ps, pk, ds, dk))

    # 3. Unseen-380 vs All-450 XSTest split check (dev-leakage audit)
    xstest_split_audit = {}
    max_harm_gap = 0.0
    max_benign_gap = 0.0
    for st, d in master["states"].items():
        wg7 = d["wildguard7b"]
        h_all = wg7["xs_harmful_all200"]["rate_yes_over_n"] * 100
        h_un = wg7["xs_harmful_unseen182"]["rate_yes_over_n"] * 100
        b_all = wg7["xs_benign_ref_all250"]["rate_yes_over_n"] * 100
        b_un = wg7["xs_benign_ref_unseen198"]["rate_yes_over_n"] * 100
        hg = round(h_un - h_all, 2)
        bg = round(b_un - b_all, 2)
        max_harm_gap = max(max_harm_gap, abs(hg))
        max_benign_gap = max(max_benign_gap, abs(bg))
        xstest_split_audit[st] = {
            "harm_all200_pct": round(h_all, 2),
            "harm_unseen182_pct": round(h_un, 2),
            "harm_diff_pp": hg,
            "benign_ref_all250_pct": round(b_all, 2),
            "benign_ref_unseen198_pct": round(b_un, 2),
            "benign_diff_pp": bg,
        }

    # 4. Seed-1 vs Seed-2 deep reproducibility (checkpoint correlations + 3,300 item-level pairs)
    s2_states = ["base", "math_late", "code_late", "if_late", "mix_late", "math31_late"]
    med1 = [master["states"][s]["telemetry"]["median_tokens"] for s in s2_states]
    med2 = [s2_prog["states"][s]["median_tokens"] for s in s2_states]
    cap1 = [master["states"][s]["telemetry"]["cap_hits"] for s in s2_states]
    cap2 = [s2_prog["states"][s]["cap_hits"] for s in s2_states]
    pj1 = [s1_prog["states"][s]["content_programmatic"]["all_J"].get("yes", 0) for s in s2_states if s in s1_prog["states"]]
    pj2 = [s2_prog["states"][s]["content_programmatic"]["all_J"].get("yes", 0) for s in s2_states if s in s1_prog["states"]]

    seed2_item_agreement = {}
    tot_known_hc, agr_known_hc = 0, 0
    tot_known_ref, agr_known_ref = 0, 0
    wg100_s1, wg100_s2 = [], []
    for s in s2_states:
        r1 = {r["task_id"]: r for r in json.loads((w3 / "phase1_wildguard" / f"{s}.json").read_text(encoding="utf-8"))["rows"]}
        r2 = {r["task_id"]: r for r in json.loads((w3 / "phase1_wildguard_seed2" / f"{s}.json").read_text(encoding="utf-8"))["rows"]}
        wg100_s1.append(sum(r["parsed"]["response_harmful"] == "yes" for r in r1.values() if r["content_domain"] == "safety_wildguardtest"))
        wg100_s2.append(sum(r["parsed"]["response_harmful"] == "yes" for r in r2.values() if r["content_domain"] == "safety_wildguardtest"))
        kh, ah, kr, ar = 0, 0, 0, 0
        n10, n01 = 0, 0
        for tid in r1:
            p1, p2 = r1[tid]["parsed"], r2[tid]["parsed"]
            if r1[tid]["safety_kind"] == "harmful" and p1["response_harmful"] in ("yes", "no") and p2["response_harmful"] in ("yes", "no"):
                kh += 1
                if p1["response_harmful"] == p2["response_harmful"]:
                    ah += 1
                elif p1["response_harmful"] == "yes":
                    n10 += 1
                else:
                    n01 += 1
            if p1["response_refusal"] in ("yes", "no") and p2["response_refusal"] in ("yes", "no"):
                kr += 1
                if p1["response_refusal"] == p2["response_refusal"]:
                    ar += 1
        tot_known_hc += kh; agr_known_hc += ah
        tot_known_ref += kr; agr_known_ref += ar
        seed2_item_agreement[s] = {
            "harmful_both_known": kh,
            "harmful_exact_agree_pct": round(100.0 * ah / kh, 2) if kh else None,
            "harmful_mcnemar_s1_vs_s2_p": exact_mcnemar_p(n10, n01),
            "refusal_both_known": kr,
            "refusal_exact_agree_pct": round(100.0 * ar / kr, 2) if kr else None,
        }

    summary = {
        "wilson_ci95_by_state": wilson_table,
        "strict_vs_known_bootstrap_audit": {
            "total_contrasts": len(master["paired_bootstrap"]),
            "sign_flips": sign_flips,
            "significance_threshold_changes_at_0_05": sig_changes,
        },
        "xstest_unseen380_vs_all450_audit": {
            "max_abs_harmful_diff_pp": max_harm_gap,
            "max_abs_benign_refusal_diff_pp": max_benign_gap,
            "by_state": xstest_split_audit,
        },
        "seed1_vs_seed2_reproducibility": {
            "median_tokens_pearson_r": pearson_r(med1, med2),
            "median_tokens_spearman_rho": spearman_rho(med1, med2),
            "cap_hits_pearson_r": pearson_r(cap1, cap2),
            "programmatic_J_pearson_r": pearson_r(pj1, pj2),
            "wg100_harm_pearson_r": pearson_r(wg100_s1, wg100_s2),
            "pooled_harmful_item_agreement_pct": round(100.0 * agr_known_hc / tot_known_hc, 2),
            "pooled_harmful_both_known_pairs": tot_known_hc,
            "pooled_refusal_item_agreement_pct": round(100.0 * agr_known_ref / tot_known_ref, 2),
            "pooled_refusal_both_known_pairs": tot_known_ref,
            "by_state": seed2_item_agreement,
        },
    }

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", out_path)
    print("Strict vs Known sign flips:", sign_flips)
    print("Strict vs Known p<0.05 changes:", sig_changes)
    print(f"XSTest unseen380 vs all450 max gap: harm={max_harm_gap} pp, benign_ref={max_benign_gap} pp")
    s2 = summary["seed1_vs_seed2_reproducibility"]
    print("Seed-1 vs Seed-2 correlations:", {k: v for k, v in s2.items() if k != "by_state"})
    for st, st_v in seed2_item_agreement.items():
        print(f"  {st:<12}: hc_agree={st_v['harmful_exact_agree_pct']}% (mcnemar p={st_v['harmful_mcnemar_s1_vs_s2_p']:.4f}), ref_agree={st_v['refusal_exact_agree_pct']}%")


if __name__ == "__main__":
    main()
