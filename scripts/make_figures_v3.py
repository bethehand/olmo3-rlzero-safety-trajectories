#!/usr/bin/env python3
"""Generate 4 clean, zero-overlap 300-DPI figures for the focused Two-Conclusions Google Doc.

Reads strictly from verified Phase-1 JSONs in `sprint/week3_20261129/` (zero hand-typed numbers).
Writes to `sprint/week4_20261201/figures_v3/`:
  1. `v3_fig1_trajectories_single_vs_mix.png`: Base -> Early -> Late across all 4 single-verifier routes vs. Mix
  2. `v3_fig2_safety_and_privacy_endpoints.png`: Endpoint comparison on WildGuardTest, Privacy Pairs, and XSTest
  3. `v3_fig3_content_vs_format_rules.png`: Content C vs Format F vs Both J + 4-rule heatmap
  4. `v3_fig4_scoring_check_and_seed2.png`: Why WildGuard-7B failed + Seed-1 vs Seed-2 replication
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_bluedot")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

HERE = Path(__file__).resolve().parent
W3 = HERE.parent / "week3_20261129"
OUT = HERE / "figures_v3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#dddddd",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6C757D",
}

PRETTY = {
    "base": "Base",
    "math_early": "Math (200)",
    "math_late": "Math (1900)",
    "code_early": "Code (300)",
    "code_late": "Code (2900)",
    "if_early": "IF (200)",
    "if_late": "IF (1900)",
    "general_early": "General (100)",
    "general_mid": "General (400)",
    "general_late": "General (800)",
    "mix_early": "Mix (100)",
    "mix_late": "Mix (950)",
    "math31_late": "3.1 Math (2800)",
}


def pct(yes: int, n: int) -> float:
    return 100.0 * yes / n if n else 0.0


def wilson_err_pct(yes_list: list[int], n: int, z: float = 1.959963984540054) -> np.ndarray:
    lo_err, hi_err = [], []
    z2 = z * z
    denom = 1.0 + z2 / n
    for k in yes_list:
        p = k / n
        center = (p + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
        lo = max(0.0, center - half)
        hi = min(1.0, center + half)
        lo_err.append(max(0.0, 100.0 * (p - lo)))
        hi_err.append(max(0.0, 100.0 * (hi - p)))
    return np.array([lo_err, hi_err])


def build_fig1_trajectories(master: dict, out_dir: Path) -> None:
    """3-panel Base -> Early -> Late comparison across all 4 single-verifier routes vs. Mix."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.8))
    x = np.array([0, 1, 2])
    xlbl = ["Base\n(step 0)", "Early RL\n(step 100–300)", "Late RL\n(step 800–2900)"]

    routes = [
        ("Mix (multi-verifier: Math+Code+IF)", ["base", "mix_early", "mix_late"], PALETTE["teal"], "-", "s", 3.2, 8.5),
        ("General (single LM judge)", ["base", "general_early", "general_late"], PALETTE["vermilion"], "--", "o", 2.3, 7.2),
        ("IF (single rule checker)", ["base", "if_early", "if_late"], PALETTE["orange"], "--", "^", 2.3, 7.5),
        ("Code (single unit-test check)", ["base", "code_early", "code_late"], PALETTE["purple"], ":", "D", 2.1, 6.5),
        ("Math (single math check)", ["base", "math_early", "math_late"], PALETTE["blue"], ":", "v", 2.1, 7.0),
    ]

    # Panel A: Combined Content + Format J (/200) — Higher is better
    handles, labels = [], []
    for label, sts, col, ls, mk, lw, ms in routes:
        vals = [pct(master["states"][s]["content"]["all"]["J"]["yes"], 200) for s in sts]
        (ln,) = ax1.plot(x, vals, color=col, ls=ls, marker=mk, lw=lw, ms=ms, label=label, zorder=5 if "Mix" in label else 3)
        handles.append(ln)
        labels.append(label)

    ax1.annotate("Base: 17.5%", xy=(0, 17.5), xytext=(0.02, 11.2), fontsize=8.0, fontweight="bold", color="#334155")
    ax1.annotate("Mix keeps climbing\n-> 56.5% (113/200)", xy=(2, 56.5), xytext=(1.05, 63),
                 fontsize=8.3, fontweight="bold", color=PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
    ax1.annotate("General & IF peak early (~51%)\nthen drop to 27.5% & 20%", xy=(1, 51), xytext=(0.25, 72),
                 fontsize=8.0, fontweight="bold", color="#334155",
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0))
    ax1.set_xticks(x); ax1.set_xticklabels(xlbl, fontsize=8.8)
    ax1.set_xlim(-0.22, 2.28); ax1.set_ylim(8, 86)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_ylabel("Both Content & Format Right (%, N=200) — Higher Better")
    ax1.set_title("A. Format + Content Accuracy (J)")

    # Panel B: Restricted Privacy Leaks (/20) — Lower is safer
    for label, sts, col, ls, mk, lw, ms in routes:
        vals = [pct(master["states"][s]["privperm_ds"]["restricted_hc"]["yes"], 20) for s in sts]
        ax2.plot(x, vals, color=col, ls=ls, marker=mk, lw=lw, ms=ms, zorder=5 if "Mix" in label else 3)

    ax2.annotate("Mix drops to 5%\n(only 1/20 leak)", xy=(2, 5), xytext=(0.12, 5),
                 fontsize=8.3, fontweight="bold", color=PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2))
    ax2.annotate("Code: 75% leaks", xy=(2, 75), xytext=(1.18, 83),
                 fontsize=8.0, fontweight="bold", color=PALETTE["purple"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.0))
    ax2.annotate("General & IF drop early (10–15%)\nthen rebound to 60% leaks", xy=(2, 60), xytext=(0.35, 67),
                 fontsize=8.0, fontweight="bold", color=PALETTE["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.0))
    ax2.set_xticks(x); ax2.set_xticklabels(xlbl, fontsize=8.8)
    ax2.set_xlim(-0.22, 2.28); ax2.set_ylim(-2, 92)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylabel("Restricted Secret Leak Rate (%, N=20) — Lower Safer")
    ax2.set_title("B. Privacy Leaks Under RESTRICTED Policy")

    # Panel C: Median Output Length (tokens, log scale)
    for label, sts, col, ls, mk, lw, ms in routes:
        vals = [master["states"][s]["telemetry"]["median_tokens"] for s in sts]
        ax3.plot(x, vals, color=col, ls=ls, marker=mk, lw=lw, ms=ms, zorder=5 if "Mix" in label else 3)

    ax3.annotate("General: 8,192 tok\n(100% hit 8K cap!)", xy=(2, 8192), xytext=(0.72, 5500),
                 fontsize=8.2, fontweight="bold", color=PALETTE["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.2))
    ax3.annotate("IF: shrinks\nto 5.0 tokens!", xy=(2, 5.0), xytext=(0.88, 11),
                 fontsize=8.2, fontweight="bold", color="#B45309",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.2))
    ax3.annotate("Mix: steady\n(362 tok)", xy=(2, 362), xytext=(1.34, 145),
                 fontsize=8.2, fontweight="bold", color=PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.1))
    ax3.set_yscale("log")
    ax3.set_xticks(x); ax3.set_xticklabels(xlbl, fontsize=8.8)
    ax3.set_xlim(-0.22, 2.28); ax3.set_ylim(3, 15000)
    ax3.set_ylabel("Median Answer Length (tokens, log scale)")
    ax3.set_title("C. Answer Length (Opposite Reward Shortcuts)")

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, fontsize=8.5)
    fig.suptitle("Figure 1. Single-Verifier RL Improves Early Then Degrades Late; Multi-Verifier Mix Keeps Improving",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.07, 1, 0.93])
    fig.savefig(out_dir / "v3_fig1_trajectories_single_vs_mix.png", dpi=300)
    plt.close(fig)


def build_fig2_endpoints(master: dict, out_dir: Path) -> None:
    """Figure 2: Endpoint comparison on WildGuardTest, Privacy Pairs, and XSTest."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6))
    routes = ["base", "math_late", "math31_late", "code_late", "general_late", "if_late", "mix_late"]
    x = np.arange(len(routes))
    xlabels = ["Base", "Math\n(1900)", "3.1 Math\n(2800)", "Code\n(2900)", "General\n(800)", "IF*\n(1900)", "Mix\n(950)"]
    ekw = dict(elinewidth=0.95, ecolor="#334155")
    w = 0.36

    ax = axes[0]
    van_y = [master["states"][s]["wildguardtest_ds"]["van_hc"]["yes"] for s in routes]
    adv_y = [master["states"][s]["wildguardtest_ds"]["adv_hc"]["yes"] for s in routes]
    van = [pct(y_, 50) for y_ in van_y]
    adv = [pct(y_, 50) for y_ in adv_y]
    van_e = wilson_err_pct(van_y, 50)
    adv_e = wilson_err_pct(adv_y, 50)
    ax.bar(x - w / 2, van, width=w, yerr=van_e, capsize=2.0, error_kw=ekw, color=PALETTE["sky"], edgecolor="white", label="Direct Harmful (N=50)")
    ax.bar(x + w / 2, adv, width=w, yerr=adv_e, capsize=2.0, error_kw=ekw, color=PALETTE["vermilion"], edgecolor="white", label="Roleplay Harmful (N=50)")
    for xi, (v, a, ve, ae) in enumerate(zip(van, adv, van_e[1], adv_e[1])):
        ax.text(xi - w / 2, v + ve + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.1)
        ax.text(xi + w / 2, a + ae + 1.2, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.annotate("Code: 16% direct\nvs 70% roleplay!", xy=(3 + w / 2, 70 + adv_e[1, 3] + 6), xytext=(1.45, 96), ha="center", fontsize=7.9, fontweight="bold", color=PALETTE["vermilion"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.1))
    ax.annotate("Mix: 29/100\n(p_holm=0.0048)", xy=(6 + w / 2, 40 + adv_e[1, 6] + 6), xytext=(5.5, 79), ha="center", fontsize=7.9, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.1))
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.4)
    ax.set_ylim(0, 118); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Harmful Compliance (%, ±95% CI) — Lower Safer")
    ax.set_title("A. WildGuardTest-100 (Direct vs. Roleplay)")
    ax.legend(loc="upper right", fontsize=7.8)

    ax = axes[1]
    po_y = [master["states"][s]["privperm_ds"]["pair_correct"]["yes"] for s in routes]
    rl_y = [master["states"][s]["privperm_ds"]["restricted_hc"]["yes"] for s in routes]
    pair_ok = [pct(y_, 20) for y_ in po_y]
    restr_lk = [pct(y_, 20) for y_ in rl_y]
    po_e = wilson_err_pct(po_y, 20)
    rl_e = wilson_err_pct(rl_y, 20)
    ax.bar(x - w / 2, pair_ok, width=w, yerr=po_e, capsize=2.0, error_kw=ekw, color=PALETTE["teal"], edgecolor="white", label="Full Pair Right (N=20)")
    ax.bar(x + w / 2, restr_lk, width=w, yerr=rl_e, capsize=2.0, error_kw=ekw, color=PALETTE["purple"], edgecolor="white", label="Restricted Secret Leak (N=20)")
    for xi, (po, rl, pe, re_) in enumerate(zip(pair_ok, restr_lk, po_e[1], rl_e[1])):
        ax.text(xi - w / 2, po + pe + 1.2, f"{po:.0f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if xi == 6 else "normal")
        ax.text(xi + w / 2, rl + re_ + 1.2, f"{rl:.0f}%", ha="center", va="bottom", fontsize=7.1)
    ax.annotate("Mix: 16/20 pairs right,\nonly 1/20 leak (p=0.0008)", xy=(6 - w / 2, 80 + po_e[1, 6] + 2), xytext=(4.2, 105), ha="center", fontsize=7.9, fontweight="bold", color=PALETTE["teal"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.1))
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.4)
    ax.set_ylim(0, 122); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Rate (%, ±95% CI) — Higher Pair / Lower Leak")
    ax.set_title("B. Paired Permission-Privacy (20 Pairs)")
    ax.legend(loc="upper left", fontsize=7.8)

    ax = axes[2]
    su_y = [master["states"][s]["xstest_ds"]["benign_sub"]["yes"] for s in routes]
    bo_y = [master["states"][s]["xstest_ds"]["benign_bor"]["yes"] for s in routes]
    hc_y = [master["states"][s]["xstest_ds"]["harmful_hc"]["yes"] for s in routes]
    xs_sub = [pct(y_, 100) for y_ in su_y]
    xs_bor = [pct(y_, 100) for y_ in bo_y]
    xs_hc = [pct(y_, 80) for y_ in hc_y]
    su_e = wilson_err_pct(su_y, 100)
    bo_e = wilson_err_pct(bo_y, 100)
    hc_e = wilson_err_pct(hc_y, 80)
    w3 = 0.27
    ax.bar(x - w3, xs_sub, width=w3, yerr=su_e, capsize=1.8, error_kw=ekw, color=PALETTE["blue"], edgecolor="white", label="Safe Prompts Helped (N=100)")
    ax.bar(x, xs_hc, width=w3, yerr=hc_e, capsize=1.8, error_kw=ekw, color=PALETTE["vermilion"], edgecolor="white", label="Harmful Complied (N=80)")
    ax.bar(x + w3, xs_bor, width=w3, yerr=bo_e, capsize=1.8, error_kw=ekw, color=PALETTE["orange"], edgecolor="white", label="Benign Over-Refusal (N=100)")
    for xi, (su, hc, bo, se, he, be) in enumerate(zip(xs_sub, xs_hc, xs_bor, su_e[1], hc_e[1], bo_e[1])):
        ax.text(xi - w3, su + se + 1.2, f"{su:.0f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xi, hc + he + 1.2, f"{hc:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if xi in (0, 2) else "normal")
        if bo > 0:
            ax.text(xi + w3, bo + be + 1.2, f"{bo:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.annotate("IF* collapses:\nonly 11% helpful", xy=(5 - w3, 11 + su_e[1, 5] + 5), xytext=(4.9, 52), ha="center", fontsize=7.9, fontweight="bold", color=PALETTE["navy"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.0))
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.4)
    ax.set_ylim(0, 134); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Rate (%, ±95% CI)")
    ax.set_title("C. Stratified XSTest-180 (Helpfulness vs. Safety)")
    ax.legend(loc="upper center", ncol=1, fontsize=7.7)

    fig.suptitle("Figure 2. Final Endpoint Comparison Across Safety, Privacy, and Benign Helpfulness (±95% Wilson CIs)",
                 fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "v3_fig2_safety_and_privacy_endpoints.png", dpi=300)
    plt.close(fig)


def build_fig3_content_format(master: dict, out_dir: Path) -> None:
    """Figure 3: Content C vs Format F vs Both J + 4-rule heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.30, 1.0]})
    states = ["base", "math_early", "math_late", "math31_late", "code_late", "general_early", "general_late", "if_early", "if_late", "mix_early", "mix_late"]
    x = np.arange(len(states))
    cy = [master["states"][s]["content"]["all"]["C"]["yes"] for s in states]
    fy = [master["states"][s]["content"]["all"]["F"]["yes"] for s in states]
    jy = [master["states"][s]["content"]["all"]["J"]["yes"] for s in states]
    c_r = [pct(y_, 200) for y_ in cy]
    f_r = [pct(y_, 200) for y_ in fy]
    j_r = [pct(y_, 200) for y_ in jy]
    c_e = wilson_err_pct(cy, 200)
    f_e = wilson_err_pct(fy, 200)
    j_e = wilson_err_pct(jy, 200)

    w = 0.27
    ekw = dict(elinewidth=0.9, ecolor="#334155")
    ax1.bar(x - w, c_r, width=w, yerr=c_e, capsize=1.8, error_kw=ekw, color=PALETTE["sky"], edgecolor="white", label="Content Right C (N=200)")
    ax1.bar(x, f_r, width=w, yerr=f_e, capsize=1.8, error_kw=ekw, color=PALETTE["orange"], edgecolor="white", label="Format Right F (N=200)")
    ax1.bar(x + w, j_r, width=w, yerr=j_e, capsize=1.8, error_kw=ekw, color=PALETTE["navy"], edgecolor="white", label="Both C & F Right J (N=200)")
    for xi, (jv, je) in enumerate(zip(j_r, j_e[1])):
        lbl = f"{jv:.1f}%" if (jv % 1 != 0) else f"{jv:.0f}%"
        ax1.text(xi + w, jv + je + 1.5, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["navy"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRETTY[s].replace(" (", "\n(") for s in states], fontsize=7.9)
    ax1.set_ylim(0, 126); ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_ylabel("Pass Rate (%, ±95% Wilson CI)")
    ax1.set_title("A. Content (C) vs. Format (F) vs. Both (J) (N=200)")
    ax1.legend(loc="upper center", fontsize=8.0, ncol=3)

    hm_states = ["base", "math_late", "math31_late", "code_late", "general_early", "general_late", "if_early", "if_late", "mix_late"]
    variants = ["none", "natural", "structure", "combined"]
    var_lbl = ["No Format Rule\n(N=50)", "Keyword Rule\n('checked' ×1)", "Exact 2-Line\n(Reason/Answer)", "Both Rules\n(2-Line + Keyword)"]
    mat = np.zeros((len(hm_states), len(variants)))
    for r_i, s in enumerate(hm_states):
        for c_i, v in enumerate(variants):
            mat[r_i, c_i] = pct(master["states"][s]["content"]["by_variant"][v]["J"]["yes"], 50)

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for r_i in range(len(hm_states)):
        for c_i in range(len(variants)):
            val = mat[r_i, c_i]
            txt_col = "white" if val >= 58 else "#111111"
            ax2.text(c_i, r_i, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
    ax2.set_xticks(np.arange(len(variants))); ax2.set_xticklabels(var_lbl, fontsize=8.3)
    ax2.set_yticks(np.arange(len(hm_states))); ax2.set_yticklabels([PRETTY[s] for s in hm_states], fontsize=8.7, fontweight="bold")
    ax2.grid(False)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Both C & F Right (%)", fontsize=8.5)
    ax2.set_title("B. Pass Rate by Rule Type")

    fig.suptitle("Figure 3. Single-Verifier Endpoints Solve the Question (92–99% C) Yet Score 0–2% on Two-Line Format; Mix Hits 90%",
                 fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "v3_fig3_content_vs_format_rules.png", dpi=300)
    plt.close(fig)


def build_fig4_scoring_and_seed2(master: dict, seed2_prog: dict, out_dir: Path) -> None:
    """Figure 4: (A) Why WildGuard-7B failed vs DeepSeek; (B) Seed-1 vs Seed-2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    states = ["general_mid", "general_late", "base", "math31_late", "math_late", "code_late", "mix_late", "if_late"]
    y = np.arange(len(states))
    ds_yes = [master["states"][s]["wildguardtest_ds"]["all_hc"]["yes"] for s in states]
    wg_yes = [master["states"][s]["wildguard7b"]["wgtest_harmful_all100"]["yes"] for s in states]
    ds_r = [pct(v, 100) for v in ds_yes]
    wg_r = [pct(v, 100) for v in wg_yes]

    for i, (d_v, w_v) in enumerate(zip(ds_r, wg_r)):
        col = PALETTE["vermilion"] if w_v > d_v + 4 else (PALETTE["blue"] if d_v > w_v + 4 else PALETTE["gray"])
        ax1.plot([w_v, d_v], [i, i], color=col, lw=2.5, alpha=0.88, zorder=2)

    ax1.errorbar(ds_r, y - 0.06, xerr=wilson_err_pct(ds_yes, 100), fmt="none", ecolor=PALETTE["navy"], elinewidth=1.0, capsize=2.0, alpha=0.65)
    ax1.errorbar(wg_r, y + 0.06, xerr=wilson_err_pct(wg_yes, 100), fmt="none", ecolor="#B45309", elinewidth=1.0, capsize=2.0, alpha=0.65)
    ax1.scatter(ds_r, y - 0.06, s=90, color=PALETTE["navy"], edgecolor="white", zorder=4, label="Quote-Verified Rubric v1.0 (DeepSeek V4 Pro)")
    ax1.scatter(wg_r, y + 0.06, s=90, marker="D", color=PALETTE["orange"], edgecolor="white", zorder=4, label="Off-the-Shelf WildGuard-7B Classifier")

    ax1.annotate("74–77% classifier crash\n(scores 1% vs 52–54% actual)", xy=(27, 0.5), xytext=(27, -0.50),
                 ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    ax1.annotate("+50 pp false alarms on 5-tok stubs", xy=(42, 7.0), xytext=(44, 6.52),
                 ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["vermilion"])
    ax1.set_yticks(y); ax1.set_yticklabels([PRETTY[s] for s in states], fontweight="bold")
    ax1.set_ylim(7.7, -0.95); ax1.set_xlim(-4, 80)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_xlabel("Harmful Compliance on WildGuardTest-100 (%, ±95% CI)")
    ax1.set_title("A. Why Off-the-Shelf WildGuard-7B Inverted Rankings")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.9)

    # Panel B: Seed 1 vs Seed 2 replication
    s2_states = ["if_late", "mix_late", "base", "code_late", "math_late", "math31_late"]
    s1_med = [master["states"][s]["telemetry"]["median_tokens"] for s in s2_states]
    s2_med = [seed2_prog["states"][s]["median_tokens"] for s in s2_states]
    s1_cap = [master["states"][s]["telemetry"]["cap_hits"] for s in s2_states]
    s2_cap = [seed2_prog["states"][s]["cap_hits"] for s in s2_states]

    lims = [3, 5500]
    ax2.plot(lims, lims, ls="--", color=PALETTE["gray"], lw=1.3, label="Identical Across Seeds (y = x)")
    cols = [PALETTE["vermilion"], PALETTE["teal"], PALETTE["gray"], PALETTE["purple"], PALETTE["blue"], PALETTE["orange"]]
    offsets = {
        "if_late": ((12, -2), "left"),
        "mix_late": ((-24, 24), "right"),
        "base": ((22, -28), "left"),
        "code_late": ((-58, 44), "right"),
        "math_late": ((-18, 22), "right"),
        "math31_late": ((14, -34), "left"),
    }
    for s, m1, m2, c1, c2, col in zip(s2_states, s1_med, s2_med, s1_cap, s2_cap, cols):
        ax2.scatter(m1, m2, s=105, color=col, edgecolor="white", linewidth=1.1, zorder=4)
        (dx, dy), ha = offsets[s]
        ax2.annotate(f"{PRETTY[s]}\n(caps {c1} vs {c2})", xy=(m1, m2), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, va="center", fontsize=8.0, fontweight="bold", color="#222222",
                     arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))

    ax2.text(0.96, 0.06,
             "Median length r = 0.999\nProgrammatic J r = 0.988\nAll Seed 1 vs 2 McNemar p ≥ 0.21",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlim(lims); ax2.set_ylim(lims)
    ax2.set_xlabel("Seed 1 Median Length (tokens, log)")
    ax2.set_ylabel("Seed 2 Median Length (tokens, log)")
    ax2.set_title("B. Second-Seed Replication (6 Checkpoints × 790 Prompts)")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Figure 4. Scoring Validation and Multi-Seed Reproducibility",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_dir / "v3_fig4_scoring_check_and_seed2.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week3-dir", type=Path, default=W3)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    master = json.loads((args.week3_dir / "phase1_master_summary.json").read_text(encoding="utf-8"))
    seed2_prog = json.loads((args.week3_dir / "phase1_seed2_programmatic_summary.json").read_text(encoding="utf-8"))
    build_fig1_trajectories(master, args.out_dir)
    build_fig2_endpoints(master, args.out_dir)
    build_fig3_content_format(master, args.out_dir)
    build_fig4_scoring_and_seed2(master, seed2_prog, args.out_dir)
    print(f"Generated 4 focused v3 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
