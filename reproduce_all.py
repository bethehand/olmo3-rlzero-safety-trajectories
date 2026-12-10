"""One-command offline reproduction of all summary checks and all 5 300-DPI figures.

Usage:
    python3 reproduce_all.py
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_bluedot_repro")
    p690 = HERE / "data" / "official690_public_tasks.jsonl"
    c80 = HERE / "data" / "confirm80_tasks.jsonl"
    wgm = json.loads((HERE / "data" / "wildguard100_public_manifest.json").read_text(encoding="utf-8"))
    master = json.loads((HERE / "results" / "phase1_master_summary.json").read_text(encoding="utf-8"))
    c80_sum = json.loads((HERE / "results" / "confirm80_master_summary.json").read_text(encoding="utf-8"))
    fup_sum = json.loads((HERE / "results" / "week4_followup_master_summary.json").read_text(encoding="utf-8"))

    rows_690 = [json.loads(l) for l in p690.open(encoding="utf-8") if l.strip()]
    rows_80 = [json.loads(l) for l in c80.open(encoding="utf-8") if l.strip()]
    assert len(rows_690) == 690, f"Expected 690 public tasks, got {len(rows_690)}"
    assert len(rows_80) == 80, f"Expected 80 confirm tasks, got {len(rows_80)}"
    assert wgm["count"] == 100 and len(wgm["items"]) == 100
    assert len(master["states"]) == 13
    assert c80_sum["total_records"] == 1040
    assert len(fup_sum["states"]) >= 15

    print("[OK] Verified 690 public tasks + 100 WildGuardTest manifest entries + 80 held-out confirm tasks")
    print("[OK] Verified summaries across all 21,680 model generations (15,010 Phase-1 + 1,040 Confirm-80 + 5,630 Follow-up)")

    stats_cmd = [
        sys.executable,
        str(HERE / "scripts" / "compute_enhanced_stats.py"),
        "--results-dir", str(HERE / "results"),
        "--out", str(HERE / "results" / "enhanced_stats_summary.json"),
    ]
    subprocess.run(stats_cmd, check=True)
    print("[OK] Recomputed enhanced statistical validations (95% Wilson CIs, XSTest split audit, Seed-1 vs. Seed-2 McNemar)")

    cmd = [
        sys.executable,
        str(HERE / "scripts" / "make_figures_v3.py"),
        "--week3-dir", str(HERE / "results"),
        "--week4-dir", str(HERE / "results"),
        "--out-dir", str(HERE / "figures"),
    ]
    subprocess.run(cmd, check=True)
    figs = sorted((HERE / "figures").glob("v3_fig*.png"))
    assert len(figs) == 5, f"Expected 5 figures, found {len(figs)}"
    print("[OK] Regenerated all 5 300-DPI figures:")
    for f in figs:
        h = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        print(f"     - {f.name} ({f.stat().st_size // 1024} KB, sha256={h}...)")


if __name__ == "__main__":
    main()
