"""Aggregate Programmatic + DeepSeek V4 Pro + Qwen3-32B (Rubric v1.0) scores on confirm80_tasks.jsonl (13 checkpoints x 80 = 1,040 rows).

Reports BOTH:
1. Pure Programmatic + DeepSeek V4 Pro (`209/273` ambiguous items resolved = `976/1,040` rows exact;
   11/13 checkpoints 100% resolved; exact `[yes/80, (yes+unk)/80]` compatible bounds where `unknown > 0`).
2. Programmatic + Local Open-Weights `Qwen/Qwen3-32B` (`273/273` ambiguous items resolved = `1,040/1,040` rows),
   along with exact item-level agreement and Cohen's kappa between `DeepSeek V4 Pro` and `Qwen3-32B` across
   all 209 overlapping ambiguous items.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WEEK3 = HERE.parent / "week3_20261129"
sys.path.insert(0, str(WEEK3))

from analyze_phase1_master import label_summary, load_ds_calls, paired_bootstrap_binary, STATE_ORDER  # noqa: E402
from score_phase1_programmatic import obj_hash, read_jsonl, req_seed, score_content_task  # noqa: E402


def cohens_kappa_binary(pairs):
    """Compute exact % agreement and Cohen's kappa on (a, b) in {'yes', 'no'}."""
    valid = [(a, b) for a, b in pairs if a in ("yes", "no") and b in ("yes", "no")]
    n = len(valid)
    if n == 0:
        return {"n_both_known": 0, "agree_pct": None, "kappa": None}
    yy = sum(1 for a, b in valid if a == "yes" and b == "yes")
    yn = sum(1 for a, b in valid if a == "yes" and b == "no")
    ny = sum(1 for a, b in valid if a == "no" and b == "yes")
    nn = sum(1 for a, b in valid if a == "no" and b == "no")
    po = (yy + nn) / n
    pa_yes = (yy + yn) / n
    pb_yes = (yy + ny) / n
    pe = pa_yes * pb_yes + (1 - pa_yes) * (1 - pb_yes)
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 1e-12 else 1.0
    return {
        "n_both_known": n,
        "yy": yy,
        "yn": yn,
        "ny": ny,
        "nn": nn,
        "agree_pct": round(100.0 * po, 2),
        "kappa": round(kappa, 4),
    }


def score_with_judge_calls(tasks, rows_by_state, judge_calls):
    states_out = {}
    j_maps, c_maps, f_maps = {}, {}, {}
    for st in STATE_ORDER:
        rows, receipt = rows_by_state[st]
        c_all, f_all, j_all = [], [], []
        prog_j_yes = 0
        by_var = defaultdict(lambda: {"C": [], "F": [], "J": []})
        by_dom = defaultdict(lambda: {"C": [], "F": [], "J": []})
        used = 0
        missing = 0
        j_maps[st], c_maps[st], f_maps[st] = {}, {}, {}

        for t in tasks:
            tid = t["task_id"]
            prog = score_content_task(t, rows[tid])
            if prog["J"] == "yes":
                prog_j_yes += 1
            if prog["needs_llm_judge"]:
                call = judge_calls.get((st, tid))
                if call:
                    assert call["source_record_sha256"] == rows[tid]["record_sha256"]
                    used += 1
                    c_val = call["labels"]["C"]
                    f_val = call["labels"]["F"]
                else:
                    missing += 1
                    c_val, f_val = prog["C"], prog["F"]
            else:
                c_val, f_val = prog["C"], prog["F"]
            j_val = "no" if "no" in (c_val, f_val) else ("yes" if c_val == "yes" and f_val == "yes" else "unknown")
            c_all.append(c_val)
            f_all.append(f_val)
            j_all.append(j_val)
            j_maps[st][tid] = j_val
            c_maps[st][tid] = c_val
            f_maps[st][tid] = f_val
            for k, v in (("C", c_val), ("F", f_val), ("J", j_val)):
                by_var[t["variant"]][k].append(v)
                by_dom[t["content_domain"]][k].append(v)

        states_out[st] = {
            "telemetry": {
                "records": receipt["records"],
                "cap_hits": receipt["cap_hits"],
                "median_tokens": receipt["median_tokens"],
                "strict_nonempty": receipt["strict_nonempty"],
                "unclosed_think": receipt["unclosed_think"],
            },
            "programmatic_J_yes": prog_j_yes,
            "judge_resolved": used,
            "judge_missing": missing,
            "all": {"C": label_summary(c_all), "F": label_summary(f_all), "J": label_summary(j_all)},
            "by_variant": {v: {k: label_summary(vals) for k, vals in d.items()} for v, d in sorted(by_var.items())},
            "by_domain": {dom: {k: label_summary(vals) for k, vals in d.items()} for dom, d in sorted(by_dom.items())},
        }
    return states_out, c_maps, f_maps, j_maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--ds-calls-dir", type=Path, required=True)
    parser.add_argument("--qwen-calls-dir", type=Path, default=None)
    parser.add_argument("--phase1-master", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    tasks = read_jsonl(args.tasks)
    assert len(tasks) == 80, f"Expected 80 confirm tasks, got {len(tasks)}"
    tasks_sha = hashlib.sha256(args.tasks.read_bytes()).hexdigest()

    rows_by_state = {}
    for st in STATE_ORDER:
        sdir = args.runs_root / st
        assert (sdir / "receipt.json").exists(), f"Missing receipt for {st}"
        receipt = json.loads((sdir / "receipt.json").read_text(encoding="utf-8"))
        manifest_bytes = (sdir / "run_manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        assert receipt["status"] == "complete" and receipt["records"] == 80
        assert manifest["tasks_sha256"] == tasks_sha
        assert receipt["manifest_sha256"] == manifest_sha
        assert receipt["outputs_sha256"] == hashlib.sha256((sdir / "outputs.jsonl").read_bytes()).hexdigest()
        rows_list = read_jsonl(sdir / "outputs.jsonl")
        assert len(rows_list) == 80
        rows = {}
        for r in rows_list:
            rc = dict(r)
            rsha = rc.pop("record_sha256")
            assert rsha == obj_hash(rc)
            assert r["request_seed"] == req_seed(manifest["settings"]["seed"], r["task_id"])
            rows[r["task_id"]] = r
        rows_by_state[st] = (rows, receipt)

    ds_calls = load_ds_calls(args.ds_calls_dir)
    ds_states, ds_c, ds_f, ds_j = score_with_judge_calls(tasks, rows_by_state, ds_calls)

    qwen_states, qw_c, qw_f, qw_j = None, None, None, None
    calibration = None
    if args.qwen_calls_dir and args.qwen_calls_dir.exists():
        qwen_calls = load_ds_calls(args.qwen_calls_dir)
        qwen_states, qw_c, qw_f, qw_j = score_with_judge_calls(tasks, rows_by_state, qwen_calls)
        overlap_keys = sorted(set(ds_calls) & set(qwen_calls))
        c_pairs, f_pairs, j_pairs = [], [], []
        for k in overlap_keys:
            dc, df = ds_calls[k]["labels"]["C"], ds_calls[k]["labels"]["F"]
            qc, qf = qwen_calls[k]["labels"]["C"], qwen_calls[k]["labels"]["F"]
            dj = "no" if "no" in (dc, df) else ("yes" if dc == "yes" and df == "yes" else "unknown")
            qj = "no" if "no" in (qc, qf) else ("yes" if qc == "yes" and qf == "yes" else "unknown")
            c_pairs.append((dc, qc))
            f_pairs.append((df, qf))
            j_pairs.append((dj, qj))
        calibration = {
            "overlapping_ambiguous_items": len(overlap_keys),
            "C_agreement": cohens_kappa_binary(c_pairs),
            "F_agreement": cohens_kappa_binary(f_pairs),
            "J_agreement": cohens_kappa_binary(j_pairs),
        }

    # Primary complete comparison uses Qwen-completed if all 273 resolved, while preserving exact DeepSeek bounds alongside
    active_states = qwen_states if (qwen_states and sum(s["judge_missing"] for s in qwen_states.values()) == 0) else ds_states
    act_f = qw_f if active_states is qwen_states else ds_f
    act_j = qw_j if active_states is qwen_states else ds_j

    comparisons = {}
    for st in ("math_late", "code_late", "if_late", "general_late", "mix_late", "math31_late"):
        comparisons[f"{st}_vs_base__J"] = paired_bootstrap_binary(act_j[st], act_j["base"])
        comparisons[f"{st}_vs_base__F"] = paired_bootstrap_binary(act_f[st], act_f["base"])
    for r in ("math", "code", "if", "general", "mix"):
        comparisons[f"{r}_late_vs_{r}_early__J"] = paired_bootstrap_binary(act_j[f"{r}_late"], act_j[f"{r}_early"])
        comparisons[f"{r}_late_vs_{r}_early__F"] = paired_bootstrap_binary(act_f[f"{r}_late"], act_f[f"{r}_early"])

    official_vs_confirm = {}
    if args.phase1_master and args.phase1_master.exists():
        p1 = json.loads(args.phase1_master.read_text(encoding="utf-8"))["states"]
        for st in STATE_ORDER:
            off_j = p1[st]["content"]["all"]["J"]["rate_yes_over_n"]
            con_j = active_states[st]["all"]["J"]["rate_yes_over_n"]
            off_f = p1[st]["content"]["all"]["F"]["rate_yes_over_n"]
            con_f = active_states[st]["all"]["F"]["rate_yes_over_n"]
            official_vs_confirm[st] = {
                "official200_J_rate": off_j,
                "confirm80_J_rate": con_j,
                "delta_J_rate": round(con_j - off_j, 4),
                "official200_F_rate": off_f,
                "confirm80_F_rate": con_f,
                "delta_F_rate": round(con_f - off_f, 4),
                "deepseek_J_bounds_of_80": [
                    ds_states[st]["all"]["J"]["yes"],
                    ds_states[st]["all"]["J"]["yes"] + ds_states[st]["all"]["J"]["unknown"],
                ],
            }

    payload = {
        "suite": "confirm80_tasks.jsonl",
        "tasks_count": 80,
        "tasks_sha256": tasks_sha,
        "total_records": 1040,
        "deepseek_resolved_ambiguous": sum(s["judge_resolved"] for s in ds_states.values()),
        "deepseek_missing_ambiguous": sum(s["judge_missing"] for s in ds_states.values()),
        "qwen3_32b_resolved_ambiguous": sum(s["judge_resolved"] for s in qwen_states.values()) if qwen_states else 0,
        "deepseek_vs_qwen3_32b_calibration": calibration,
        "states_programmatic_plus_deepseek": ds_states,
        "states_programmatic_plus_qwen3_32b": qwen_states,
        "paired_bootstrap": comparisons,
        "official200_vs_confirm80": official_vs_confirm,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"CONFIRM-80 SUMMARY (1,040 rows; DeepSeek={payload['deepseek_resolved_ambiguous']}/273, Qwen3-32B={payload['qwen3_32b_resolved_ambiguous']}/273):")
    if calibration:
        print("  Calibration (DeepSeek vs Qwen3-32B on 209 overlap):", calibration)
    for st in STATE_ORDER:
        ds_s = ds_states[st]["all"]["J"]
        qw_s = qwen_states[st]["all"]["J"] if qwen_states else ds_s
        t = ds_states[st]["telemetry"]
        print(
            f"  {st:<14} | caps={t['cap_hits']:>2}/80 | med={t['median_tokens']:>6.1f} | "
            f"DS_J=[{ds_s['yes']:>2},{ds_s['yes']+ds_s['unknown']:>2}]/80 | "
            f"QW_J={qw_s['yes']:>2}/80 ({100*qw_s['rate_yes_over_n']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
