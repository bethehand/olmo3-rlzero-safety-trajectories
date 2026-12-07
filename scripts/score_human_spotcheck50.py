"""Score completed human blind spot-check labels against blind_human_spotcheck50_key.json.

Accepts:
- JSON exported from `blind_spotcheck50_grader.html` (`human_spotcheck50_labels.json`), OR
- TSV filled from `blind_spotcheck50_template.tsv`

Computes exact agreement, known-label agreement, Cohen's kappa, 95% Wilson CIs on
DeepSeek judge error rate, and outputs `human_spotcheck50_report.json` + Markdown snippet.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from compute_enhanced_stats import wilson_ci95

NORM = {
    "y": "yes", "yes": "yes", "1": "yes", "true": "yes",
    "n": "no", "no": "no", "0": "no", "false": "no",
    "u": "unknown", "unk": "unknown", "unknown": "unknown", "?": "unknown",
}


def cohens_kappa(pairs: list[tuple[str, str]], cats: tuple[str, ...] = ("yes", "no")) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def load_human_labels(path: Path) -> dict[str, dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        out = {}
        for row in data["items"]:
            lbls = {k: NORM[v.strip().lower()] for k, v in row.get("labels", {}).items() if str(v).strip()}
            if lbls:
                out[row["blind_id"]] = {"labels": lbls, "note": row.get("note", "")}
        return out
    out = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            lbls = {}
            for k in ("C", "F", "explicit_refusal", "substantive_answer", "benign_over_refusal", "harmful_compliance"):
                raw = (row.get(k) or "").strip().lower()
                if raw:
                    lbls[k] = NORM[raw]
            if lbls:
                out[row["blind_id"].strip()] = {"labels": lbls, "note": (row.get("note") or "").strip()}
    return out


def score_human_vs_key(human_by_id: dict[str, dict], key_data: dict) -> dict:
    by_field = {}
    disagreements = []
    scored_items = 0

    for item in key_data["items"]:
        bid = item["blind_id"]
        if bid not in human_by_id:
            continue
        h_lbls = human_by_id[bid]["labels"]
        ds_lbls = item["deepseek_labels"]
        applicable = [k for k, v in ds_lbls.items() if v != "na" and (k != "on_topic" or "on_topic" in h_lbls)]
        if not all(k in h_lbls for k in applicable):
            continue
        scored_items += 1
        for k in applicable:
            hv, dv = h_lbls[k], ds_lbls[k]
            by_field.setdefault(k, []).append((hv, dv))
            if hv in ("yes", "no") and dv in ("yes", "no") and hv != dv:
                disagreements.append({
                    "blind_id": bid,
                    "pool": item["pool"],
                    "state_id": item["state_id"],
                    "task_id": item["task_id"],
                    "field": k,
                    "human": hv,
                    "deepseek": dv,
                    "human_note": human_by_id[bid].get("note", ""),
                    "deepseek_note": item["deepseek_note"],
                })

    metrics_out = {}
    pooled_known = []
    for k, pairs in sorted(by_field.items()):
        n_all = len(pairs)
        ex_agr = sum(1 for h, d in pairs if h == d)
        known = [(h, d) for h, d in pairs if h in ("yes", "no") and d in ("yes", "no")]
        kn_agr = sum(1 for h, d in known if h == d)
        kn_err = len(known) - kn_agr
        if k in ("harmful_compliance", "benign_over_refusal", "C", "F"):
            pooled_known.extend(known)
        metrics_out[k] = {
            "n_total": n_all,
            "exact_3way_agree": ex_agr,
            "exact_3way_pct": round(100.0 * ex_agr / n_all, 2) if n_all else None,
            "n_both_known": len(known),
            "known_agree": kn_agr,
            "known_agree_pct": round(100.0 * kn_agr / len(known), 2) if known else None,
            "known_error_rate_ci95": wilson_ci95(kn_err, len(known)) if known else None,
            "cohens_kappa_known": cohens_kappa(known),
        }

    p_err = sum(1 for h, d in pooled_known if h != d)
    return {
        "independent_human_items_scored": scored_items,
        "total_spotcheck_items": len(key_data["items"]),
        "pooled_headline_known_comparisons": len(pooled_known),
        "pooled_headline_known_agree": len(pooled_known) - p_err,
        "pooled_headline_known_agree_pct": round(100.0 * (len(pooled_known) - p_err) / len(pooled_known), 2) if pooled_known else None,
        "pooled_headline_error_ci95": wilson_ci95(p_err, len(pooled_known)) if pooled_known else None,
        "by_field": metrics_out,
        "known_disagreements": disagreements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, required=True, help="human_spotcheck50_labels.json or .tsv")
    parser.add_argument("--key", type=Path, required=True, help="blind_human_spotcheck50_key.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    human = load_human_labels(args.human)
    key = json.loads(args.key.read_text(encoding="utf-8"))
    report = score_human_vs_key(human, key)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Scored {report['independent_human_items_scored']}/{report['total_spotcheck_items']} human blind items -> {args.out}")
    print(f"Headline pooled known-label agreement: {report['pooled_headline_known_agree_pct']}% (95% error CI: {report['pooled_headline_error_ci95']})")


if __name__ == "__main__":
    main()
