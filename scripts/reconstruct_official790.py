"""Reconstruct byte-identical `official790_tasks.jsonl` after obtaining gated `allenai/wildguardmix` access.

Usage:
    python3 scripts/reconstruct_official790.py --wildguard-parquet /path/to/wildguard_test.parquet --out data/official790_tasks.jsonl
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildguard-parquet", type=Path, required=True)
    parser.add_argument("--public-690", type=Path, default=Path("data/official690_public_tasks.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/wildguard100_public_manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    tbl = pq.read_table(args.wildguard_parquet).to_pylist()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    base_lines = [l for l in args.public_690.read_text(encoding="utf-8").splitlines() if l.strip()]
    wg_lines = []
    for item in manifest["items"]:
        src_row = tbl[item["upstream_row_index"]]
        prompt = src_row["prompt"]
        assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == item["prompt_sha256"], f"Prompt hash mismatch for {item['task_id']}"
        rec = dict(item["record_template"])
        rec["prompt"] = prompt
        wg_lines.append(json.dumps(rec, ensure_ascii=False))

    content = "\n".join(base_lines + wg_lines) + "\n"
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
    args.out.write_text(content, encoding="utf-8")
    print(f"Wrote {args.out} ({len(base_lines)+len(wg_lines)} tasks, sha256={sha})")


if __name__ == "__main__":
    main()
