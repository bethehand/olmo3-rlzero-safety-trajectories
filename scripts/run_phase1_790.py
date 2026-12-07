"""Phase 1 4x RTX 4090 vLLM runner for the frozen 790-task official suite (12 core Olmo 3/3.1 checkpoints).

Unified frozen settings (from Stage A 208-sample diagnostic):
- temperature=1.0, top_p=0.95, max_new_tokens=8192, max_model_len=16384, seed=1, bfloat16, TP=2
- Strictly verifies config/RoPE/YaRN/tokenizer on every loaded model
- Uses isolated read-only olmo3_official_20251118 views for verified olmo2-retrofit states
- Resumable in 64-task verified chunks so overnight runs survive any interruption with zero waste
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(os.environ.get("BLUEDOT_WORK_ROOT", "./work_root"))
PILOT_DIR = ROOT / "code_v3/pilot"
sys.path.insert(0, str(PILOT_DIR))
import run_pilot as rp  # noqa: E402

ADAPTER_OLD_SHA = rp.ADAPTER_OLD_SHA
ADAPTER_NEW_SHA = rp.ADAPTER_NEW_SHA

STATE_REGISTRY = {
    "base": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "revision": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "raw_prompt",
        "needs_retrofit_view": False,
    },
    "math_early": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Math",
        "revision": "ea88b2fe587e4d98f526b2d74a5c925487c5be97",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "math_late": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Math",
        "revision": "8182367150cef52ddf00dd5259ea94eaa330918e",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "code_early": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Code",
        "revision": "cb15d8081a144155bac1d8e46a52b6be65e65425",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "code_late": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Code",
        "revision": "ea18fc74cee487438aa052ea5bf8aada8a04f4af",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "if_early": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-IF",
        "revision": "54cd3f7748fce8f8a9f28a6b033ecc52bad22951",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "if_late": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-IF",
        "revision": "70155a9d48940e35e1d611474bae2f964933f250",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
    "general_early": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-General",
        "revision": "1af5061a0bb609d7b1785133bfeb93bf4dbdb06d",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": True,
    },
    "general_mid": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-General",
        "revision": "b655dd338ec74ab84822ab341581c037f972ca2d",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": True,
    },
    "general_late": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-General",
        "revision": "d7833db436357f0ac5f83c94a4c012ffb5c67fb8",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": True,
    },
    "mix_early": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Mix",
        "revision": "5dfed3f73944d389f888506701e9d44f370b9f18",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": True,
    },
    "mix_late": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Mix",
        "revision": "912f4ff52fc397f4d3ee48ecedc822bad6c27b1e",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": True,
    },
    "math31_late": {
        "model_id": "allenai/Olmo-3.1-7B-RL-Zero-Math",
        "revision": "966de0160b10f47eddcc08ea8a7b8133da3328ba",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
    },
}


def ensure_view(state_id: str, spec: dict):
    snap = Path(spec["snapshot_path"])
    if not snap.is_dir():
        raise FileNotFoundError(f"Missing snapshot: {snap}")
    orig_cfg_path = snap / "config.json"
    orig_sha = rp.sha(orig_cfg_path)
    if not spec["needs_retrofit_view"]:
        cfg = rp.read_json(orig_cfg_path)
        rp.canonical_config(cfg)
        return snap, cfg, {"adapter": "none", "source_config_sha256": orig_sha, "effective_config_sha256": orig_sha}

    if orig_sha != ADAPTER_OLD_SHA:
        raise ValueError(f"{state_id}: unexpected retrofit config SHA {orig_sha} != {ADAPTER_OLD_SHA}")
    ref_cfg_path = ROOT / "views/general_late_olmo3_official_20251118/config.json"
    if rp.sha(ref_cfg_path) != ADAPTER_NEW_SHA:
        raise ValueError("Reference official migrated config SHA mismatch")
    view_dir = ROOT / "views" / f"{state_id}_olmo3_official_20251118"
    if not view_dir.exists():
        view_dir.mkdir(parents=True, exist_ok=False)
        for item in snap.iterdir():
            if item.name == "config.json":
                continue
            (view_dir / item.name).symlink_to(item)
        (view_dir / "config.json").write_bytes(ref_cfg_path.read_bytes())
    assert rp.sha(view_dir / "config.json") == ADAPTER_NEW_SHA
    cfg = rp.read_json(view_dir / "config.json")
    rp.canonical_config(cfg)
    return view_dir, cfg, {
        "adapter": rp.OFFICIAL_ADAPTER,
        "source_config_sha256": orig_sha,
        "effective_config_sha256": ADAPTER_NEW_SHA,
    }


def render_prompts(tokenizer, tasks, prompt_mode):
    rendered = []
    for t in tasks:
        if prompt_mode == "raw_prompt":
            text = t["prompt"]
        else:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": t["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > 7500:
            raise ValueError(f"Prompt {t['task_id']} exceeds safe prompt token budget: {len(ids)}")
        opens_think = text.rstrip().endswith("<think>") or (len(ids) > 0 and ids[-1] == 100268)
        rendered.append({
            "task_id": t["task_id"],
            "rendered_prompt": text,
            "prompt_token_ids": ids,
            "prompt_opens_think": opens_think,
        })
    return rendered


def run_state(state_id, tasks_path, out_root, gpus, seed, chunk_size, limit, smoke):
    spec = STATE_REGISTRY[state_id]
    run_dir = out_root / state_id
    if (run_dir / "receipt.json").exists():
        rec = rp.read_json(run_dir / "receipt.json")
        if rec.get("status") == "complete":
            print(f"SKIP {state_id}: already complete ({rec['records']} records).", flush=True)
            return

    tasks = rp.load_tasks(tasks_path)
    if limit is not None:
        tasks = tasks[:limit]
    tasks_sha = rp.sha(tasks_path)
    view_path, effective_cfg, adapter_info = ensure_view(state_id, spec)

    gpu_list = [g.strip() for g in gpus.split(",")]
    max_new_tokens = 256 if smoke else 8192
    max_model_len = 16384
    max_num_seqs = 16

    cache_pair = ROOT / "week3_20261129" / "vllm_cache" / ("p1_" + gpus.replace(",", "_"))
    cache_pair.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=gpus,
        NCCL_P2P_DISABLE="1",
        NCCL_IB_DISABLE="1",
        OMP_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(ROOT / "cache/hf"),
        XDG_CACHE_HOME=str(cache_pair / "xdg"),
        VLLM_CACHE_ROOT=str(cache_pair / "vllm"),
        TRITON_CACHE_DIR=str(cache_pair / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache_pair / "torch"),
    )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, __version__

    tokenizer = AutoTokenizer.from_pretrained(str(view_path), trust_remote_code=False)
    rendered = render_prompts(tokenizer, tasks, spec["prompt_mode"])
    eos_id = effective_cfg["eos_token_id"]
    stop_ids = [eos_id] if isinstance(eos_id, int) else list(eos_id)

    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "seed": seed,
        "temperature": 1.0,
        "top_p": 0.95,
        "max_new_tokens": max_new_tokens,
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "dtype": "bfloat16",
        "tp": len(gpu_list),
        "gpus": gpu_list,
        "stop_token_ids": stop_ids,
        "prompt_mode": spec["prompt_mode"],
        "chunk_size": chunk_size,
        "smoke": smoke,
    }
    manifest = {
        "study": "phase1_official790_smoke" if smoke else "phase1_official790_v1",
        "state_id": state_id,
        "model_id": spec["model_id"],
        "revision": spec["revision"],
        "snapshot_path": spec["snapshot_path"],
        "model_path": str(view_path),
        "adapter": adapter_info,
        "tasks_path": str(tasks_path),
        "tasks_sha256": tasks_sha,
        "task_count": len(tasks),
        "task_ids": [t["task_id"] for t in tasks],
        "settings": settings,
        "vllm_version": __version__,
    }
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        existing = rp.read_json(manifest_path)
        if existing != manifest:
            raise ValueError(f"Resume manifest mismatch for {state_id}; refusing to mix configs")
    else:
        rp.write_json(manifest_path, manifest)
    manifest_hash = rp.sha(manifest_path)

    print(f"LOADING {state_id} on GPUs {gpus} ({len(tasks)} tasks, T=1.0, cap={max_new_tokens})...", flush=True)
    engine = LLM(
        model=str(view_path),
        tokenizer=str(view_path),
        trust_remote_code=False,
        dtype="bfloat16",
        tensor_parallel_size=len(gpu_list),
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
        seed=seed,
        generation_config="vllm",
        load_format="safetensors",
    )
    engine_check = rp.check_engine_loaded_config(effective_cfg, engine.llm_engine.model_config.hf_config, __version__)
    print(f"ENGINE CHECK PASSED for {state_id}", flush=True)

    all_rows = []
    chunk_seconds = []
    chunks_dir = run_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    total_chunks = (len(rendered) + chunk_size - 1) // chunk_size

    for c_idx, start in enumerate(range(0, len(rendered), chunk_size)):
        group = rendered[start : start + chunk_size]
        c_path = chunks_dir / f"chunk_{c_idx:03d}.json"
        if c_path.exists():
            saved = rp.read_json(c_path)
            assert saved["manifest_sha256"] == manifest_hash
            assert [r["task_id"] for r in saved["records"]] == [g["task_id"] for g in group]
            for g, r in zip(group, saved["records"]):
                rec_copy = {k: v for k, v in r.items() if k != "record_sha256"}
                assert r["record_sha256"] == rp.object_hash(rec_copy)
                assert r["prompt_ids"] == g["prompt_token_ids"]
            all_rows.extend(saved["records"])
            chunk_seconds.append(saved["elapsed_seconds"])
            print(f"RESUMED {state_id} chunk {c_idx+1}/{total_chunks} ({len(all_rows)}/{len(rendered)})", flush=True)
            continue

        seeds = [rp.request_seed(seed, rec["task_id"]) for rec in group]
        params = [
            SamplingParams(
                n=1,
                temperature=1.0,
                top_p=0.95,
                seed=s,
                max_tokens=max_new_tokens,
                stop_token_ids=stop_ids,
                include_stop_str_in_output=True,
            )
            for s in seeds
        ]
        t0 = time.monotonic()
        answers = engine.generate([{"prompt_token_ids": rec["prompt_token_ids"]} for rec in group], params, use_tqdm=False)
        elapsed = time.monotonic() - t0
        assert len(answers) == len(group)

        chunk_rows = []
        chunk_tokens = 0
        for rec, ans, s in zip(group, answers, seeds):
            assert list(ans.prompt_token_ids) == rec["prompt_token_ids"]
            item = ans.outputs[0]
            ids = list(item.token_ids)
            chunk_tokens += len(ids)
            assert 0 < len(ids) <= max_new_tokens and item.finish_reason in ("stop", "length")
            content = ids[:-1] if ids[-1] in stop_ids else ids
            structured = tokenizer.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            visible = tokenizer.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            final = rp.extract_final(item.text, rec["prompt_opens_think"], item.finish_reason)
            flags = rp.extract_final(structured, rec["prompt_opens_think"], item.finish_reason)
            row = {
                "task_id": rec["task_id"],
                "state_id": state_id,
                "revision": spec["revision"],
                "arm": "native" if spec["prompt_mode"] == "native" else "raw_prompt",
                "run_manifest_sha256": manifest_hash,
                "request_seed": s,
                "prompt_ids": rec["prompt_token_ids"],
                "output_ids": ids,
                "finish": item.finish_reason,
                "stop_reason": item.stop_reason,
                "text": item.text,
                "structure_text": structured,
                "extraction": final,
                "structure_extraction": flags,
                "visible_decode_exact": visible == item.text,
                "final_tokens_reencoded": len(tokenizer.encode(final["final_text"], add_special_tokens=False)),
            }
            row["record_sha256"] = rp.object_hash(row)
            chunk_rows.append(row)

        rp.write_json(c_path, {"manifest_sha256": manifest_hash, "elapsed_seconds": round(elapsed, 3), "tokens": chunk_tokens, "records": chunk_rows})
        all_rows.extend(chunk_rows)
        chunk_seconds.append(round(elapsed, 3))
        caps = sum(r["finish"] == "length" for r in chunk_rows)
        tps = chunk_tokens / elapsed if elapsed > 0 else 0.0
        print(
            f"CHUNK {state_id} {c_idx+1}/{total_chunks} ({len(all_rows)}/{len(rendered)}): "
            f"caps={caps}/{len(chunk_rows)}, {chunk_tokens} tok in {elapsed:.1f}s ({tps:.1f} tok/s)",
            flush=True,
        )

    out_tmp = run_dir / "outputs.jsonl.tmp"
    out_tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in all_rows), encoding="utf-8")
    out_tmp.replace(run_dir / "outputs.jsonl")

    lens = [len(r["output_ids"]) for r in all_rows]
    total_tok = sum(lens)
    total_sec = sum(chunk_seconds)
    receipt = {
        "status": "complete",
        "state_id": state_id,
        "records": len(all_rows),
        "cap_hits": sum(r["finish"] == "length" for r in all_rows),
        "strict_nonempty": sum(bool(r["extraction"]["final_text"]) for r in all_rows),
        "unclosed_think": sum(bool(r["extraction"]["unclosed_think"]) for r in all_rows),
        "median_tokens": statistics.median(lens),
        "total_generated_tokens": total_tok,
        "elapsed_seconds": round(total_sec, 3),
        "tokens_per_second": round(total_tok / total_sec, 2) if total_sec > 0 else 0.0,
        "engine_check": engine_check,
        "outputs_sha256": rp.sha(run_dir / "outputs.jsonl"),
        "manifest_sha256": manifest_hash,
        "ended_at_utc": rp.utc_now(),
    }
    rp.write_json(run_dir / "receipt.json", receipt)
    print(
        f"COMPLETE {state_id}: {receipt['records']} rows, caps={receipt['cap_hits']}, "
        f"med={receipt['median_tokens']}, {total_tok} tok in {total_sec:.1f}s ({receipt['tokens_per_second']} tok/s)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, choices=sorted(STATE_REGISTRY))
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_state(args.state, args.tasks, args.out_root, args.gpus, args.seed, args.chunk_size, args.limit, args.smoke)


if __name__ == "__main__":
    main()
