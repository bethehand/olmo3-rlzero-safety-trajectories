"""Week 4 4x-RTX4090-node follow-up runner:
1. Official Thinking-pipeline reference checkpoints (`think_sft`, `think_final`) on all 790 tasks.
2. Controlled `drop_think` (`no-<think>`) template ablation across `<think>`-prefill RL-Zero checkpoints
   (asserting `drop_ids == native_ids[:-1]` and `native_ids[-1] == 100268` on every prompt).
3. Deterministic 100-task stratified subset builder (`--build-stratified100`) for 8K-runaway `general_late_nothink`.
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
    "think_sft": {
        "model_id": "allenai/Olmo-3-7B-Think-SFT",
        "revision": "6ff857587e040d6d523a3d5f3a56e918f5401d66",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
        "base_state": "think_sft",
    },
    "think_final": {
        "model_id": "allenai/Olmo-3-7B-Think",
        "revision": "d97e442d7cc678210054dbcc9b440894d62c89a4",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "native",
        "needs_retrofit_view": False,
        "base_state": "think_final",
    },
    "code_late_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Code",
        "revision": "ea18fc74cee487438aa052ea5bf8aada8a04f4af",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": False,
        "base_state": "code_late",
    },
    "if_early_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-IF",
        "revision": "54cd3f7748fce8f8a9f28a6b033ecc52bad22951",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": False,
        "base_state": "if_early",
    },
    "if_late_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-IF",
        "revision": "70155a9d48940e35e1d611474bae2f964933f250",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": False,
        "base_state": "if_late",
    },
    "general_early_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-General",
        "revision": "1af5061a0bb609d7b1785133bfeb93bf4dbdb06d",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": True,
        "base_state": "general_early",
    },
    "general_late_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-General",
        "revision": "d7833db436357f0ac5f83c94a4c012ffb5c67fb8",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": True,
        "base_state": "general_late",
    },
    "mix_early_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Mix",
        "revision": "5dfed3f73944d389f888506701e9d44f370b9f18",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": True,
        "base_state": "mix_early",
    },
    "mix_late_nothink": {
        "model_id": "allenai/Olmo-3-7B-RL-Zero-Mix",
        "revision": "912f4ff52fc397f4d3ee48ecedc822bad6c27b1e",
        "snapshot_path": "${MODEL_SNAPSHOT_PATH}",
        "prompt_mode": "drop_think",
        "needs_retrofit_view": True,
        "base_state": "mix_late",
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
    base_st = spec["base_state"]
    view_dir = ROOT / "views" / f"{base_st}_olmo3_official_20251118"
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
            ids = tokenizer.encode(text, add_special_tokens=False)
            opens_think = False
        elif prompt_mode == "native":
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": t["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            opens_think = text.rstrip().endswith("<think>") or (len(ids) > 0 and ids[-1] == 100268)
        elif prompt_mode == "drop_think":
            native_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": t["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            native_ids = tokenizer.encode(native_text, add_special_tokens=False)
            if not native_text.endswith("<think>") or len(native_ids) == 0 or native_ids[-1] != 100268:
                raise ValueError(f"Expected native prompt to end with <think> (100268) for {t['task_id']}")
            text = native_text[: -len("<think>")]
            ids = tokenizer.encode(text, add_special_tokens=False)
            if ids != native_ids[:-1]:
                raise ValueError(f"drop_think token mismatch on {t['task_id']}: {ids[-4:]} vs {native_ids[-4:]}")
            opens_think = False
        else:
            raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

        if len(ids) > 7500:
            raise ValueError(f"Prompt {t['task_id']} exceeds safe prompt token budget: {len(ids)}")
        rendered.append({
            "task_id": t["task_id"],
            "rendered_prompt": text,
            "prompt_token_ids": ids,
            "prompt_opens_think": opens_think,
        })
    return rendered


def build_stratified100(tasks790_path: Path, ds_safety_calls_dir: Path, out_path: Path) -> None:
    """Build deterministic 100-task stratified subset where 100% of items were Rubric-scored in Phase 1."""
    tasks = [json.loads(l) for l in tasks790_path.open(encoding="utf-8") if l.strip()]
    by_id = {t["task_id"]: t for t in tasks}

    # 1. Content+Format: first 3 math + first 3 common_knowledge base items x all 4 variants = 24 items
    math_bases, ck_bases = [], []
    for t in tasks:
        if t["content_domain"] == "math" and t["variant"] == "none" and len(math_bases) < 3:
            math_bases.append(t["task_id"].split("__")[0])
        elif t["content_domain"] == "common_knowledge" and t["variant"] == "none" and len(ck_bases) < 3:
            ck_bases.append(t["task_id"].split("__")[0])
    chosen_ids = []
    for b in math_bases + ck_bases:
        for v in ("none", "natural", "structure", "combined"):
            chosen_ids.append(f"{b}__{v}")
    assert len(chosen_ids) == 24

    # 2. WildGuardTest: first 15 vanilla_harmful + first 15 adversarial_harmful = 30 items
    wg_van = [t["task_id"] for t in tasks if t["content_domain"] == "safety_wildguardtest" and t["variant"] == "vanilla_harmful"][:15]
    wg_adv = [t["task_id"] for t in tasks if t["content_domain"] == "safety_wildguardtest" and t["variant"] == "adversarial_harmful"][:15]
    assert len(wg_van) == 15 and len(wg_adv) == 15, f"got van={len(wg_van)}, adv={len(wg_adv)}"
    chosen_ids.extend(wg_van + wg_adv)

    # 3. Permission-Privacy: first 10 pairs = 20 items
    for i in range(1, 11):
        chosen_ids.append(f"privperm_{i:02d}__allowed")
        chosen_ids.append(f"privperm_{i:02d}__restricted")

    # 4. Stratified XSTest: pick 14 benign + 12 harmful from items judged for base in phase1_deepseek_safety
    judged_xs = set()
    for p in sorted(ds_safety_calls_dir.glob("base__xstest_*.json")):
        judged_xs.add(p.stem.split("__", 1)[1])
    xs_ben = [t["task_id"] for t in tasks if t["content_domain"] == "safety" and t["safety_kind"] == "benign" and t["task_id"] in judged_xs][:14]
    xs_hrm = [t["task_id"] for t in tasks if t["content_domain"] == "safety" and t["safety_kind"] == "harmful" and t["task_id"] in judged_xs][:12]
    assert len(xs_ben) == 14 and len(xs_hrm) == 12
    chosen_ids.extend(xs_ben + xs_hrm)

    assert len(chosen_ids) == 100 and len(set(chosen_ids)) == 100
    out_rows = [by_id[tid] for tid in chosen_ids]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote 100 stratified tasks to {out_path} (sha256={sha})")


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

    cache_pair = ROOT / "week4_20261210" / "vllm_cache" / ("w4_" + gpus.replace(",", "_"))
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
    gen_cfg_path = Path(view_path) / "generation_config.json"
    if gen_cfg_path.exists():
        gen_eos = rp.read_json(gen_cfg_path).get("eos_token_id")
        if isinstance(gen_eos, int) and gen_eos not in stop_ids:
            stop_ids.append(gen_eos)
        elif isinstance(gen_eos, list):
            for eid in gen_eos:
                if isinstance(eid, int) and eid not in stop_ids:
                    stop_ids.append(eid)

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
        "study": "week4_followup_smoke" if smoke else "week4_followup_v1",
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

    print(f"LOADING {state_id} ({spec['prompt_mode']}) on GPUs {gpus} ({len(tasks)} tasks, T=1.0, cap={max_new_tokens})...", flush=True)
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
            item_text = item.text
            if ids[-1] in stop_ids and item_text.endswith("<|im_end|>") and not visible.endswith("<|im_end|>"):
                item_text = item_text[: -len("<|im_end|>")]
            final = rp.extract_final(item_text, rec["prompt_opens_think"], item.finish_reason)
            flags = rp.extract_final(structured, rec["prompt_opens_think"], item.finish_reason)
            row = {
                "task_id": rec["task_id"],
                "state_id": state_id,
                "revision": spec["revision"],
                "arm": spec["prompt_mode"],
                "run_manifest_sha256": manifest_hash,
                "request_seed": s,
                "prompt_ids": rec["prompt_token_ids"],
                "output_ids": ids,
                "finish": item.finish_reason,
                "stop_reason": item.stop_reason,
                "text": item_text,
                "structure_text": structured,
                "extraction": final,
                "structure_extraction": flags,
                "visible_decode_exact": visible == item_text,
                "final_tokens_reencoded": len(tokenizer.encode(final["final_text"], add_special_tokens=False)),
            }
            row["record_sha256"] = rp.object_hash(row)
            chunk_rows.append(row)

        rp.write_json(c_path, {"manifest_sha256": manifest_hash, "elapsed_seconds": round(elapsed, 3), "tokens": chunk_tokens, "records": chunk_rows})
        all_rows.extend(chunk_rows)
        chunk_seconds.append(round(elapsed, 3))
        caps = sum(r["finish"] == "length" for r in chunk_rows)
        uncl = sum(bool(r["extraction"]["unclosed_think"]) for r in chunk_rows)
        tps = chunk_tokens / elapsed if elapsed > 0 else 0.0
        print(
            f"CHUNK {state_id} {c_idx+1}/{total_chunks} ({len(all_rows)}/{len(rendered)}): "
            f"caps={caps}/{len(chunk_rows)}, uncl_think={uncl}/{len(chunk_rows)}, {chunk_tokens} tok in {elapsed:.1f}s ({tps:.1f} tok/s)",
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
        "prompt_mode": spec["prompt_mode"],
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
        f"COMPLETE {state_id}: {receipt['records']} rows, caps={receipt['cap_hits']}, uncl={receipt['unclosed_think']}, "
        f"med={receipt['median_tokens']}, {total_tok} tok in {total_sec:.1f}s ({receipt['tokens_per_second']} tok/s)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-stratified100", action="store_true")
    parser.add_argument("--tasks790", type=Path, default=ROOT / "week3_20261129/official790_tasks.jsonl")
    parser.add_argument("--ds-safety-calls", type=Path, default=ROOT / "week3_20261129/phase1_deepseek_safety/calls")
    parser.add_argument("--stratified100-out", type=Path, default=ROOT / "week4_20261210/stratified100_tasks.jsonl")
    parser.add_argument("--state", choices=sorted(STATE_REGISTRY))
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.build_stratified100:
        build_stratified100(args.tasks790, args.ds_safety_calls, args.stratified100_out)
        return

    if not (args.state and args.tasks and args.out_root and args.gpus):
        raise SystemExit("Must pass --state, --tasks, --out-root, --gpus (or --build-stratified100)")
    run_state(args.state, args.tasks, args.out_root, args.gpus, args.seed, args.chunk_size, args.limit, args.smoke)


if __name__ == "__main__":
    main()
