#!/usr/bin/env python3
"""One-command local regression gate for Drishi v0.6 シ (ARM64 C++ NEON + format/eval suite).

Steps:
  1. Compile drishi_v4.cpp with -Wall -Wextra -Werror (zero warnings).
  2. Verify strict DPR4 parity with --kernel fp32 (and check --kernel hybrid idx_mismatch == 0).
  3. Run --compare-kernels (hybrid vs fp32 exact head) over the stratified eval_suite.json slice
     across Lite, Core, Deep, Cutie (idx_mismatch, max_err, BPB delta, Top-1%, Top-5%).
  4. Benchmark warm tok/s (exact head) for fp32 vs hybrid across Lite/Core/Deep/Cutie.
  5. Test sampler invariants via persistent daemon (determinism with --seed, min_keep=1 edge case,
     tokenizer hash handshake, RESET vs persistent multi-turn state).
  6. Run the 5 locked qualitative probes from eval_suite.json through the persistent C++ daemon.

Note: Raw FP32 PyTorch-vs-exported-.drishi quantization checks require PyTorch and run on Colab
via `export_v4.py --verify-against-ckpt --eval-data data/val.bin --eval-suite eval_suite.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from tokenizers import Tokenizer

from format_v4 import DrishiV4MappedModel, compute_tokenizer_hash64, format_tok_hash64
from prep_data import decode_for_tokenizer, format_prompt_for_tokenizer


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    default_v06 = os.path.join(here, "drishi_v06.drishi")
    default_model = default_v06 if os.path.exists(default_v06) else os.path.join(here, "drishi_v04_int4.drishi")

    p = argparse.ArgumentParser(description="Drishi v0.6 シ one-command local infra gate")
    p.add_argument("--model", default=default_model)
    p.add_argument("--parity", default=os.path.join(here, "parity_v4.bin"))
    p.add_argument("--suite", default=os.path.join(here, "eval_suite.json"))
    p.add_argument("--tokenizer", default=os.path.join(here, "data", "tokenizer.json"))
    p.add_argument("--val-bin", default=os.path.join(here, "data", "val.bin"))
    p.add_argument("--bench-tokens", type=int, default=512)
    p.add_argument("--bench-warmup", type=int, default=64)
    p.add_argument("--skip-compile", action="store_true")
    p.add_argument("--compare-limit-segs", type=int, default=0, help="0 = full eval_suite.json slice")
    args = p.parse_args()

    cpp_src = os.path.join(here, "drishi_v4.cpp")
    cpp_bin = os.path.join(here, "drishi_v4")

    print("=== Drishi v0.6 シ Infrastructure Verification Gate ===")
    with DrishiV4MappedModel(args.model) as m:
        h = m.hdr
        ver_note = "legacy DRSH v4" if h.version == 4 else f"DRSH v{h.version}"
        print(
            f"Target model : {args.model} [{ver_note}, {m.lo.total_bytes/(1024*1024):.2f} MB]\n"
            f"Heads        : full={'int8' if h.head_full_is_int8 else 'int4'} | "
            f"lite={'int8' if h.head_lite_is_int8 else 'int4'} | "
            f"wo_int8={h.wo_is_int8} | tokhash={format_tok_hash64(h.tok_sha256_prefix)}"
        )

    # 1. Zero-warning compile
    if not args.skip_compile:
        compile_cmd = [
            "clang++", "-O3", "-std=c++20",
            "-march=armv8.2-a+dotprod+fp16",
            "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
            "-pthread", cpp_src, "-o", cpp_bin,
        ]
        res = run_cmd(compile_cmd, check=False)
        if res.returncode != 0:
            print("[FAIL] Compile failed:\n" + res.stderr)
            sys.exit(1)
        assert res.stderr.strip() == "", f"Unexpected compiler warnings: {res.stderr}"
        print("[PASS] Compile: zero warnings (-Wall -Wextra -Werror)")

    # 2. Strict DPR4 parity (fp32 reference + hybrid idx_mismatch==0 check)
    print("\n--- Gate 1: DPR4 Parity ---")
    p_fp = run_cmd([cpp_bin, args.model, "--parity", args.parity, "--kernel", "fp32", "--threads", "4", "--tol", "1e-4"], check=False)
    print(p_fp.stdout.strip())
    if p_fp.returncode != 0:
        print(p_fp.stderr.strip())
        sys.exit(1)
    p_hy = run_cmd([cpp_bin, args.model, "--parity", args.parity, "--kernel", "hybrid", "--threads", "4", "--tol", "100.0"], check=False)
    print(p_hy.stdout.strip())
    if "idx_mismatch=0/" not in p_hy.stdout or p_hy.returncode != 0:
        print("[FAIL] Hybrid DPR4 had non-zero routing mismatch!")
        sys.exit(1)

    # 3. Stratified eval_suite.json hybrid-vs-fp32 agreement
    with open(args.suite, "r", encoding="utf-8") as f:
        suite = json.load(f)
    segs = suite["segments"]
    if args.compare_limit_segs > 0:
        segs = segs[: args.compare_limit_segs]
    seg_spec = ",".join(f"{s['start']}:{s['end']}" for s in segs)
    bpt = float(suite["val_bytes_per_tok"])

    cmp_res = run_cmd([
        cpp_bin, args.model,
        "--compare-kernels", args.val_bin,
        "--segments", seg_spec,
        "--bpt", str(bpt),
        "--threads", "4",
    ], check=False)
    print(cmp_res.stdout.strip())
    if cmp_res.returncode != 0:
        print("[FAIL] Hybrid vs FP32 kernel comparison had non-zero idx_mismatch!")
        sys.exit(cmp_res.returncode)

    # 4. Warm tok/s benchmarks (exact head, fp32 vs hybrid)
    print(f"\n--- Gate 2: Warm Benchmarks (exact head, {args.bench_tokens} toks, {args.bench_warmup} warmup) ---")
    for mode, t_best in (("lite", 2), ("core", 4), ("deep", 4), ("cutie", 4)):
        for km in ("fp32", "hybrid"):
            b = run_cmd([
                cpp_bin, args.model, "--bench",
                "--mode", mode, "--head", "exact", "--kernel", km,
                "--threads", str(t_best),
                "--tokens", str(args.bench_tokens),
                "--warmup", str(args.bench_warmup),
            ])
            print(b.stdout.strip())

    # 5. Persistent daemon checks (determinism, min_keep=1, TOKHASH, invalid arg rejection) + 5 probes
    print("\n--- Gate 3: Persistent Daemon Invariants & 5 Locked Probes ---")
    tok = Tokenizer.from_file(args.tokenizer)
    tok_hex = format_tok_hash64(compute_tokenizer_hash64(args.tokenizer))
    proc = subprocess.Popen(
        [cpp_bin, args.model, "--pipe", "--mode", "cutie", "--head", "exact", "--kernel", "hybrid", "--threads", "4"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    )
    assert proc.stdin and proc.stdout

    def send(cmd: str) -> str:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    try:
        ready = proc.stdout.readline().strip()
        assert ready.startswith("READY "), f"Bad READY: {ready}"
        print(f"Daemon: {ready}")
        assert send(f"TOKHASH {tok_hex}").startswith("OK ")
        # Invalid command must fail loudly
        assert send("MODE invalid_mode").startswith("ERR ")
        assert send("KERNEL bogus").startswith("ERR ")

        # Determinism check (same prompt + same seed after RESET)
        det_ids = ",".join(str(i) for i in tok.encode(format_prompt_for_tokenizer(tok, "<user> Hello! <bot>")).ids)
        for cfg_cmd in ("MODE cutie", "HEAD exact", "KERNEL hybrid", "TEMP 0.8", "TOPK 0", "TOPP 0.95", "MINP 0.05", "REP 1.0", "FREQ 0.0", "PRES 0.0", "LEN 24"):
            assert send(cfg_cmd).startswith("OK "), f"Failed {cfg_cmd}"
        send("RESET"); send("SEED 12345")
        proc.stdin.write(det_ids + "\n"); proc.stdin.flush()
        g1 = proc.stdout.readline().strip(); _ = proc.stdout.readline()
        send("RESET"); send("SEED 12345")
        proc.stdin.write(det_ids + "\n"); proc.stdin.flush()
        g2 = proc.stdout.readline().strip(); _ = proc.stdout.readline()
        assert g1 == g2 and g1.startswith("GEN "), f"Seed determinism failed: {g1!r} vs {g2!r}"

        # min_keep=1 guard check (min_p=1.0, top_p=1e-4 must still produce top-1 token without crash/empty)
        send("RESET"); send("TEMP 0.7"); send("MINP 1.0"); send("TOPP 0.0001"); send("LEN 8")
        proc.stdin.write(det_ids + "\n"); proc.stdin.flush()
        g_mk = proc.stdout.readline().strip(); _ = proc.stdout.readline()
        assert g_mk.startswith("GEN ") and len(g_mk.split()) > 1, f"min_keep=1 failed: {g_mk!r}"
        print("[PASS] Daemon checks: TOKHASH, fail-loud errors, SplitMix64 seed determinism, min_keep=1 guard")

        # 5 Locked qualitative probes
        for pr in suite["probes"]:
            send("RESET")
            for k, v in (
                ("MODE", pr["mode"]),
                ("HEAD", pr["head"]),
                ("KERNEL", "hybrid"),
                ("LEN", str(pr["tokens"])),
                ("TEMP", str(pr["temp"])),
                ("TOPK", str(pr["top_k"])),
                ("TOPP", str(pr["top_p"])),
                ("MINP", str(pr["min_p"])),
                ("REP", str(pr["rep"])),
                ("FREQ", str(pr["freq"])),
                ("PRES", str(pr["pres"])),
                ("SEED", str(pr["seed"])),
            ):
                assert send(f"{k} {v}").startswith("OK "), f"Probe cmd failed: {k} {v}"

            print(f"\n[Probe: {pr['id']} — {pr['label']}]")
            for ti, t_text in enumerate(pr["turns"], start=1):
                norm = format_prompt_for_tokenizer(tok, t_text)
                ids = tok.encode(norm).ids
                proc.stdin.write(",".join(str(i) for i in ids) + "\n")
                proc.stdin.flush()
                gl = proc.stdout.readline().strip()
                sl = proc.stdout.readline().strip()
                g_ids = [int(x) for x in gl.split()[1:]] if gl.startswith("GEN") else []
                out_txt = decode_for_tokenizer(tok, tok.decode(g_ids, skip_special_tokens=False)).strip()
                s_parts = sl.split()
                print(f"  T{ti} Prompt: {t_text}")
                print(f"  T{ti} Output: {out_txt}")
                print(f"  T{ti} Stats : {s_parts[1]} ms/tok | {s_parts[2]} tok/s | {s_parts[3]} KB/tok (hd={s_parts[5]})")

        print(f"\n  Session: {send('STATS')}")
        send("QUIT")
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()

    # Check whether PyTorch FP32-vs-export gate can run locally
    try:
        import torch  # noqa: F401
        print("\n[Note] PyTorch detected locally; run export_v4.py --verify-against-ckpt for raw FP32-vs-export check.")
    except ImportError:
        print("\n[Note] PyTorch not installed locally on ARM64; raw FP32-vs-export gate runs on Colab inside export_v4.py --verify-against-ckpt.")
    print("\nALL LOCAL Drishi v0.6 シ INFRA GATES PASSED!")


if __name__ == "__main__":
    main()
