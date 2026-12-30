#!/usr/bin/env python3
"""Persistent prewarmed BPE chat wrapper for Drishi v0.6 シ (C++ ARM64 NEON runner)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from tokenizers import Tokenizer

from format_v4 import compute_tokenizer_hash64, format_tok_hash64
from prep_data import decode_for_tokenizer, format_prompt_for_tokenizer, tokenizer_uses_legacy_nl

PRESETS = {
    "precise":  {"TEMP": "0.0", "TOPK": "0",  "TOPP": "1.0",  "MINP": "0.0",  "REP": "1.0",  "FREQ": "0.0", "PRES": "0.0"},
    "balanced": {"TEMP": "0.6", "TOPK": "40", "TOPP": "0.95", "MINP": "0.05", "REP": "1.0",  "FREQ": "0.0", "PRES": "0.0"},
    "creative": {"TEMP": "0.9", "TOPK": "0",  "TOPP": "0.95", "MINP": "0.05", "REP": "1.05", "FREQ": "0.0", "PRES": "0.0"},
}


def default_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    v06 = os.path.join(here, "drishi_v06.drishi")
    return v06 if os.path.exists(v06) else os.path.join(here, "drishi_v04_int4.drishi")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Drishi v0.6 シ persistent C++ ARM64 NEON CLI")
    p.add_argument("--bin", default=os.path.join(here, "drishi_v4"))
    p.add_argument("--model", default=default_model_path())
    p.add_argument("--tokenizer", default=os.path.join(here, "data", "tokenizer.json"))
    p.add_argument("--mode", default="cutie", choices=["lite", "core", "deep", "cutie"])
    p.add_argument("--head", default="exact", choices=["exact", "tree"])
    p.add_argument("--exact-head", action="store_true", help="Alias for --head exact")
    p.add_argument("--top-clusters", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--kernel", default="hybrid", choices=["hybrid", "fp32", "q8"])
    p.add_argument("--kv-dtype", default=None, choices=["fp32", "fp16"], help="Override model header KV cache dtype")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--rep-penalty", type=float, default=1.0)
    p.add_argument("--freq-penalty", type=float, default=0.0)
    p.add_argument("--pres-penalty", type=float, default=0.0)
    p.add_argument("--last-n", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw", action="store_true", help="Raw completion mode (bypass <user> ... <bot> wrapping for base models)")
    p.add_argument("--prompt", default=None, help="One-shot prompt (omit for interactive CLI)")
    args = p.parse_args()

    head_mode = "exact" if args.exact_head else args.head
    tok = Tokenizer.from_file(args.tokenizer)
    tok_hex = format_tok_hash64(compute_tokenizer_hash64(args.tokenizer))

    cmd = [
        args.bin, args.model, "--pipe",
        "--mode", args.mode,
        "--head", head_mode,
        "--top-clusters", str(args.top_clusters),
        "--threads", str(args.threads),
        "--kernel", args.kernel,
        "--tokens", str(args.tokens),
        "--temp", str(args.temp),
        "--top-k", str(args.top_k),
        "--top-p", str(args.top_p),
        "--min-p", str(args.min_p),
        "--rep-penalty", str(args.rep_penalty),
        "--freq-penalty", str(args.freq_penalty),
        "--pres-penalty", str(args.pres_penalty),
        "--last-n", str(args.last_n),
        "--seed", str(args.seed),
        "--verify-tok-hash", tok_hex,
    ]
    if args.kv_dtype is not None:
        cmd.extend(["--kv-dtype", args.kv_dtype])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdin and proc.stdout

    def send_cmd(line: str) -> str:
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
        resp = proc.stdout.readline().strip()
        if not resp:
            raise RuntimeError("C++ daemon exited unexpectedly")
        return resp

    ready = proc.stdout.readline().strip()
    if not ready.startswith("READY "):
        rc = proc.wait(timeout=5)
        raise SystemExit(f"[Drishi v0.6] Daemon failed to start (rc={rc}): {ready}")

    tok_reply = send_cmd(f"TOKHASH {tok_hex}")
    if tok_reply.startswith("ERR"):
        send_cmd("QUIT")
        proc.wait()
        raise SystemExit(f"[Drishi v0.6] {tok_reply}")

    def run_turn(prompt_text: str) -> None:
        if args.raw:
            full = prompt_text
        else:
            # Exact Drishi_train_v1.txt multi-turn spacing: '<user>text<bot>' concatenated directly
            # onto the live engine state (no <eos> fed back, no state reset until /reset).
            full = prompt_text if "<user>" in prompt_text else f"<user> {prompt_text} <bot>"
        norm = format_prompt_for_tokenizer(tok, full)
        ids = tok.encode(norm).ids
        proc.stdin.write(",".join(str(i) for i in ids) + "\n")
        proc.stdin.flush()
        gen_line = proc.stdout.readline().strip()
        if gen_line.startswith("ERR"):
            print(f"[err] {gen_line}")
            return
        stats_line = proc.stdout.readline().strip()
        gen_ids = [int(x) for x in gen_line.split()[1:]] if gen_line.startswith("GEN") else []
        out_text = decode_for_tokenizer(tok, tok.decode(gen_ids, skip_special_tokens=False))
        print(f"{decode_for_tokenizer(tok, norm)}{out_text}")
        if stats_line.startswith("STATS"):
            s = stats_line.split()
            print(f"  [Drishiシ | {s[1]} ms/tok | {s[2]} tok/s | total={s[3]} KB/tok (sp={s[4]}, hd={s[5]}, at={s[6]}, kv={s[7]})]")

    def show_help() -> None:
        print(
            "Commands:\n"
            "  /mode lite|core|deep|cutie   /head exact|tree      /kernel hybrid|fp32|q8\n"
            "  /kv fp32|fp16                /clusters <n>         /len <n>   /reset\n"
            "  /temp <f>   /greedy          /topk <n>  /topp <f>  /minp <f>\n"
            "  /rep <f>    /freq <f>        /pres <f>  /lastn <n> /seed <u>\n"
            "  /preset precise|balanced|creative                  /stats   /help   /exit"
        )

    try:
        if args.prompt is not None:
            run_turn(args.prompt)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait()
            return

        tok_mode = "legacy-<nl>" if tokenizer_uses_legacy_nl(tok) else "real-newline"
        print(f"=== Drishiシ Persistent C++ ARM64 NEON CLI ({'RAW' if args.raw else 'CHAT'}, {tok_mode}) ===")
        print(f"Daemon: {ready}")
        print(f"Model : {args.model} | tokhash={tok_hex}")
        show_help()

        simple_map = {
            "/mode": "MODE",
            "/head": "HEAD",
            "/kernel": "KERNEL",
            "/kv": "KV",
            "/clusters": "CLUSTERS",
            "/temp": "TEMP",
            "/topk": "TOPK",
            "/topp": "TOPP",
            "/minp": "MINP",
            "/rep": "REP",
            "/freq": "FREQ",
            "/pres": "PRES",
            "/lastn": "LASTN",
            "/seed": "SEED",
            "/len": "LEN",
        }
        while True:
            try:
                line = input("drishi-v06> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye! シ")
                break
            if not line:
                continue
            if line in ("/exit", "/quit"):
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                print("Bye! シ")
                break
            if line.startswith("/"):
                parts = line.split()
                op = parts[0].lower()
                if op == "/help":
                    show_help()
                elif op == "/greedy" and len(parts) == 1:
                    print(send_cmd("TEMP 0"))
                elif op == "/reset" and len(parts) == 1:
                    print(send_cmd("RESET"))
                elif op == "/stats" and len(parts) == 1:
                    print(f"[Drishi v0.6 シ] {send_cmd('STATS')}")
                elif op == "/preset" and len(parts) == 2:
                    preset = PRESETS.get(parts[1].lower())
                    if not preset:
                        print("[err] choose precise, balanced, or creative")
                    else:
                        res = [send_cmd(f"{k} {v}") for k, v in preset.items()]
                        print(f"[preset:{parts[1].lower()}] " + " ".join(r.replace("OK ", "") for r in res))
                elif op in simple_map and len(parts) == 2:
                    print(send_cmd(f"{simple_map[op]} {parts[1]}"))
                else:
                    print("[cmd] unknown or malformed command (/help)")
                continue
            run_turn(line)
    finally:
        if proc.poll() is None:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=2)
            except Exception:
                proc.terminate()
                proc.wait()


if __name__ == "__main__":
    main()
