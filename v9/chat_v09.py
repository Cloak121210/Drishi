#!/usr/bin/env python3
"""CLI & interactive tokenizer wrapper for Drishiシ v0.9 native C++ ARM64 runner (`drishi_v09`)."""

import argparse
import os
import subprocess
import sys


def run_once(bin_path: str, args: argparse.Namespace, tok, prompt: str, nl_id: int) -> None:
    if args.chat:
        ids = [2, nl_id] + tok.encode(prompt).ids + [nl_id, 3, nl_id]
    else:
        ids = tok.encode(prompt).ids
    cmd = [
        bin_path,
        "--model", args.model,
        "--mode", args.mode,
        "--head", args.head,
        "--kv-mode", args.kv_mode,
        "--kernel", args.kernel,
        "--threads", str(args.threads),
        "--shortlist-m", str(args.shortlist_m),
        "--prompt-ids", ",".join(str(i) for i in ids),
        "--max-new", str(args.max_new),
        "--temp", str(args.temp),
        "--top-k", str(args.top_k),
        "--top-p", str(args.top_p),
        "--rep-penalty", str(args.rep_penalty),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        return
    id_line = [l.strip() for l in res.stdout.splitlines() if l.strip() and l.strip()[0].isdigit()]
    if id_line:
        gen_ids = [int(x) for x in id_line[-1].split(",") if x.strip()]
        if args.chat:
            print(tok.decode(gen_ids))
        else:
            print(prompt + tok.decode(gen_ids))
    else:
        print("(no tokens generated)")


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Run Drishiシ v0.9 (DRSH v6) via native ARM64 NEON binary")
    p.add_argument("--model", default=os.path.join(here, "drishi_v09_stage1.drishi"))
    p.add_argument("--tokenizer", default=os.path.join(os.path.dirname(here), "v4", "data_v08", "tokenizer_v08.json"))
    p.add_argument("--mode", choices=["cutie", "lite"], default="cutie")
    p.add_argument("--head", choices=["matryoshka", "exact"], default="matryoshka")
    p.add_argument("--shortlist-m", type=int, default=0)
    p.add_argument("--kv-mode", choices=["rht2", "dense"], default="rht2")
    p.add_argument("--kernel", choices=["hybrid", "fp32"], default="hybrid")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--rep-penalty", type=float, default=1.0)
    p.add_argument("--chat", action="store_true", help="Wrap prompts with SFT chat template (<user>\\n...\\n<bot>\\n)")
    p.add_argument("--prompt", default=None)
    args = p.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    nl_id = tok.encode("\n").ids[0]
    bin_path = os.path.join(here, "drishi_v09")

    if args.prompt is not None:
        run_once(bin_path, args, tok, args.prompt, nl_id)
        return

    kind = "SFT Chat" if args.chat else "Base Completion"
    print(f"Drishiシ v0.9 Interactive {kind} | model={os.path.basename(args.model)} | mode={args.mode} head={args.head} kv={args.kv_mode} kern={args.kernel} T={args.threads}")
    print("Commands: /chat on|off | /mode cutie|lite | /head matryoshka|exact | /kv rht2|dense | /temp <f> | /rp <f> | /tokens <n> | /quit\n")
    while True:
        try:
            line = input(f"[{'chat' if args.chat else 'raw'}|{args.mode}|{args.head}|{args.kv_mode}] > ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        s = line.strip()
        if not s:
            continue
        if s in ("/quit", "/exit", "exit"):
            break
        if s.startswith("/chat "):
            v = s.split(None, 1)[1].strip().lower()
            args.chat = v in ("on", "1", "true", "yes")
            print(f"-> chat={args.chat}")
            continue
        if s.startswith("/rp "):
            args.rep_penalty = float(s.split(None, 1)[1].strip())
            print(f"-> rep_penalty={args.rep_penalty}")
            continue
        if s.startswith("/mode "):
            v = s.split(None, 1)[1].strip()
            if v in ("cutie", "lite"):
                args.mode = v
                print(f"-> mode={args.mode}")
            continue
        if s.startswith("/head "):
            v = s.split(None, 1)[1].strip()
            if v in ("matryoshka", "exact"):
                args.head = v
                print(f"-> head={args.head}")
            continue
        if s.startswith("/kv "):
            v = s.split(None, 1)[1].strip()
            if v in ("rht2", "dense"):
                args.kv_mode = v
                print(f"-> kv_mode={args.kv_mode}")
            continue
        if s.startswith("/temp "):
            args.temp = float(s.split(None, 1)[1].strip())
            print(f"-> temp={args.temp}")
            continue
        if s.startswith("/tokens "):
            args.max_new = int(s.split(None, 1)[1].strip())
            print(f"-> max_new={args.max_new}")
            continue
        run_once(bin_path, args, tok, line, nl_id)
        print()


if __name__ == "__main__":
    main()
