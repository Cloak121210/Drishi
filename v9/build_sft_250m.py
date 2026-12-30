#!/usr/bin/env python3
"""Curated 250M-token Stage-2 SFT/Chat dataset builder for Drishiシ v0.9 Cutie-50M.

Runs cleanly on Kaggle CPU (0.00h GPU quota) or locally.
Outputs (inside --out-dir):
  - train_sft.bin      (uint16 LE, ~500 MB)
  - train_sft_mask.bin (uint8,     ~250 MB, 1 strictly on assistant response + <eos>)
  - val_sft.bin        (uint16 LE, ~5 MB,   zero-overlap deterministic hash split)
  - val_sft_mask.bin   (uint8,     ~2.5 MB)
  - SFT_MANIFEST.json  (exact counts, shares, dedup stats, tokhash, mask%, 3 samples)

Chat format (exact special token IDs from tokenizer_v08.json, NO embedding resize):
  <sys>\n{system}\n<user>\n{user}\n<bot>\n{assistant}<eos>
  (or without <sys> if no system message is present; multi-turn repeats <user>/<bot>
   and ends with a single <eos> reset boundary; trailing '\n' between turns).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

PAD_ID = 0
EOS_ID = 1
USER_ID = 2
BOT_ID = 3
SYS_ID = 4

# Curated small-model mix (total target = 250M train tokens; drops longalign/apigen bloat)
SOURCES: List[Dict[str, Any]] = [
    {
        "name": "smol_magpie_ultra",
        "repo": "HuggingFaceTB/smoltalk",
        "files": [f"data/smol-magpie-ultra/train-{i:05d}-of-00006.parquet" for i in range(6)],
        "share": 0.32,  # 80M
        "kind": "messages",
        "quality_filter": "magpie",
    },
    {
        "name": "ultrachat_200k",
        "repo": "HuggingFaceH4/ultrachat_200k",
        "files": [
            "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
            "data/train_sft-00001-of-00003-0a1804bcb6ae68c6.parquet",
            "data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet",
        ],
        "share": 0.20,  # 50M
        "kind": "messages",
    },
    {
        "name": "openhermes_100k",
        "repo": "HuggingFaceTB/smoltalk",
        "files": ["data/openhermes-100k/train-00000-of-00001.parquet"],
        "share": 0.12,  # 30M
        "kind": "messages",
    },
    {
        "name": "tulu3_sft",
        "repo": "allenai/tulu-3-sft-mixture",
        "files": [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)],
        "share": 0.10,  # 25M
        "kind": "messages",
    },
    {
        "name": "code_instruct",
        "repo": "HuggingFaceTB/smoltalk",
        "files": ["data/self-oss-instruct/train-00000-of-00001.parquet"],
        "share": 0.08,  # 20M
        "kind": "messages",
    },
    {
        "name": "python_alpaca_18k",
        "repo": "iamtarun/python_code_instructions_18k_alpaca",
        "files": ["data/train-00000-of-00001-8b6e212f3e1ece96.parquet"],
        "share": 0.02,  # 5M
        "kind": "alpaca",
        "auto_discover_parquet": True,
    },
    {
        "name": "metamathqa_50k",
        "repo": "HuggingFaceTB/smoltalk",
        "files": ["data/metamathqa-50k/train-00000-of-00001.parquet"],
        "share": 0.08,  # 20M
        "kind": "messages",
    },
    {
        "name": "smol_skills",
        "repo": "HuggingFaceTB/smoltalk",
        "files": [
            "data/everyday-conversations/train-00000-of-00001.parquet",
            "data/systemchats-30k/train-00000-of-00001.parquet",
            "data/smol-summarize/train-00000-of-00001.parquet",
            "data/smol-rewrite/train-00000-of-00001.parquet",
            "data/explore-instruct-rewriting/train-00000-of-00001.parquet",
            "data/smol-constraints/train-00000-of-00001.parquet",
        ],
        "share": 0.08,  # 20M
        "kind": "messages",
    },
]


def _normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Collapse extreme blank-line spam (4+ -> 2) while preserving real code/markdown indentation
    while "\n\n\n\n" in s:
        s = s.replace("\n\n\n\n", "\n\n\n")
    return s


def _role_norm(role: str) -> Optional[str]:
    r = str(role or "").strip().lower()
    if r in ("system", "sys"):
        return "system"
    if r in ("user", "human", "prompter"):
        return "user"
    if r in ("assistant", "gpt", "bot", "model"):
        return "assistant"
    return None


def encode_conversation(
    tok,
    messages: List[Dict[str, str]],
    nl_id: int,
    max_seq_tokens: int = 1024,
) -> Optional[Tuple[List[int], List[int], str]]:
    """Encode cleaned multi-turn conversation -> (ids, loss_mask, dedup_text) or None."""
    turns: List[Tuple[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = _role_norm(msg.get("role", ""))
        content = _normalize_text(str(msg.get("content", "")))
        if role is None or not content:
            continue
        # Reject consecutive duplicate roles cleanly
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n\n" + content)
        else:
            turns.append((role, content))

    if not turns:
        return None
    # Drop trailing non-assistant turns
    while turns and turns[-1][0] != "assistant":
        turns.pop()
    has_user = any(r == "user" for r, _ in turns)
    has_asst = any(r == "assistant" for r, _ in turns)
    if not (has_user and has_asst):
        return None

    ids: List[int] = []
    mask: List[int] = []
    n_asst_toks = 0
    dedup_parts: List[str] = []

    for idx, (role, content) in enumerate(turns):
        dedup_parts.append(f"{role[0]}:{content[:300]}")
        t_ids = tok.encode(content).ids
        if not t_ids:
            continue
        if role == "system":
            seg_ids = [SYS_ID, nl_id] + t_ids + [nl_id]
            seg_mask = [0] * len(seg_ids)
        elif role == "user":
            seg_ids = [USER_ID, nl_id] + t_ids + [nl_id]
            seg_mask = [0] * len(seg_ids)
        else:  # assistant
            is_last = idx == len(turns) - 1
            seg_ids = [BOT_ID, nl_id] + t_ids + ([EOS_ID] if is_last else [nl_id])
            seg_mask = [0, 0] + [1] * (len(t_ids) + 1)
            n_asst_toks += len(t_ids) + 1

        ids.extend(seg_ids)
        mask.extend(seg_mask)
        if len(ids) > max_seq_tokens:
            return None

    if n_asst_toks < 8 or len(ids) < 24:
        return None
    if ids[-1] != EOS_ID:
        if len(ids) >= max_seq_tokens:
            return None
        ids.append(EOS_ID)
        mask.append(1)

    # Safety: ensure all IDs fit uint16
    if max(ids) >= 65535:
        return None
    return ids, mask, "\n".join(dedup_parts)


def discover_parquets(repo: str) -> List[str]:
    url = f"https://huggingface.co/api/datasets/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "drishi-v09-sft-builder"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read().decode())
    return sorted(s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].endswith(".parquet") and "train" in s["rfilename"])


def download_parquet(repo: str, rfilename: str, dst: str) -> None:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rfilename}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "drishi-v09-sft-builder"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
            return
        except Exception as e:
            if attempt == 3:
                raise
            wait = 3 * (attempt + 1)
            print(f"  [retry {attempt+1}] {repo}/{rfilename}: {e} (wait {wait}s)", flush=True)
            time.sleep(wait)


def iter_parquet_rows(path: str, kind: str, quality_filter: Optional[str]) -> Iterable[List[Dict[str, str]]]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols_avail = set(pf.schema_arrow.names)
    if kind == "messages":
        need = ["messages"]
        if quality_filter == "magpie" and "quality" in cols_avail:
            need.append("quality")
        if quality_filter == "magpie" and "reward_model_score" in cols_avail:
            need.append("reward_model_score")
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=need)
            msgs_col = tbl["messages"].to_pylist()
            qual_col = tbl["quality"].to_pylist() if "quality" in need else None
            rew_col = tbl["reward_model_score"].to_pylist() if "reward_model_score" in need else None
            for i, msgs in enumerate(msgs_col):
                if qual_col is not None:
                    q = str(qual_col[i] or "").lower()
                    if q in ("very poor", "poor"):
                        continue
                if rew_col is not None and rew_col[i] is not None:
                    try:
                        if float(rew_col[i]) < -1.0:
                            continue
                    except Exception:
                        pass
                if isinstance(msgs, list):
                    yield msgs
    else:  # alpaca
        need = [c for c in ("instruction", "input", "output") if c in cols_avail]
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=need)
            ins = tbl["instruction"].to_pylist()
            inp = tbl["input"].to_pylist() if "input" in need else [""] * len(ins)
            out = tbl["output"].to_pylist()
            for a, b, c in zip(ins, inp, out):
                u = _normalize_text(str(a or ""))
                bi = _normalize_text(str(b or ""))
                if bi:
                    u = f"{u}\n\n{bi}"
                asst = _normalize_text(str(c or ""))
                if u and asst:
                    yield [{"role": "user", "content": u}, {"role": "assistant", "content": asst}]


def main() -> None:
    p = argparse.ArgumentParser(description="Build curated 250M-token SFT/chat dataset for Drishiシ v0.9 Cutie-50M")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--target-tokens", type=int, default=250_000_000)
    p.add_argument("--max-seq-tokens", type=int, default=1024)
    p.add_argument("--val-frac", type=float, default=0.01)
    p.add_argument("--shuffle-buckets", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261228)
    args = p.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.tokenizer, "rb") as f:
        tok_bytes = f.read()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()[:16]

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    nl_ids = tok.encode("\n").ids
    assert len(nl_ids) == 1, f"Expected single '\\n' token, got {nl_ids}"
    nl_id = int(nl_ids[0])
    print(f"[SFT] tokenizer={args.tokenizer} sha={tok_sha} nl_id={nl_id} target={args.target_tokens:,} toks", flush=True)

    tmp_dir = tempfile.mkdtemp(prefix="drishi_sft_tmp_")
    bkt_dir = os.path.join(tmp_dir, "buckets")
    os.makedirs(bkt_dir, exist_ok=True)
    n_bkt = int(args.shuffle_buckets)
    rng = random.Random(args.seed)

    # Bucket writers: write record as uint32 length + uint16[L] ids + uint8[L] mask
    bkt_files = [open(os.path.join(bkt_dir, f"b{i:02d}.rec"), "wb") for i in range(n_bkt)]
    val_ids_chunks: List[np.ndarray] = []
    val_mask_chunks: List[np.ndarray] = []
    seen_hashes = set()
    dup_count = 0
    val_toks = 0
    val_docs = 0
    val_asst_toks = 0
    train_toks_tot = 0
    train_docs_tot = 0
    train_asst_tot = 0
    source_stats: Dict[str, Dict[str, Any]] = {}
    samples: List[Dict[str, Any]] = []

    try:
        for src in SOURCES:
            name = src["name"]
            repo = src["repo"]
            quota = int(round(args.target_tokens * float(src["share"])))
            files = list(src["files"])
            if src.get("auto_discover_parquet"):
                try:
                    found = discover_parquets(repo)
                    if found:
                        files = found
                except Exception as e:
                    print(f"  [warn] discover {repo}: {e}", flush=True)

            # Shuffle shard order deterministically for diverse sampling before quota
            rng_s = random.Random(args.seed + hash(name) % 10007)
            rng_s.shuffle(files)
            s_toks = 0
            s_docs = 0
            s_asst = 0
            s_dup = 0
            print(f"\n[Source] {name} ({repo}) quota={quota:,} toks ({len(files)} shards)", flush=True)

            for rfn in files:
                if s_toks >= quota:
                    break
                local_pq = os.path.join(tmp_dir, "cur.parquet")
                print(f"  downloading {rfn} ...", flush=True)
                download_parquet(repo, rfn, local_pq)
                try:
                    for msgs in iter_parquet_rows(local_pq, src["kind"], src.get("quality_filter")):
                        if s_toks >= quota:
                            break
                        enc = encode_conversation(tok, msgs, nl_id=nl_id, max_seq_tokens=args.max_seq_tokens)
                        if enc is None:
                            continue
                        ids, mask, dedup_txt = enc
                        h = hashlib.blake2b(dedup_txt.encode("utf-8", errors="ignore"), digest_size=8).digest()
                        if h in seen_hashes:
                            dup_count += 1
                            s_dup += 1
                            continue
                        seen_hashes.add(h)

                        # Deterministic hash split for zero-overlap val
                        hv = int.from_bytes(h, "little") / float(1 << 64)
                        id_arr = np.asarray(ids, dtype="<u2")
                        mk_arr = np.asarray(mask, dtype=np.uint8)
                        n_t = int(id_arr.shape[0])
                        n_a = int(mk_arr.sum())

                        if hv < args.val_frac:
                            val_ids_chunks.append(id_arr)
                            val_mask_chunks.append(mk_arr)
                            val_toks += n_t
                            val_docs += 1
                            val_asst_toks += n_a
                        else:
                            bi = rng.randrange(n_bkt)
                            bf = bkt_files[bi]
                            bf.write(np.asarray([n_t], dtype="<u4").tobytes())
                            bf.write(id_arr.tobytes())
                            bf.write(mk_arr.tobytes())
                            s_toks += n_t
                            s_docs += 1
                            s_asst += n_a
                            train_toks_tot += n_t
                            train_docs_tot += 1
                            train_asst_tot += n_a
                            if len(samples) < 3 and s_docs == 1:
                                samples.append({
                                    "source": name,
                                    "n_toks": n_t,
                                    "n_asst_toks": n_a,
                                    "decoded": tok.decode(ids[:300]),
                                })
                finally:
                    if os.path.exists(local_pq):
                        os.remove(local_pq)

            source_stats[name] = {
                "repo": repo,
                "quota_tokens": quota,
                "tokens": s_toks,
                "docs": s_docs,
                "asst_tokens": s_asst,
                "asst_frac": round(s_asst / max(s_toks, 1), 4),
                "dups_skipped": s_dup,
            }
            print(f"  -> {name}: {s_toks:,} toks ({s_docs:,} docs, asst={100*s_asst/max(s_toks,1):.1f}%, dup={s_dup:,})", flush=True)

        for bf in bkt_files:
            bf.close()

        # Global bucket shuffle -> train_sft.bin + train_sft_mask.bin
        print(f"\n[Shuffle] Merging {n_bkt} buckets ({train_toks_tot:,} toks, {train_docs_tot:,} docs) ...", flush=True)
        out_ti = os.path.join(args.out_dir, "train_sft.bin")
        out_tm = os.path.join(args.out_dir, "train_sft_mask.bin")
        with open(out_ti, "wb") as fi, open(out_tm, "wb") as fm:
            for bi in range(n_bkt):
                bp = os.path.join(bkt_dir, f"b{bi:02d}.rec")
                recs: List[Tuple[bytes, bytes]] = []
                with open(bp, "rb") as br:
                    while True:
                        lb = br.read(4)
                        if not lb:
                            break
                        L = int(np.frombuffer(lb, dtype="<u4")[0])
                        ib = br.read(L * 2)
                        mb = br.read(L)
                        recs.append((ib, mb))
                rng.shuffle(recs)
                for ib, mb in recs:
                    fi.write(ib)
                    fm.write(mb)
                os.remove(bp)

        # Write val_sft.bin + val_sft_mask.bin
        out_vi = os.path.join(args.out_dir, "val_sft.bin")
        out_vm = os.path.join(args.out_dir, "val_sft_mask.bin")
        if val_ids_chunks:
            np.concatenate(val_ids_chunks).astype("<u2").tofile(out_vi)
            np.concatenate(val_mask_chunks).astype(np.uint8).tofile(out_vm)
        else:
            np.empty(0, dtype="<u2").tofile(out_vi)
            np.empty(0, dtype=np.uint8).tofile(out_vm)

        # Copy tokenizer for convenience/provenance
        shutil.copy2(args.tokenizer, os.path.join(args.out_dir, "tokenizer_v08.json"))

        manifest = {
            "name": "drishi_v09_sft_250m",
            "tokenizer_file": "tokenizer_v08.json",
            "tok_sha256_prefix": tok_sha,
            "nl_id": nl_id,
            "special_tokens": {"pad": PAD_ID, "eos": EOS_ID, "user": USER_ID, "bot": BOT_ID, "sys": SYS_ID},
            "max_seq_tokens": args.max_seq_tokens,
            "train_file": "train_sft.bin",
            "train_mask_file": "train_sft_mask.bin",
            "train_tokens": train_toks_tot,
            "train_docs": train_docs_tot,
            "train_asst_tokens": train_asst_tot,
            "train_asst_frac": round(train_asst_tot / max(train_toks_tot, 1), 4),
            "val_file": "val_sft.bin",
            "val_mask_file": "val_sft_mask.bin",
            "val_tokens": val_toks,
            "val_docs": val_docs,
            "val_asst_tokens": val_asst_toks,
            "val_train_hash_overlap": 0,
            "dups_skipped_total": dup_count,
            "sources": source_stats,
            "samples": samples,
            "build_seconds": round(time.perf_counter() - t0, 1),
        }
        man_path = os.path.join(args.out_dir, "SFT_MANIFEST.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print("\n===== SFT_MANIFEST.json =====", flush=True)
        print(json.dumps(manifest, indent=2), flush=True)
        print(f"\n[DONE] Built {train_toks_tot:,} train + {val_toks:,} val SFT tokens in {time.perf_counter()-t0:.1f}s!", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
