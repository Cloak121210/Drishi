#!/usr/bin/env python3
"""Prepare Drishi v0.4 BPE tokenizer and flat uint16 memmap token binaries.

Special tokens:
  0: <pad>
  1: <eos>   (inserted at raw newline boundaries to teach clean turn termination)
  2: <user>
  3: <bot>
  4: <nl>    (normalized from ' <nl> ' so '<nl>  <nl>' becomes two consecutive <nl> tokens)

Note: Uses HuggingFace `tokenizers` (Rust-backed) with ByteLevel BPE so there are
zero <unk> tokens and full UTF-8 reversibility.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Iterator, List

import numpy as np
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: List[str] = ["<pad>", "<eos>", "<user>", "<bot>", "<nl>"]
PAD_ID = 0
EOS_ID = 1
USER_ID = 2
BOT_ID = 3
NL_ID = 4

_RE_NL_PAD = re.compile(r" ?<nl> ?")
_RE_USER_PAD = re.compile(r" ?<user> ?")
_RE_BOT_PAD = re.compile(r" ?<bot> ?")


def normalize_text(text: str) -> str:
    """Normalize padding spaces around structural tags without collapsing double tags.

    Examples:
      'a. <nl>  <nl> b' -> 'a.<nl><nl>b'
      '<user> hi <bot> ok' -> '<user>hi<bot>ok'
    """
    text = _RE_NL_PAD.sub("<nl>", text)
    text = _RE_USER_PAD.sub("<user>", text)
    text = _RE_BOT_PAD.sub("<bot>", text)
    return text


def detokenize_display(text: str) -> str:
    """Convert normalized structural tags back to readable text for CLI display."""
    return (
        text.replace("<nl>", "\n")
        .replace("<user>", "\n<user> ")
        .replace("<bot>", "\n<bot> ")
    )


def tokenizer_uses_legacy_nl(tok) -> bool:
    """True only for legacy v0.4/v0.6 tokenizers that encode newlines as special `<nl>`."""
    try:
        return tok.token_to_id("<nl>") is not None
    except Exception:
        return False


def format_prompt_for_tokenizer(tok, text: str) -> str:
    """Normalize legacy `<nl>`/`<user>`/`<bot>` spacing only when the tokenizer defines `<nl>`."""
    return normalize_text(text) if tokenizer_uses_legacy_nl(tok) else text


def decode_for_tokenizer(tok, text: str) -> str:
    """Apply legacy `<nl>` display expansion only for tokenizers that define `<nl>`."""
    return detokenize_display(text) if tokenizer_uses_legacy_nl(tok) else text


def iter_normalized_lines(path: str, chunk_lines: int = 2000) -> Iterator[List[str]]:
    """Stream normalized non-empty lines for tokenizer training (low RAM)."""
    buf: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if not s:
                continue
            buf.append(normalize_text(s))
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
    if buf:
        yield buf


def build_tokenizer(train_path: str, vocab_size: int, min_freq: int = 2) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    special_added = [
        AddedToken(t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
        for t in SPECIAL_TOKENS
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_freq,
        special_tokens=special_added,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter_normalized_lines(train_path), trainer=trainer)

    # Sanity-check exact special token IDs
    for expected_id, name in enumerate(SPECIAL_TOKENS):
        actual = tok.token_to_id(name)
        if actual != expected_id:
            raise RuntimeError(f"Special token {name} got id={actual}, expected {expected_id}")

    return tok


def encode_to_bin(
    tok: Tokenizer,
    src_path: str,
    dst_path: str,
    dtype: np.dtype = np.dtype("<u2"),
    batch_lines: int = 1024,
) -> dict:
    """Stream-encode text file into flat binary memmap token array with <eos> per line."""
    raw_bytes = os.path.getsize(src_path)
    total_tokens = 0
    total_docs = 0
    total_nl = 0
    double_nl = 0
    eos_id = EOS_ID
    freq = np.zeros(tok.get_vocab_size(), dtype=np.int64)

    buf: List[str] = []
    with open(src_path, "r", encoding="utf-8", errors="replace") as fin, open(dst_path, "wb") as fout:

        def flush(lines: List[str]) -> None:
            nonlocal total_tokens, total_docs, total_nl, double_nl, freq
            encs = tok.encode_batch(lines)
            out_ids: List[int] = []
            for enc in encs:
                ids = enc.ids
                total_docs += 1
                prev_nl = False
                for tid in ids:
                    if tid == NL_ID:
                        total_nl += 1
                        if prev_nl:
                            double_nl += 1
                        prev_nl = True
                    else:
                        prev_nl = False
                out_ids.extend(ids)
                out_ids.append(eos_id)
            arr = np.asarray(out_ids, dtype=dtype)
            arr.tofile(fout)
            freq += np.bincount(arr, minlength=freq.shape[0])
            total_tokens += int(arr.size)

        for line in fin:
            s = line.rstrip("\r\n")
            if not s:
                continue
            buf.append(normalize_text(s))
            if len(buf) >= batch_lines:
                flush(buf)
                buf = []
        if buf:
            flush(buf)

    bytes_per_tok = raw_bytes / max(total_tokens, 1)
    return {
        "src_path": os.path.abspath(src_path),
        "bin_path": os.path.abspath(dst_path),
        "raw_utf8_bytes": int(raw_bytes),
        "num_tokens": int(total_tokens),
        "num_docs": int(total_docs),
        "bytes_per_tok": float(bytes_per_tok),
        "count_nl": int(total_nl),
        "count_double_nl": int(double_nl),
        "dtype": str(dtype),
        "freq": freq,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Drishi v0.4 BPE tokenizer and binary memmap data")
    parser.add_argument("--train", required=True, help="Path to Drishi_train_v1.txt")
    parser.add_argument("--val", required=True, help="Path to Drishi_val_v1.txt")
    parser.add_argument("--out-dir", default="drishi/v4/data", help="Output directory")
    parser.add_argument("--vocab-size", type=int, default=16384, help="BPE vocab size (default 16384)")
    parser.add_argument("--min-freq", type=int, default=2, help="BPE min pair frequency")
    parser.add_argument("--reuse-tokenizer", default=None, help="Reuse existing tokenizer.json")
    args = parser.parse_args()

    if args.vocab_size > 65535:
        raise ValueError("vocab_size > 65535 requires uint32 bins (uint16 format assumed)")

    os.makedirs(args.out_dir, exist_ok=True)
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    train_bin = os.path.join(args.out_dir, "train.bin")
    val_bin = os.path.join(args.out_dir, "val.bin")
    freq_path = os.path.join(args.out_dir, "token_freq.npy")
    meta_path = os.path.join(args.out_dir, "meta.json")

    t0 = time.perf_counter()
    if args.reuse_tokenizer:
        print(f"[Prep] Loading tokenizer: {args.reuse_tokenizer}")
        tok = Tokenizer.from_file(args.reuse_tokenizer)
        if args.reuse_tokenizer != tok_path:
            tok.save(tok_path)
    else:
        print(f"[Prep] Training ByteLevel BPE (vocab={args.vocab_size}, min_freq={args.min_freq})...")
        tok = build_tokenizer(args.train, args.vocab_size, min_freq=args.min_freq)
        tok.save(tok_path)
        print(f"[Prep] Saved tokenizer: {tok_path} (actual vocab={tok.get_vocab_size()}) in {time.perf_counter()-t0:.1f}s")

    # Verify double-<nl> preservation & round-trip sanity
    probe = "<user> Hi! <bot> Line 1 <nl>  <nl> Line 2 <nl> End"
    norm_probe = normalize_text(probe)
    probe_ids = tok.encode(norm_probe).ids
    assert [t for t in probe_ids if t == NL_ID].__len__() == 3, f"Expected 3 <nl> tokens, got {probe_ids}"
    # Check two consecutive NL_IDs exist
    has_double = any(probe_ids[i] == NL_ID and probe_ids[i + 1] == NL_ID for i in range(len(probe_ids) - 1))
    assert has_double, f"Double <nl> collapsed! ids={probe_ids}"
    print(f"[Prep] Probe OK: {probe!r} -> {probe_ids} (double <nl> preserved)")

    t1 = time.perf_counter()
    print(f"[Prep] Encoding train -> {train_bin}")
    tr_stats = encode_to_bin(tok, args.train, train_bin)
    freq = tr_stats.pop("freq")
    np.save(freq_path, freq)
    print(
        f"  train: {tr_stats['num_tokens']:,} toks | {tr_stats['num_docs']:,} docs | "
        f"{tr_stats['bytes_per_tok']:.3f} B/tok | <nl>={tr_stats['count_nl']:,} "
        f"(double={tr_stats['count_double_nl']:,}) | {time.perf_counter()-t1:.1f}s"
    )

    t2 = time.perf_counter()
    print(f"[Prep] Encoding val -> {val_bin}")
    va_stats = encode_to_bin(tok, args.val, val_bin)
    va_stats.pop("freq")
    print(
        f"  val  : {va_stats['num_tokens']:,} toks | {va_stats['num_docs']:,} docs | "
        f"{va_stats['bytes_per_tok']:.3f} B/tok | <nl>={va_stats['count_nl']:,} "
        f"(double={va_stats['count_double_nl']:,}) | {time.perf_counter()-t2:.1f}s"
    )

    # Zipf stats for Hot-128 bucket justification
    order = np.argsort(-freq)
    top128_cov = 100.0 * float(np.sum(freq[order[:128]])) / max(int(np.sum(freq)), 1)
    dead_toks = int(np.sum(freq == 0))
    rare_toks = int(np.sum(freq < 5))
    print(
        f"[Prep] Vocab stats: top-128 coverage={top128_cov:.2f}% | "
        f"zero-freq={dead_toks} | <5 hits={rare_toks}"
    )

    meta = {
        "version": 4,
        "vocab_size": int(tok.get_vocab_size()),
        "special_tokens": {t: i for i, t in enumerate(SPECIAL_TOKENS)},
        "tokenizer_path": os.path.abspath(tok_path),
        "freq_path": os.path.abspath(freq_path),
        "train": tr_stats,
        "val": va_stats,
        "top128_coverage_pct": top128_cov,
        "zero_freq_tokens": dead_toks,
        "rare_lt5_tokens": rare_toks,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Prep] Wrote metadata: {meta_path}")


if __name__ == "__main__":
    main()
