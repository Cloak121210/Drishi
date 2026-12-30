from __future__ import annotations

import argparse
import codecs
import struct
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

from drishi_format import DrishiMappedModel

RMS_EPS = np.float32(1e-6)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0.0
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (np.float32(1.0) + ez)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def sample_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    temp: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    if temp <= 0.0:
        return int(np.argmax(logits))

    scaled = logits.astype(np.float64) / float(temp)
    vocab = scaled.shape[0]

    if 0 < top_k < vocab:
        keep_idx = np.argpartition(scaled, -top_k)[-top_k:]
        masked = np.full(vocab, -np.inf, dtype=np.float64)
        masked[keep_idx] = scaled[keep_idx]
        scaled = masked

    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, vocab))
        keep = order[:cutoff]
        filtered = np.zeros(vocab, dtype=np.float64)
        filtered[keep] = probs[keep]
        probs = filtered / np.sum(filtered)

    # Guard against tiny floating-point sum drift for rng.choice
    probs /= np.sum(probs)
    return int(rng.choice(vocab, p=probs))


class DrishiEngine:
    def __init__(self, model: DrishiMappedModel) -> None:
        self.model = model
        h = model.hdr
        self.state = np.zeros((h.L, h.d), dtype=np.float32)
        self.bit_shifts = np.arange(h.B, dtype=np.uint32)

    def reset(self) -> None:
        self.state.fill(0.0)

    def forward_step(
        self, token: int, active_k: int
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Run one byte token through Stages A-D.

        Returns (logits[vocab], active_indices[L, active_k], sparse_bytes_read).
        """
        m = self.model
        h = m.hdr
        if active_k <= 0 or active_k > h.K_max:
            raise ValueError(f"active_k must be in [1, {h.K_max}]")

        x_curr = np.array(m.emb[token], dtype=np.float32, copy=True)
        inv_sqrt_k = np.float32(1.0 / np.sqrt(float(active_k)))
        indices = np.empty((h.L, active_k), dtype=np.uint32)
        sparse_bytes = 0

        for l in range(h.L):
            # Stage A: Rotary-Decay State Mixer
            s_l = self.state[l]
            s0 = s_l[0::2]
            s1 = s_l[1::2]
            s_rot = np.empty_like(s_l)
            s_rot[0::2] = s0 * m.rope_cos - s1 * m.rope_sin
            s_rot[1::2] = s0 * m.rope_sin + s1 * m.rope_cos
            lam = sigmoid(m.w_decay[l])
            s_new = lam * s_rot + (np.float32(1.0) - lam) * x_curr
            self.state[l] = s_new

            # Stage B: Centering + Weightless RMSNorm
            centered = s_new - m.mu[l]
            inv_rms_s = np.float32(
                1.0 / np.sqrt(np.mean(centered * centered, dtype=np.float32) + RMS_EPS)
            )
            s_tilde = centered * inv_rms_s

            # Stage C: Fixed SimHash Compasses + Sparse Micro-Block FFN
            acc = np.zeros(h.d, dtype=np.float32)
            for k in range(active_k):
                dots = m.compass[l, k] @ s_tilde
                bits = (dots > m.tau[l, k]).astype(np.uint32)
                idx = int(np.sum(bits << self.bit_shifts))
                indices[l, k] = idx

                U, VT = m.get_block(l, k, idx)
                sparse_bytes += m.lo.block_bytes
                pre = U @ s_tilde
                act = silu(pre)
                acc += act @ VT

            g = sigmoid(m.w_gate[l] * s_tilde + m.b_gate[l])
            dx = silu(acc * inv_sqrt_k) * g

            # Stage D: Anti-Thrashing Residual Chaining
            inv_rms_dx = np.float32(
                1.0 / np.sqrt(np.mean(dx * dx, dtype=np.float32) + RMS_EPS)
            )
            x_curr = x_curr + m.gamma[l] * (dx * inv_rms_dx)

        inv_rms_f = np.float32(
            1.0 / np.sqrt(np.mean(x_curr * x_curr, dtype=np.float32) + RMS_EPS)
        )
        xf = (x_curr * inv_rms_f) * m.norm_final_w
        logits = m.w_head @ xf
        return logits, indices, sparse_bytes


def run_parity(model_path: str, ref_path: str, tol: float = 1e-5) -> int:
    with open(ref_path, "rb") as f:
        data = f.read()

    pos = 0
    magic, seq_len, num_modes = struct.unpack_from("<4sII", data, pos)
    pos += 12
    if magic != b"DPAR":
        raise ValueError("Invalid parity reference file")

    tokens = np.frombuffer(data, dtype=np.uint8, count=seq_len, offset=pos)
    pos += seq_len
    prompt_str = bytes(tokens).decode("utf-8", errors="replace")

    with DrishiMappedModel(model_path) as model:
        h = model.hdr
        print(
            f"[Py] Loaded {model_path} | d={h.d} L={h.L} B={h.B} "
            f"K_max={h.K_max} m={h.m} | prompt={prompt_str!r}"
        )
        engine = DrishiEngine(model)
        all_ok = True

        for _ in range(num_modes):
            (k_mode,) = struct.unpack_from("<I", data, pos)
            pos += 4

            n_idx = seq_len * h.L * k_mode
            ref_idx = np.frombuffer(data, dtype="<u4", count=n_idx, offset=pos).reshape(
                seq_len, h.L, k_mode
            )
            pos += n_idx * 4

            n_log = seq_len * h.vocab
            ref_logits = np.frombuffer(data, dtype="<f4", count=n_log, offset=pos).reshape(
                seq_len, h.vocab
            )
            pos += n_log * 4

            (min_margin,) = struct.unpack_from("<f", data, pos)
            pos += 4

            engine.reset()
            got_idx = np.empty_like(ref_idx)
            got_logits = np.empty_like(ref_logits)
            total_sparse_bytes = 0

            for t, tok in enumerate(tokens):
                logits, idxs, s_bytes = engine.forward_step(int(tok), k_mode)
                got_idx[t] = idxs
                got_logits[t] = logits
                total_sparse_bytes += s_bytes

            idx_mismatches = int(np.sum(got_idx != ref_idx))
            diff = np.abs(got_logits - ref_logits)
            max_err = float(np.max(diff))
            mean_err = float(np.mean(diff))
            kb_per_tok = (total_sparse_bytes / max(seq_len, 1)) / 1024.0
            pct_godown = 100.0 * (total_sparse_bytes / max(seq_len, 1)) / model.lo.blocks_raw_bytes

            passed = (idx_mismatches == 0) and (max_err < tol)
            all_ok = all_ok and passed
            status = "PASS" if passed else "FAIL"
            print(
                f"[Parity K={k_mode}] {status} | idx_mismatch={idx_mismatches}/{n_idx} "
                f"| max_err={max_err:.3e} | mean_err={mean_err:.3e} "
                f"| min|dot-tau|={min_margin:.3e} "
                f"| sparse_read={kb_per_tok:.1f} KB/tok ({pct_godown:.2f}%)"
            )

        return 0 if all_ok else 1


def stream_generate(
    engine: DrishiEngine,
    prompt: str,
    active_k: int,
    n_tokens: int,
    temp: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
    print_stream: bool = True,
) -> dict:
    prompt_bytes = prompt.encode("utf-8")
    if not prompt_bytes:
        raise ValueError("Prompt cannot be empty")

    sparse_total = 0
    seen_buckets = [set() for _ in range(engine.model.hdr.L)]
    last_idx: Optional[np.ndarray] = None
    logits: Optional[np.ndarray] = None

    for b in prompt_bytes:
        logits, idxs, s_bytes = engine.forward_step(b, active_k)
        sparse_total += s_bytes
        last_idx = idxs
        for l in range(engine.model.hdr.L):
            for k in range(active_k):
                seen_buckets[l].add((k, int(idxs[l, k])))

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    generated = bytearray()
    if print_stream:
        sys.stdout.write(prompt)
        sys.stdout.flush()

    t0 = time.perf_counter()
    assert logits is not None
    for _ in range(n_tokens):
        next_tok = sample_token(logits, rng, temp=temp, top_k=top_k, top_p=top_p)
        generated.append(next_tok)
        if print_stream:
            chunk = decoder.decode(bytes([next_tok]), final=False)
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()

        logits, idxs, s_bytes = engine.forward_step(next_tok, active_k)
        sparse_total += s_bytes
        last_idx = idxs
        for l in range(engine.model.hdr.L):
            for k in range(active_k):
                seen_buckets[l].add((k, int(idxs[l, k])))

    dt = time.perf_counter() - t0
    if print_stream:
        tail = decoder.decode(b"", final=True)
        if tail:
            sys.stdout.write(tail)
        sys.stdout.write("\n")
        sys.stdout.flush()

    total_steps = len(prompt_bytes) + n_tokens
    kb_per_tok = (sparse_total / max(total_steps, 1)) / 1024.0
    ms_per_tok = (dt * 1000.0) / max(n_tokens, 1)
    tok_per_s = n_tokens / max(dt, 1e-9)
    pct_godown = 100.0 * (sparse_total / max(total_steps, 1)) / engine.model.lo.blocks_raw_bytes

    return {
        "text": generated.decode("utf-8", errors="replace"),
        "active_k": active_k,
        "ms_per_tok": ms_per_tok,
        "tok_per_s": tok_per_s,
        "kb_per_tok": kb_per_tok,
        "pct_godown": pct_godown,
        "unique_per_layer": [len(s) for s in seen_buckets],
        "last_idx": last_idx,
    }


def run_generate(
    model_path: str,
    prompt: str,
    k_mode: int,
    n_tokens: int,
    temp: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    with DrishiMappedModel(model_path) as model:
        engine = DrishiEngine(model)
        stats = stream_generate(
            engine, prompt, k_mode, n_tokens, temp, top_k, top_p, rng, print_stream=True
        )
        print(
            f"[Drishi シ K={k_mode}] {stats['ms_per_tok']:.2f} ms/tok ({stats['tok_per_s']:.1f} tok/s) "
            f"| sparse={stats['kb_per_tok']:.1f} KB/tok ({stats['pct_godown']:.2f}% godown)"
        )


def mode_label(k: int, k_max: int) -> str:
    if k <= 2 and k < k_max:
        return "Lite"
    if k == k_max:
        return "Core"
    return "Custom"


def run_cli(
    model_path: str,
    init_k: Optional[int],
    n_tokens: int,
    temp: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    with DrishiMappedModel(model_path) as model:
        h = model.hdr
        active_k = h.K_max if init_k is None else max(1, min(init_k, h.K_max))
        keep_state = False
        engine = DrishiEngine(model)
        last_stats: Optional[dict] = None
        k_lite = min(2, h.K_max)

        print(
            f"\n=== Drishi シ Interactive CLI ===\n"
            f"Model : {model_path} ({model.lo.total_bytes / (1024 * 1024):.2f} MB mmap)\n"
            f"Config: d={h.d} L={h.L} B={h.B} ({model.lo.num_blocks} blks/bank) "
            f"K_max={h.K_max} m={h.m} step={h.step}\n"
            f"Active: K={active_k} ({mode_label(active_k, h.K_max)}) | len={n_tokens} "
            f"temp={temp} top_k={top_k} top_p={top_p} keep_state={'on' if keep_state else 'off'}\n"
            f"Cmds  : /mode lite|core  /k <1..{h.K_max}>  /len <n>  /temp <f>  "
            f"/topk <n>  /topp <f>\n"
            f"        /keep  /reset  /stats  /exit\n"
        )

        while True:
            try:
                line = input(f"drishi({mode_label(active_k, h.K_max)}:K={active_k})> ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye! シ")
                break

            cmd = line.strip()
            if not cmd:
                continue

            if cmd in ("/exit", "/quit"):
                print("Bye! シ")
                break

            if cmd.startswith("/"):
                parts: List[str] = cmd.split()
                op = parts[0].lower()
                try:
                    if op == "/mode" and len(parts) == 2:
                        target = parts[1].lower()
                        if target == "lite":
                            active_k = k_lite
                        elif target == "core":
                            active_k = h.K_max
                        else:
                            raise ValueError("use lite or core")
                        print(f"[mode] K={active_k} ({mode_label(active_k, h.K_max)})")
                    elif op == "/k" and len(parts) == 2:
                        val = int(parts[1])
                        if not (1 <= val <= h.K_max):
                            raise ValueError(f"K must be in 1..{h.K_max}")
                        active_k = val
                        print(f"[k] K={active_k} ({mode_label(active_k, h.K_max)})")
                    elif op == "/len" and len(parts) == 2:
                        n_tokens = max(1, int(parts[1]))
                        print(f"[len] {n_tokens} bytes")
                    elif op == "/temp" and len(parts) == 2:
                        temp = max(0.0, float(parts[1]))
                        print(f"[temp] {temp}")
                    elif op == "/topk" and len(parts) == 2:
                        top_k = max(0, int(parts[1]))
                        print(f"[top_k] {top_k}")
                    elif op == "/topp" and len(parts) == 2:
                        top_p = float(parts[1])
                        if not (0.0 < top_p <= 1.0):
                            raise ValueError("top_p must be in (0, 1]")
                        print(f"[top_p] {top_p}")
                    elif op == "/keep":
                        keep_state = not keep_state
                        print(f"[keep_state] {'on' if keep_state else 'off'}")
                    elif op == "/reset":
                        engine.reset()
                        print("[state] reset to zeros")
                    elif op == "/stats":
                        if last_stats is None:
                            print("[stats] abhi koi generation run nahi hua")
                        else:
                            s = last_stats
                            print(
                                f"[stats] K={s['active_k']} | {s['ms_per_tok']:.2f} ms/tok "
                                f"({s['tok_per_s']:.1f} tok/s) | sparse={s['kb_per_tok']:.1f} KB/tok "
                                f"({s['pct_godown']:.2f}% godown)\n"
                                f"        unique (k,blk) per layer: {s['unique_per_layer']}\n"
                                f"        last active idx:\n{s['last_idx']}"
                            )
                    else:
                        print("[cmd] unknown or invalid command")
                except ValueError as e:
                    print(f"[err] {e}")
                continue

            if not keep_state:
                engine.reset()
            last_stats = stream_generate(
                engine, line, active_k, n_tokens, temp, top_k, top_p, rng, print_stream=True
            )
            print(
                f"  [{last_stats['ms_per_tok']:.2f} ms/tok | "
                f"{last_stats['kb_per_tok']:.1f} KB/tok | "
                f"{last_stats['pct_godown']:.2f}% godown]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Drishi v0.1 sparse inference & interactive CLI")
    parser.add_argument("--parity", nargs=2, metavar=("MODEL", "REF"), help="Run C++ vs Python parity")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max absolute logit tolerance")
    parser.add_argument("--generate", metavar="MODEL", help="One-shot generation")
    parser.add_argument("--cli", metavar="MODEL", help="Interactive Drishi シ CLI")
    parser.add_argument("--prompt", default="Drishi", help="UTF-8 prompt text")
    parser.add_argument("--k", type=int, default=None, help="Active compasses K")
    parser.add_argument("--tokens", type=int, default=180, help="Bytes to generate")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-K sampling cutoff (0=off)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-P nucleus cutoff (1.0=off)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    if args.parity:
        sys.exit(run_parity(args.parity[0], args.parity[1], tol=args.tol))
    elif args.generate:
        with DrishiMappedModel(args.generate) as tmp:
            k_use = tmp.hdr.K_max if args.k is None else args.k
        run_generate(
            args.generate, args.prompt, k_use, args.tokens,
            args.temp, args.top_k, args.top_p, args.seed,
        )
    elif args.cli:
        run_cli(
            args.cli, args.k, args.tokens,
            args.temp, args.top_k, args.top_p, args.seed,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
