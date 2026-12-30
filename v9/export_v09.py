#!/usr/bin/env python3
"""DRSH v6 binary exporter + DPR6 parity generator for Drishiシ v0.9 (A1, 310.37M).

Zero PyTorch required inside the format spec; PyTorch only used to load best_weights.pt.

Header layout (exact 256 bytes = 4 x 64B cache lines, little-endian):
  struct "<4s29IQ10Q48s":
    magic ("DRSH"), version (6), flags,
    vocab, d, L, B, K_max, K_lite, m,
    n_q, n_kv, window, w_loc, k_fetch,
    cutie_attn_mask, lite_attn_mask,
    c_lite, c_cutie, M_lite, M_cutie,
    eos_id, pad_id, head_group_size, block_group_size,
    head_rht_seed, kv_rht_seed, reserved0, reserved1, reserved2,
    tok_sha256_prefix (uint64 LE),
    off_compass, off_mu_tau, off_mixer,
    off_head_prefix, off_head_tail,
    off_head_signs, off_kv_signs,
    off_attn, off_blocks, total_file_bytes,
    reserved_tail (48 zero bytes)

All sections are 64-byte aligned. Quantization:
  - Sparse blocks [L, K_max, 2^B, 2*m, d]: INT4 gs=64 (offset-binary nibble-8, low=even, high=odd, FP16 scale)
  - MQA Attention (wq, wk, wv, wo): per-row symmetric INT8 (FP32 row scale) — MANDATORY (--attn-int8)
  - Tied Emb / Matryoshka Head:
      * Prefix [V, c_cutie]: block-64 RHT-INT4 gs=64 (FP16 scale) — nested 0..64 subset 0..128
      * Tail   [V, d-c_cutie]: per-row symmetric INT8 (FP32 row scale)
  - Compasses [L, K_max, B, d]: LSB-first bit-packed (1 if +1.0 else 0)
  - Mixer / norms / mu / tau / signs: FP32
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import struct
from typing import Dict, Tuple

import numpy as np

HEADER_V6 = struct.Struct("<4s29IQ10Q48s")
assert HEADER_V6.size == 256, f"DRSH v6 header must be 256B, got {HEADER_V6.size}"

DPR6_HEADER = struct.Struct("<4s7I")
assert DPR6_HEADER.size == 32

MAGIC_DRSH = b"DRSH"
MAGIC_DPR6 = b"DPR6"
VERSION_V6 = 6

FLAG_ATTN_INT8 = 1 << 0
FLAG_HEAD_RHT4_TAIL8 = 1 << 1
FLAG_EMB_INT8 = 1 << 2  # Prefix [V, c_cutie] stored as per-row symmetric INT8 (no FWHT, ~7x lower L0 flip!)


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad_to64(f) -> int:
    pos = f.tell()
    rem = pos & 63
    if rem:
        f.write(b"\x00" * (64 - rem))
    return f.tell()


def tok_hash64(tok_path: str) -> int:
    with open(tok_path, "rb") as f:
        return int.from_bytes(hashlib.sha256(f.read()).digest()[:8], "little")


def fwht_block64_np(x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, dtype=np.float32).reshape(*x.shape[:-1], x.shape[-1] // 64, 64).copy()
    step = 1
    while step < 64:
        hv = h.reshape(*h.shape[:-1], -1, 2, step)
        a = hv[..., 0, :].copy()
        b = hv[..., 1, :].copy()
        hv[..., 0, :] = a + b
        hv[..., 1, :] = a - b
        step <<= 1
    return (h * 0.125).reshape(x.shape)


def make_rht_signs_np(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)


def pack_int4_gs64_np(w: np.ndarray, gs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [..., cols] float32 -> (packed uint8 [..., cols//2], scales fp16 [..., cols//gs])."""
    orig = w.shape
    cols = orig[-1]
    assert cols % gs == 0 and cols % 2 == 0
    rows = int(np.prod(orig[:-1]))
    wg = np.asarray(w, dtype=np.float32).reshape(rows, cols // gs, gs)
    max_abs = np.max(np.abs(wg), axis=-1, keepdims=True)
    sc = np.maximum(max_abs / 7.0, 1e-8).astype(np.float16)
    q = np.clip(np.round(wg / sc.astype(np.float32)), -7, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8).reshape(rows, cols)
    pk = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return pk.reshape(*orig[:-1], cols // 2), sc.reshape(*orig[:-1], cols // gs)


def unpack_int4_gs64_np(pk: np.ndarray, sc: np.ndarray, gs: int = 64) -> np.ndarray:
    orig = pk.shape
    cols = orig[-1] * 2
    rows = int(np.prod(orig[:-1]))
    p2 = pk.reshape(rows, cols // 2)
    lo = (p2 & 0x0F).astype(np.int8) - 8
    hi = ((p2 >> 4) & 0x0F).astype(np.int8) - 8
    q = np.stack((lo, hi), axis=-1).reshape(rows, cols // gs, gs).astype(np.float32)
    return (q * sc.astype(np.float32).reshape(rows, cols // gs, 1)).reshape(*orig[:-1], cols)


def pack_int8_row_np(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [rows, cols] float32 -> (q int8 [rows, cols], scales fp32 [rows])."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.ndim == 2
    sc = np.maximum(np.max(np.abs(wf), axis=-1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(wf / sc[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(sc)


def unpack_int8_row_np(q: np.ndarray, sc: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * sc.astype(np.float32)[:, None]


def pack_compass_bits_np(compass: np.ndarray) -> np.ndarray:
    """Pack [L, K_max, B, d] in {-1,+1} -> LSB-first uint8 [L, K_max, B, d//8]."""
    assert compass.shape[-1] % 8 == 0
    bits = (compass > 0.0).astype(np.uint8).reshape(*compass.shape[:-1], compass.shape[-1] // 8, 8)
    out = np.zeros(bits.shape[:-1], dtype=np.uint8)
    for i in range(8):
        out |= bits[..., i] << i
    return np.ascontiguousarray(out)


def _rmsnorm_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def compute_dpr6_parity(
    tokens: np.ndarray,
    cfg: dict,
    compass_bits_f32: np.ndarray,
    mu: np.ndarray,
    tau: np.ndarray,
    w_decay: np.ndarray,
    w_gate: np.ndarray,
    b_gate: np.ndarray,
    gamma: np.ndarray,
    norm_final_w: np.ndarray,
    emb_deq: np.ndarray,
    attn_deq: list,
    banks_deq: np.ndarray,
    out_path: str,
) -> None:
    """Exact sequential FP32 reference over dequantized DRSH v6 weights (Cutie & Lite)."""
    V, d, L, B = int(cfg["vocab"]), int(cfg["d"]), int(cfg["L"]), int(cfg["B"])
    K_max, K_lite, m = int(cfg["K_max"]), int(cfg["K_lite"]), int(cfg["m"])
    n_q, n_kv = int(cfg["n_q"]), int(cfg["n_kv"])
    hd = d // n_q
    eos_id = int(cfg["eos_id"])
    cutie_mask = int(cfg["cutie_attn_mask"])
    lite_mask = int(cfg["lite_attn_mask"])
    cutie_layers = [l for l in range(L) if (cutie_mask >> l) & 1]
    l2slot = {l: i for i, l in enumerate(cutie_layers)}
    T = int(tokens.shape[0])

    # Precompute mixer step cos/sin & attention RoPE inv_freq
    p_m = np.arange(d // 2, dtype=np.float64)
    th_m = 10000.0 ** (-2.0 * p_m / float(d))
    mcos, msin = np.cos(th_m).astype(np.float32), np.sin(th_m).astype(np.float32)

    p_a = np.arange(hd // 2, dtype=np.float64)
    inv_f = (10000.0 ** (-2.0 * p_a / float(hd))).astype(np.float32)
    scale = 1.0 / math.sqrt(float(hd))

    with open(out_path, "wb") as f:
        f.write(DPR6_HEADER.pack(MAGIC_DPR6, VERSION_V6, T, V, d, L, K_max, K_lite))
        f.write(np.asarray(tokens, dtype="<i4").tobytes())

        for tier_name, ak, amask in (("cutie", K_max, cutie_mask), ("lite", K_lite, lite_mask)):
            states = np.zeros((L, d), dtype=np.float32)
            k_caches: Dict[int, list] = {l: [] for l in cutie_layers}
            v_caches: Dict[int, list] = {l: [] for l in cutie_layers}
            rope_pos = 0
            all_idx = np.empty((T, L, ak), dtype="<i4")
            all_log = np.empty((T, V), dtype="<f4")

            for t in range(T):
                tok = int(tokens[t])
                x = emb_deq[tok].copy()
                if t > 0 and int(tokens[t - 1]) == eos_id:
                    states.fill(0.0)
                    for l in cutie_layers:
                        k_caches[l].clear()
                        v_caches[l].clear()
                    rope_pos = 0

                for l in range(L):
                    if ((amask >> l) & 1) and l in l2slot:
                        ad = attn_deq[l2slot[l]]
                        h = _rmsnorm_np(x) * ad["norm_w"]
                        q = (h @ ad["wq"].T).reshape(n_q, hd)
                        k = (h @ ad["wk"].T).reshape(n_kv, hd)
                        v = (h @ ad["wv"].T).reshape(n_kv, hd)
                        q = _rmsnorm_np(q) * ad["q_norm_w"]
                        k = _rmsnorm_np(k) * ad["k_norm_w"]
                        fr = float(rope_pos) * inv_f
                        cs, sn = np.cos(fr)[None, :], np.sin(fr)[None, :]
                        q = _apply_rope_np(q, cs, sn)
                        k = _apply_rope_np(k, cs, sn)
                        k_caches[l].append(k[0])
                        v_caches[l].append(v[0])
                        km = np.stack(k_caches[l], axis=0)  # [len, hd]
                        vm = np.stack(v_caches[l], axis=0)
                        sc = (q @ km.T) * scale  # [n_q, len]
                        sc = sc - sc.max(axis=-1, keepdims=True)
                        pr = np.exp(sc)
                        pr /= pr.sum(axis=-1, keepdims=True)
                        ao = (pr @ vm).reshape(d)
                        x = x + ad["gamma_attn"] * (ao @ ad["wo"].T)

                    lam = 1.0 / (1.0 + np.exp(-w_decay[l]))
                    s0, s1 = states[l, 0::2], states[l, 1::2]
                    r0 = s0 * mcos - s1 * msin
                    r1 = s0 * msin + s1 * mcos
                    states[l, 0::2] = lam * r0 + (1.0 - lam) * x[0::2]
                    states[l, 1::2] = lam * r1 + (1.0 - lam) * x[1::2]
                    st = _rmsnorm_np(states[l] - mu[l])

                    acc = np.zeros(d, dtype=np.float32)
                    for ki in range(ak):
                        dots = compass_bits_f32[l, ki] @ st  # [B]
                        idx = 0
                        for bi in range(B):
                            if dots[bi] > tau[l, ki, bi]:
                                idx |= 1 << bi
                        all_idx[t, l, ki] = idx
                        blk = banks_deq[l, ki, idx]  # [2*m, d]
                        pre = blk[:m] @ st
                        act = pre / (1.0 + np.exp(-pre))
                        acc += act @ blk[m:]

                    g = 1.0 / (1.0 + np.exp(-(w_gate[l] * st + b_gate[l])))
                    dx = (acc / math.sqrt(float(ak)))
                    dx = (dx / (1.0 + np.exp(-dx))) * g
                    x = x + gamma[l] * _rmsnorm_np(dx)

                xn = _rmsnorm_np(x) * norm_final_w
                all_log[t] = xn @ emb_deq.T
                rope_pos += 1

            f.write(all_idx.tobytes())
            f.write(all_log.tobytes())
            print(f"[DPR6] wrote tier={tier_name} T={T} routing={all_idx.shape} logits={all_log.shape}", flush=True)


def export_v09(ckpt_path: str, out_path: str, tok_path: str, parity_out: str | None = None, parity_tokens: np.ndarray | None = None, emb_int8: bool = False) -> None:
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    sd = ck["model"]

    V, d, L, B = int(cfg["vocab"]), int(cfg["d"]), int(cfg["L"]), int(cfg["B"])
    K_max, K_lite, m = int(cfg["K_max"]), int(cfg["K_lite"]), int(cfg["m"])
    n_q, n_kv = int(cfg["n_q"]), int(cfg["n_kv"])
    hd = d // n_q
    c_lite, c_cutie = int(cfg["c_lite"]), int(cfg["c_cutie"])
    M_lite, M_cutie = int(cfg["M_lite"]), int(cfg["M_cutie"])
    head_rht_seed, kv_rht_seed = int(cfg["head_rht_seed"]), int(cfg["kv_rht_seed"])
    gs = int(cfg.get("head_group_size", 64))
    cutie_mask, lite_mask = int(cfg["cutie_attn_mask"]), int(cfg["lite_attn_mask"])
    cutie_layers = [l for l in range(L) if (cutie_mask >> l) & 1]
    n_blk = 1 << B
    t_hash = tok_hash64(tok_path) if tok_path and os.path.exists(tok_path) else 0
    flags = FLAG_ATTN_INT8 | (FLAG_EMB_INT8 if emb_int8 else FLAG_HEAD_RHT4_TAIL8)

    print(f"[Export] Drishiシ v0.9 DRSH v6 | V={V} d={d} L={L} K={K_max}/{K_lite} B={B} m={m} | emb_int8={emb_int8} | flags=0x{flags:x} | tok={t_hash:016x}", flush=True)

    # 1. Compasses (bit-packed)
    compass_f32 = sd["compass"].detach().cpu().float().numpy()
    compass_pk = pack_compass_bits_np(compass_f32)
    compass_sign_f32 = np.where(compass_f32 > 0.0, 1.0, -1.0).astype(np.float32)

    # 2. EMA mu, tau & mixer params
    mu = sd["mu"].detach().cpu().float().numpy()
    tau = sd["tau"].detach().cpu().float().numpy()
    w_decay = sd["w_decay"].detach().cpu().float().numpy()
    w_gate = sd["w_gate"].detach().cpu().float().numpy()
    b_gate = sd["b_gate"].detach().cpu().float().numpy()
    gamma = sd["gamma"].detach().cpu().float().numpy()
    norm_final_w = sd["norm_final_w"].detach().cpu().float().numpy()

    # 3. Tied Emb / Matryoshka Head (prefix [V, c_cutie] INT8 if --emb-int8 else RHT-INT4 + per-row INT8 tail [V, d-c_cutie])
    emb_f32 = sd["emb"].detach().cpu().float().numpy()
    head_signs = make_rht_signs_np(c_cutie, head_rht_seed)
    kv_signs = make_rht_signs_np(hd, kv_rht_seed)
    if emb_int8:
        hp_q8, hp_s8 = pack_int8_row_np(emb_f32[:, :c_cutie])
        hp_pk = hp_sc = None
    else:
        prefix_rht = fwht_block64_np(emb_f32[:, :c_cutie] * head_signs[None, :])
        hp_pk, hp_sc = pack_int4_gs64_np(prefix_rht, gs=gs)
        hp_q8 = hp_s8 = None
    ht_q, ht_sc = pack_int8_row_np(emb_f32[:, c_cutie:])

    # 4. Attention layers (ALL per-row INT8)
    attn_packed = []
    attn_deq = []
    for i in range(len(cutie_layers)):
        ad_p = {
            "norm_w": sd[f"attn_blocks.{i}.norm_w"].detach().cpu().float().numpy(),
            "q_norm_w": sd[f"attn_blocks.{i}.q_norm_w"].detach().cpu().float().numpy(),
            "k_norm_w": sd[f"attn_blocks.{i}.k_norm_w"].detach().cpu().float().numpy(),
            "gamma_attn": sd[f"attn_blocks.{i}.gamma_attn"].detach().cpu().float().numpy(),
        }
        ad_d = dict(ad_p)
        for nm in ("wq", "wk", "wv", "wo"):
            wf = sd[f"attn_blocks.{i}.{nm}.weight"].detach().cpu().float().numpy()
            qi, si = pack_int8_row_np(wf)
            ad_p[f"{nm}_q"] = qi
            ad_p[f"{nm}_s"] = si
            ad_d[nm] = unpack_int8_row_np(qi, si)
        attn_packed.append(ad_p)
        attn_deq.append(ad_d)

    # 5. Write DRSH v6 binary (stream blocks directly to keep peak RAM low!)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(b"\x00" * HEADER_V6.size)

        off_compass = pad_to64(f)
        f.write(compass_pk.tobytes())

        off_mu_tau = pad_to64(f)
        f.write(mu.astype("<f4").tobytes())
        f.write(tau.astype("<f4").tobytes())

        off_mixer = pad_to64(f)
        for arr in (w_decay, w_gate, b_gate, gamma, norm_final_w):
            f.write(arr.astype("<f4").tobytes())

        off_head_prefix = pad_to64(f)
        if emb_int8:
            f.write(hp_q8.tobytes())
            f.write(hp_s8.astype("<f4").tobytes())
        else:
            f.write(hp_pk.tobytes())
            f.write(hp_sc.astype("<f2").tobytes())

        off_head_tail = pad_to64(f)
        f.write(ht_q.tobytes())
        f.write(ht_sc.astype("<f4").tobytes())

        off_head_signs = pad_to64(f)
        f.write(head_signs.astype("<f4").tobytes())

        off_kv_signs = pad_to64(f)
        f.write(kv_signs.astype("<f4").tobytes())

        off_attn = pad_to64(f)
        for ad in attn_packed:
            for nm in ("norm_w", "q_norm_w", "k_norm_w", "gamma_attn"):
                f.write(ad[nm].astype("<f4").tobytes())
            for nm in ("wq", "wk", "wv", "wo"):
                f.write(ad[f"{nm}_q"].tobytes())
                f.write(ad[f"{nm}_s"].astype("<f4").tobytes())

        off_blocks = pad_to64(f)
        banks_deq = None
        if parity_out is not None:
            banks_deq = np.empty((L, K_max, n_blk, 2 * m, d), dtype=np.float32)
        for l in range(L):
            for k in range(K_max):
                bk = sd[f"banks.{l * K_max + k}"].detach().cpu().float().numpy()  # [n_blk, 2m, d]
                b_pk, b_sc = pack_int4_gs64_np(bk, gs=gs)
                f.write(b_pk.tobytes())
                f.write(b_sc.astype("<f2").tobytes())
                if banks_deq is not None:
                    banks_deq[l, k] = unpack_int4_gs64_np(b_pk, b_sc, gs=gs)

        total_bytes = pad_to64(f)
        f.seek(0)
        hdr = HEADER_V6.pack(
            MAGIC_DRSH, VERSION_V6, flags,
            V, d, L, B, K_max, K_lite, m,
            n_q, n_kv, int(cfg["window"]), int(cfg["w_loc"]), int(cfg["k_fetch"]),
            cutie_mask, lite_mask,
            c_lite, c_cutie, M_lite, M_cutie,
            int(cfg["eos_id"]), int(cfg["pad_id"]), gs, gs,
            head_rht_seed, kv_rht_seed, 0, 0, 0,
            t_hash,
            off_compass, off_mu_tau, off_mixer,
            off_head_prefix, off_head_tail,
            off_head_signs, off_kv_signs,
            off_attn, off_blocks, total_bytes,
            b"\x00" * 48,
        )
        f.write(hdr)

    os.replace(tmp_path, out_path)
    print(f"[Export] WROTE {out_path}: {total_bytes:,} bytes ({total_bytes/(1024*1024):.2f} MiB / {total_bytes/1e6:.2f} MB)", flush=True)
    print(
        f"  offsets: compass={off_compass} head_p={off_head_prefix}({(off_head_tail-off_head_prefix)/1e6:.2f}MB) "
        f"head_t={off_head_tail}({(off_head_signs-off_head_tail)/1e6:.2f}MB) attn={off_attn}({(off_blocks-off_attn)/1e6:.2f}MB) "
        f"blocks={off_blocks}({(total_bytes-off_blocks)/1e6:.2f}MB)",
        flush=True,
    )

    if parity_out is not None:
        assert parity_tokens is not None and banks_deq is not None
        if emb_int8:
            p_deq = unpack_int8_row_np(hp_q8, hp_s8)
        else:
            p_deq = fwht_block64_np(unpack_int4_gs64_np(hp_pk, hp_sc, gs=gs)) * head_signs[None, :]
        t_deq = unpack_int8_row_np(ht_q, ht_sc)
        emb_deq = np.concatenate([p_deq, t_deq], axis=-1).astype(np.float32)
        compute_dpr6_parity(
            parity_tokens, cfg, compass_sign_f32, mu, tau,
            w_decay, w_gate, b_gate, gamma, norm_final_w,
            emb_deq, attn_deq, banks_deq, parity_out,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Export Drishiシ v0.9 best_weights.pt -> DRSH v6 (.drishi)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--parity-out", default="")
    p.add_argument("--parity-tokens", default="", help="Comma-separated token IDs or path to .bin")
    p.add_argument("--parity-len", type=int, default=16)
    p.add_argument("--emb-int8", action="store_true", help="Store prefix [V, c_cutie] as per-row INT8 (FLAG_EMB_INT8) instead of RHT-INT4")
    args = p.parse_args()

    ptoks = None
    if args.parity_out:
        if args.parity_tokens and os.path.exists(args.parity_tokens):
            mm = np.memmap(args.parity_tokens, dtype="<u2", mode="r")
            ptoks = np.asarray(mm[: args.parity_len], dtype=np.int32)
        elif args.parity_tokens:
            ptoks = np.array([int(x) for x in args.parity_tokens.split(",")], dtype=np.int32)
        else:
            ptoks = np.array([2, 42, 100, 1000, 1, 55, 777, 12, 88, 999, 15, 200, 3, 404, 19, 321], dtype=np.int32)

    export_v09(args.ckpt, args.out, args.tokenizer, parity_out=args.parity_out or None, parity_tokens=ptoks, emb_int8=args.emb_int8)


if __name__ == "__main__":
    main()
