"""Drishi v0.6 シ (.drishi v5, with read-only legacy v4 support) binary format & mmap reader.

Single source of truth shared by export_v4.py, infer_v4.py, diagnostics_v4.py,
and parity checks. Zero PyTorch dependency.

DRSH v5 Header (128 bytes = 2x 64B cache lines):
  Bytes  0..63 : identical layout to DRSH v4 (version=5)
  Bytes 64..71 : tok_sha256_prefix (uint64 LE, first 8 bytes of SHA-256(tokenizer.json), 0=unset)
  Bytes 72..73 : head_full_dtype (uint16: 0=INT4 gs, 1=INT8 per-row)
  Bytes 74..75 : head_lite_dtype (uint16: 0=INT4 gs, 1=INT8 per-row)
  Bytes 76..79 : reserved_u32 (0)
  Bytes 80..83 : attn_window_slot0 (uint32: 0=fallback to base `window`)
  Bytes 84..87 : attn_window_slot1 (uint32: 0=fallback to base `window`)
  Bytes 88..89 : kv_dtype (uint16: 0=FP32 legacy/default, 1=FP16)
  Bytes 90..127: reserved_tail (38 zero bytes)

Legacy DRSH v4 (64 bytes) stays readable (read-only) with INT4 heads and tok_hash=0.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# Exact 64-byte base header (DRSH v4, and bytes 0..63 of DRSH v5)
HEADER_V4_STRUCT = struct.Struct("<4s8I10HQ")
assert HEADER_V4_STRUCT.size == 64, f"v4 header must be 64 bytes, got {HEADER_V4_STRUCT.size}"

# Exact 64-byte extension for DRSH v5 (bytes 64..127)
HEADER_V5_EXT_STRUCT = struct.Struct("<Q2HI2IH38s")
assert HEADER_V5_EXT_STRUCT.size == 64, f"v5 ext header must be 64 bytes, got {HEADER_V5_EXT_STRUCT.size}"

HEADER_V5_STRUCT = struct.Struct("<4s8I10HQQ2HI2IH38s")
assert HEADER_V5_STRUCT.size == 128, f"v5 header must be 128 bytes, got {HEADER_V5_STRUCT.size}"

# Backwards-compat alias
HEADER_STRUCT = HEADER_V4_STRUCT

MAGIC = b"DRSH"
VERSION_V4 = 4
VERSION_V5 = 5
VERSION = VERSION_V5

FLAG_WO_INT8 = 1 << 0
FLAG_HEAD_FULL_INT8 = 1 << 1
FLAG_HEAD_LITE_INT8 = 1 << 2
FLAG_ATTN_INT8 = 1 << 3

HEAD_DTYPE_INT4_GS = 0
HEAD_DTYPE_INT8_ROW = 1

KV_DTYPE_FP32 = 0
KV_DTYPE_FP16 = 1

# Precomputed lookup table for fast nibble -> signed float32 unpacking
# Nibble encoding: unsigned nibble in [0..15] maps to signed integer (nibble - 8) in [-8..+7].
INT4_LUT = np.empty((256, 2), dtype=np.float32)
for _b in range(256):
    INT4_LUT[_b, 0] = float((_b & 0x0F) - 8)
    INT4_LUT[_b, 1] = float(((_b >> 4) & 0x0F) - 8)


def align64(n: int) -> int:
    return (n + 63) & ~63


def popcount_mask(mask: int, L: int) -> List[int]:
    return [l for l in range(L) if (mask >> l) & 1]


def compute_tokenizer_hash64(tok_path: str) -> int:
    """Return little-endian uint64 prefix of SHA-256 over raw tokenizer.json bytes."""
    with open(tok_path, "rb") as f:
        digest = hashlib.sha256(f.read()).digest()
    return int.from_bytes(digest[:8], "little")


def format_tok_hash64(val: int) -> str:
    return f"{int(val) & 0xFFFFFFFFFFFFFFFF:016x}"


def verify_tokenizer_hash(hdr: "DrishiV4Header", tok_path: str) -> None:
    """Fail loudly if checkpoint embeds a tokenizer fingerprint that mismatches `tok_path`."""
    if hdr.tok_sha256_prefix == 0:
        return
    if not tok_path or not os.path.exists(tok_path):
        raise FileNotFoundError(
            f"Checkpoint requires tokenizer verification ({format_tok_hash64(hdr.tok_sha256_prefix)}), "
            f"but tokenizer file not found: {tok_path}"
        )
    actual = compute_tokenizer_hash64(tok_path)
    if actual != hdr.tok_sha256_prefix:
        raise ValueError(
            f"Tokenizer fingerprint mismatch! checkpoint={format_tok_hash64(hdr.tok_sha256_prefix)} "
            f"!= {tok_path}={format_tok_hash64(actual)}"
        )


def q4_bytes(rows: int, cols: int, gs: int) -> Tuple[int, int]:
    """Return (packed_bytes, scale_bytes) for a [rows, cols] INT4 matrix."""
    assert cols % 2 == 0 and cols % gs == 0, f"cols={cols} must be even and divisible by gs={gs}"
    packed = rows * (cols // 2)
    scales = rows * (cols // gs) * 2  # fp16
    return packed, scales


def q8_row_bytes(rows: int, cols: int) -> Tuple[int, int]:
    """Return (int8_bytes, scale_bytes) for a [rows, cols] per-row INT8 matrix."""
    return rows * cols, rows * 2  # fp16 scale per row


def quantize_int4_grouped(arr: np.ndarray, gs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-wise INT4 quantization along last axis."""
    x = np.asarray(arr, dtype=np.float32)
    *lead, cols = x.shape
    if cols % 2 != 0 or cols % gs != 0:
        raise ValueError(f"Last dim {cols} must be even and divisible by group_size={gs}")
    xg = x.reshape(*lead, cols // gs, gs)
    amax = np.max(np.abs(xg), axis=-1)
    scales = (amax / 7.0).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe_s = np.where(s_f32 > 0.0, s_f32, 1.0)
    q = np.rint(xg / safe_s[..., None])
    q = np.clip(q, -7.0, 7.0).astype(np.int16)
    q = np.where(s_f32[..., None] > 0.0, q, 0)
    nib = (q + 8).astype(np.uint8).reshape(*lead, cols)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def dequantize_int4_grouped(packed: np.ndarray, scales: np.ndarray, gs: int = 64) -> np.ndarray:
    """Fast LUT-based INT4 dequantization returning float32 array of shape (..., cols)."""
    *lead, half_cols = packed.shape
    cols = half_cols * 2
    q = INT4_LUT[packed].reshape(*lead, cols // gs, gs)
    out = q * scales.astype(np.float32)[..., None]
    return out.reshape(*lead, cols)


def quantize_int8_grouped(arr: np.ndarray, gs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-wise INT8 quantization along last axis (diagnostic comparison helper)."""
    x = np.asarray(arr, dtype=np.float32)
    *lead, cols = x.shape
    if cols % gs != 0:
        raise ValueError(f"Last dim {cols} must be divisible by group_size={gs}")
    xg = x.reshape(*lead, cols // gs, gs)
    amax = np.max(np.abs(xg), axis=-1)
    scales = (amax / 127.0).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe_s = np.where(s_f32 > 0.0, s_f32, 1.0)
    q = np.clip(np.rint(xg / safe_s[..., None]), -127.0, 127.0).astype(np.int8)
    q = np.where(s_f32[..., None] > 0.0, q, 0)
    return np.ascontiguousarray(q.reshape(*lead, cols)), np.ascontiguousarray(scales)


def dequantize_int8_grouped(q: np.ndarray, scales: np.ndarray, gs: int = 64) -> np.ndarray:
    *lead, cols = q.shape
    qg = q.astype(np.float32).reshape(*lead, cols // gs, gs)
    return (qg * scales.astype(np.float32)[..., None]).reshape(*lead, cols)


def quantize_int8_rowwise(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization along last axis."""
    x = np.asarray(arr, dtype=np.float32)
    amax = np.max(np.abs(x), axis=-1)
    scales = (amax / 127.0).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    safe_s = np.where(s_f32 > 0.0, s_f32, 1.0)
    q = np.clip(np.rint(x / safe_s[..., None]), -127.0, 127.0).astype(np.int8)
    q = np.where(s_f32[..., None] > 0.0, q, 0)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def dequantize_int8_rowwise(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales.astype(np.float32)[..., None]


def pack_compass_bits(compass_pm1: np.ndarray) -> np.ndarray:
    """Pack Rademacher compasses [L, K_max, B, d] (>=0 => 1, <0 => 0), LSB-first."""
    bits = (np.asarray(compass_pm1) >= 0).astype(np.uint8)
    return np.ascontiguousarray(np.packbits(bits, axis=-1, bitorder="little"))


def unpack_compass_bits(packed: np.ndarray, shape: Tuple[int, int, int, int]) -> np.ndarray:
    bits = np.unpackbits(packed, bitorder="little").astype(np.float32)
    return (bits * np.float32(2.0) - np.float32(1.0)).reshape(shape)


@dataclass(frozen=True)
class DrishiV4Header:
    magic: bytes
    version: int
    vocab: int
    d: int
    L: int
    B: int
    K_max: int
    m: int
    d_lite: int
    n_q: int
    n_kv: int
    window: int
    attn_mask: int
    n_clusters: int
    hot_k: int
    group_size: int
    flags: int
    eos_id: int
    pad_id: int
    step: int
    # DRSH v5 extension fields (default 0 for legacy DRSH v4)
    tok_sha256_prefix: int = 0
    head_full_dtype: int = HEAD_DTYPE_INT4_GS
    head_lite_dtype: int = HEAD_DTYPE_INT4_GS
    attn_window_slot0: int = 0
    attn_window_slot1: int = 0
    kv_dtype: int = KV_DTYPE_FP32

    @property
    def header_bytes(self) -> int:
        return 128 if self.version == VERSION_V5 else 64

    @property
    def attn_layers(self) -> List[int]:
        return popcount_mask(self.attn_mask, self.L)

    @property
    def n_attn(self) -> int:
        return len(self.attn_layers)

    def attn_window_for_slot(self, slot: int) -> int:
        if slot == 0 and self.attn_window_slot0 > 0:
            return int(self.attn_window_slot0)
        if slot == 1 and self.attn_window_slot1 > 0:
            return int(self.attn_window_slot1)
        return int(self.window)

    @property
    def attn_windows(self) -> Tuple[int, ...]:
        return tuple(self.attn_window_for_slot(s) for s in range(self.n_attn))

    @property
    def kv_is_fp16(self) -> bool:
        return self.kv_dtype == KV_DTYPE_FP16

    @property
    def head_dim(self) -> int:
        return self.d // self.n_q

    @property
    def kv_dim(self) -> int:
        return self.n_kv * self.head_dim

    @property
    def attn_is_int8(self) -> bool:
        return bool(self.flags & FLAG_ATTN_INT8)

    @property
    def wo_is_int8(self) -> bool:
        return bool(self.flags & (FLAG_WO_INT8 | FLAG_ATTN_INT8))

    @property
    def head_full_is_int8(self) -> bool:
        return self.head_full_dtype == HEAD_DTYPE_INT8_ROW

    @property
    def head_lite_is_int8(self) -> bool:
        return self.head_lite_dtype == HEAD_DTYPE_INT8_ROW

    def pack(self) -> bytes:
        base = HEADER_V4_STRUCT.pack(
            self.magic, self.version, self.vocab, self.d, self.L, self.B,
            self.K_max, self.m, self.d_lite,
            self.n_q, self.n_kv, self.window, self.attn_mask,
            self.n_clusters, self.hot_k, self.group_size, self.flags,
            self.eos_id, self.pad_id, self.step,
        )
        if self.version == VERSION_V4:
            if (
                self.tok_sha256_prefix != 0
                or self.head_full_dtype != 0
                or self.head_lite_dtype != 0
                or self.attn_window_slot0 != 0
                or self.attn_window_slot1 != 0
                or self.kv_dtype != 0
            ):
                raise ValueError("Legacy DRSH v4 header cannot store v5 tokenizer hash, head dtypes, or per-slot windows/kv_dtype")
            return base
        if self.version == VERSION_V5:
            ext = HEADER_V5_EXT_STRUCT.pack(
                int(self.tok_sha256_prefix) & 0xFFFFFFFFFFFFFFFF,
                int(self.head_full_dtype),
                int(self.head_lite_dtype),
                0,
                int(self.attn_window_slot0),
                int(self.attn_window_slot1),
                int(self.kv_dtype),
                b"\x00" * 38,
            )
            return base + ext
        raise ValueError(f"Unsupported DRSH version for pack: {self.version}")

    @classmethod
    def unpack(cls, buf: bytes, offset: int = 0) -> "DrishiV4Header":
        u = HEADER_V4_STRUCT.unpack_from(buf, offset)
        magic, ver = u[0], u[1]
        if magic != MAGIC:
            raise ValueError(f"Invalid DRSH magic: {magic!r}")
        if ver == VERSION_V4:
            return cls(
                *u,
                tok_sha256_prefix=0,
                head_full_dtype=HEAD_DTYPE_INT4_GS,
                head_lite_dtype=HEAD_DTYPE_INT4_GS,
                attn_window_slot0=0,
                attn_window_slot1=0,
                kv_dtype=KV_DTYPE_FP32,
            )
        if ver == VERSION_V5:
            if len(buf) - offset < 128:
                raise ValueError("Truncated DRSH v5 header (expected 128 bytes)")
            tok_hash, hf_dt, hl_dt, _res, aw0, aw1, kv_dt, _tail = HEADER_V5_EXT_STRUCT.unpack_from(buf, offset + 64)
            if hf_dt not in (HEAD_DTYPE_INT4_GS, HEAD_DTYPE_INT8_ROW):
                raise ValueError(f"Unsupported head_full_dtype={hf_dt}")
            if hl_dt not in (HEAD_DTYPE_INT4_GS, HEAD_DTYPE_INT8_ROW):
                raise ValueError(f"Unsupported head_lite_dtype={hl_dt}")
            if kv_dt not in (KV_DTYPE_FP32, KV_DTYPE_FP16):
                raise ValueError(f"Unsupported kv_dtype={kv_dt}")
            return cls(
                *u,
                tok_sha256_prefix=int(tok_hash),
                head_full_dtype=int(hf_dt),
                head_lite_dtype=int(hl_dt),
                attn_window_slot0=int(aw0),
                attn_window_slot1=int(aw1),
                kv_dtype=int(kv_dt),
            )
        raise ValueError(f"Unsupported DRSH version: {ver} (supported: {VERSION_V4}, {VERSION_V5})")


@dataclass(frozen=True)
class DrishiV4Layout:
    num_blocks: int
    compass_row_bytes: int
    compass_raw_bytes: int
    stats_raw_bytes: int
    dense_raw_bytes: int
    tables_raw_bytes: int
    heads_raw_bytes: int
    attn_layer_bytes: int
    attn_raw_bytes: int
    half_block_packed: int
    half_block_scales: int
    block_bytes: int
    blocks_raw_bytes: int

    off_compass: int
    off_stats: int
    off_dense: int
    off_tables: int
    off_heads: int
    off_attn: int
    off_blocks: int
    total_bytes: int

    @classmethod
    def from_header(cls, h: DrishiV4Header) -> "DrishiV4Layout":
        if h.d == 0 or h.d % 8 != 0:
            raise ValueError("d must be a non-zero multiple of 8")
        if h.d % h.group_size != 0 or h.d_lite % h.group_size != 0:
            raise ValueError("d and d_lite must be divisible by group_size")
        if h.d % h.n_q != 0 or h.n_q % h.n_kv != 0:
            raise ValueError("d must be divisible by n_q, and n_q by n_kv")
        if h.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if h.vocab > 65535:
            raise ValueError("vocab > 65535 not supported with uint16 tables")
        if h.hot_k >= h.vocab:
            raise ValueError("hot_k must be < vocab")

        num_blocks = 1 << h.B
        gs = h.group_size
        n_attn = h.n_attn
        hd = h.head_dim
        kv_dim = h.kv_dim

        # 1. Compasses
        compass_row_bytes = h.d // 8
        compass_raw_bytes = h.L * h.K_max * h.B * compass_row_bytes

        # 2. Stats (FP32): mu[L, d], tau[L, K_max, B]
        stats_raw_bytes = (h.L * h.d + h.L * h.K_max * h.B) * 4

        # 3. Dense 1D (FP16)
        dense_elems = (
            h.L * (h.d // 2)     # w_decay (tied per RoPE pair)
            + h.L * h.d          # w_gate
            + h.L * h.d          # b_gate
            + h.L * h.d          # gamma
            + n_attn * h.d       # gamma_attn
            + n_attn * h.d       # attn_norm_w
            + n_attn * hd        # q_norm_w
            + n_attn * hd        # k_norm_w
            + h.d                # norm_final_w
        )
        dense_raw_bytes = dense_elems * 2

        # 4. Cluster tables: for full & lite -> tok_to_row[V](u16), row_to_tok[V](u16), offsets[C+1](u32)
        tables_raw_bytes = 2 * (h.vocab * 2 + h.vocab * 2 + (h.n_clusters + 1) * 4)

        # 5. Heads (w_head_full & w_head_lite may be per-row INT8 in DRSH v5; centroids & proj_lite INT4 gs)
        wf_p, wf_s = q8_row_bytes(h.vocab, h.d) if h.head_full_is_int8 else q4_bytes(h.vocab, h.d, gs)
        cf_p, cf_s = q4_bytes(h.n_clusters, h.d, gs)
        wl_p, wl_s = q8_row_bytes(h.vocab, h.d_lite) if h.head_lite_is_int8 else q4_bytes(h.vocab, h.d_lite, gs)
        cl_p, cl_s = q4_bytes(h.n_clusters, h.d_lite, gs)
        pl_p, pl_s = q4_bytes(h.d_lite, h.d, gs)
        heads_raw_bytes = (wf_p + wf_s) + (cf_p + cf_s) + (wl_p + wl_s) + (cl_p + cl_s) + (pl_p + pl_s)

        # 6. Local attention weights per layer
        if h.attn_is_int8:
            wq_p, wq_s = q8_row_bytes(h.d, h.d)
            wk_p, wk_s = q8_row_bytes(kv_dim, h.d)
            wv_p, wv_s = q8_row_bytes(kv_dim, h.d)
            wo_p, wo_s = q8_row_bytes(h.d, h.d)
        else:
            wq_p, wq_s = q4_bytes(h.d, h.d, gs)
            wk_p, wk_s = q4_bytes(kv_dim, h.d, gs)
            wv_p, wv_s = q4_bytes(kv_dim, h.d, gs)
            wo_p, wo_s = q8_row_bytes(h.d, h.d) if h.wo_is_int8 else q4_bytes(h.d, h.d, gs)
        attn_layer_bytes = (wq_p + wq_s) + (wk_p + wk_s) + (wv_p + wv_s) + (wo_p + wo_s)
        attn_raw_bytes = n_attn * attn_layer_bytes

        # 7. Sparse blocks [L, K_max, num_blocks] each storing (U_p, U_s, VT_p, VT_s)
        half_p, half_s = q4_bytes(h.m, h.d, gs)
        block_bytes = 2 * (half_p + half_s)
        blocks_raw_bytes = h.L * h.K_max * num_blocks * block_bytes

        off_compass = h.header_bytes  # 64 for v4, 128 for v5
        off_stats = off_compass + align64(compass_raw_bytes)
        off_dense = off_stats + align64(stats_raw_bytes)
        off_tables = off_dense + align64(dense_raw_bytes)
        off_heads = off_tables + align64(tables_raw_bytes)
        off_attn = off_heads + align64(heads_raw_bytes)
        off_blocks = off_attn + align64(attn_raw_bytes)
        total_bytes = off_blocks + blocks_raw_bytes

        return cls(
            num_blocks=num_blocks,
            compass_row_bytes=compass_row_bytes,
            compass_raw_bytes=compass_raw_bytes,
            stats_raw_bytes=stats_raw_bytes,
            dense_raw_bytes=dense_raw_bytes,
            tables_raw_bytes=tables_raw_bytes,
            heads_raw_bytes=heads_raw_bytes,
            attn_layer_bytes=attn_layer_bytes,
            attn_raw_bytes=attn_raw_bytes,
            half_block_packed=half_p,
            half_block_scales=half_s,
            block_bytes=block_bytes,
            blocks_raw_bytes=blocks_raw_bytes,
            off_compass=off_compass,
            off_stats=off_stats,
            off_dense=off_dense,
            off_tables=off_tables,
            off_heads=off_heads,
            off_attn=off_attn,
            off_blocks=off_blocks,
            total_bytes=total_bytes,
        )


class DrishiV4MappedModel:
    """Zero-copy read-only mmap reader for .drishi v5 (and legacy v4) checkpoints."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

        if len(self._mm) < 64:
            self.close()
            raise ValueError(f"File too small: {path}")

        try:
            h = DrishiV4Header.unpack(self._mm, 0)
        except Exception:
            self.close()
            raise

        self.hdr = h
        self.lo = DrishiV4Layout.from_header(h)
        if len(self._mm) != self.lo.total_bytes:
            actual = len(self._mm)
            expected = self.lo.total_bytes
            self.close()
            raise ValueError(f"File size mismatch: got {actual}, expected {expected}")

        self._views: List[object] = []
        lo = self.lo
        gs = h.group_size
        n_attn = h.n_attn
        hd = h.head_dim
        kv_dim = h.kv_dim

        # 1. Compasses (unpacked once)
        c_packed = np.frombuffer(self._mm, dtype=np.uint8, count=lo.compass_raw_bytes, offset=lo.off_compass)
        self.compass = unpack_compass_bits(c_packed, (h.L, h.K_max, h.B, h.d))
        self.compass_T = np.ascontiguousarray(self.compass.transpose(0, 1, 3, 2))
        del c_packed

        # 2. Running EMA stats (FP32)
        off = lo.off_stats
        self.mu = self._take_f32(off, (h.L, h.d))
        off += h.L * h.d * 4
        self.tau = self._take_f32(off, (h.L, h.K_max, h.B))

        # 3. Dense 1D (FP16 -> FP32 once)
        off = lo.off_dense

        def take_f16_as_f32(shape: Tuple[int, ...]) -> np.ndarray:
            nonlocal off
            cnt = 1
            for s in shape:
                cnt *= s
            arr = np.frombuffer(self._mm, dtype="<f2", count=cnt, offset=off).reshape(shape).astype(np.float32)
            off += cnt * 2
            return arr

        self.w_decay = take_f16_as_f32((h.L, h.d // 2))
        self.w_gate = take_f16_as_f32((h.L, h.d))
        self.b_gate = take_f16_as_f32((h.L, h.d))
        self.gamma = take_f16_as_f32((h.L, h.d))
        self.gamma_attn = take_f16_as_f32((n_attn, h.d))
        self.attn_norm_w = take_f16_as_f32((n_attn, h.d))
        self.q_norm_w = take_f16_as_f32((n_attn, hd))
        self.k_norm_w = take_f16_as_f32((n_attn, hd))
        self.norm_final_w = take_f16_as_f32((h.d,))

        wd = self.w_decay.astype(np.float64)
        self.lam = (1.0 / (1.0 + np.exp(-wd))).astype(np.float32)
        self.one_m_lam = (1.0 - self.lam).astype(np.float32)

        half_d = h.d // 2
        p_m = np.arange(half_d, dtype=np.float64)
        th_m = 10000.0 ** (-2.0 * p_m / float(h.d))
        self.mixer_cos = np.cos(th_m).astype(np.float32)
        self.mixer_sin = np.sin(th_m).astype(np.float32)

        p_a = np.arange(hd // 2, dtype=np.float64)
        self.attn_inv_freq = (10000.0 ** (-2.0 * p_a / float(hd))).astype(np.float32)

        self.attn_layers = h.attn_layers
        self.layer_to_attn = {l: idx for idx, l in enumerate(self.attn_layers)}

        # 4. Cluster tables
        off = lo.off_tables

        def take_arr(dtype_str: str, shape: Tuple[int, ...], elem_bytes: int) -> np.ndarray:
            nonlocal off
            cnt = 1
            for s in shape:
                cnt *= s
            arr = np.frombuffer(self._mm, dtype=dtype_str, count=cnt, offset=off).reshape(shape)
            self._views.append(arr)
            off += cnt * elem_bytes
            return arr

        self.full_tok_to_row = take_arr("<u2", (h.vocab,), 2)
        self.full_row_to_tok = take_arr("<u2", (h.vocab,), 2)
        self.full_offsets = take_arr("<u4", (h.n_clusters + 1,), 4)
        self.lite_tok_to_row = take_arr("<u2", (h.vocab,), 2)
        self.lite_row_to_tok = take_arr("<u2", (h.vocab,), 2)
        self.lite_offsets = take_arr("<u4", (h.n_clusters + 1,), 4)

        # 5. Heads
        off = lo.off_heads

        def take_q4(rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal off
            pk = take_arr("u1", (rows, cols // 2), 1)
            sc = take_arr("<f2", (rows, cols // gs), 2)
            return pk, sc

        def take_q8(rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal off
            q = take_arr("i1", (rows, cols), 1)
            sc = take_arr("<f2", (rows,), 2)
            return q, sc

        if h.head_full_is_int8:
            self.w_head_full_p, self.w_head_full_s = take_q8(h.vocab, h.d)
            self.full_row_bytes = h.d + 2
        else:
            self.w_head_full_p, self.w_head_full_s = take_q4(h.vocab, h.d)
            self.full_row_bytes = (h.d // 2) + (h.d // gs) * 2
        self.cent_full_p, self.cent_full_s = take_q4(h.n_clusters, h.d)

        if h.head_lite_is_int8:
            self.w_head_lite_p, self.w_head_lite_s = take_q8(h.vocab, h.d_lite)
            self.lite_row_bytes = h.d_lite + 2
        else:
            self.w_head_lite_p, self.w_head_lite_s = take_q4(h.vocab, h.d_lite)
            self.lite_row_bytes = (h.d_lite // 2) + (h.d_lite // gs) * 2
        self.cent_lite_p, self.cent_lite_s = take_q4(h.n_clusters, h.d_lite)
        self.proj_lite_p, self.proj_lite_s = take_q4(h.d_lite, h.d)

        cent_full_rb = (h.d // 2) + (h.d // gs) * 2
        cent_lite_rb = (h.d_lite // 2) + (h.d_lite // gs) * 2
        self.cent_full_bytes = h.n_clusters * cent_full_rb
        self.cent_lite_bytes = h.n_clusters * cent_lite_rb
        self.proj_lite_bytes = h.d_lite * cent_full_rb

        # 6. Local attention weights
        off = lo.off_attn
        self.attn_weights = []
        for _ in range(n_attn):
            if h.attn_is_int8:
                wq = take_q8(h.d, h.d)
                wk = take_q8(kv_dim, h.d)
                wv = take_q8(kv_dim, h.d)
                wo = take_q8(h.d, h.d)
            else:
                wq = take_q4(h.d, h.d)
                wk = take_q4(kv_dim, h.d)
                wv = take_q4(kv_dim, h.d)
                wo = take_q8(h.d, h.d) if h.wo_is_int8 else take_q4(h.d, h.d)
            self.attn_weights.append((wq, wk, wv, wo))

        # 7. Sparse blocks
        self._block_u_packed_shape = (h.m, h.d // 2)
        self._block_u_scales_shape = (h.m, h.d // gs)

    def _take_f32(self, offset: int, shape: Tuple[int, ...]) -> np.ndarray:
        cnt = 1
        for s in shape:
            cnt *= s
        arr = np.frombuffer(self._mm, dtype="<f4", count=cnt, offset=offset).reshape(shape)
        self._views.append(arr)
        return arr

    def get_emb_row(self, token_id: int) -> np.ndarray:
        """Dequantize a single token row from the weight-tied cluster-reordered full head."""
        row = int(self.full_tok_to_row[token_id])
        if self.hdr.head_full_is_int8:
            return dequantize_int8_rowwise(
                self.w_head_full_p[row : row + 1],
                self.w_head_full_s[row : row + 1],
            )[0]
        return dequantize_int4_grouped(
            self.w_head_full_p[row : row + 1],
            self.w_head_full_s[row : row + 1],
            self.hdr.group_size,
        )[0]

    def get_block(self, l: int, k: int, blk: int) -> Tuple[np.ndarray, np.ndarray]:
        h = self.hdr
        lo = self.lo
        flat_idx = (l * h.K_max + k) * lo.num_blocks + blk
        off = lo.off_blocks + flat_idx * lo.block_bytes
        hp = lo.half_block_packed
        hs = lo.half_block_scales

        u_p = np.frombuffer(self._mm, dtype=np.uint8, count=hp, offset=off).reshape(self._block_u_packed_shape)
        u_s = np.frombuffer(self._mm, dtype="<f2", count=hs // 2, offset=off + hp).reshape(self._block_u_scales_shape)
        vt_off = off + hp + hs
        vt_p = np.frombuffer(self._mm, dtype=np.uint8, count=hp, offset=vt_off).reshape(self._block_u_packed_shape)
        vt_s = np.frombuffer(self._mm, dtype="<f2", count=hs // 2, offset=vt_off + hp).reshape(self._block_u_scales_shape)

        gs = h.group_size
        return dequantize_int4_grouped(u_p, u_s, gs), dequantize_int4_grouped(vt_p, vt_s, gs)

    def get_attn_layer_f32(self, slot: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        gs = self.hdr.group_size
        wq, wk, wv, wo = self.attn_weights[slot]
        if self.hdr.attn_is_int8:
            return (
                dequantize_int8_rowwise(wq[0], wq[1]),
                dequantize_int8_rowwise(wk[0], wk[1]),
                dequantize_int8_rowwise(wv[0], wv[1]),
                dequantize_int8_rowwise(wo[0], wo[1]),
            )
        wq_f = dequantize_int4_grouped(wq[0], wq[1], gs)
        wk_f = dequantize_int4_grouped(wk[0], wk[1], gs)
        wv_f = dequantize_int4_grouped(wv[0], wv[1], gs)
        if self.hdr.wo_is_int8:
            wo_f = dequantize_int8_rowwise(wo[0], wo[1])
        else:
            wo_f = dequantize_int4_grouped(wo[0], wo[1], gs)
        return wq_f, wk_f, wv_f, wo_f

    def close(self) -> None:
        for name in (
            "mu", "tau",
            "full_tok_to_row", "full_row_to_tok", "full_offsets",
            "lite_tok_to_row", "lite_row_to_tok", "lite_offsets",
            "w_head_full_p", "w_head_full_s", "cent_full_p", "cent_full_s",
            "w_head_lite_p", "w_head_lite_s", "cent_lite_p", "cent_lite_s",
            "proj_lite_p", "proj_lite_s",
        ):
            if hasattr(self, name):
                setattr(self, name, None)
        self.attn_weights = []
        self._views.clear()
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "DrishiV4MappedModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
