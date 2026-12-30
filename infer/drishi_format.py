from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from typing import Tuple

import numpy as np

HEADER_STRUCT = struct.Struct("<4s9IQ4I")
assert HEADER_STRUCT.size == 64


def align64(n: int) -> int:
    return (n + 63) & ~63


@dataclass(frozen=True)
class DrishiHeader:
    magic: bytes
    version: int
    vocab: int
    d: int
    L: int
    B: int
    K_max: int
    m: int
    dtype: int
    flags: int
    step: int


@dataclass(frozen=True)
class DrishiLayout:
    num_blocks: int
    compass_row_bytes: int
    compass_raw_bytes: int
    stats_raw_bytes: int
    dense_raw_bytes: int
    block_floats: int
    block_bytes: int
    blocks_raw_bytes: int
    off_compass: int
    off_stats: int
    off_dense: int
    off_blocks: int
    total_bytes: int

    @classmethod
    def from_header(cls, h: DrishiHeader) -> "DrishiLayout":
        if h.d == 0 or h.d % 8 != 0:
            raise ValueError("d must be a non-zero multiple of 8")
        if h.B == 0 or h.B > 20:
            raise ValueError("B must be in [1, 20]")

        num_blocks = 1 << h.B
        compass_row_bytes = h.d // 8
        compass_raw_bytes = h.L * h.K_max * h.B * compass_row_bytes

        stats_floats = h.L * h.d + h.L * h.K_max * h.B
        stats_raw_bytes = stats_floats * 4

        dense_floats = (
            h.vocab * h.d      # emb
            + h.L * h.d        # w_decay
            + h.L * h.d        # w_gate
            + h.L * h.d        # b_gate
            + h.L * h.d        # gamma
            + h.d              # norm_final_w
            + h.vocab * h.d    # w_head
        )
        dense_raw_bytes = dense_floats * 4

        block_floats = 2 * h.m * h.d
        block_bytes = block_floats * 4
        blocks_raw_bytes = h.L * h.K_max * num_blocks * block_bytes

        off_compass = 64
        off_stats = off_compass + align64(compass_raw_bytes)
        off_dense = off_stats + align64(stats_raw_bytes)
        off_blocks = off_dense + align64(dense_raw_bytes)
        total_bytes = off_blocks + blocks_raw_bytes

        return cls(
            num_blocks=num_blocks,
            compass_row_bytes=compass_row_bytes,
            compass_raw_bytes=compass_raw_bytes,
            stats_raw_bytes=stats_raw_bytes,
            dense_raw_bytes=dense_raw_bytes,
            block_floats=block_floats,
            block_bytes=block_bytes,
            blocks_raw_bytes=blocks_raw_bytes,
            off_compass=off_compass,
            off_stats=off_stats,
            off_dense=off_dense,
            off_blocks=off_blocks,
            total_bytes=total_bytes,
        )


class DrishiMappedModel:
    """Zero-copy read-only mmap wrapper for .drishi v1 checkpoints."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._file = open(path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

        if len(self._mm) < 64:
            self.close()
            raise ValueError(f"File too small: {path}")

        unpacked = HEADER_STRUCT.unpack_from(self._mm, 0)
        magic = unpacked[0]
        version, vocab, d, L, B, K_max, m, dtype, flags = unpacked[1:10]
        step = unpacked[10]

        if magic != b"DRSH" or version != 1 or dtype != 0:
            self.close()
            raise ValueError("Invalid or unsupported .drishi header")

        self.hdr = DrishiHeader(
            magic=magic, version=version, vocab=vocab, d=d, L=L,
            B=B, K_max=K_max, m=m, dtype=dtype, flags=flags, step=step,
        )
        self.lo = DrishiLayout.from_header(self.hdr)

        if len(self._mm) != self.lo.total_bytes:
            actual = len(self._mm)
            expected = self.lo.total_bytes
            self.close()
            raise ValueError(f"File size mismatch: got {actual}, expected {expected}")

        h = self.hdr
        lo = self.lo

        # 1. Unpack LSB-first bit-packed Rademacher compasses (1 -> +1.0, 0 -> -1.0)
        packed = np.frombuffer(
            self._mm, dtype=np.uint8, count=lo.compass_raw_bytes, offset=lo.off_compass
        )
        bits = np.unpackbits(packed, bitorder="little").astype(np.float32)
        self.compass = (bits * np.float32(2.0) - np.float32(1.0)).reshape(
            h.L, h.K_max, h.B, h.d
        )
        del packed

        # 2. Running stats (zero-copy views)
        off = lo.off_stats
        self.mu = np.frombuffer(
            self._mm, dtype="<f4", count=h.L * h.d, offset=off
        ).reshape(h.L, h.d)
        off += h.L * h.d * 4

        self.tau = np.frombuffer(
            self._mm, dtype="<f4", count=h.L * h.K_max * h.B, offset=off
        ).reshape(h.L, h.K_max, h.B)

        # 3. Dense weights (zero-copy views in exact C++ save order)
        off = lo.off_dense

        def take_f32(shape: Tuple[int, ...]) -> np.ndarray:
            nonlocal off
            count = 1
            for s in shape:
                count *= s
            arr = np.frombuffer(self._mm, dtype="<f4", count=count, offset=off).reshape(shape)
            off += count * 4
            return arr

        self.emb = take_f32((h.vocab, h.d))
        self.w_decay = take_f32((h.L, h.d))
        self.w_gate = take_f32((h.L, h.d))
        self.b_gate = take_f32((h.L, h.d))
        self.gamma = take_f32((h.L, h.d))
        self.norm_final_w = take_f32((h.d,))
        self.w_head = take_f32((h.vocab, h.d))

        # Precompute identical RoPE angles (double -> float32)
        half = h.d // 2
        p = np.arange(half, dtype=np.float64)
        theta = 10000.0 ** (-2.0 * p / float(h.d))
        self.rope_cos = np.cos(theta).astype(np.float32)
        self.rope_sin = np.sin(theta).astype(np.float32)

    def get_block(self, l: int, k: int, blk: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return read-only mmap views (U[m, d], VT[m, d]) for one micro-block."""
        h = self.hdr
        lo = self.lo
        flat_idx = (l * h.K_max + k) * lo.num_blocks + blk
        off = lo.off_blocks + flat_idx * lo.block_bytes
        arr = np.frombuffer(self._mm, dtype="<f4", count=lo.block_floats, offset=off)
        md = h.m * h.d
        return arr[:md].reshape(h.m, h.d), arr[md:].reshape(h.m, h.d)

    _VIEW_ATTRS = (
        "mu",
        "tau",
        "emb",
        "w_decay",
        "w_gate",
        "b_gate",
        "gamma",
        "norm_final_w",
        "w_head",
    )

    def close(self) -> None:
        # Release all zero-copy NumPy buffer views before closing mmap
        for name in self._VIEW_ATTRS:
            if hasattr(self, name):
                setattr(self, name, None)
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "DrishiMappedModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

