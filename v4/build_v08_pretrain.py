#!/usr/bin/env python3
"""Build Drishiシ v0.8 Stage-1 750M-token corpus & fresh 16,384 ByteLevel BPE tokenizer.

Key properties:
  - Zero `datasets` dependency: streams Parquet directly via `pyarrow.parquet` + `requests`.
  - Default `--stream-mode range` pulls only needed row groups (~1-3 MB each) strided evenly
    across multiple shards (eliminates CC-MAIN-2013-20 bias and keeps disk near zero on low-disk
    hosts). `--stream-mode shard` downloads one shard at a time and deletes it immediately.
  - All 5 Stage-1 sources are verified ungated direct-text Parquet datasets:
      45% FineWeb-Edu Dedup  (HuggingFaceTB/smollm-corpus, fineweb-edu-dedup/)
      30% Cosmopedia v2      (HuggingFaceTB/smollm-corpus, cosmopedia-v2/)
      12% Clean Code         (affjljoo3581/stack-edu, 7-language mix, download_success=True)
       8% FineMath 4+        (HuggingFaceTB/finemath, finemath-4plus/)
       5% Wikipedia EN       (wikimedia/wikipedia, 20231101.en/)
  - Real `\\n` ByteLevel BPE (drops legacy `<nl>`), reserving 8 special tokens (IDs 0..7):
      ["<pad>", "<eos>", "<user>", "<bot>", "<sys>", "<|rsv1|>", "<|rsv2|>", "<|rsv3|>"]
  - Deterministic zero-overlap document hash split -> 5 per-domain held-out val bins + val_stage1.bin.
  - Disk-safe 64-bucket shuffle (~3.0 GB peak disk, ~50 MB RAM for 750M uint16 tokens).
  - Full reproducible manifests: TOKENIZER_SPEC.json & DATASET_MANIFEST.json (commits, SHA-256,
    license & score breakdowns, fertility benchmarks, exact per-domain bpt).

Never modifies legacy `drishi/v4/data/` or any frozen baseline files.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS_V08: List[str] = [
    "<pad>",
    "<eos>",
    "<user>",
    "<bot>",
    "<sys>",
    "<|rsv1|>",
    "<|rsv2|>",
    "<|rsv3|>",
]
PAD_ID = 0
EOS_ID = 1

# Pinned commits verified during Step 0 audit (override with --no-pin to track main)
PINNED_REVISIONS: Dict[str, str] = {
    "HuggingFaceTB/smollm-corpus": "3ba9d605774198c5868892d7a8deda78031a781f",
    "affjljoo3581/stack-edu": "b9d29ba29c3a5bc6dd7819588c756cfaa819f9ac",
    "HuggingFaceTB/finemath": "e92b25a616738fe95dc186b64dfb19f9c8525594",
    "wikimedia/wikipedia": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
}

DOMAIN_ORDER: List[str] = ["fineweb", "cosmopedia", "code", "math", "wiki"]

DOMAIN_WEIGHTS: Dict[str, float] = {
    "fineweb": 0.45,
    "cosmopedia": 0.30,
    "code": 0.12,
    "math": 0.08,
    "wiki": 0.05,
}

# Verified 7-language mix inside affjljoo3581/stack-edu (sums to 1.00)
DEFAULT_CODE_LANG_MIX: Dict[str, float] = {
    "Python": 0.45,
    "Cpp": 0.15,
    "JavaScript": 0.15,
    "TypeScript": 0.10,
    "Rust": 0.05,
    "C": 0.05,
    "SQL": 0.05,
}

DOMAIN_VAL_FILENAMES: Dict[str, str] = {
    "fineweb": "val_fineweb.bin",
    "cosmopedia": "val_cosmopedia.bin",
    "code": "val_code.bin",
    "math": "val_math.bin",
    "wiki": "val_wiki.bin",
}

DOMAIN_META: Dict[str, Dict[str, Any]] = {
    "fineweb": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "subdir": "fineweb-edu-dedup",
        "text_col": "text",
        "columns": ["text", "id", "metadata"],
        "max_shards": 16,
    },
    "cosmopedia": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "subdir": "cosmopedia-v2",
        "text_col": "text",
        "columns": ["text", "format"],
        "max_shards": 12,
    },
    "code": {
        "repo": "affjljoo3581/stack-edu",
        "subdir": None,  # per-language subdirs
        "text_col": "text",
        "columns": ["text", "blob_id", "int_score", "license_type", "download_success"],
        "max_shards_per_lang": 4,
    },
    "math": {
        "repo": "HuggingFaceTB/finemath",
        "subdir": "finemath-4plus",
        "text_col": "text",
        "columns": ["text", "url", "int_score"],
        "max_shards": 8,
    },
    "wiki": {
        "repo": "wikimedia/wikipedia",
        "subdir": "20231101.en",
        "text_col": "text",
        "columns": ["text", "id", "title"],
        "max_shards": 8,
    },
}

_RE_EXCESS_NL = re.compile(r"\n{3,}")

FERTILITY_PROBES: Dict[str, str] = {
    "english_prose": (
        "The discovery of general relativity transformed our understanding of gravity, "
        "replacing instantaneous attraction with the curvature of spacetime caused by mass and energy. "
        "Astronomers later confirmed its predictions through gravitational lensing and orbital precession.\n"
    ),
    "markdown_table": (
        "| Model | Active Params | BPB | Speed (tok/s) |\n"
        "| :--- | ---: | ---: | ---: |\n"
        "| Drishiシ Lite | 2.6M | 1.146 | 2,701 |\n"
        "| Drishiシ Cutie | 20.6M | 0.967 | 1,180 |\n"
    ),
    "python_code": (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ),
    "cpp_code": (
        "#include <vector>\n\n"
        "int dot_sum(const std::vector<int>& a, const std::vector<int>& b) {\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < a.size(); ++i) {\n"
        "        acc += a[i] * b[i];\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    ),
    "math_latex": (
        "$$\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$$\n"
        "For all ε > 0, there exists δ > 0 such that |x - a| < δ implies |f(x) - L| < ε.\n"
        "Matrix identity: det(AB) = det(A)det(B), and ∇·(∇f) = Δf.\n"
    ),
    "literal_nl_tag": (
        "Literal tags like <nl> or spaces around <nl> stay untouched when real newlines\n"
        "are encoded directly inside the tokenizer vocabulary.\n"
    ),
}


def compute_tok_hash64(tok_path: str) -> int:
    with open(tok_path, "rb") as f:
        digest = hashlib.sha256(f.read()).digest()
    return int.from_bytes(digest[:8], "little")


def format_tok_hash64(val: int) -> str:
    return f"{int(val) & 0xFFFFFFFFFFFFFFFF:016x}"


def sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> Tuple[int, str]:
    h = hashlib.sha256()
    sz = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            sz += len(buf)
    return sz, h.hexdigest()


def hash64(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def clean_text(text: str, is_code: bool, min_chars: int, max_chars: int) -> Optional[str]:
    if not isinstance(text, str) or not text:
        return None
    # Normalize CRLF / CR -> LF so BPE never wastes tokens on '\r'
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = _RE_EXCESS_NL.sub("\n\n", s)
    # Preserve leading indentation for code; strip only trailing whitespace/newlines
    s = s.rstrip() if is_code else s.strip()
    n = len(s)
    if n < min_chars or n > max_chars:
        return None
    return s


def make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "drishi-v08-builder/1.0"})
    return sess


def http_get_json(sess: requests.Session, url: str, retries: int = 5, timeout: int = 30) -> Any:
    last_err: Optional[BaseException] = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            wait = min(30.0, 1.5 * (2 ** attempt))
            time.sleep(wait)
    raise RuntimeError(f"GET JSON failed after {retries} attempts for {url}: {last_err}")


def list_parquet_files(
    sess: requests.Session,
    repo: str,
    subdir: str,
    revision: str,
) -> List[str]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{subdir}"
    items = http_get_json(sess, url)
    files = sorted(it["path"] for it in items if it.get("type") == "file" and it.get("path", "").endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No parquet files found at {repo}@{revision}/{subdir}")
    return files


def select_strided(items: List[str], max_count: int) -> List[str]:
    if max_count <= 0 or len(items) <= max_count:
        return list(items)
    if max_count == 1:
        return [items[0]]
    # Evenly spaced across the full list (avoids single-crawl-dump bias!)
    idxs = [round(i * (len(items) - 1) / (max_count - 1)) for i in range(max_count)]
    seen = set()
    out: List[str] = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    return out


def hf_resolve_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP-Range file reader with retry/backoff and small footer cache for PyArrow."""

    def __init__(self, sess: requests.Session, url: str, retries: int = 5, timeout: int = 45) -> None:
        self.sess = sess
        self.url = url
        self.retries = retries
        self.timeout = timeout
        self.pos = 0
        self.bytes_fetched = 0
        self._tail_start = -1
        self._tail_buf = b""

        last_err: Optional[BaseException] = None
        for attempt in range(retries):
            try:
                h = sess.head(url, allow_redirects=True, timeout=timeout)
                if h.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {h.status_code}", response=h)
                h.raise_for_status()
                self.final_url = h.url
                self.size = int(h.headers["Content-Length"])
                break
            except Exception as e:
                last_err = e
                time.sleep(min(30.0, 1.5 * (2 ** attempt)))
        else:
            raise RuntimeError(f"HEAD failed for {url}: {last_err}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        if self.pos < 0:
            self.pos = 0
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        # Serve Parquet footer probes from cached tail if available
        if self._tail_start >= 0 and start >= self._tail_start and end < self._tail_start + len(self._tail_buf):
            s0 = start - self._tail_start
            return self._tail_buf[s0 : s0 + (end - start + 1)]
        req_start = start
        # Pre-fetch last 256 KB on footer probe so Arrow footer reads take 1 round-trip
        if end >= self.size - 1 and (end - start + 1) < 262144 and self.size > 0:
            req_start = max(0, self.size - 262144)
        last_err: Optional[BaseException] = None
        for attempt in range(self.retries):
            try:
                r = self.sess.get(
                    self.final_url,
                    headers={"Range": f"bytes={req_start}-{end}"},
                    timeout=self.timeout,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                if r.status_code == 403 and attempt == 0:
                    # Signed redirect may have expired; re-resolve
                    h = self.sess.head(self.url, allow_redirects=True, timeout=self.timeout)
                    h.raise_for_status()
                    self.final_url = h.url
                    continue
                r.raise_for_status()
                data = r.content
                self.bytes_fetched += len(data)
                if end >= self.size - 1 and req_start < start:
                    self._tail_start = req_start
                    self._tail_buf = data
                    off = start - req_start
                    return data[off : off + (end - start + 1)]
                return data
            except Exception as e:
                last_err = e
                time.sleep(min(30.0, 1.5 * (2 ** attempt)))
        raise RuntimeError(f"Range GET {req_start}-{end} failed for {self.url}: {last_err}")

    def readinto(self, b) -> int:
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        end = min(self.size - 1, self.pos + n - 1)
        data = self._fetch(self.pos, end)
        got = len(data)
        b[:got] = data
        self.pos += got
        return got


def download_shard(sess: requests.Session, url: str, dst_path: str, retries: int = 4) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp = dst_path + ".part"
    last_err: Optional[BaseException] = None
    for attempt in range(retries):
        try:
            with sess.get(url, stream=True, allow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp, dst_path)
            return
        except Exception as e:
            last_err = e
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(min(30.0, 2.0 * (2 ** attempt)))
    raise RuntimeError(f"Shard download failed for {url}: {last_err}")


def _extract_doc_key(domain: str, row_cols: Dict[str, List[Any]], idx: int, text: str) -> str:
    if domain in ("fineweb", "wiki") and "id" in row_cols:
        v = row_cols["id"][idx]
        if v:
            return str(v)
    if domain == "code" and "blob_id" in row_cols:
        v = row_cols["blob_id"][idx]
        if v:
            return str(v)
    if domain == "math" and "url" in row_cols:
        v = row_cols["url"][idx]
        if v:
            return str(v)
    return hashlib.sha256(text[:512].encode("utf-8", "replace")).hexdigest()[:24]


def _extract_dump(meta_val: Any) -> Optional[str]:
    if isinstance(meta_val, dict):
        d = meta_val.get("dump")
        return str(d) if d else None
    return None


def iter_source_rows(
    sess: requests.Session,
    domain: str,
    repo: str,
    revision: str,
    shard_paths: List[str],
    columns: List[str],
    stream_mode: str,
    tmp_dir: str,
    seed: int,
    rg_stride_seed_offset: int = 0,
    max_rgs_per_shard: int = 0,
    interleave_rgs: bool = True,
    stats_out: Optional[Dict[str, Any]] = None,
) -> Iterator[Tuple[str, Dict[str, List[Any]], int]]:
    """Yield `(shard_path, col_dict, row_idx)` strided across multiple shards.

    In `range` mode, opens ParquetFile metadata over HTTP Range and reads row groups round-robin
    across shards (CC-MAIN dump diversity + zero shard disk usage).
    In `shard` mode, downloads one shard at a time into `tmp_dir` and deletes it immediately after.
    """
    rng = np.random.default_rng(seed + rg_stride_seed_offset)
    if stream_mode == "shard":
        for sp in shard_paths:
            local_p = os.path.join(tmp_dir, sp.replace("/", "__"))
            url = hf_resolve_url(repo, revision, sp)
            print(f"    [shard] downloading {repo}/{sp} ...", flush=True)
            download_shard(sess, url, local_p)
            try:
                pf = pq.ParquetFile(local_p)
                avail = set(pf.schema_arrow.names)
                use_cols = [c for c in columns if c in avail]
                rg_order = list(range(pf.num_row_groups))
                rng.shuffle(rg_order)
                if max_rgs_per_shard > 0:
                    rg_order = rg_order[:max_rgs_per_shard]
                for rg_i in rg_order:
                    tbl = pf.read_row_group(rg_i, columns=use_cols)
                    cd = {c: tbl[c].to_pylist() for c in use_cols}
                    n_rows = tbl.num_rows
                    if stats_out is not None:
                        stats_out["row_groups_read"] += 1
                    for r_i in range(n_rows):
                        yield sp, cd, r_i
            finally:
                if os.path.exists(local_p):
                    os.remove(local_p)
        return

    # HTTP-Range mode: open footer handles lazily/compactly and read RGs round-robin across shards
    handles: List[Tuple[str, HttpRangeFile, pq.ParquetFile, List[str], List[int]]] = []
    try:
        for sp in shard_paths:
            hf = HttpRangeFile(sess, hf_resolve_url(repo, revision, sp))
            pf = pq.ParquetFile(hf)
            avail = set(pf.schema_arrow.names)
            use_cols = [c for c in columns if c in avail]
            rg_order = list(range(pf.num_row_groups))
            rng.shuffle(rg_order)
            if max_rgs_per_shard > 0:
                rg_order = rg_order[:max_rgs_per_shard]
            handles.append((sp, hf, pf, use_cols, rg_order))
            if stats_out is not None:
                stats_out["shards_opened"].add(sp)

        if interleave_rgs:
            cursor = [0] * len(handles)
            while True:
                progressed = False
                for si, (sp, hf, pf, use_cols, rg_order) in enumerate(handles):
                    if cursor[si] >= len(rg_order):
                        continue
                    rg_i = rg_order[cursor[si]]
                    cursor[si] += 1
                    progressed = True
                    prev_b = hf.bytes_fetched
                    tbl = pf.read_row_group(rg_i, columns=use_cols)
                    if stats_out is not None:
                        stats_out["row_groups_read"] += 1
                        stats_out["range_bytes_fetched"] += (hf.bytes_fetched - prev_b)
                    cd = {c: tbl[c].to_pylist() for c in use_cols}
                    n_rows = tbl.num_rows
                    for r_i in range(n_rows):
                        yield sp, cd, r_i
                if not progressed:
                    break
        else:
            for sp, hf, pf, use_cols, rg_order in handles:
                for rg_i in rg_order:
                    prev_b = hf.bytes_fetched
                    tbl = pf.read_row_group(rg_i, columns=use_cols)
                    if stats_out is not None:
                        stats_out["row_groups_read"] += 1
                        stats_out["range_bytes_fetched"] += (hf.bytes_fetched - prev_b)
                    cd = {c: tbl[c].to_pylist() for c in use_cols}
                    for r_i in range(tbl.num_rows):
                        yield sp, cd, r_i
    finally:
        for _, hf, _, _, _ in handles:
            try:
                hf.close()
            except Exception:
                pass


def compute_val_bps(train_target: int, val_target: int) -> int:
    # Reserve enough hash space so val fills cleanly before train finishes (min 1.5%, max 25%)
    frac = 1.8 * float(val_target) / max(float(train_target + val_target), 1.0)
    return max(150, min(2500, int(round(10000.0 * frac))))


def parse_code_mix(spec: Optional[str]) -> Dict[str, float]:
    if not spec:
        return dict(DEFAULT_CODE_LANG_MIX)
    out: Dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[k.strip()] = float(v.strip())
    tot = sum(out.values())
    if tot <= 0:
        raise ValueError("Code mix weights must sum > 0")
    return {k: v / tot for k, v in out.items()}


def resolve_revision(repo: str, no_pin: bool) -> str:
    return "main" if no_pin else PINNED_REVISIONS.get(repo, "main")


def benchmark_tokenizer(tok: Tokenizer) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    all_ok = True
    for name, txt in FERTILITY_PROBES.items():
        ids = tok.encode(txt).ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        raw_b = len(txt.encode("utf-8"))
        n_tok = max(len(ids), 1)
        exact = (decoded == txt)
        all_ok = all_ok and exact
        results[name] = {
            "chars": len(txt),
            "utf8_bytes": raw_b,
            "tokens": len(ids),
            "bytes_per_token": raw_b / n_tok,
            "chars_per_token": len(txt) / n_tok,
            "roundtrip_exact": exact,
        }
    results["all_roundtrips_exact"] = all_ok
    return results


def train_tokenizer_v08(
    sess: requests.Session,
    out_dir: str,
    vocab_size: int,
    tok_sample_mb: float,
    stream_mode: str,
    tmp_dir: str,
    seed: int,
    no_pin: bool,
    code_mix: Dict[str, float],
    code_min_score: int,
    code_permissive_only: bool,
    min_chars: int,
    max_chars: int,
    val_bps_by_domain: Dict[str, int],
) -> Dict[str, Any]:
    """Phase A: Train real-`\\n` 16,384 ByteLevel BPE tokenizer on balanced train-only sample."""
    t0 = time.perf_counter()
    tok_path = os.path.join(out_dir, "tokenizer_v08.json")
    spec_path = os.path.join(out_dir, "TOKENIZER_SPEC.json")
    target_bytes_total = int(tok_sample_mb * 1024 * 1024)
    sample_stats: Dict[str, Dict[str, int]] = {}

    def sample_iter() -> Iterator[List[str]]:
        for dom in DOMAIN_ORDER:
            dom_target = max(16 * 1024, int(round(target_bytes_total * DOMAIN_WEIGHTS[dom])))
            meta = DOMAIN_META[dom]
            repo = meta["repo"]
            rev = resolve_revision(repo, no_pin)
            val_bps = val_bps_by_domain[dom]
            got_bytes = 0
            got_docs = 0
            print(f"[TokSample] {dom:<10} target={dom_target/1e6:.2f} MB from {repo}@{rev[:10]} ...", flush=True)

            if dom == "code":
                for lang, lw in code_mix.items():
                    lang_target = max(8 * 1024, int(round(dom_target * lw)))
                    lang_bytes = 0
                    shards = select_strided(list_parquet_files(sess, repo, lang, rev), 2)
                    for sp, cd, r_i in iter_source_rows(
                        sess, "code", repo, rev, shards, meta["columns"], stream_mode, tmp_dir,
                        seed=seed, rg_stride_seed_offset=hash(lang) % 997, max_rgs_per_shard=4, interleave_rgs=True,
                    ):
                        if "download_success" in cd and not cd["download_success"][r_i]:
                            continue
                        if code_permissive_only and cd.get("license_type", [None] * (r_i + 1))[r_i] != "permissive":
                            continue
                        sc = cd["int_score"][r_i] if "int_score" in cd else None
                        if sc is not None and sc < min(code_min_score, 3):
                            continue
                        if sc is not None and sc < code_min_score and lang_bytes < lang_target // 2:
                            continue
                        cleaned = clean_text(cd["text"][r_i], is_code=True, min_chars=min_chars, max_chars=max_chars)
                        if cleaned is None:
                            continue
                        dk = _extract_doc_key("code", cd, r_i, cleaned)
                        if (hash64(f"code:{dk}") % 10000) < val_bps:
                            continue
                        b_len = len(cleaned.encode("utf-8"))
                        yield [cleaned]
                        lang_bytes += b_len
                        got_bytes += b_len
                        got_docs += 1
                        if lang_bytes >= lang_target:
                            break
            else:
                shards = select_strided(list_parquet_files(sess, repo, meta["subdir"], rev), min(6, meta["max_shards"]))
                batch: List[str] = []
                for sp, cd, r_i in iter_source_rows(
                    sess, dom, repo, rev, shards, meta["columns"], stream_mode, tmp_dir,
                    seed=seed, rg_stride_seed_offset=DOMAIN_ORDER.index(dom) * 31, max_rgs_per_shard=4, interleave_rgs=True,
                ):
                    cleaned = clean_text(cd[meta["text_col"]][r_i], is_code=False, min_chars=min_chars, max_chars=max_chars)
                    if cleaned is None:
                        continue
                    dk = _extract_doc_key(dom, cd, r_i, cleaned)
                    if (hash64(f"{dom}:{dk}") % 10000) < val_bps:
                        continue
                    b_len = len(cleaned.encode("utf-8"))
                    batch.append(cleaned)
                    got_bytes += b_len
                    got_docs += 1
                    if len(batch) >= 256:
                        yield batch
                        batch = []
                    if got_bytes >= dom_target:
                        break
                if batch:
                    yield batch
            sample_stats[dom] = {"docs": got_docs, "utf8_bytes": got_bytes}
            print(f"  -> sampled {got_docs:,} docs ({got_bytes/1e6:.2f} MB)", flush=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special_added = [
        AddedToken(t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
        for t in SPECIAL_TOKENS_V08
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_added,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    print(f"[Phase A] Training ByteLevel BPE (vocab={vocab_size}, real '\\n', 8 specials) ...", flush=True)
    tok.train_from_iterator(sample_iter(), trainer=trainer)

    # Hard assertions on special token IDs and absence of legacy <nl>
    for expected_id, name in enumerate(SPECIAL_TOKENS_V08):
        actual = tok.token_to_id(name)
        if actual != expected_id:
            raise RuntimeError(f"Special token {name} got id={actual}, expected {expected_id}")
    assert tok.token_to_id("<nl>") is None, "Legacy <nl> must NOT be a special token in v0.8!"

    tok.save(tok_path)
    tok_sz, tok_sha = sha256_file(tok_path)
    tok_hash64 = format_tok_hash64(compute_tok_hash64(tok_path))
    probes = benchmark_tokenizer(tok)
    if not probes["all_roundtrips_exact"]:
        bad = [k for k, v in probes.items() if isinstance(v, dict) and not v["roundtrip_exact"]]
        raise RuntimeError(f"Tokenizer round-trip mismatch on probes: {bad}")

    spec = {
        "schema_version": 1,
        "name": "drishi-v08-bpe16k-realnl",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tokenizer_file": os.path.basename(tok_path),
        "vocab_size": int(tok.get_vocab_size()),
        "target_vocab_size": int(vocab_size),
        "pre_tokenizer": "ByteLevel(add_prefix_space=False, use_regex=True)",
        "decoder": "ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)",
        "uses_real_newline": True,
        "uses_legacy_nl_tag": False,
        "special_tokens": {t: i for i, t in enumerate(SPECIAL_TOKENS_V08)},
        "sha256": tok_sha,
        "tok_sha256_prefix": tok_hash64,
        "file_bytes": tok_sz,
        "train_sample_mb_target": float(tok_sample_mb),
        "train_sample_by_domain": sample_stats,
        "fertility_probes": probes,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    print(f"[Phase A] Saved {tok_path} (tokhash={tok_hash64}, V={tok.get_vocab_size()}) & {spec_path}", flush=True)
    return spec


class BucketShuffler:
    """Disk-safe K-bucket document shuffler (~1.51 GB peak disk, ~50 MB peak RAM for 750M toks)."""

    def __init__(self, bucket_dir: str, num_buckets: int = 64, seed: int = 42) -> None:
        self.bucket_dir = bucket_dir
        self.num_buckets = int(num_buckets)
        self.seed = int(seed)
        os.makedirs(bucket_dir, exist_ok=True)
        self._paths = [os.path.join(bucket_dir, f"b_{i:02d}.bin") for i in range(self.num_buckets)]
        self._files = [open(p, "wb") for p in self._paths]
        self.doc_counts = [0] * self.num_buckets
        self.total_tokens = 0
        self.total_docs = 0

    def add(self, domain: str, doc_key: str, ids_with_eos: np.ndarray) -> None:
        bi = hash64(f"shuf:{self.seed}:{domain}:{doc_key}") % self.num_buckets
        n = int(ids_with_eos.size)
        f = self._files[bi]
        f.write(struct.pack("<I", n))
        f.write(ids_with_eos.tobytes())
        self.doc_counts[bi] += 1
        self.total_docs += 1
        self.total_tokens += n

    def finalize_into(self, dst_path: str) -> Dict[str, Any]:
        for f in self._files:
            f.close()
        self._files = []

        rng = np.random.default_rng(self.seed + 777)
        written_toks = 0
        written_docs = 0
        with open(dst_path, "wb") as fout:
            for bi, p in enumerate(self._paths):
                if not os.path.exists(p):
                    continue
                docs: List[bytes] = []
                with open(p, "rb") as fb:
                    while True:
                        hdr = fb.read(4)
                        if not hdr:
                            break
                        (n,) = struct.unpack("<I", hdr)
                        payload = fb.read(n * 2)
                        if len(payload) != n * 2:
                            raise RuntimeError(f"Truncated record in bucket {p}")
                        docs.append(payload)
                        written_toks += n
                os.remove(p)
                if docs:
                    order = rng.permutation(len(docs))
                    for oi in order:
                        fout.write(docs[int(oi)])
                    written_docs += len(docs)
                if (bi + 1) % 16 == 0 or bi == self.num_buckets - 1:
                    print(f"    [shuffle] merged bucket {bi+1}/{self.num_buckets} ({written_toks:,} toks)", flush=True)
        try:
            os.rmdir(self.bucket_dir)
        except OSError:
            pass
        assert written_toks == self.total_tokens and written_docs == self.total_docs
        return {"num_buckets": self.num_buckets, "written_tokens": written_toks, "written_docs": written_docs}

    def close_abort(self) -> None:
        for f in self._files:
            try:
                f.close()
            except Exception:
                pass
        self._files = []


def encode_stage1_dataset(
    sess: requests.Session,
    out_dir: str,
    tok: Tokenizer,
    tok_spec: Dict[str, Any],
    total_tokens: int,
    val_tokens_per_domain: int,
    num_buckets: int,
    stream_mode: str,
    tmp_dir: str,
    seed: int,
    no_pin: bool,
    code_mix: Dict[str, float],
    code_min_score: int,
    code_permissive_only: bool,
    min_chars: int,
    max_chars: int,
    max_shards_scale: float,
    val_bps_by_domain: Dict[str, int],
) -> Dict[str, Any]:
    """Phase B: Encode 5-domain train_stage1.bin + 5 per-domain held-out val_*.bin rulers."""
    t0 = time.perf_counter()
    vocab_size = int(tok.get_vocab_size())
    assert vocab_size <= 65535, "uint16 .bin format requires vocab_size <= 65535"

    freq = np.zeros(vocab_size, dtype=np.int64)
    bucket_dir = os.path.join(tmp_dir, "shuffle_buckets")
    if os.path.exists(bucket_dir):
        shutil.rmtree(bucket_dir)
    shuffler = BucketShuffler(bucket_dir, num_buckets=num_buckets, seed=seed)

    val_dir = out_dir
    domain_reports: Dict[str, Any] = {}
    val_segment_map: List[Dict[str, Any]] = []
    train_raw_bytes_total = 0
    val_raw_bytes_total = 0
    val_tokens_total = 0
    val_docs_total = 0
    total_overlap = 0

    def encode_and_commit(
        dom: str,
        batch_items: List[Tuple[str, str, int, bool, Dict[str, Any]]],
        val_fout,
        val_hashes: Set[int],
        val_state: Dict[str, int],
        train_state: Dict[str, int],
        train_target: int,
        val_target: int,
        extra_counts: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, bool]:
        nonlocal train_raw_bytes_total, val_raw_bytes_total, val_tokens_total, val_docs_total, total_overlap
        if not batch_items:
            return (train_state["tokens"] >= train_target), (val_state["tokens"] >= val_target)
        texts = [x[1] for x in batch_items]
        encs = tok.encode_batch(texts)
        for (dk, txt, h_val, is_val, meta_info), enc in zip(batch_items, encs):
            raw_b = len(txt.encode("utf-8"))
            ids = enc.ids
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype="<u2")
            arr[:-1] = np.asarray(ids, dtype="<u2")
            arr[-1] = EOS_ID
            n_tok = int(arr.size)

            if is_val:
                if val_state["tokens"] < val_target:
                    val_hashes.add(h_val)
                    arr.tofile(val_fout)
                    val_state["tokens"] += n_tok
                    val_state["docs"] += 1
                    val_state["raw_bytes"] += raw_b
                    val_tokens_total += n_tok
                    val_docs_total += 1
                    val_raw_bytes_total += raw_b
                # Always drop hash-reserved val docs from train (even after val fills!)
                continue

            if h_val in val_hashes:
                total_overlap += 1
                raise RuntimeError(f"Train/Val hash overlap detected in domain={dom}!")
            if train_state["tokens"] >= train_target:
                continue
            shuffler.add(dom, dk, arr)
            np.add(freq, np.bincount(arr, minlength=vocab_size), out=freq)
            train_state["tokens"] += n_tok
            train_state["docs"] += 1
            train_state["raw_bytes"] += raw_b
            train_raw_bytes_total += raw_b
            if extra_counts is not None:
                if meta_info.get("int_score") is not None:
                    extra_counts["score_counts"][str(meta_info["int_score"])] += 1
                if meta_info.get("license_type") is not None:
                    extra_counts["license_counts"][str(meta_info["license_type"])] += 1
                if meta_info.get("dump") is not None:
                    extra_counts["dump_counts"][str(meta_info["dump"])] += 1
        return (train_state["tokens"] >= train_target), (val_state["tokens"] >= val_target)

    try:
        for dom in DOMAIN_ORDER:
            dt0 = time.perf_counter()
            meta = DOMAIN_META[dom]
            repo = meta["repo"]
            rev = resolve_revision(repo, no_pin)
            train_target = int(round(total_tokens * DOMAIN_WEIGHTS[dom]))
            val_target = int(val_tokens_per_domain)
            val_bps = val_bps_by_domain[dom]
            val_path = os.path.join(val_dir, DOMAIN_VAL_FILENAMES[dom])

            val_hashes: Set[int] = set()
            val_state = {"tokens": 0, "docs": 0, "raw_bytes": 0}
            train_state = {"tokens": 0, "docs": 0, "raw_bytes": 0}
            rejected = 0
            stream_stats: Dict[str, Any] = {"shards_opened": set(), "row_groups_read": 0, "range_bytes_fetched": 0}
            dump_counts: collections.Counter = collections.Counter()

            print(
                f"\n[Phase B] Domain={dom:<10} | train_target={train_target:,} | val_target={val_target:,} | "
                f"val_bps={val_bps} | {repo}@{rev[:10]} ({stream_mode})",
                flush=True,
            )

            with open(val_path, "wb") as val_fout:
                if dom == "code":
                    lang_reports: Dict[str, Any] = {}
                    for lang, lw in code_mix.items():
                        lang_train_tgt = int(round(train_target * lw))
                        lang_val_tgt = max(2048, int(round(val_target * lw)))
                        lang_tr = {"tokens": 0, "docs": 0, "raw_bytes": 0}
                        lang_va = {"tokens": 0, "docs": 0, "raw_bytes": 0}
                        lang_rej = 0
                        lang_extra = {
                            "score_counts": collections.Counter(),
                            "license_counts": collections.Counter(),
                            "dump_counts": collections.Counter(),
                        }
                        used_score3_fallback = False

                        all_shards = list_parquet_files(sess, repo, lang, rev)
                        n_sh = max(1, int(round(meta["max_shards_per_lang"] * max_shards_scale)))
                        shards = select_strided(all_shards, n_sh)

                        def run_code_pass(min_sc: int, exact_sc: Optional[int] = None) -> None:
                            nonlocal lang_rej, rejected
                            batch_items: List[Tuple[str, str, int, bool, Dict[str, Any]]] = []
                            for sp, cd, r_i in iter_source_rows(
                                sess, "code", repo, rev, shards, meta["columns"], stream_mode, tmp_dir,
                                seed=seed, rg_stride_seed_offset=100 + hash(lang) % 997,
                                max_rgs_per_shard=0, interleave_rgs=True, stats_out=stream_stats,
                            ):
                                if "download_success" in cd and not cd["download_success"][r_i]:
                                    lang_rej += 1
                                    rejected += 1
                                    continue
                                lt = cd["license_type"][r_i] if "license_type" in cd else "unknown"
                                if code_permissive_only and lt != "permissive":
                                    lang_rej += 1
                                    rejected += 1
                                    continue
                                sc = cd["int_score"][r_i] if "int_score" in cd else None
                                if exact_sc is not None:
                                    if sc != exact_sc:
                                        continue
                                elif sc is not None and sc < min_sc:
                                    lang_rej += 1
                                    rejected += 1
                                    continue
                                cleaned = clean_text(cd["text"][r_i], is_code=True, min_chars=min_chars, max_chars=max_chars)
                                if cleaned is None:
                                    lang_rej += 1
                                    rejected += 1
                                    continue
                                dk = _extract_doc_key("code", cd, r_i, cleaned)
                                h_val = hash64(f"code:{dk}")
                                is_val = (h_val % 10000) < val_bps
                                batch_items.append((dk, cleaned, h_val, is_val, {"int_score": sc, "license_type": lt}))
                                if len(batch_items) >= 256:
                                    tr_d, va_d = encode_and_commit(
                                        "code", batch_items, val_fout, val_hashes, lang_va, lang_tr,
                                        lang_train_tgt, lang_val_tgt, extra_counts=lang_extra,
                                    )
                                    batch_items = []
                                    if tr_d and va_d:
                                        break
                            if batch_items:
                                encode_and_commit(
                                    "code", batch_items, val_fout, val_hashes, lang_va, lang_tr,
                                    lang_train_tgt, lang_val_tgt, extra_counts=lang_extra,
                                )

                        run_code_pass(code_min_score)
                        # Guard: gracefully fall back to int_score == 3 if a smaller language runs short
                        if code_min_score > 3 and (lang_tr["tokens"] < lang_train_tgt or lang_va["tokens"] < lang_val_tgt):
                            used_score3_fallback = True
                            print(
                                f"    [code:{lang}] score>={code_min_score} yielded {lang_tr['tokens']:,}/{lang_train_tgt:,} toks; "
                                f"falling back to int_score==3 for remainder",
                                flush=True,
                            )
                            run_code_pass(3, exact_sc=3)

                        train_state["tokens"] += lang_tr["tokens"]
                        train_state["docs"] += lang_tr["docs"]
                        train_state["raw_bytes"] += lang_tr["raw_bytes"]
                        val_state["tokens"] += lang_va["tokens"]
                        val_state["docs"] += lang_va["docs"]
                        val_state["raw_bytes"] += lang_va["raw_bytes"]
                        lang_reports[lang] = {
                            "target_share_of_code": lw,
                            "shards_selected": shards,
                            "train_tokens": lang_tr["tokens"],
                            "train_docs": lang_tr["docs"],
                            "train_bytes_per_tok": lang_tr["raw_bytes"] / max(lang_tr["tokens"], 1),
                            "val_tokens": lang_va["tokens"],
                            "val_docs": lang_va["docs"],
                            "rejected_docs": lang_rej,
                            "used_score3_fallback": used_score3_fallback,
                            "score_counts": dict(sorted(lang_extra["score_counts"].items())),
                            "license_counts": dict(lang_extra["license_counts"]),
                        }
                        print(
                            f"    [code:{lang:<10}] train={lang_tr['tokens']:,} ({lang_tr['docs']:,} docs) | "
                            f"val={lang_va['tokens']:,} | fallback_s3={used_score3_fallback} | "
                            f"scores={lang_reports[lang]['score_counts']} | lic={lang_reports[lang]['license_counts']}",
                            flush=True,
                        )
                    extra_domain = {"languages": lang_reports, "code_min_score": code_min_score, "permissive_only": code_permissive_only}
                else:
                    all_shards = list_parquet_files(sess, repo, meta["subdir"], rev)
                    n_sh = max(1, int(round(meta["max_shards"] * max_shards_scale)))
                    shards = select_strided(all_shards, n_sh)
                    dom_extra = {
                        "score_counts": collections.Counter(),
                        "license_counts": collections.Counter(),
                        "dump_counts": dump_counts,
                    }
                    batch_items = []
                    for sp, cd, r_i in iter_source_rows(
                        sess, dom, repo, rev, shards, meta["columns"], stream_mode, tmp_dir,
                        seed=seed, rg_stride_seed_offset=DOMAIN_ORDER.index(dom) * 73,
                        max_rgs_per_shard=0, interleave_rgs=True, stats_out=stream_stats,
                    ):
                        cleaned = clean_text(cd[meta["text_col"]][r_i], is_code=False, min_chars=min_chars, max_chars=max_chars)
                        if cleaned is None:
                            rejected += 1
                            continue
                        dk = _extract_doc_key(dom, cd, r_i, cleaned)
                        h_val = hash64(f"{dom}:{dk}")
                        is_val = (h_val % 10000) < val_bps
                        mi: Dict[str, Any] = {}
                        if "metadata" in cd:
                            mi["dump"] = _extract_dump(cd["metadata"][r_i])
                        if "int_score" in cd:
                            mi["int_score"] = cd["int_score"][r_i]
                        batch_items.append((dk, cleaned, h_val, is_val, mi))
                        if len(batch_items) >= 256:
                            tr_d, va_d = encode_and_commit(
                                dom, batch_items, val_fout, val_hashes, val_state, train_state,
                                train_target, val_target, extra_counts=dom_extra,
                            )
                            batch_items = []
                            if tr_d and va_d:
                                break
                    if batch_items:
                        encode_and_commit(
                            dom, batch_items, val_fout, val_hashes, val_state, train_state,
                            train_target, val_target, extra_counts=dom_extra,
                        )
                    extra_domain = {
                        "shards_selected": shards,
                        "score_counts": dict(sorted(dom_extra["score_counts"].items())),
                        "dump_counts_top12": dict(dump_counts.most_common(12)),
                    }

            val_sz, val_sha = sha256_file(val_path)
            val_bpt = val_state["raw_bytes"] / max(val_state["tokens"], 1)
            tr_bpt = train_state["raw_bytes"] / max(train_state["tokens"], 1)
            domain_reports[dom] = {
                "repo": repo,
                "revision": rev,
                "subdir": meta["subdir"],
                "weight": DOMAIN_WEIGHTS[dom],
                "train_tokens": train_state["tokens"],
                "train_docs": train_state["docs"],
                "train_raw_utf8_bytes": train_state["raw_bytes"],
                "train_bytes_per_tok": tr_bpt,
                "rejected_docs": rejected,
                "val_file": DOMAIN_VAL_FILENAMES[dom],
                "val_tokens": val_state["tokens"],
                "val_docs": val_state["docs"],
                "val_raw_utf8_bytes": val_state["raw_bytes"],
                "val_bytes_per_tok": val_bpt,
                "val_file_bytes": val_sz,
                "val_sha256": val_sha,
                "val_bps": val_bps,
                "row_groups_read": stream_stats["row_groups_read"],
                "shards_opened": sorted(stream_stats["shards_opened"]),
                "range_bytes_fetched": stream_stats["range_bytes_fetched"],
                "elapsed_s": round(time.perf_counter() - dt0, 2),
                **extra_domain,
            }
            print(
                f"  -> {dom}: train={train_state['tokens']:,} toks ({train_state['docs']:,} docs, {tr_bpt:.3f} B/tok) | "
                f"val={val_state['tokens']:,} toks ({val_bpt:.3f} B/tok) | rgs={stream_stats['row_groups_read']} | "
                f"dl={stream_stats['range_bytes_fetched']/1e6:.1f} MB | {time.perf_counter()-dt0:.1f}s",
                flush=True,
            )

        # Merge per-domain val_*.bin -> val_stage1.bin (exact domain boundaries logged)
        val_merged_path = os.path.join(out_dir, "val_stage1.bin")
        cursor_tok = 0
        with open(val_merged_path, "wb") as fout:
            for dom in DOMAIN_ORDER:
                vp = os.path.join(out_dir, DOMAIN_VAL_FILENAMES[dom])
                n_tok = domain_reports[dom]["val_tokens"]
                with open(vp, "rb") as fin:
                    shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                val_segment_map.append({"domain": dom, "start": cursor_tok, "end": cursor_tok + n_tok, "bytes_per_tok": domain_reports[dom]["val_bytes_per_tok"]})
                cursor_tok += n_tok
        vm_sz, vm_sha = sha256_file(val_merged_path)

        # Save token_freq_v08.npy
        freq_path = os.path.join(out_dir, "token_freq_v08.npy")
        np.save(freq_path, freq)
        order = np.argsort(-freq)
        top256_cov = 100.0 * float(np.sum(freq[order[:256]])) / max(int(np.sum(freq)), 1)
        zero_freq = int(np.sum(freq == 0))

        # Global 64-bucket shuffle -> train_stage1.bin
        train_path = os.path.join(out_dir, "train_stage1.bin")
        print(f"\n[Phase B] Shuffling {shuffler.total_docs:,} docs ({shuffler.total_tokens:,} toks) across {num_buckets} buckets -> {train_path}", flush=True)
        shuf_info = shuffler.finalize_into(train_path)
        tr_sz, tr_sha = sha256_file(train_path)

        total_tr_toks = shuf_info["written_tokens"]
        global_tr_bpt = train_raw_bytes_total / max(total_tr_toks, 1)
        # Exact mix-weighted aggregate val B/tok matching train domain weights
        weighted_val_bpt = sum(DOMAIN_WEIGHTS[d] * domain_reports[d]["val_bytes_per_tok"] for d in DOMAIN_ORDER)
        merged_val_bpt = val_raw_bytes_total / max(val_tokens_total, 1)

        manifest = {
            "schema_version": 1,
            "name": "drishi-v08-stage1",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "seed": int(seed),
            "stream_mode": stream_mode,
            "vocab_size": vocab_size,
            "special_tokens": {t: i for i, t in enumerate(SPECIAL_TOKENS_V08)},
            "tokenizer_file": tok_spec["tokenizer_file"],
            "tokenizer_sha256": tok_spec["sha256"],
            "tok_sha256_prefix": tok_spec["tok_sha256_prefix"],
            "train_file": os.path.basename(train_path),
            "train_file_bytes": tr_sz,
            "train_sha256": tr_sha,
            "train_tokens": total_tr_toks,
            "train_docs": shuf_info["written_docs"],
            "train_bytes_per_tok": global_tr_bpt,
            "val_file": os.path.basename(val_merged_path),
            "val_file_bytes": vm_sz,
            "val_sha256": vm_sha,
            "val_tokens": val_tokens_total,
            "val_docs": val_docs_total,
            "val_bytes_per_tok": merged_val_bpt,
            "val_weighted_bytes_per_tok": weighted_val_bpt,
            "val_segments": val_segment_map,
            "token_freq_file": os.path.basename(freq_path),
            "top256_coverage_pct": top256_cov,
            "zero_freq_tokens": zero_freq,
            "val_train_hash_overlap": total_overlap,
            "shuffle": shuf_info,
            "domains": domain_reports,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        manifest_path = os.path.join(out_dir, "DATASET_MANIFEST.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(
            f"\n[Phase B] Done! {train_path} ({tr_sz/1e6:.1f} MB, {total_tr_toks:,} toks, {global_tr_bpt:.3f} B/tok) | "
            f"val_overlap={total_overlap} | top256={top256_cov:.2f}% | zero_freq={zero_freq} | {manifest_path}",
            flush=True,
        )
        return manifest
    except Exception:
        shuffler.close_abort()
        raise


def push_dataset_hf(out_dir: str, repo_id: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    print(f"[HF] Uploading {out_dir} -> private dataset {repo_id} ...", flush=True)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Drishiシ v0.8 Stage-1 dataset & manifests",
    )
    print(f"[HF] Upload complete: {repo_id}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Drishiシ v0.8 Stage-1 750M corpus & 16k real-\\n BPE tokenizer")
    p.add_argument("--out-dir", default="drishi/v4/data_v08", help="Output directory (never uses legacy data/)")
    p.add_argument("--tmp-dir", default=None, help="Temp directory for shuffle buckets / shard cache")
    p.add_argument("--total-tokens", type=int, default=750_000_000)
    p.add_argument("--val-tokens-per-domain", type=int, default=380_000)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--tok-sample-mb", type=float, default=80.0, help="MB of balanced train text for BPE training")
    p.add_argument("--num-buckets", type=int, default=64)
    p.add_argument("--stream-mode", choices=["range", "shard"], default="range")
    p.add_argument("--code-lang-mix", default=None, help="e.g. Python:0.45,Cpp:0.15,JavaScript:0.15,TypeScript:0.10,Rust:0.05,C:0.05,SQL:0.05")
    p.add_argument("--code-min-score", type=int, default=4, help="Min int_score for stack-edu (falls back to 3 if short)")
    p.add_argument("--code-permissive-only", action="store_true", help="Keep only license_type=='permissive' code docs")
    p.add_argument("--min-chars", type=int, default=100)
    p.add_argument("--max-chars", type=int, default=200_000)
    p.add_argument("--max-shards-scale", type=float, default=1.0, help="Scale shard fan-out (e.g. 0.25 for smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pin", action="store_true", help="Read HF main instead of Step-0 pinned commit SHAs")
    p.add_argument("--only-tokenizer", action="store_true")
    p.add_argument("--only-encode", action="store_true")
    p.add_argument("--tokenizer-path", default=None, help="Existing tokenizer_v08.json (for --only-encode)")
    p.add_argument("--smoke-test", action="store_true", help="Fast 1.5M-token live HF test across all 5 sources")
    p.add_argument("--push-hf-dataset", default=None, help="Optional private HF dataset repo_id to upload output")
    args = p.parse_args()

    if args.only_tokenizer and args.only_encode:
        raise SystemExit("Cannot combine --only-tokenizer and --only-encode")
    if args.vocab_size > 65535:
        raise SystemExit("vocab_size > 65535 requires uint32 bins")
    if os.path.abspath(args.out_dir).rstrip("/") == os.path.abspath("drishi/v4/data").rstrip("/"):
        raise SystemExit("Refusing to write v0.8 outputs into frozen legacy drishi/v4/data/!")

    if args.smoke_test:
        args.total_tokens = 1_500_000
        args.val_tokens_per_domain = 16_000
        args.tok_sample_mb = 3.0
        args.num_buckets = 8
        args.max_shards_scale = 0.25
        print("[SMOKE TEST] 1.5M train toks | 16k val/domain | 3 MB BPE sample | 8 buckets | HTTP-Range live HF")

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = args.tmp_dir or os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    code_mix = parse_code_mix(args.code_lang_mix)
    val_bps_by_domain = {
        dom: compute_val_bps(int(round(args.total_tokens * DOMAIN_WEIGHTS[dom])), args.val_tokens_per_domain)
        for dom in DOMAIN_ORDER
    }

    sess = make_session()
    try:
        tok_path = args.tokenizer_path or os.path.join(args.out_dir, "tokenizer_v08.json")
        spec_path = os.path.join(args.out_dir, "TOKENIZER_SPEC.json")

        if not args.only_encode:
            tok_spec = train_tokenizer_v08(
                sess=sess,
                out_dir=args.out_dir,
                vocab_size=args.vocab_size,
                tok_sample_mb=args.tok_sample_mb,
                stream_mode=args.stream_mode,
                tmp_dir=tmp_dir,
                seed=args.seed,
                no_pin=args.no_pin,
                code_mix=code_mix,
                code_min_score=args.code_min_score,
                code_permissive_only=args.code_permissive_only,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                val_bps_by_domain=val_bps_by_domain,
            )
            if args.only_tokenizer:
                return
        else:
            if not os.path.exists(tok_path):
                raise FileNotFoundError(f"Tokenizer not found for --only-encode: {tok_path}")
            if os.path.exists(spec_path):
                with open(spec_path, "r", encoding="utf-8") as f:
                    tok_spec = json.load(f)
            else:
                _, sha = sha256_file(tok_path)
                tok_spec = {
                    "tokenizer_file": os.path.basename(tok_path),
                    "sha256": sha,
                    "tok_sha256_prefix": format_tok_hash64(compute_tok_hash64(tok_path)),
                }

        tok = Tokenizer.from_file(tok_path)
        encode_stage1_dataset(
            sess=sess,
            out_dir=args.out_dir,
            tok=tok,
            tok_spec=tok_spec,
            total_tokens=args.total_tokens,
            val_tokens_per_domain=args.val_tokens_per_domain,
            num_buckets=args.num_buckets,
            stream_mode=args.stream_mode,
            tmp_dir=tmp_dir,
            seed=args.seed,
            no_pin=args.no_pin,
            code_mix=code_mix,
            code_min_score=args.code_min_score,
            code_permissive_only=args.code_permissive_only,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            max_shards_scale=args.max_shards_scale,
            val_bps_by_domain=val_bps_by_domain,
        )

        if args.push_hf_dataset:
            push_dataset_hf(args.out_dir, args.push_hf_dataset)
    finally:
        sess.close()
        if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass


if __name__ == "__main__":
    main()
