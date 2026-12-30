from __future__ import annotations

import argparse
import math
import time
from typing import List

import numpy as np

from drishi_format import DrishiMappedModel
from drishi_infer import DrishiEngine, sample_token


def ascii_bar(counts: np.ndarray, width: int = 16) -> str:
    """Compress hit counts across 2^B blocks into a compact density sparkline."""
    n = counts.shape[0]
    chars = " .:-=+*#%@"
    out = []
    max_v = float(np.max(counts)) if np.max(counts) > 0 else 1.0
    for i in range(width):
        a = (i * n) // width
        b = max(a + 1, ((i + 1) * n) // width)
        v = float(np.mean(counts[a:b])) / max_v
        ci = min(len(chars) - 1, int(v * (len(chars) - 1) + 0.5))
        out.append(chars[ci])
    return "".join(out)


def evaluate_k(
    model: DrishiMappedModel, data: bytes, active_k: int
) -> dict:
    h = model.hdr
    n_blocks = model.lo.num_blocks
    engine = DrishiEngine(model)
    counts = np.zeros((h.L, active_k, n_blocks), dtype=np.int64)

    n_pred = len(data) - 1
    total_loss = 0.0
    correct = 0
    sparse_bytes = 0

    t0 = time.perf_counter()
    for t in range(n_pred):
        tok = data[t]
        tgt = data[t + 1]
        logits, idxs, s_bytes = engine.forward_step(tok, active_k)
        sparse_bytes += s_bytes

        for l in range(h.L):
            for k in range(active_k):
                counts[l, k, int(idxs[l, k])] += 1

        shifted = logits.astype(np.float64)
        m = float(np.max(shifted))
        shifted -= m
        log_z = math.log(float(np.sum(np.exp(shifted))))
        total_loss += -(float(shifted[tgt]) - log_z)
        if int(np.argmax(logits)) == tgt:
            correct += 1
    dt = time.perf_counter() - t0

    avg_loss = total_loss / n_pred
    bpb = avg_loss / math.log(2.0)
    ppl = math.exp(min(avg_loss, 50.0))
    acc = 100.0 * correct / n_pred
    ms_per_tok = (dt * 1000.0) / n_pred
    kb_per_tok = (sparse_bytes / n_pred) / 1024.0
    pct_godown = 100.0 * (sparse_bytes / n_pred) / model.lo.blocks_raw_bytes

    total_slots = h.L * active_k * n_blocks
    dead_slots = int(np.sum(counts == 0))
    util_pct = 100.0 * (total_slots - dead_slots) / total_slots

    entropies = []
    for l in range(h.L):
        for k in range(active_k):
            c = counts[l, k]
            s = float(np.sum(c))
            if s <= 0:
                entropies.append(0.0)
                continue
            p = c[c > 0].astype(np.float64) / s
            ent = -float(np.sum(p * np.log2(p)))
            entropies.append(100.0 * ent / float(h.B))

    return {
        "k": active_k,
        "loss": avg_loss,
        "bpb": bpb,
        "ppl": ppl,
        "acc": acc,
        "ms_per_tok": ms_per_tok,
        "kb_per_tok": kb_per_tok,
        "pct_godown": pct_godown,
        "util_pct": util_pct,
        "dead": dead_slots,
        "total_slots": total_slots,
        "entropy_pct": float(np.mean(entropies)),
        "counts": counts,
    }


def greedy_complete(model: DrishiMappedModel, prompt: str, active_k: int, n_bytes: int) -> str:
    engine = DrishiEngine(model)
    logits = None
    for b in prompt.encode("utf-8"):
        logits, _, _ = engine.forward_step(b, active_k)
    assert logits is not None
    out = bytearray()
    rng = np.random.default_rng(0)
    for _ in range(n_bytes):
        nxt = sample_token(logits, rng, temp=0.0)
        out.append(nxt)
        logits, _, _ = engine.forward_step(nxt, active_k)
    return out.decode("utf-8", errors="replace").replace("\n", "\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drishi v0.1 diagnostics & bucket heatmap")
    parser.add_argument("model", help="Path to .drishi checkpoint")
    parser.add_argument("--data", required=True, help="Evaluation text file")
    parser.add_argument("--max-bytes", type=int, default=4096, help="Max bytes to evaluate")
    parser.add_argument("--k-list", default="1,2,4", help="Comma-separated K values to compare")
    parser.add_argument("--prompt", default="Drishi ek ", help="Shared prompt for completion compare")
    parser.add_argument("--gen-bytes", type=int, default=120, help="Bytes for side-by-side preview")
    args = parser.parse_args()

    with open(args.data, "rb") as f:
        raw = f.read(args.max_bytes)
    if len(raw) < 2:
        raise SystemExit("Evaluation file must contain at least 2 bytes")

    with DrishiMappedModel(args.model) as model:
        h = model.hdr
        ks: List[int] = sorted({int(x) for x in args.k_list.split(",") if x.strip()})
        ks = [k for k in ks if 1 <= k <= h.K_max]
        if not ks:
            ks = [h.K_max]

        print(f"=== Drishi シ Diagnostics: {args.model} ===")
        print(
            f"Config: d={h.d} L={h.L} B={h.B} ({model.lo.num_blocks} blks/bank) "
            f"K_max={h.K_max} m={h.m} | step={h.step} | eval={len(raw)} B"
        )
        print(
            f"Size  : total={model.lo.total_bytes / (1024*1024):.2f} MB "
            f"(dense={model.lo.dense_raw_bytes / 1024:.1f} KB, "
            f"sparse={model.lo.blocks_raw_bytes / (1024*1024):.2f} MB)\n"
        )

        print(
            f"{'K':>3} | {'Loss':>7} | {'BPB':>6} | {'PPL':>6} | {'Acc%':>6} | "
            f"{'Util%':>6} | {'Dead':>5} | {'Ent%':>6} | {'KB/tok':>7} | {'ms/tok':>6}"
        )
        print("-" * 82)
        results = []
        for k in ks:
            r = evaluate_k(model, raw, k)
            results.append(r)
            print(
                f"{r['k']:>3} | {r['loss']:>7.4f} | {r['bpb']:>6.3f} | {r['ppl']:>6.2f} | "
                f"{r['acc']:>5.1f}% | {r['util_pct']:>5.1f}% | {r['dead']:>5d} | "
                f"{r['entropy_pct']:>5.1f}% | {r['kb_per_tok']:>7.1f} | {r['ms_per_tok']:>6.2f}"
            )

        # Print detailed per-(layer, compass) heatmap for the largest evaluated K
        top = results[-1]
        print(f"\n--- Bucket Heatmap (K={top['k']}, 16 bins over {model.lo.num_blocks} blocks) ---")
        for l in range(h.L):
            for k in range(top["k"]):
                c = top["counts"][l, k]
                dead_c = int(np.sum(c == 0))
                print(
                    f"L{l} K{k}: [{ascii_bar(c)}] "
                    f"min={int(np.min(c)):>3} max={int(np.max(c)):>3} dead={dead_c:>2}"
                )

        print(f"\n--- Side-by-Side Greedy Completion (prompt={args.prompt!r}) ---")
        for k in ks:
            comp = greedy_complete(model, args.prompt, k, args.gen_bytes)
            print(f"[K={k}] {args.prompt}{comp}")


if __name__ == "__main__":
    main()
