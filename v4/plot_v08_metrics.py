#!/usr/bin/env python3
"""Generate paper-ready SVG (+ optional PNG) plots from Drishiシ v0.8 `stage1_metrics.jsonl`.

Zero required third-party dependencies for SVG output.
PNG export uses `matplotlib` if installed, otherwise falls back cleanly to `Pillow` (PIL).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

DOMAIN_COLORS: Dict[str, str] = {
    "fineweb": "#2563eb",
    "cosmopedia": "#059669",
    "code": "#d97706",
    "math": "#7c3aed",
    "wiki": "#dc2626",
}


def load_metrics_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    rows.sort(key=lambda r: int(r.get("step", 0)))
    return rows


def _nice_bounds(vals: List[float], pad_frac: float = 0.08, floor_zero: bool = False) -> Tuple[float, float]:
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    if floor_zero:
        lo = 0.0
    if abs(hi - lo) < 1e-6:
        hi = lo + 1.0
    pad = (hi - lo) * pad_frac
    return (0.0 if floor_zero else lo - pad), hi + pad


def _fmt_num(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


class _SvgPanel:
    def __init__(self, x0: float, y0: float, w: float, h: float, title: str, xlabel: str, ylabel: str) -> None:
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
        self.pl = 60.0
        self.pr = 18.0
        self.pt = 54.0
        self.pb = 44.0
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.elems: List[str] = []

    @property
    def ix(self) -> float:
        return self.x0 + self.pl

    @property
    def iy(self) -> float:
        return self.y0 + self.pt

    @property
    def iw(self) -> float:
        return self.w - self.pl - self.pr

    @property
    def ih(self) -> float:
        return self.h - self.pt - self.pb

    def map_xy(self, x: float, y: float, xmin: float, xmax: float, ymin: float, ymax: float) -> Tuple[float, float]:
        dx = max(xmax - xmin, 1e-9)
        dy = max(ymax - ymin, 1e-9)
        px = self.ix + (x - xmin) / dx * self.iw
        py = self.iy + (1.0 - (y - ymin) / dy) * self.ih
        return px, py

    def render_frame(self, xmin: float, xmax: float, ymin: float, ymax: float, ticks: int = 5) -> None:
        self.elems.append(
            f'<rect x="{self.x0:.1f}" y="{self.y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}" '
            f'rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
        )
        self.elems.append(
            f'<text x="{self.ix:.1f}" y="{self.y0+22:.1f}" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="14" font-weight="600" fill="#0f172a">{html.escape(self.title)}</text>'
        )
        for i in range(ticks + 1):
            frac = i / ticks
            yv = ymin + frac * (ymax - ymin)
            py = self.iy + (1.0 - frac) * self.ih
            self.elems.append(
                f'<line x1="{self.ix:.1f}" y1="{py:.1f}" x2="{self.ix+self.iw:.1f}" y2="{py:.1f}" '
                f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            self.elems.append(
                f'<text x="{self.ix-8:.1f}" y="{py+4:.1f}" text-anchor="end" '
                f'font-family="ui-monospace,monospace" font-size="10.5" fill="#475569">{_fmt_num(yv)}</text>'
            )
            xv = xmin + frac * (xmax - xmin)
            px = self.ix + frac * self.iw
            self.elems.append(
                f'<text x="{px:.1f}" y="{self.iy+self.ih+17:.1f}" text-anchor="middle" '
                f'font-family="ui-monospace,monospace" font-size="10.5" fill="#475569">{_fmt_num(xv)}</text>'
            )
        self.elems.append(
            f'<line x1="{self.ix:.1f}" y1="{self.iy:.1f}" x2="{self.ix:.1f}" y2="{self.iy+self.ih:.1f}" stroke="#64748b" stroke-width="1.2"/>'
        )
        self.elems.append(
            f'<line x1="{self.ix:.1f}" y1="{self.iy+self.ih:.1f}" x2="{self.ix+self.iw:.1f}" y2="{self.iy+self.ih:.1f}" stroke="#64748b" stroke-width="1.2"/>'
        )
        self.elems.append(
            f'<text x="{self.ix+self.iw/2:.1f}" y="{self.y0+self.h-10:.1f}" text-anchor="middle" '
            f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5" fill="#334155">{html.escape(self.xlabel)}</text>'
        )
        cy = self.iy + self.ih / 2
        self.elems.append(
            f'<text x="{self.x0+15:.1f}" y="{cy:.1f}" text-anchor="middle" transform="rotate(-90 {self.x0+15:.1f} {cy:.1f})" '
            f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="11.5" fill="#334155">{html.escape(self.ylabel)}</text>'
        )

    def add_line(
        self,
        xs: List[float],
        ys: List[float],
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        color: str,
        width: float = 2.2,
        dash: Optional[str] = None,
    ) -> None:
        if not xs:
            return
        pts = [self.map_xy(x, y, xmin, xmax, ymin, ymax) for x, y in zip(xs, ys)]
        d_str = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.elems.append(
            f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="{width:.1f}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'
        )
        for px, py in pts:
            self.elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.7" fill="{color}"/>')

    def add_legend(self, items: List[Tuple[str, str]]) -> None:
        lx = self.ix
        ly = self.y0 + 36.0
        col_w = 112.0
        for idx, (label, color) in enumerate(items):
            cx = lx + (idx % 3) * col_w
            cy = ly + (idx // 3) * 14
            self.elems.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+16:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="2.5"/>')
            self.elems.append(
                f'<text x="{cx+21:.1f}" y="{cy+3.5:.1f}" font-family="ui-sans-serif,system-ui,sans-serif" '
                f'font-size="10" fill="#1e293b">{html.escape(label)}</text>'
            )


def render_svg_dashboard(rows: List[Dict[str, Any]], out_svg: str, title: str = "Drishiシ v0.8 Stage-1 Training Metrics") -> None:
    if not rows:
        raise ValueError("No valid metric rows found in JSONL")

    has_toks = any(r.get("tokens_seen", 0) > 0 for r in rows)
    xs = [float(r["tokens_seen"]) / 1e6 if has_toks else float(r["step"]) for r in rows]
    xlab = "Tokens Seen (M)" if has_toks else "Step"
    xmin, xmax = _nice_bounds(xs, pad_frac=0.04, floor_zero=True)

    W, H = 1280, 440
    pw, ph = 406, 352
    gap = 18
    x_starts = [16, 16 + pw + gap, 16 + 2 * (pw + gap)]
    py0 = 66

    # Panel 1: Overall Cutie vs Lite (and optional Core/Deep)
    p1 = _SvgPanel(x_starts[0], py0, pw, ph, "Overall Validation BPB", xlab, "Bits per Byte (BPB)")
    series_1: List[Tuple[str, str, List[float], List[float], Optional[str]]] = []
    for key, label, color, dash in (
        ("cutie_bpb", "Cutie (K=16)", "#0f172a", None),
        ("lite_bpb", "Lite (K=2)", "#0284c7", None),
        ("deep_bpb", "Deep (K=8)", "#64748b", "5,3"),
        ("core_bpb", "Core (K=4)", "#94a3b8", "3,3"),
    ):
        sx, sy = zip(*[(x, float(r[key])) for x, r in zip(xs, rows) if r.get(key) is not None]) if any(r.get(key) is not None for r in rows) else ([], [])
        if sx:
            series_1.append((label, color, list(sx), list(sy), dash))
    all_y1 = [y for s in series_1 for y in s[3]]
    y1min, y1max = _nice_bounds(all_y1, pad_frac=0.14)
    p1.render_frame(xmin, xmax, y1min, y1max)
    for label, color, sx, sy, dash in series_1:
        p1.add_line(sx, sy, xmin, xmax, y1min, y1max, color, dash=dash)
    p1.add_legend([(s[0], s[1]) for s in series_1])

    # Panel 2: 5-Domain Val BPB breakdown (Cutie)
    p2 = _SvgPanel(x_starts[1], py0, pw, ph, "Per-Domain Val BPB (Cutie)", xlab, "Bits per Byte (BPB)")
    dom_names: List[str] = []
    for r in rows:
        db = r.get("domain_bpb") or {}
        for k in db:
            if k not in dom_names:
                dom_names.append(k)
    series_2: List[Tuple[str, str, List[float], List[float]]] = []
    fallback_colors = ["#0891b2", "#ea580c", "#4f46e5", "#16a34a", "#be123c"]
    for i, d in enumerate(dom_names):
        pts = [(x, float(r["domain_bpb"][d])) for x, r in zip(xs, rows) if isinstance(r.get("domain_bpb"), dict) and d in r["domain_bpb"]]
        if pts:
            col = DOMAIN_COLORS.get(d, fallback_colors[i % len(fallback_colors)])
            series_2.append((d, col, [p[0] for p in pts], [p[1] for p in pts]))
    all_y2 = [y for s in series_2 for y in s[3]] or [0.0, 1.0]
    y2min, y2max = _nice_bounds(all_y2, pad_frac=0.16)
    p2.render_frame(xmin, xmax, y2min, y2max)
    for label, color, sx, sy in series_2:
        p2.add_line(sx, sy, xmin, xmax, y2min, y2max, color, width=2.0)
    p2.add_legend([(s[0], s[1]) for s in series_2])

    # Panel 3: Routing Health (util%, ent%, flip%)
    p3 = _SvgPanel(x_starts[2], py0, pw, ph, "Sparse Routing Health (%)", xlab, "Percentage (%)")
    util_y = [float(r.get("util_pct", 0.0)) for r in rows]
    ent_y = [float(r.get("ent_pct", 0.0)) for r in rows]
    flip_y = [float(r.get("flip_pct", 0.0)) for r in rows]
    last_dead = int(rows[-1].get("dead", 0))
    p3.render_frame(xmin, xmax, 0.0, 105.0)
    p3.add_line(xs, util_y, xmin, xmax, 0.0, 105.0, "#16a34a", width=2.0)
    p3.add_line(xs, ent_y, xmin, xmax, 0.0, 105.0, "#2563eb", width=2.0)
    p3.add_line(xs, flip_y, xmin, xmax, 0.0, 105.0, "#ea580c", width=1.8, dash="4,3")
    p3.add_legend([("util %", "#16a34a"), ("entropy %", "#2563eb"), ("flip %", "#ea580c")])
    badge_bg = "#dcfce7" if last_dead == 0 else "#fee2e2"
    badge_fg = "#166534" if last_dead == 0 else "#991b1b"
    p3.elems.append(
        f'<rect x="{p3.x0+p3.w-108:.1f}" y="{p3.y0+8:.1f}" width="92" height="20" rx="10" fill="{badge_bg}"/>'
        f'<text x="{p3.x0+p3.w-62:.1f}" y="{p3.y0+21.5:.1f}" text-anchor="middle" '
        f'font-family="ui-monospace,monospace" font-size="10.5" font-weight="600" fill="{badge_fg}">dead={last_dead}</text>'
    )

    last = rows[-1]
    subtitle = (
        f"latest step={last.get('step')} | tokens={int(last.get('tokens_seen', 0)):,} | "
        f"cutie={last.get('cutie_bpb')} | lite={last.get('lite_bpb')} | "
        f"tok/s={last.get('tok_s')} | vram={last.get('vram_gb')} GiB"
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#f8fafc"/>',
        f'<text x="20" y="30" font-family="ui-sans-serif,system-ui,sans-serif" font-size="18" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="20" y="50" font-family="ui-monospace,monospace" font-size="11.5" fill="#475569">{html.escape(subtitle)}</text>',
        *p1.elems,
        *p2.elems,
        *p3.elems,
        "</svg>",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def render_png_dashboard(rows: List[Dict[str, Any]], out_png: str, title: str = "Drishiシ v0.8 Stage-1 Training Metrics") -> str:
    """Render PNG using matplotlib if installed, else clean Pillow fallback."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    has_toks = any(r.get("tokens_seen", 0) > 0 for r in rows)
    xs = [float(r["tokens_seen"]) / 1e6 if has_toks else float(r["step"]) for r in rows]
    xlab = "Tokens Seen (M)" if has_toks else "Step"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140)
        fig.suptitle(title, fontsize=13, fontweight="bold")
        for key, label, col, ls in (
            ("cutie_bpb", "Cutie (K=16)", "#0f172a", "-"),
            ("lite_bpb", "Lite (K=2)", "#0284c7", "-"),
            ("deep_bpb", "Deep (K=8)", "#64748b", "--"),
            ("core_bpb", "Core (K=4)", "#94a3b8", ":"),
        ):
            pts = [(x, float(r[key])) for x, r in zip(xs, rows) if r.get(key) is not None]
            if pts:
                axes[0].plot([p[0] for p in pts], [p[1] for p in pts], label=label, color=col, linestyle=ls, marker="o", ms=3)
        axes[0].set_title("Overall Val BPB"); axes[0].set_xlabel(xlab); axes[0].set_ylabel("BPB"); axes[0].grid(True, ls="--", alpha=0.4); axes[0].legend(fontsize=8)

        doms: List[str] = []
        for r in rows:
            for k in (r.get("domain_bpb") or {}):
                if k not in doms:
                    doms.append(k)
        for d in doms:
            pts = [(x, float(r["domain_bpb"][d])) for x, r in zip(xs, rows) if isinstance(r.get("domain_bpb"), dict) and d in r["domain_bpb"]]
            if pts:
                axes[1].plot([p[0] for p in pts], [p[1] for p in pts], label=d, color=DOMAIN_COLORS.get(d), marker="o", ms=3)
        axes[1].set_title("Per-Domain Val BPB (Cutie)"); axes[1].set_xlabel(xlab); axes[1].set_ylabel("BPB"); axes[1].grid(True, ls="--", alpha=0.4)
        if doms:
            axes[1].legend(fontsize=8)

        axes[2].plot(xs, [float(r.get("util_pct", 0.0)) for r in rows], label="util %", color="#16a34a", marker="o", ms=3)
        axes[2].plot(xs, [float(r.get("ent_pct", 0.0)) for r in rows], label="ent %", color="#2563eb", marker="o", ms=3)
        axes[2].plot(xs, [float(r.get("flip_pct", 0.0)) for r in rows], label="flip %", color="#ea580c", ls="--", marker="o", ms=3)
        axes[2].set_ylim(0, 105); axes[2].set_title(f"Routing Health (dead={rows[-1].get('dead', 0)})")
        axes[2].set_xlabel(xlab); axes[2].set_ylabel("%"); axes[2].grid(True, ls="--", alpha=0.4); axes[2].legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except ImportError:
        pass

    # Pure Pillow fallback (works on Termux ARM64 without matplotlib!)
    from PIL import Image, ImageDraw

    W, H = 1280, 440
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    pil_title = title.replace("シ", "")
    draw.text((20, 16), pil_title, fill=(15, 23, 42))
    last = rows[-1]
    draw.text(
        (20, 38),
        f"step={last.get('step')} | tokens={int(last.get('tokens_seen', 0)):,} | "
        f"cutie={last.get('cutie_bpb')} | lite={last.get('lite_bpb')} | dead={last.get('dead', 0)}",
        fill=(71, 85, 105),
    )

    def hex_rgb(hx: str) -> Tuple[int, int, int]:
        hx = hx.lstrip("#")
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    xmin, xmax = _nice_bounds(xs, pad_frac=0.04, floor_zero=True)
    pw, ph, gap, py0 = 406, 352, 18, 66

    def draw_panel(px0: int, ptitle: str, lines: List[Tuple[str, str, List[float], List[float]]], force_0_105: bool = False) -> None:
        draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(255, 255, 255), outline=(226, 232, 240))
        draw.text((px0 + 56, py0 + 8), ptitle, fill=(15, 23, 42))
        ix, iy, iw, ih = px0 + 56, py0 + 58, pw - 74, ph - 102
        all_y = [y for l in lines for y in l[3]] or [0.0, 1.0]
        ymin, ymax = (0.0, 105.0) if force_0_105 else _nice_bounds(all_y, pad_frac=0.14)
        for i in range(5):
            fr = i / 4.0
            py = int(iy + (1.0 - fr) * ih)
            draw.line([(ix, py), (ix + iw, py)], fill=(226, 232, 240))
            draw.text((px0 + 8, py - 6), _fmt_num(ymin + fr * (ymax - ymin)), fill=(71, 85, 105))
            px = int(ix + fr * iw)
            draw.text((px - 10, iy + ih + 6), _fmt_num(xmin + fr * (xmax - xmin)), fill=(71, 85, 105))
        draw.line([(ix, iy), (ix, iy + ih)], fill=(100, 116, 139))
        draw.line([(ix, iy + ih), (ix + iw, iy + ih)], fill=(100, 116, 139))
        draw.text((ix + iw // 2 - 40, iy + ih + 22), xlab, fill=(51, 65, 85))
        for li, (label, hx, sx, sy) in enumerate(lines):
            col = hex_rgb(hx)
            lx = ix + (li % 3) * 108
            ly = py0 + 26 + (li // 3) * 14
            draw.line([(lx, ly + 5), (lx + 14, ly + 5)], fill=col, width=2)
            draw.text((lx + 18, ly), label, fill=(30, 41, 59))
            pts = [
                (
                    ix + (x - xmin) / max(xmax - xmin, 1e-9) * iw,
                    iy + (1.0 - (y - ymin) / max(ymax - ymin, 1e-9)) * ih,
                )
                for x, y in zip(sx, sy)
            ]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            for cx, cy in pts:
                draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=col)

    l1 = []
    for k, lbl, hx in (("cutie_bpb", "Cutie", "#0f172a"), ("lite_bpb", "Lite", "#0284c7"), ("deep_bpb", "Deep", "#64748b")):
        pts = [(x, float(r[k])) for x, r in zip(xs, rows) if r.get(k) is not None]
        if pts:
            l1.append((lbl, hx, [p[0] for p in pts], [p[1] for p in pts]))
    draw_panel(16, "Overall Val BPB", l1)

    doms: List[str] = []
    for r in rows:
        for k in (r.get("domain_bpb") or {}):
            if k not in doms:
                doms.append(k)
    l2 = []
    for d in doms:
        pts = [(x, float(r["domain_bpb"][d])) for x, r in zip(xs, rows) if isinstance(r.get("domain_bpb"), dict) and d in r["domain_bpb"]]
        if pts:
            l2.append((d, DOMAIN_COLORS.get(d, "#475569"), [p[0] for p in pts], [p[1] for p in pts]))
    draw_panel(16 + pw + gap, "Per-Domain BPB (Cutie)", l2)

    l3 = [
        ("util%", "#16a34a", xs, [float(r.get("util_pct", 0.0)) for r in rows]),
        ("ent%", "#2563eb", xs, [float(r.get("ent_pct", 0.0)) for r in rows]),
        ("flip%", "#ea580c", xs, [float(r.get("flip_pct", 0.0)) for r in rows]),
    ]
    draw_panel(16 + 2 * (pw + gap), f"Routing Health (dead={last.get('dead', 0)})", l3, force_0_105=True)
    img.save(out_png)
    return "pillow"


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Drishiシ v0.8 stage1_metrics.jsonl to SVG (+ optional PNG)")
    p.add_argument("metrics_jsonl", help="Path to stage1_metrics.jsonl")
    p.add_argument("--out-svg", default=None, help="Output SVG path (default alongside input)")
    p.add_argument("--out-png", default=None, help="Optional output PNG path (matplotlib or Pillow fallback)")
    p.add_argument("--title", default="Drishiシ v0.8 Stage-1 Training Metrics")
    args = p.parse_args()

    rows = load_metrics_jsonl(args.metrics_jsonl)
    if not rows:
        raise SystemExit(f"No valid metric records in {args.metrics_jsonl}")

    out_svg = args.out_svg or os.path.splitext(args.metrics_jsonl)[0] + ".svg"
    render_svg_dashboard(rows, out_svg, title=args.title)
    print(f"[Plot] Wrote SVG ({len(rows)} eval pts): {out_svg}")

    if args.out_png:
        backend = render_png_dashboard(rows, args.out_png, title=args.title)
        print(f"[Plot] Wrote PNG via {backend}: {args.out_png}")


if __name__ == "__main__":
    main()
