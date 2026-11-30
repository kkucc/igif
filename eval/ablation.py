"""Ablation of igif's stages at one size cap (default 1.9 MB) on every manifest clip.

  python eval/ablation.py [--cap 1.9] [--clips F float shooy] [--out results/ablation]

Variants are cumulative: a) weighted palette (uniform Bayer, no freeze, no blur), b) + no dither on the
background, c0) + temporal freeze without ghosting fixes, c) + freeze with fixes (max staleness, camera-motion
refresh, smooth tau ramp), d) + background blur, e) + background quantisation (Phase 1 default).
Variants without the freeze have no rate knob: they are encoded once and flagged `over_cap` if too big;
freeze variants that cannot reach the cap are encoded at quality 0 and flagged the same way.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from media import PipelineError, load_manifest, make_reference, read_frames
from metrics import check_gif, evaluate
from ours import check_loader_parity, clip_args, igif_exe, parse_result, run_igif

NO_SIMPLIFY = ["--blur", "0", "--bg-quant", "1"]
NO_FIXES = ["--tau-gamma", "1", "--max-stale", "0", "--motion-refresh", "0"]
VARIANTS = [
    ("a", "weighted palette", ["--dither-mode", "uniform", "--tau-bg", "0", "--tau-roi", "0", *NO_SIMPLIFY], False),
    ("b", "+ no bg dither", ["--tau-bg", "0", "--tau-roi", "0", *NO_SIMPLIFY], False),
    ("c0", "+ freeze (no fixes)", [*NO_SIMPLIFY, *NO_FIXES], True),
    ("c", "+ freeze (fixed)", NO_SIMPLIFY, True),
    ("d", "+ bg blur", ["--blur", "2", "--bg-quant", "1"], True),
    ("e", "+ bg quantisation", ["--blur", "2", "--bg-quant", "12"], True),  # = Phase 1 defaults
]
FIELDS = ["clip", "variant", "label", "cap_mb", "status", "quality", "bytes", "frames", "masked_ssim", "bg_ssim",
          "full_ssim", "flicker_out", "flicker_src", "flicker_delta"]


def encode(exe, clip, extra, rate, cap, gif):
    if rate:
        rc, out, err = run_igif(exe, [*clip_args(clip), *extra, "--target-mb", f"{cap:g}", "-o", str(gif)])
        res = parse_result(out)
        if res and res["status"] == "ok":
            return "ok", res
        if not res:
            raise PipelineError(f"igif failed:\n{err}")
    rc, out, err = run_igif(exe, [*clip_args(clip), *extra, "--quality", "0" if rate else "1", "-o", str(gif)])
    res = parse_result(out)
    if rc != 0 or not res:
        raise PipelineError(f"igif failed:\n{err}")
    return ("ok" if int(res["bytes"]) <= cap * 1e6 else "over_cap"), res


def pick_frames(ref):
    """Middle frame, plus the frame 2 after the largest background motion in the middle 80% of the clip
    (where freeze ghosting shows). Dark frames (fades, cuts to black) are never picked."""
    W, H = ref["width"], ref["height"]
    n = ref["frames"]
    prev, motion, luma = None, [0.0], []
    for f in read_frames(ref["path"], W, H):
        luma.append(float(f[..., :3].mean()))
        if prev is not None:
            bg = f[..., 3] < 128
            d = np.abs(f[..., :3].astype(np.int16) - prev[..., :3]).mean(axis=2)
            motion.append(float(d[bg].mean()) if bg.any() else 0.0)
        prev = f
    lo, hi = int(0.1 * n), max(int(0.1 * n) + 1, int(0.9 * n) - 2)
    ok = [t for t in range(lo, hi) if luma[min(t + 2, n - 1)] > 20]
    t = max(ok, key=lambda i: motion[i]) if ok else n // 2
    return sorted({n // 2, min(t + 2, n - 1)})


def frame_sheet(ref, tiles, ts, path):
    """One row per picked frame: source then every variant, at half size; labels on each tile."""
    W, H = ref["width"], ref["height"]
    w, h = W // 2, H // 2
    sheet = Image.new("RGB", (len(tiles) * w, len(ts) * h), (0, 0, 0))
    for col, (label, src) in enumerate(tiles):
        frames = {i: f for i, f in enumerate(read_frames(src, W, H, "rgb24")) if i in ts}
        for row, t in enumerate(ts):
            img = Image.fromarray(frames[t]).resize((w, h), Image.LANCZOS)
            text = f"{label}  (frame {t})" if col == 0 else label
            ImageDraw.Draw(img).rectangle((0, 0, 6 * len(text) + 8, 13), fill=(0, 0, 0))
            ImageDraw.Draw(img).text((4, 1), text, fill=(255, 255, 255))
            sheet.paste(img, (col * w, row * h))
    sheet.save(path)


def crop_sheet(ref, tiles, t, path):
    """Full-resolution crop around the ROI of frame t, source then every variant."""
    W, H = ref["width"], ref["height"]
    f0 = next(f for i, f in enumerate(read_frames(ref["path"], W, H)) if i == t)
    ys, xs = np.nonzero(f0[..., 3] >= 128)
    cw, ch = 300, 220
    x0 = int(np.clip((xs.min() + xs.max()) // 2 - cw // 2, 0, W - cw)) if xs.size else (W - cw) // 2
    y0 = int(np.clip((ys.min() + ys.max()) // 2 - ch // 2, 0, H - ch)) if ys.size else (H - ch) // 2
    sheet = Image.new("RGB", (len(tiles) * cw, ch), (0, 0, 0))
    for col, (label, src) in enumerate(tiles):
        f = next(f for i, f in enumerate(read_frames(src, W, H, "rgb24")) if i == t)
        img = Image.fromarray(f[y0:y0 + ch, x0:x0 + cw].copy())
        ImageDraw.Draw(img).rectangle((0, 0, 6 * len(label) + 8, 13), fill=(0, 0, 0))
        ImageDraw.Draw(img).text((4, 1), label, fill=(255, 255, 255))
        sheet.paste(img, (col * cw, 0))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--cap", type=float, default=1.9)
    ap.add_argument("--clips", nargs="*", default=["F", "float", "shooy"])
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--refs", default="results/refs")
    ap.add_argument("--sheets-only", action="store_true", help="re-render frame sheets from existing GIFs")
    args = ap.parse_args()
    out = Path(args.out)
    exe = igif_exe()
    rows = []
    for clip in [c for c in load_manifest(args.manifest) if c["name"] in args.clips]:
        ref = make_reference(clip, Path(args.refs) / clip["name"])
        d = out / clip["name"]
        d.mkdir(parents=True, exist_ok=True)
        check_loader_parity(exe, clip, ref, d)
        print(f"[{clip['name']}] {ref['width']}x{ref['height']} @ {ref['fps']} fps, {ref['frames']} frames")
        tiles = [("source", ref["path"])]
        for key, label, extra, rate in VARIANTS:
            gif = d / f"{key}.gif"
            if args.sheets_only:
                tiles.append((f"{key}) {label}  {gif.stat().st_size / 1e6:.2f} MB", gif))
                continue
            status, res = encode(exe, clip, extra, rate, args.cap, gif)
            check_gif(gif, ref)
            m = evaluate(ref, gif)
            rows.append({"clip": clip["name"], "variant": key, "label": label, "cap_mb": f"{args.cap:g}",
                         "status": status, "quality": res["quality"], "bytes": int(res["bytes"]), **m})
            tiles.append((f"{key}) {label}  {int(res['bytes']) / 1e6:.2f} MB", gif))
            print(f"  {key:2s} {label:22s} {status:8s} q={res['quality']} {int(res['bytes']):>9,d} B  "
                  f"maskedSSIM={m['masked_ssim']:.4f} bgSSIM={m['bg_ssim']:.4f} flicker_delta={m['flicker_delta']:+.3f}")
        ts = pick_frames(ref)
        frame_sheet(ref, tiles, ts, out / f"{clip['name']}_frames.png")
        crop_sheet(ref, tiles, ts[-1], out / f"{clip['name']}_roi_crop.png")
        print(f"  wrote {out / (clip['name'] + '_frames.png')} and _roi_crop.png (frames {ts})")
    if args.sheets_only:
        return
    from run_eval import write_csv
    write_csv(out / "ablation.csv", rows, FIELDS)
    print(f"wrote {out / 'ablation.csv'}")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
