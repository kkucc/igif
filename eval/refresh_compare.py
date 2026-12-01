import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from media import PipelineError, load_manifest, make_reference, read_frames
from metrics import check_gif, evaluate
from ours import check_loader_parity, clip_args, igif_exe, parse_result, run_igif

VARIANT_SETS = {
    "refresh": [
        ("a", "frame 0.3", ["--refresh", "frame", "--lzw-scale", "0"]),
        ("b", "off", ["--refresh", "off", "--lzw-scale", "0"]),
        ("c", "pixel 24", ["--refresh", "pixel", "--lzw-scale", "0"]),
    ],
    "lzw": [
        ("a", "lossless LZW", ["--lzw-scale", "0"]),
        ("b", "lossy LZW 0.5", []),
    ],
}
FIELDS = ["clip", "variant", "label", "setting", "status", "quality", "bytes", "frames", "masked_ssim", "bg_ssim",
          "full_ssim", "flicker_out", "flicker_src", "flicker_delta", "roi_frac"]


def motion_per_frame(ref, delta):
    W, H = ref["width"], ref["height"]
    out, prev = [0.0], None
    for f in read_frames(ref["path"], W, H):
        if prev is not None:
            bg = f[..., 3] < 128
            moved = (np.abs(f[..., :3].astype(np.int16) - prev[..., :3]) > delta).any(axis=2)
            out.append(float(moved[bg].mean()) if bg.any() else 0.0)
        prev = f
    return out


def top_moves(motion, k):
    picked = []
    for t in sorted(range(1, len(motion)), key=lambda i: -motion[i]):
        if all(abs(t - p) > 2 for p in picked):
            picked.append(t)
        if len(picked) == k:
            break
    return sorted(picked)


def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 6 * len(text) + 8, 13), fill=(0, 0, 0))
    d.text((4, 1), text, fill=(255, 255, 255))


def contact_sheet(ref, tiles, moves, motion, path):
    W, H = ref["width"], ref["height"]
    rows = [(t, s) for t in moves for s in (t, t + 1) if s < ref["frames"]]
    want = {s for _, s in rows}
    sheet = Image.new("RGB", (len(tiles) * W, len(rows) * H), (0, 0, 0))
    for col, (name, src) in enumerate(tiles):
        frames = {i: f for i, f in enumerate(read_frames(src, W, H, "rgb24")) if i in want}
        for row, (t, s) in enumerate(rows):
            img = Image.fromarray(frames[s])
            text = f"{name}  frame {s} ({'move' if s == t else 'move+1'}, bg moved {motion[t]:.0%})" if col == 0 else name
            label(img, text)
            sheet.paste(img, (col * W, row * H))
    sheet.save(path)


def run(exe, clip, extra, setting, gif):
    rate = ["--target-mb", setting] if setting != "q0" else ["--quality", "0"]
    rc, out, err = run_igif(exe, [*clip_args(clip), *extra, *rate, "-o", str(gif)])
    res = parse_result(out)
    if res is None or rc not in (0, 3):
        raise PipelineError(f"igif failed ({rc}):\n{err}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--clips", nargs="*", default=["shooy", "float", "F"])
    ap.add_argument("--caps", nargs="+", default=["1", "1.5", "1.9"])
    ap.add_argument("--sheet-cap", default="1.9")
    ap.add_argument("--moves", type=int, default=3)
    ap.add_argument("--motion-delta", type=int, default=12)
    ap.add_argument("--variants", default="refresh", choices=sorted(VARIANT_SETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--refs", default="results/refs")
    args = ap.parse_args()
    out = Path(args.out or f"results/{args.variants}")
    exe = igif_exe()
    rows = []
    for clip in [c for c in load_manifest(args.manifest) if c["name"] in args.clips]:
        name = clip["name"]
        ref = make_reference(clip, Path(args.refs) / name)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        check_loader_parity(exe, clip, ref, d)
        print(f"[{name}] {ref['width']}x{ref['height']} @ {ref['fps']} fps, speed {clip['speed']:.4g}x, "
              f"{ref['frames']} frames, igif input == reference")
        tiles = [("source", ref["path"])]
        for key, lab, extra in VARIANT_SETS[args.variants]:
            sheet_gif = None
            for setting in [*args.caps, "q0"]:
                gif = d / f"{key}_{setting}.gif"
                res = run(exe, clip, extra, setting, gif)
                row = {"clip": name, "variant": key, "label": lab, "setting": setting, "status": res["status"],
                       "quality": res["quality"], "bytes": int(res["bytes"]), "frames": ref["frames"]}
                if res["status"] == "ok":
                    check_gif(gif, ref)
                    row.update(evaluate(ref, gif))
                    print(f"  {key}) {lab:10s} {setting:>4s}: q={res['quality']} {row['bytes']:>9,d} B  "
                          f"masked={row['masked_ssim']:.4f} bg={row['bg_ssim']:.4f} "
                          f"flickerD={row['flicker_delta']:+.3f}")
                else:
                    print(f"  {key}) {lab:10s} {setting:>4s}: INFEASIBLE (q=0 -> {row['bytes']:,d} B)")
                rows.append(row)
                if setting == args.sheet_cap and res["status"] == "ok":
                    sheet_gif = (f"{key}) {lab}  {args.sheet_cap} MB cap, q={res['quality']}, "
                                 f"{row['bytes'] / 1e6:.2f} MB", gif)
            if sheet_gif is None:
                q0 = next(r for r in rows if r["clip"] == name and r["variant"] == key and r["setting"] == "q0")
                sheet_gif = (f"{key}) {lab}  q=0, {q0['bytes'] / 1e6:.2f} MB (over {args.sheet_cap} MB)",
                             d / f"{key}_q0.gif")
            tiles.append(sheet_gif)
        motion = motion_per_frame(ref, args.motion_delta)
        moves = top_moves(motion, args.moves)
        path = out / f"{name}_moves.png"
        contact_sheet(ref, tiles, moves, motion, path)
        print(f"  biggest moves at frames {moves} (bg moved {[f'{motion[t]:.0%}' for t in moves]}), wrote {path}")
    from run_eval import write_csv
    write_csv(out / "summary.csv", rows, FIELDS)
    print(f"wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
