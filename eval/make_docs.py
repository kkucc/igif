"""README media from existing eval results: hero GIF (baseline vs igif at equal size) and zoomed ROI crops.

  python eval/make_docs.py [--clip F] [--cap 1.0] [--out docs]

Inputs are the GIFs written by run_eval.py (results/<method>/<clip>/<method>_<cap>MB.gif); run it first.

hero.gif stacks both encodes vertically and is pixel-exact: the two decoded GIFs together use more than 256
colours, so a single-palette composite would re-quantize both. Instead each panel is redrawn as its own
sub-image with a local colour table, the panels alternating at twice the clip rate (delay = half a frame,
>= 2 cs so browsers do not clamp it). The lower panel therefore lags the upper one by half a frame.
Unchanged pixels use the transparent index. The script decodes hero.gif and checks every panel against the
source GIFs exactly.

crop_*.png: one frame (the middle one), the same window in source / baseline / igif, nearest-neighbour zoom so
dither patterns stay visible. The window is the most textured region (source gradient energy) that lies fully
inside the mask (I >= 0.9); it is chosen from the source only, never from the encodes. --crop-at overrides it
(the README crops use `--crop 150x120 --crop-at 285,155` to frame the pistol on F).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter, uniform_filter

from media import PipelineError, load_manifest, make_reference, probe, read_frames

STRIP = 16  # label strip height above each panel


def lzw_encode(idx, min_code=8):
    """GIF LZW of a flat index sequence -> data sub-blocks (without the min-code-size byte)."""
    clear, eoi = 1 << min_code, (1 << min_code) + 1
    out, acc, nbits = bytearray(), 0, 0

    def emit(code, size):
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += size
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8

    table = {(i,): i for i in range(clear)}
    nxt, size = eoi + 1, min_code + 1
    emit(clear, size)
    cur = (int(idx[0]),)
    for v in idx[1:].tolist():
        s = cur + (v,)
        if s in table:
            cur = s
            continue
        emit(table[cur], size)
        if nxt == 4096:
            emit(clear, size)
            table = {(i,): i for i in range(clear)}
            nxt, size = eoi + 1, min_code + 1
        else:
            table[s] = nxt
            if nxt == (1 << size) and size < 12:
                size += 1
            nxt += 1
        cur = (v,)
    emit(table[cur], size)
    emit(eoi, size)
    if nbits:
        out.append(acc & 0xFF)
    blocks = bytearray()
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        blocks += bytes([len(chunk)]) + chunk
    return bytes(blocks) + b"\x00"


def pack_rgb(f):
    return (f[..., 0].astype(np.int32) << 16) | (f[..., 1].astype(np.int32) << 8) | f[..., 2]


def sub_image(x, y, idx, palette, delay_cs, transparent):
    """GCE (disposal: none) + image descriptor with a 256-entry local colour table + LZW data."""
    h, w = idx.shape
    gce = bytes([0x21, 0xF9, 4, (1 << 2) | (1 if transparent is not None else 0)]) + \
        delay_cs.to_bytes(2, "little") + bytes([transparent or 0, 0])
    lct = np.zeros((256, 3), np.uint8)
    lct[:len(palette)] = palette
    desc = b"\x2C" + x.to_bytes(2, "little") + y.to_bytes(2, "little") + w.to_bytes(2, "little") + \
        h.to_bytes(2, "little") + bytes([0x80 | 7])
    return gce + desc + lct.tobytes() + bytes([8]) + lzw_encode(idx.reshape(-1))


def label_strip(text, w, fg, bg):
    """Binary-rendered text (no antialiasing) so it maps exactly onto two palette entries."""
    m = Image.new("1", (w, STRIP), 0)
    ImageDraw.Draw(m).text((4, 2), text, fill=1, font=ImageFont.load_default())
    return np.where(np.array(m), fg, bg).astype(np.uint8)


def write_hero(path, panels, W, H, fps):
    """panels: [(label, frames as list of (H, W, 3) uint8)], all with the same frame count."""
    if 100 % (2 * fps):
        raise PipelineError(f"fps={fps}: half-frame delay is not a whole number of centiseconds")
    delay = 100 // (2 * fps)
    PH = STRIP + H
    pal_info = []
    for label, frames in panels:
        cols = np.unique(np.concatenate([np.unique(pack_rgb(f)) for f in frames]))
        if len(cols) > 255:
            raise PipelineError(f"{label}: {len(cols)} colours; needs <= 255 to keep a transparent index")
        pal = np.stack([(cols >> 16) & 255, (cols >> 8) & 255, cols & 255], axis=1).astype(np.uint8)
        luma = pal.astype(np.int32) @ np.array([299, 587, 114])
        fg, bg = int(luma.argmax()), int(luma.argmin())
        pal_info.append((cols, pal, label_strip(label, W, fg, bg)))
    T = len(panels[0][1])
    canvas_h = len(panels) * PH
    gif = bytearray(b"GIF89a" + W.to_bytes(2, "little") + canvas_h.to_bytes(2, "little") + bytes([0, 0, 0]))
    gif += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"  # loop forever
    for t in range(T):
        for p, (label, frames) in enumerate(panels):
            cols, pal, strip = pal_info[p]
            idx = np.searchsorted(cols, pack_rgb(frames[t])).astype(np.uint8)
            if t == 0:
                gif += sub_image(0, p * PH, np.vstack([strip, idx]), pal, delay, None)
                continue
            changed = np.any(frames[t] != frames[t - 1], axis=2)
            if not changed.any():
                gif += sub_image(0, p * PH + STRIP, np.full((1, 1), 255, np.uint8), pal, delay, 255)
                continue
            ys, xs = np.nonzero(changed)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sub = np.where(changed, idx, 255)[y0:y1, x0:x1]
            gif += sub_image(int(x0), int(p * PH + STRIP + y0), sub, pal, delay, 255)
    gif += b"\x3B"
    Path(path).write_bytes(gif)
    return canvas_h


def verify_hero(path, panels, W, H):
    """Every decoded sub-frame must show each panel's latest source frame exactly."""
    PH = STRIP + H
    n_sub = 0
    for k, comp in enumerate(read_frames(path, W, len(panels) * PH, "rgb24")):
        t, drawn = divmod(k, len(panels))
        for p, (label, frames) in enumerate(panels):
            want = t if p <= drawn else t - 1
            if want < 0:
                continue
            if not np.array_equal(comp[p * PH + STRIP:(p + 1) * PH], frames[want]):
                raise PipelineError(f"{path}: sub-frame {k}, panel '{label}' != source frame {want}")
        n_sub += 1
    expected = len(panels) * len(panels[0][1])
    if n_sub != expected:
        raise PipelineError(f"{path}: decoded {n_sub} sub-frames, expected {expected}")
    return n_sub


def pick_crop(src, mask, cw, ch):
    """Top-left of the cw x ch window inside I >= 0.9 with the highest mean source gradient energy."""
    g = src.astype(np.float64).mean(axis=2)
    gy, gx = np.gradient(g)
    energy = uniform_filter(gx * gx + gy * gy, size=(ch, cw), mode="constant")
    inside = minimum_filter(mask, size=(ch, cw), mode="constant", cval=0) >= 230
    if not inside.any():
        raise PipelineError(f"no {cw}x{ch} window lies fully inside the mask; use a smaller --crop")
    cy, cx = np.unravel_index(np.argmax(np.where(inside, energy, -1.0)), energy.shape)
    return int(cx - cw // 2), int(cy - ch // 2)


def summary_row(results, method, clip, cap):
    with open(Path(results) / method / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["clip"] == clip and float(r["cap_mb"]) == cap:
                return r
    raise PipelineError(f"no {method} row for {clip} @ {cap} MB in {results}/{method}/summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--refs", default="results/refs")
    ap.add_argument("--clip", default="F")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--crop", default="160x110", help="crop window WxH in output pixels")
    ap.add_argument("--crop-at", default=None, help="crop top-left X,Y (default: auto, most textured window in mask)")
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()

    clip = next((c for c in load_manifest(args.manifest) if c["name"] == args.clip), None)
    if clip is None:
        raise PipelineError(f"clip {args.clip!r} not in {args.manifest}")
    ref = make_reference(clip, Path(args.refs) / clip["name"])
    W, H, fps = ref["width"], ref["height"], ref["fps"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    methods = [("baseline", "ffmpeg + gifsicle"), ("ours", "igif")]
    panels, decoded = [], {}
    for m, name in methods:
        gif = Path(args.results) / m / clip["name"] / f"{m}_{args.cap:.1f}MB.gif"
        row = summary_row(args.results, m, clip["name"], args.cap)
        if row["status"] != "ok":
            raise PipelineError(f"{m} is '{row['status']}' for {clip['name']} @ {args.cap} MB; no equal-size pair")
        if gif.stat().st_size != int(row["bytes"]):
            raise PipelineError(f"{gif} size {gif.stat().st_size} != summary.csv {row['bytes']}; re-run run_eval.py")
        info = probe(gif, count_frames=False)
        if (info["width"], info["height"]) != (W, H):
            raise PipelineError(f"{gif}: {info['width']}x{info['height']} != reference {W}x{H}")
        frames = list(read_frames(gif, W, H, "rgb24"))
        if len(frames) != ref["frames"]:
            raise PipelineError(f"{gif}: {len(frames)} frames != reference {ref['frames']}")
        decoded[m] = frames
        label = f"{name}   {int(row['bytes']) / 1e6:.2f} MB   masked SSIM {float(row['masked_ssim']):.3f}"
        panels.append((label, frames))
        print(f"  {m:8s} {gif}  {int(row['bytes']):,d} B  {len(frames)} frames")

    hero = out / "hero.gif"
    hh = write_hero(hero, panels, W, H, fps)
    n_sub = verify_hero(hero, panels, W, H)
    print(f"wrote {hero}: {W}x{hh}, {n_sub} sub-frames, {hero.stat().st_size:,d} B; every panel pixel-exact")

    cw, ch = (int(v) for v in args.crop.lower().split("x"))
    t = ref["frames"] // 2
    src = next(f for i, f in enumerate(read_frames(ref["path"], W, H, "rgba")) if i == t)
    if args.crop_at:
        x0, y0 = (int(v) for v in args.crop_at.split(","))
        if not (0 <= x0 <= W - cw and 0 <= y0 <= H - ch):
            raise PipelineError(f"--crop-at {args.crop_at} with {cw}x{ch} leaves the {W}x{H} frame")
    else:
        x0, y0 = pick_crop(src[..., :3], src[..., 3], cw, ch)
    win = (slice(y0, y0 + ch), slice(x0, x0 + cw))
    crops = {"source": src[..., :3], "baseline": decoded["baseline"][t], "igif": decoded["ours"][t]}
    ref_crop = src[..., :3][win].astype(np.float64)
    for name, f in crops.items():
        c = f[win]
        p = out / f"crop_{name}.png"
        Image.fromarray(np.ascontiguousarray(c)).resize((cw * args.zoom, ch * args.zoom), Image.NEAREST).save(p)
        mse = float(((c.astype(np.float64) - ref_crop) ** 2).mean())
        psnr = "inf" if mse == 0 else f"{10 * np.log10(255 ** 2 / mse):.2f} dB"
        print(f"wrote {p}: frame {t}, window x={x0} y={y0} {cw}x{ch}, x{args.zoom} nearest; PSNR vs source {psnr}")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
