import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter, uniform_filter

from media import PipelineError, load_manifest, make_reference, parse_speed, probe, read_frames

STRIP = 16


def lzw_encode(idx, min_code=8):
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
    h, w = idx.shape
    gce = bytes([0x21, 0xF9, 4, (1 << 2) | (1 if transparent is not None else 0)]) + \
        delay_cs.to_bytes(2, "little") + bytes([transparent or 0, 0])
    lct = np.zeros((256, 3), np.uint8)
    lct[:len(palette)] = palette
    desc = b"\x2C" + x.to_bytes(2, "little") + y.to_bytes(2, "little") + w.to_bytes(2, "little") + \
        h.to_bytes(2, "little") + bytes([0x80 | 7])
    return gce + desc + lct.tobytes() + bytes([8]) + lzw_encode(idx.reshape(-1))


def label_strip(text, w, fg, bg):
    m = Image.new("1", (w, STRIP), 0)
    ImageDraw.Draw(m).text((4, 2), text, fill=1, font=ImageFont.load_default())
    return np.where(np.array(m), fg, bg).astype(np.uint8)


def write_hero(path, panels, W, H, fps):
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
    gif += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"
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


def diff_window(frames, cw, ch, mask=None):
    st = np.stack([f[..., :3].astype(np.float32).mean(axis=2) for f in frames]).std(axis=0)
    H, W = st.shape
    score = uniform_filter(st, size=(ch, cw), mode="constant")
    if mask is not None:
        score = np.where(minimum_filter(mask, size=(ch, cw), mode="constant", cval=0) >= 230, score, -1.0)
    valid = np.full_like(score, -2.0)
    valid[ch // 2:H - ch + ch // 2 + 1, cw // 2:W - cw + cw // 2 + 1] = score[ch // 2:H - ch + ch // 2 + 1,
                                                                          cw // 2:W - cw + cw // 2 + 1]
    if valid.max() < 0:
        raise PipelineError(f"no {cw}x{ch} window fits (inside the mask: {mask is not None})")
    cy, cx = np.unravel_index(np.argmax(valid), valid.shape)
    return int(cx - cw // 2), int(cy - ch // 2)


def parse_window(args, frames, mask=None):
    cw, ch = (int(v) for v in args.crop.lower().split("x"))
    H, W = frames[0].shape[:2]
    if args.crop_at:
        x0, y0 = (int(v) for v in args.crop_at.split(","))
        if not (0 <= x0 <= W - cw and 0 <= y0 <= H - ch):
            raise PipelineError(f"--crop-at {args.crop_at} with {cw}x{ch} leaves the {W}x{H} frame")
    else:
        x0, y0 = diff_window(frames, cw, ch, mask)
    return x0, y0, cw, ch


def zoomed(frame, win, zoom):
    x0, y0, cw, ch = win
    c = np.ascontiguousarray(frame[y0:y0 + ch, x0:x0 + cw, :3])
    return Image.fromarray(c).resize((cw * zoom, ch * zoom), Image.NEAREST)


def write_tiles(tiles, win, zoom, prefix):
    src = tiles[0][1][..., :3].astype(np.float64)
    x0, y0, cw, ch = win
    for key, f in tiles:
        img = zoomed(f, win, zoom)
        path = prefix.with_name(f"{prefix.name}_{key}.png")
        img.save(path)
        mse = float(((f[y0:y0 + ch, x0:x0 + cw, :3].astype(np.float64) - src[y0:y0 + ch, x0:x0 + cw]) ** 2).mean())
        psnr = "inf" if mse == 0 else f"{10 * np.log10(255 ** 2 / mse):.2f} dB"
        print(f"wrote {path}: {img.width}x{img.height}, PSNR vs source {psnr}")


def write_zoom_sheet(tiles, win, zoom, cols, path):
    x0, y0, cw, ch = win
    tw, th = cw * zoom, ch * zoom
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + STRIP)), (0, 0, 0))
    for i, (label, f) in enumerate(tiles):
        x, y = (i % cols) * tw, (i // cols) * (th + STRIP)
        sheet.paste(Image.fromarray(label_strip(label, tw, 255, 0)).convert("RGB"), (x, y))
        sheet.paste(zoomed(f, win, zoom), (x, y + STRIP))
    sheet.save(path)
    print(f"wrote {path}: {sheet.width}x{sheet.height}, window x={x0} y={y0} {cw}x{ch}, x{zoom} nearest")


def frames_at(gif, ref, t):
    W, H = ref["width"], ref["height"]
    frames = list(read_frames(gif, W, H, "rgb24"))
    if len(frames) != ref["frames"]:
        raise PipelineError(f"{gif}: {len(frames)} frames != reference {ref['frames']}")
    return frames[t]


def sheet_dir(args):
    return Path(args.sheet_dir) if args.sheet_dir else Path(args.results) / args.sheet


def zoom_tiles(args, clip, ref):
    W, H = ref["width"], ref["height"]
    name = clip["name"]
    src = list(read_frames(ref["path"], W, H, "rgba"))
    tiles = []
    if args.sheet == "ablation":
        from ablation import VARIANTS, pick_frames
        t = pick_frames(ref)[-1]
        sizes = {}
        with open(sheet_dir(args) / "ablation.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["clip"] == name:
                    sizes[r["variant"]] = int(r["bytes"])
        for key, label, _, _ in VARIANTS:
            gif = sheet_dir(args) / name / f"{key}.gif"
            tiles.append((f"{key}) {label}  {sizes[key] / 1e6:.2f} MB", frames_at(gif, ref, t)))
        note = f"frame {t} (2 after the biggest background move)"
    else:
        from refresh_compare import VARIANT_SETS, motion_per_frame, top_moves
        motion = motion_per_frame(ref, 12)
        move = top_moves(motion, 1)[0]
        t = min(move + 1, ref["frames"] - 1)
        rows = {}
        with open(sheet_dir(args) / "summary.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["clip"] == name:
                    rows[(r["variant"], r["setting"])] = r
        for key, label, _ in VARIANT_SETS[args.sheet]:
            r = rows.get((key, f"{args.cap:g}"))
            setting = f"{args.cap:g}" if r and r["status"] == "ok" else "q0"
            r = rows[(key, setting)]
            gif = sheet_dir(args) / name / f"{key}_{setting}.gif"
            tag = f"{int(r['bytes']) / 1e6:.2f} MB" + ("" if setting != "q0" else " q0")
            tiles.append((f"{key}) {label}  {tag}", frames_at(gif, ref, t)))
        note = f"frame {t} (after the biggest camera move, frame {move}, bg moved {motion[move]:.0%})"
    return [("source", src[t])] + tiles, note


def summary_row(results, method, clip, cap):
    with open(Path(results) / method / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["clip"] == clip and float(r["cap_mb"]) == cap:
                return r
    raise PipelineError(f"no {method} row for {clip} @ {cap} MB in {results}/{method}/summary.csv")


def load_method(args, clip, ref, m):
    W, H = ref["width"], ref["height"]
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
    print(f"  {m:8s} {gif}  {int(row['bytes']):,d} B  {len(frames)} frames")
    return gif, row, frames


def nearest_frame(gif, target, W, H):
    best, best_i, best_f = None, -1, None
    for i, f in enumerate(read_frames(gif, W, H, "rgb24")):
        mse = float(((f.astype(np.float32) - target[..., :3].astype(np.float32)) ** 2).mean())
        if best is None or mse < best:
            best, best_i, best_f = mse, i, f
    return best_i, best_f


def write_regions(args, clip, ref, out):
    W, H = ref["width"], ref["height"]
    src = list(read_frames(ref["path"], W, H, "rgba"))
    t = args.frame
    _, row, frames = load_method(args, clip, ref, "ours")
    k, extra = nearest_frame(args.extra_gif, src[t], W, H)
    print(f"  extra {args.extra_gif}: nearest frame {k} to reference frame {t}")
    cw, ch = (int(v) for v in args.crop.lower().split("x"))
    for spec in args.regions.split(";"):
        name, xy = spec.split(":")
        x0, y0 = (int(v) for v in xy.split(","))
        if not (0 <= x0 <= W - cw and 0 <= y0 <= H - ch):
            raise PipelineError(f"region {name} {x0},{y0} {cw}x{ch} leaves the {W}x{H} frame")
        for key, f in (("extra", extra), ("ours", frames[t])):
            path = out / f"regions_{clip['name']}_{name}_{key}.png"
            zoomed(f, (x0, y0, cw, ch), args.zoom).save(path)
        print(f"wrote regions_{clip['name']}_{name}_{{extra,ours}}.png: window x={x0} y={y0} {cw}x{ch}, x{args.zoom}")


def write_compare(args, clip, ref, out):
    W, H = ref["width"], ref["height"]
    src = list(read_frames(ref["path"], W, H, "rgba"))
    t = int(np.argmax([(f[..., 3] >= 128).sum() for f in src]))
    names = [("ours", "igif"), ("prev", "prev (old script)"), ("baseline", "ffmpeg + gifsicle")]
    sheet = Image.new("RGB", (len(names) * W, H + STRIP), (0, 0, 0))
    decoded = {}
    for col, (m, name) in enumerate(names):
        _, row, frames = load_method(args, clip, ref, m)
        decoded[m] = frames[t]
        label = f"{name}   {int(row['bytes']) / 1e6:.2f} MB   masked SSIM {float(row['masked_ssim']):.3f}"
        sheet.paste(Image.fromarray(label_strip(label, W, 255, 0)).convert("RGB"), (col * W, 0))
        sheet.paste(Image.fromarray(frames[t]), (col * W, STRIP))
    path = out / f"compare_{clip['name']}.png"
    sheet.save(path)
    print(f"wrote {path}: full frames, frame {t} (largest mask area)")
    win = parse_window(args, list(decoded.values()), src[t][..., 3])
    write_tiles([("source", src[t]), *decoded.items()], win, args.zoom, out / f"compare_{clip['name']}")
    print(f"compare tiles: frame {t}, window x={win[0]} y={win[1]} {win[2]}x{win[3]}, x{args.zoom} nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--refs", default="results/refs")
    ap.add_argument("--clip", default="F")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--crop", default="160x110", help="crop window WxH in output pixels")
    ap.add_argument("--crop-at", default=None, help="crop top-left X,Y (default: auto, most textured window in mask)")
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--out", default="docs")
    ap.add_argument("--mode", default="pair", choices=["pair", "hero", "crops", "compare", "zoom", "regions"],
                    help="pair: stacked baseline/igif hero + crops, hero: copy the igif GIF to hero.gif, "
                         "crops: equal-size crop tiles, compare: igif / prev / baseline full-frame sheet + crop "
                         "tiles, zoom: zoomed crop of a contact sheet (--sheet)")
    ap.add_argument("--sheet", default="lzw", choices=["refresh", "lzw", "ablation"])
    ap.add_argument("--cols", type=int, default=4, help="zoom: tiles per row")
    ap.add_argument("--sheet-dir", default=None, help="zoom: results folder of the sheet (default results/<sheet>)")
    ap.add_argument("--name", default=None, help="output file name (zoom: zoom_<sheet>_<clip>.png, pair: hero.gif)")
    ap.add_argument("--extra-gif", default=None, help="regions: GIF compared with igif (nearest frame by MSE)")
    ap.add_argument("--regions", default=None, help="regions: name:X,Y;name:X,Y (top-left of each --crop window)")
    ap.add_argument("--frame", type=int, default=0, help="regions: reference frame")
    ap.add_argument("--speed", default=None, help="override the manifest speed (ablation GIFs are 1.0x)")
    args = ap.parse_args()

    clip = next((c for c in load_manifest(args.manifest) if c["name"] == args.clip), None)
    if clip is None:
        raise PipelineError(f"clip {args.clip!r} not in {args.manifest}")
    if args.speed is not None:
        clip = {**clip, "speed": parse_speed(args.speed)}
    ref = make_reference(clip, Path(args.refs) / clip["name"])
    W, H, fps = ref["width"], ref["height"], ref["fps"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "compare":
        write_compare(args, clip, ref, out)
        return
    if args.mode == "regions":
        write_regions(args, clip, ref, out)
        return
    if args.mode == "zoom":
        tiles, note = zoom_tiles(args, clip, ref)
        win = parse_window(args, [f for _, f in tiles[1:]])
        print(f"zoom {args.sheet}/{clip['name']}: {note}")
        write_zoom_sheet(tiles, win, args.zoom, args.cols, out / (args.name or f"zoom_{args.sheet}_{clip['name']}.png"))
        return
    if args.mode == "hero":
        gif, row, _ = load_method(args, clip, ref, "ours")
        hero = out / "hero.gif"
        shutil.copyfile(gif, hero)
        print(f"wrote {hero}: copy of {gif}, {hero.stat().st_size:,d} B, quality {row['param']}, "
              f"masked SSIM {float(row['masked_ssim']):.4f}")
        return

    methods = [("baseline", "ffmpeg + gifsicle"), ("ours", "igif")]
    panels, decoded = [], {}
    for m, name in methods:
        _, row, frames = load_method(args, clip, ref, m)
        decoded[m] = frames
        label = f"{name}   {int(row['bytes']) / 1e6:.2f} MB   masked SSIM {float(row['masked_ssim']):.3f}"
        panels.append((label, frames))

    if args.mode == "pair":
        hero = out / (args.name or "hero.gif")
        hh = write_hero(hero, panels, W, H, fps)
        n_sub = verify_hero(hero, panels, W, H)
        print(f"wrote {hero}: {W}x{hh}, {n_sub} sub-frames, {hero.stat().st_size:,d} B, every panel pixel-exact")

    t = ref["frames"] // 2
    src = next(f for i, f in enumerate(read_frames(ref["path"], W, H, "rgba")) if i == t)
    pair = [decoded["baseline"][t], decoded["ours"][t]]
    win = parse_window(args, pair, src[..., 3])
    write_tiles([("source", src), ("baseline", pair[0]), ("igif", pair[1])], win, args.zoom, out / "crop")
    print(f"crops: frame {t}, window x={win[0]} y={win[1]} {win[2]}x{win[3]}, x{args.zoom} nearest")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
