"""Strong ffmpeg + gifsicle baseline.

1. palettegen=stats_mode=diff on the ROI crop (union bbox of I > roi_thresh over all frames),
   255 colours + 1 reserved transparent index (same budget as ours).
2. paletteuse=dither=bayer:diff_mode=rectangle on the full frame.
3. gifsicle -O3 --lossy=N, N chosen by rate control (largest size not exceeding the cap).
"""
import shutil
from pathlib import Path

import numpy as np

from media import FFMPEG, GIFSICLE, PipelineError, read_frames, run


def roi_bbox(ref_meta, thresh=0.05):
    W, H = ref_meta["width"], ref_meta["height"]
    level = int(np.ceil(thresh * 255))
    union = np.zeros((H, W), bool)
    for f in read_frames(ref_meta["path"], W, H, "rgba"):
        union |= f[..., 3] >= level
    ys, xs = np.nonzero(union)
    if xs.size == 0:
        raise PipelineError(f"mask never exceeds {thresh}: empty ROI")
    x0, y0 = int(xs.min()), int(ys.min())
    return x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1


def build_stage1(ref_meta, bbox, work, bayer_scale=2):
    """Palette from ROI crop, then full-frame Bayer-dithered GIF (pre-gifsicle)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    palette, stage1 = work / "palette.png", work / "stage1.gif"
    x, y, w, h = bbox
    # format=rgb24 drops the mask (alpha) so it can't be interpreted as transparency.
    run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", ref_meta["path"],
         "-vf", f"format=rgb24,crop={w}:{h}:{x}:{y},palettegen=max_colors=256:reserve_transparent=1:stats_mode=diff",
         "-frames:v", "1", "-update", "1", palette])
    run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", ref_meta["path"], "-i", palette,
         "-lavfi", f"[0:v]format=rgb24[v];[v][1:v]paletteuse=dither=bayer:bayer_scale={bayer_scale}:diff_mode=rectangle",
         "-fps_mode", "passthrough", "-loop", "0", "-f", "gif", stage1])
    return palette, stage1


def build_stage1_prev(ref_meta, work):
    """The user's earlier PowerShell workflow (fps/scale come from the shared reference, speed 1.0x):
    unsharp=3:3:0.5, palettegen=max_colors=64:stats_mode=diff on the full frame,
    paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    palette, stage1 = work / "palette.png", work / "stage1.gif"
    pre = "format=rgb24,unsharp=3:3:0.5"
    run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", ref_meta["path"],
         "-vf", f"{pre},palettegen=max_colors=64:stats_mode=diff", "-frames:v", "1", "-update", "1", palette])
    run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", ref_meta["path"], "-i", palette,
         "-lavfi", f"[0:v]{pre}[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
         "-fps_mode", "passthrough", "-loop", "0", "-f", "gif", stage1])
    return palette, stage1


def cached_lossy(stage1, cache_dir, cache, n):
    if n not in cache:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache[n] = gifsicle_lossy(stage1, cached_gif(cache_dir, n), n)
    return cache[n]


def gifsicle_lossy(src, dst, n):
    run([GIFSICLE, "-O3", *([f"--lossy={n}"] if n > 0 else []), "-o", dst, src])
    return Path(dst).stat().st_size


def search_lossy(stage1, cache_dir, cap_bytes, cache, n_max=400, neighborhood=4):
    """Pick the gifsicle lossiness whose output is the largest size <= cap.

    Size is only roughly monotone in N, so: bisect for the smallest fitting N, then also try the
    `neighborhood` values just below/above it, and choose the largest fitting size (ties -> smaller N).
    `cache` maps N -> bytes and is shared across caps for one stage1. Returns N or None if infeasible.
    """
    def size(n):
        return cached_lossy(stage1, cache_dir, cache, n)

    if size(0) <= cap_bytes:
        return 0
    if size(n_max) > cap_bytes:
        return None
    lo, hi = 0, n_max  # size(lo) > cap, size(hi) <= cap
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if size(mid) <= cap_bytes:
            hi = mid
        else:
            lo = mid
    for n in range(max(1, hi - neighborhood), min(n_max, hi + neighborhood) + 1):
        size(n)
    fits = [(b, -n) for n, b in cache.items() if b <= cap_bytes]
    return -max(fits)[1]


def cached_gif(cache_dir, n):
    return Path(cache_dir) / f"lossy_{n:05d}.gif"


def reset_dir(d):
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d
