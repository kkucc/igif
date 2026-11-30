"""Deterministic synthetic test clip: a detailed disc (the "skin", I=1) moving over a static, softened
testsrc2 frame with one small moving box, plus a static gray mask box (I=0.4, "hands"). Writes <out>/video.mp4 and <out>/mask.mkv (FFV1 gray, full range).

Smoke-test fixture only, not a benchmark.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np

from media import FFMPEG, run

W, H, R, SECONDS = 1280, 720, 30, 6
OBJ, RAD, FEATHER = 400, 180, 10       # object tile size, disc radius, feather width (px)
X0, DX, Y0 = 150, 600, 160             # tile x(n) = X0 + floor(DX*n/N), y fixed
HANDS = (880, 560, 320, 140, 102)      # x, y, w, h, value (102/255 = 0.4)


def disc_alpha_expr():
    c = OBJ // 2
    return f"255*clip(({RAD}-hypot(X-{c},Y-{c}))/{FEATHER}+0.5,0,1)"


def mask_frames(n_frames):
    c = OBJ // 2
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    hx, hy, hw, hh, hv = HANDS
    for n in range(n_frames):
        tx = X0 + (DX * n) // n_frames
        d = np.hypot(xs - (tx + c), ys - (Y0 + c))
        m = np.floor(255 * np.clip((RAD - d) / FEATHER + 0.5, 0, 1)).astype(np.uint8)
        m[hy:hy + hh, hx:hx + hw] = np.maximum(m[hy:hy + hh, hx:hx + hw], hv)
        yield m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="samples/synthetic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = R * SECONDS

    # Background: frozen, softened testsrc2 frame plus one small moving box (a showcase-like scene,
    # not every pixel changing every frame).
    bg = (f"[0:v]trim=end_frame=1,loop=loop={n - 1}:size=1,setpts=N/{R}/TB,gblur=sigma=3[still];"
          f"[2:v]format=rgba[box];[still][box]overlay=x='60+5*n':y=620:shortest=1:eval=frame[bg];")
    graph = (bg + f"[1:v]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='{disc_alpha_expr()}'[obj];"
             f"[bg][obj]overlay=x='{X0}+trunc({DX}*n/{n})':y={Y0}:shortest=1:eval=frame,format=yuv420p[v]")
    run([FFMPEG, "-v", "error", "-nostdin", "-y",
         "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r={R}:d=1",
         "-f", "lavfi", "-i", f"mandelbrot=s={OBJ}x{OBJ}:r={R}",
         "-f", "lavfi", "-i", f"color=c=yellow:s=48x48:r={R}:d={SECONDS}",
         "-filter_complex", graph, "-map", "[v]", "-frames:v", n,
         "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-threads", "1",
         "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         out / "video.mp4"])

    cmd = [FFMPEG, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
           "-r", str(R), "-i", "-", "-c:v", "ffv1", "-level", "3", "-color_range", "pc", str(out / "mask.mkv")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for m in mask_frames(n):
        proc.stdin.write(m.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("mask encode failed")
    print(f"wrote {out / 'video.mp4'} and {out / 'mask.mkv'} ({n} frames, {W}x{H} @ {R} fps)")


if __name__ == "__main__":
    main()
