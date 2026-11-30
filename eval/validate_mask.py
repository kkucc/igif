import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from media import FFMPEG, PipelineError, mask_range_warnings, probe

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def gray_frames(path, W, H, input_args, in_range):
    vf = f"scale={W}:{H}:flags=bilinear:in_range={in_range}:out_range=full,format=gray"
    cmd = [FFMPEG, "-v", "error", "-nostdin", *input_args, "-i", str(path), "-vf", vf, "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    n = W * H
    with tempfile.TemporaryFile() as errf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
        while True:
            buf = p.stdout.read(n)
            if not buf:
                break
            if len(buf) != n:
                raise PipelineError(f"{path}: partial frame ({len(buf)}/{n} bytes)")
            yield np.frombuffer(buf, np.uint8).reshape(H, W)
        if p.wait() != 0:
            errf.seek(0)
            raise PipelineError(f"ffmpeg failed on {path}: {errf.read().decode(errors='replace')[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--type", choices=["auto", "video", "sequence", "image"], default="auto")
    ap.add_argument("--range", choices=["auto", "full", "limited"], default="auto")
    args = ap.parse_args()

    mtype = args.type
    if mtype == "auto":
        mtype = "sequence" if "%" in args.mask else ("image" if Path(args.mask).suffix.lower() in IMAGE_EXT else "video")
    src = probe(args.video)
    seq_args = ["-framerate", str(src["fps"])] if mtype == "sequence" else []
    m = probe(args.mask, input_args=seq_args)

    print(f"video: {args.video}: {src['width']}x{src['height']} @ {src['fps']} fps, {src['frames']} frames, "
          f"{src['pix_fmt']}")
    print(f"mask:  {args.mask} ({mtype}): {m['width']}x{m['height']} @ {m['fps']} fps, {m['frames']} frames, "
          f"pix_fmt={m['pix_fmt']} range_tag={m['color_range']}")
    fails = []
    if (m["width"], m["height"]) != (src["width"], src["height"]):
        fails.append(f"resolution {m['width']}x{m['height']} != {src['width']}x{src['height']}")
    if mtype == "video" and m["fps"] != src["fps"]:
        fails.append(f"fps {m['fps']} != {src['fps']}")
    if mtype != "image" and m["frames"] != src["frames"]:
        fails.append(f"frame count {m['frames']} != {src['frames']} (made on the full clip at original speed?)")
    if mtype == "video" and "420" in (m["pix_fmt"] or ""):
        print("  [warn] 4:2:0 mask; DNxHR HQ (4:2:2) or PNG is expected, H.264 blocks show up as mask noise")

    amin, amax, cov, soft = 255, 0, [], []
    for a in gray_frames(args.mask, m["width"], m["height"], seq_args, args.range):
        amin, amax = min(amin, int(a.min())), max(amax, int(a.max()))
        cov.append(float((a >= 128).mean()))
        soft.append(float(((a >= 25) & (a < 128)).mean()))
    cov, soft = np.array(cov), np.array(soft)
    print(f"range: min={amin} max={amax} (full range after in_range={args.range})")
    for w in mask_range_warnings(amin, amax):
        print(f"  [warn] {w}")
    print(f"coverage (I > 0.5): mean {100 * cov.mean():.1f}%, per frame min {100 * cov.min():.1f}% "
          f"(frame {int(cov.argmin())}), max {100 * cov.max():.1f}% (frame {int(cov.argmax())})")
    print(f"soft edge (0.1 <= I <= 0.5): mean {100 * soft.mean():.1f}%")
    empty = np.nonzero(cov == 0)[0]
    if empty.size:
        print(f"  [warn] {empty.size} frames with nothing above 0.5: {empty[:10].tolist()}"
              f"{'...' if empty.size > 10 else ''}")
    if fails:
        print("FAIL: " + "; ".join(fails))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
