"""ffmpeg/ffprobe helpers: manifest, probing, exact-size raw frame streaming, reference rendering.

The reference for a clip is a single lossless FFV1 file (RGB + mask in alpha) at the experiment's
fixed width/fps. Every encoder and every metric starts from this file, so scaler/colour-conversion
differences can never leak into comparisons.
"""
import hashlib
import json
import math
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
GIFSICLE = os.environ.get("GIFSICLE", "gifsicle")

REF_VERSION = 2  # bump to invalidate cached references when the render chain changes
CLIP_DEFAULTS = {"width": 636, "fps": 10, "start_frame": 0, "num_frames": None}


class PipelineError(RuntimeError):
    pass


def run(cmd):
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace")[-4000:]
        raise PipelineError(f"command failed ({r.returncode}): {subprocess.list2cmdline(cmd)}\n{err}")
    return r.stdout


def load_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    defaults = {**CLIP_DEFAULTS, **data.get("defaults", {})}
    clips = []
    for entry in data["clips"]:
        clip = {**defaults, **entry}
        clip["video"] = (path.parent / clip["video"]).resolve()
        mask = dict(clip["mask"])
        if "path" in mask:
            mask["path"] = (path.parent / mask["path"]).resolve()
        clip["mask"] = mask
        if 100 % int(clip["fps"]) != 0 or int(clip["fps"]) != clip["fps"]:
            raise PipelineError(f"{clip['name']}: fps={clip['fps']} must divide 100 (GIF delays are centiseconds)")
        clips.append(clip)
    names = [c["name"] for c in clips]
    if len(set(names)) != len(names):
        raise PipelineError(f"duplicate clip names in {path}")
    return clips


def probe(path, count_frames=True, input_args=()):
    cmd = [FFPROBE, "-v", "error", *input_args, "-select_streams", "v:0"]
    if count_frames:
        cmd.append("-count_frames")
    cmd += ["-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,nb_read_frames,pix_fmt,color_range,sample_aspect_ratio",
            "-of", "json", path]
    streams = json.loads(run(cmd)).get("streams")
    if not streams:
        raise PipelineError(f"no video stream in {path}")
    s = streams[0]
    frames = s.get("nb_read_frames", s.get("nb_frames"))
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": Fraction(s["r_frame_rate"]),
        "frames": int(frames) if frames not in (None, "N/A") else None,
        "pix_fmt": s.get("pix_fmt"),
        "color_range": s.get("color_range", "unknown"),
        "sar": s.get("sample_aspect_ratio", "1:1"),
    }


def read_frames(path, width, height, pix_fmt="rgba", input_args=()):
    """Yield every decoded frame as an (H, W, C) uint8 array; one output frame per input frame."""
    ch = {"rgba": 4, "rgb24": 3, "gray": 1}[pix_fmt]
    frame_bytes = width * height * ch
    cmd = [FFMPEG, "-v", "error", "-nostdin", *input_args, "-i", str(path),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=errf, bufsize=0)
        finished = False
        try:
            while True:
                buf = np.empty(frame_bytes, np.uint8)
                view, got = memoryview(buf), 0
                while got < frame_bytes:
                    n = proc.stdout.readinto(view[got:])
                    if not n:
                        break
                    got += n
                if got == 0:
                    break
                if got != frame_bytes:
                    raise PipelineError(f"{path}: partial frame ({got}/{frame_bytes} bytes); size mismatch?")
                yield buf.reshape(height, width, ch)
            finished = True
        finally:
            if not finished and proc.poll() is None:
                proc.kill()
            rc = proc.wait()
            if finished and rc != 0:
                errf.seek(0)
                raise PipelineError(f"ffmpeg decode of {path} failed ({rc}):\n{errf.read().decode(errors='replace')[-4000:]}")


def output_size(src_w, src_h, width):
    return width, int(math.floor(width * src_h / src_w / 2 + 0.5)) * 2


def _file_sig(p):
    st = Path(p).stat()
    return [str(p), st.st_size, st.st_mtime_ns]


def _procedural_mask(spec, w, h):
    """Feathered box/ellipse in normalised frame coords; 0.5 crossing on the nominal boundary."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = (xs + 0.5) / w, (ys + 0.5) / h
    feather_px = max(float(spec.get("feather", 0.02)) * h, 1e-6)
    if spec["type"] == "ellipse":
        rx, ry = spec["rx"], spec["ry"]
        r = np.hypot((x - spec["cx"]) / rx, (y - spec["cy"]) / ry)
        sd_px = (r - 1.0) * min(rx * w, ry * h)
    elif spec["type"] == "box":
        dx = np.abs(x - spec["cx"]) * w - spec["w"] * w / 2
        dy = np.abs(y - spec["cy"]) * h - spec["h"] * h / 2
        sd_px = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
    else:
        raise PipelineError(f"unknown procedural mask type {spec['type']!r}")
    v = np.clip(0.5 - sd_px / feather_px, 0.0, 1.0) * float(spec.get("value", 1.0))
    return np.floor(v * 255 + 0.5).astype(np.uint8)


def make_reference(clip, out_dir, log=print):
    """Render (or reuse) out_dir/ref.mkv: FFV1, RGB + mask in alpha, fixed width/fps. Returns metadata."""
    from PIL import Image

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref, meta_path = out_dir / "ref.mkv", out_dir / "ref.json"
    mask = clip["mask"]
    fps = int(clip["fps"])

    src = probe(clip["video"])
    if src["sar"] not in ("1:1", "0:1", "N/A"):
        log(f"  [warn] {clip['name']}: non-square SAR {src['sar']} is ignored")
    W, H = output_size(src["width"], src["height"], min(int(clip["width"]), src["width"]))
    a, n = int(clip["start_frame"]), clip["num_frames"]
    timing = f"setpts=PTS-STARTPTS,trim=start_frame={a}" + (f":end_frame={a + int(n)}" if n else "") + \
             f",setpts=PTS-STARTPTS,fps={fps}"

    params = {"v": REF_VERSION, "video": _file_sig(clip["video"]), "mask": {k: str(v) for k, v in mask.items()},
              "W": W, "H": H, "fps": fps, "start": a, "n": n}
    if "path" in mask and mask["type"] != "sequence":
        params["mask_sig"] = _file_sig(mask["path"])
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    if ref.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("key") == key:
            meta["path"] = str(ref)
            return meta

    mtype = mask["type"]
    in_range = {"auto": "auto", "full": "full", "limited": "limited"}[mask.get("range", "auto")]
    mscale = f"scale={W}:{H}:flags=bilinear:in_range={in_range}:out_range=full,format=gray"
    if mtype in ("ellipse", "box"):
        png = out_dir / "mask_procedural.png"
        Image.fromarray(_procedural_mask(mask, W, H), "L").save(png)
        # Same chain as an image mask, so `igif --mask mask_procedural.png` reproduces this reference exactly.
        mask_in, mchain = ["-loop", "1", "-framerate", str(src["fps"]), "-i", png], mscale
    elif mtype == "image":
        m = probe(mask["path"])
        if (m["width"], m["height"]) != (src["width"], src["height"]):
            raise PipelineError(f"{clip['name']}: mask {m['width']}x{m['height']} != video {src['width']}x{src['height']}")
        mask_in, mchain = ["-loop", "1", "-framerate", str(src["fps"]), "-i", mask["path"]], mscale
    elif mtype in ("video", "sequence"):
        seq_args = ["-framerate", str(src["fps"])] if mtype == "sequence" else []
        m = probe(mask["path"], input_args=seq_args)
        problems = []
        if (m["width"], m["height"]) != (src["width"], src["height"]):
            problems.append(f"size {m['width']}x{m['height']} != {src['width']}x{src['height']}")
        if mtype == "video" and m["fps"] != src["fps"]:
            problems.append(f"fps {m['fps']} != {src['fps']}")
        if m["frames"] != src["frames"]:
            problems.append(f"frames {m['frames']} != {src['frames']}")
        if problems:
            raise PipelineError(f"{clip['name']}: mask does not match video: " + "; ".join(problems))
        log(f"  mask: {mask['path'].name} pix_fmt={m['pix_fmt']} range_tag={m['color_range']} range_mode={in_range}")
        mask_in, mchain = [*seq_args, "-i", mask["path"]], f"{timing},{mscale}"
    else:
        raise PipelineError(f"{clip['name']}: unknown mask type {mtype!r}")

    vchain = f"{timing},scale={W}:{H}:flags=lanczos+accurate_rnd+full_chroma_int,format=rgba"
    graph = f"[0:v]{vchain}[v];[1:v]{mchain}[m];[v][m]alphamerge=shortest=1[o]"
    tmp = out_dir / "ref.tmp.mkv"
    run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", clip["video"], *mask_in,
         "-filter_complex", graph, "-map", "[o]", "-an", "-sn", "-c:v", "ffv1", "-level", "3", tmp])
    os.replace(tmp, ref)

    # Decode back: exact frame count + mask range diagnostics.
    frames, amin, amax, asum = 0, 255, 0, 0
    for f in read_frames(ref, W, H, "rgba"):
        al = f[..., 3]
        amin, amax, asum, frames = min(amin, int(al.min())), max(amax, int(al.max())), asum + int(al.sum(dtype=np.int64)), frames + 1
    if frames == 0:
        raise PipelineError(f"{clip['name']}: reference has no frames")
    n_src = int(n) if n else src["frames"] - a
    expected = n_src * fps / src["fps"]
    if abs(frames - expected) > 1.0:
        raise PipelineError(f"{clip['name']}: reference has {frames} frames, expected ~{float(expected):.1f}; mask shorter than video?")
    meta = {"key": key, "path": str(ref), "width": W, "height": H, "fps": fps, "frames": frames,
            "src": {**src, "fps": str(src["fps"])}, "mask_min": amin / 255, "mask_max": amax / 255,
            "mask_mean": asum / (255 * frames * W * H)}
    log(f"  reference: {W}x{H} @ {fps} fps, {frames} frames (src {src['width']}x{src['height']} @ {src['fps']}, "
        f"{src['frames']} frames); mask min={meta['mask_min']:.3f} max={meta['mask_max']:.3f} mean={meta['mask_mean']:.3f}")
    for w in mask_range_warnings(amin, amax):
        log(f"  [warn] {clip['name']}: {w}")
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def mask_range_warnings(amin, amax):
    out = []
    if 12 <= amin <= 20 and 230 <= amax <= 240:
        out.append(f"mask spans {amin}..{amax}: looks like limited range tagged as full; set mask.range='limited'")
    if amax < 230:
        out.append(f"mask never reaches ~1 (max {amax}/255)")
    if amin > 25:
        out.append(f"mask never reaches ~0 (min {amin}/255)")
    return out
