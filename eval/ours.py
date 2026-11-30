"""'ours': the igif CUDA encoder, driven per size cap through its own --target-mb rate control.

Before encoding, igif's loaded frames are checked to be bit-identical to the clip reference, so both
methods are measured against exactly the same input.
"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from media import PipelineError, read_frames

ROOT = Path(__file__).resolve().parents[1]


def igif_exe(path=None):
    if path:
        return Path(path)
    exe = ROOT / "build" / "bin" / "Release" / ("igif.exe" if sys.platform == "win32" else "igif")
    if not exe.exists():
        raise PipelineError(f"{exe} not found; build with: cmake -S . -B build -G \"Visual Studio 17 2022\" -A x64 && "
                            f"cmake --build build --config Release")
    return exe


def clip_args(clip):
    a = ["--video", clip["video"], "--width", clip["width"], "--fps", clip["fps"], "--start-frame", clip["start_frame"]]
    if clip["num_frames"]:
        a += ["--num-frames", clip["num_frames"]]
    m = clip["mask"]
    if m["type"] in ("ellipse", "box"):
        if float(m.get("value", 1.0)) != 1.0:
            raise PipelineError("procedural mask 'value' != 1 is not supported by igif")
        dims = (m["rx"], m["ry"]) if m["type"] == "ellipse" else (m["w"], m["h"])
        a += [f"--mask-{m['type']}", ",".join(str(v) for v in (m["cx"], m["cy"], *dims, m.get("feather", 0.02)))]
    else:
        a += ["--mask", m["path"], "--mask-type", m["type"], "--mask-range", m.get("range", "auto")]
    return [str(v) for v in a]


def run_igif(exe, args):
    r = subprocess.run([str(exe), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.returncode, r.stdout, r.stderr


def parse_result(stdout):
    m = re.search(r"^RESULT (.*)$", stdout, re.M)
    if not m:
        return None
    return dict(kv.split("=", 1) for kv in m.group(1).split())


def check_loader_parity(exe, clip, ref, work):
    raw = work / "igif_frames.rgba"
    rc, out, err = run_igif(exe, [*clip_args(clip), "--dump-raw", str(raw)])
    if rc != 0:
        raise PipelineError(f"igif --dump-raw failed:\n{err}")
    h_ref = hashlib.sha256()
    for f in read_frames(ref["path"], ref["width"], ref["height"]):
        h_ref.update(f.tobytes())
    h_raw = hashlib.sha256(raw.read_bytes()).hexdigest()
    os.remove(raw)
    if h_raw != h_ref.hexdigest():
        raise PipelineError(f"{clip['name']}: igif input frames differ from the reference; comparison would be unfair")


def encode_ours(clip, ref, caps, work, args):
    """Yields (cap, status, param, bytes, gif_path or None); writes search.csv."""
    exe = igif_exe(getattr(args, "igif", None))
    check_loader_parity(exe, clip, ref, work)
    print("  igif input frames == reference (bit-exact)")
    search = []
    for cap in caps:
        gif = work / f"ours_{cap:.1f}MB.gif"
        rc, out, err = run_igif(exe, [*clip_args(clip), "--target-mb", f"{cap:g}", "-o", str(gif)])
        (work / f"igif_{cap:.1f}MB.log").write_text(out + err, encoding="utf-8")
        res = parse_result(out)
        if res is None or rc not in (0, 3):
            raise PipelineError(f"igif failed ({rc}):\n{err}")
        for q, b in re.findall(r"^SEARCH quality=(\S+) bytes=(\d+)$", out, re.M):
            search.append({"cap_mb": f"{cap:g}", "quality": q, "bytes": int(b)})
        if res["status"] == "ok":
            yield cap, "ok", res["quality"], int(res["bytes"]), gif
        else:
            yield cap, "infeasible", res["quality"], int(res["bytes"]), None
    from run_eval import write_csv
    write_csv(work.parent / "search.csv", search, ["cap_mb", "quality", "bytes"])
