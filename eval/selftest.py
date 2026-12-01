import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from baseline import build_stage1, gifsicle_lossy, reset_dir, roi_bbox
from media import FFMPEG, PipelineError, load_manifest, make_reference, mask_range_warnings, read_frames, run
from metrics import check_gif, evaluate, pillow_frames
from ours import ROOT, check_loader_parity, clip_args, igif_exe, parse_result, run_igif

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frames_hash(meta):
    h = hashlib.sha256()
    for f in read_frames(meta["path"], meta["width"], meta["height"]):
        h.update(f.tobytes())
    return h.hexdigest()


def test_identity(ref):
    m = evaluate(ref, ref["path"])
    check("metrics: ref vs ref masked SSIM == 1", abs(m["masked_ssim"] - 1) < 1e-9, f"{m['masked_ssim']:.12f}")
    check("metrics: ref vs ref full SSIM == 1", abs(m["full_ssim"] - 1) < 1e-9, f"{m['full_ssim']:.12f}")
    check("metrics: ref vs ref flicker delta == 0", m["flicker_delta"] == 0.0, f"{m['flicker_delta']}")
    check("metrics: ROI non-empty", m["roi_frac"] > 0, f"roi_frac={m['roi_frac']:.4f}")


def test_mask_range(tmp):
    src = tmp / "range_video.mkv"
    run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=10:d=1",
         "-c:v", "ffv1", "-pix_fmt", "yuv420p", src])
    mask = tmp / "range_mask_tv.mkv"
    run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=128x72:r=10:d=1",
         "-vf", "drawbox=x=32:y=0:w=64:h=72:color=white:t=fill,format=yuv420p",
         "-c:v", "ffv1", "-color_range", "tv", mask])
    for mode, want in (("auto", (0, 255)), ("limited", (0, 255))):
        clip = {"name": f"range_{mode}", "video": src, "fps": 10, "width": 64, "start_frame": 0, "num_frames": None,
                "mask": {"type": "video", "path": mask, "range": mode}}
        meta = make_reference(clip, tmp / f"range_{mode}", log=lambda *_: None)
        got = (round(meta["mask_min"] * 255), round(meta["mask_max"] * 255))
        check(f"mask range: tv-tagged mask, range={mode} -> full range", got == want, f"min/max {got}")
    clip = {"name": "range_full", "video": src, "fps": 10, "width": 64, "start_frame": 0, "num_frames": None,
            "mask": {"type": "video", "path": mask, "range": "full"}}
    meta = make_reference(clip, tmp / "range_full", log=lambda *_: None)
    lo, hi = round(meta["mask_min"] * 255), round(meta["mask_max"] * 255)
    warns = mask_range_warnings(lo, hi)
    check("mask range: limited mask forced as full is flagged", any("limited range" in w for w in warns),
          f"min/max {lo},{hi}")


def test_procedural(tmp):
    src = tmp / "range_video.mkv"
    clip = {"name": "proc", "video": src, "fps": 10, "width": 64, "start_frame": 0, "num_frames": None,
            "mask": {"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.25, "ry": 0.3, "feather": 0.05}}
    meta = make_reference(clip, tmp / "proc", log=lambda *_: None)
    f = next(read_frames(meta["path"], meta["width"], meta["height"]))[..., 3]
    check("procedural ellipse: centre=255, corners=0", f[18, 32] == 255 and f[0, 0] == 0 and f[-1, -1] == 0,
          f"centre={f[18, 32]} corner={f[0, 0]}")


def test_baseline_determinism_and_decode(ref, tmp):
    bbox = roi_bbox(ref)
    outs = []
    for i in (1, 2):
        work = reset_dir(tmp / f"det{i}")
        pal, st1 = build_stage1(ref, bbox, work)
        lossy = work / "lossy_80.gif"
        gifsicle_lossy(st1, lossy, 80)
        outs.append((sha(pal), sha(st1), sha(lossy), lossy))
    check("determinism: palette.png identical", outs[0][0] == outs[1][0])
    check("determinism: stage1.gif identical", outs[0][1] == outs[1][1])
    check("determinism: gifsicle --lossy=80 identical", outs[0][2] == outs[1][2])

    gif = outs[0][3]
    try:
        check_gif(gif, ref)
        check("gif: frame count, 1/fps delays, infinite loop", True)
    except Exception as e:
        check("gif: frame count, 1/fps delays, infinite loop", False, str(e))
    W, H = ref["width"], ref["height"]
    max_diff, n = 0, 0
    for a, b in zip(read_frames(gif, W, H, "rgb24"), pillow_frames(gif), strict=True):
        max_diff = max(max_diff, int(np.abs(a.astype(np.int16) - b).max()))
        n += 1
    check("decode: ffmpeg == Pillow on every frame", max_diff == 0 and n == ref["frames"], f"{n} frames, max diff {max_diff}")


def decoders_agree(gif, W, H, n):
    ff = np.stack(list(read_frames(gif, W, H, "rgb24")))
    pl = np.stack(list(pillow_frames(gif)))
    ok = ff.shape == pl.shape == (n, H, W, 3) and bool((ff == pl).all())
    return ok, f"ffmpeg {ff.shape[0]} / Pillow {pl.shape[0]} frames", ff


def test_lzw_roundtrip(tmp):
    exe = ROOT / "build" / "bin" / "Release" / "gif_roundtrip_test.exe"
    d = reset_dir(tmp / "lzw")
    subprocess.run([str(exe), str(d)], check=True, stdout=subprocess.DEVNULL)
    failed = []
    cases = [line.split() for line in (d / "cases.txt").read_text().splitlines()]
    for name, w, h, n in cases:
        w, h, n = int(w), int(h), int(n)
        exp = np.fromfile(d / f"{name}.rgb", np.uint8).reshape(n, h, w, 3)
        ok, _, ff = decoders_agree(d / f"{name}.gif", w, h, n)
        if not (ok and (ff == exp).all()):
            failed.append(name)
    check("gif: LZW/GIF writer round-trip, ffmpeg + Pillow (boundary lengths, resets, sub-rects, lossy)", not failed,
          f"{len(cases)} cases" + (f", failed {failed}" if failed else ""))
    for line in (d / "lossy.txt").read_text().splitlines():
        name, status, *detail = line.split()
        check(f"gif: {name}", status == "ok", " ".join(detail))


def test_lossy_igif(exe, clip, ref, tmp, q="0.3"):
    d = reset_dir(tmp / "lossy")
    W, H, N = ref["width"], ref["height"], ref["frames"]
    runs = {}
    for name, extra in (("lossy1", []), ("lossy2", []), ("lossless", ["--lzw-scale", "0"])):
        gif, cv = d / f"{name}.gif", d / f"{name}.rgba"
        rc, out, err = run_igif(exe, [*clip_args(clip), *extra, "--quality", q, "--dump-canvas", str(cv), "-o", str(gif)])
        if rc != 0:
            check(f"igif lossy LZW ({name}) runs", False, err.strip()[-300:])
            return
        runs[name] = (gif, np.fromfile(cv, np.uint8).reshape(N, H, W, 4)[..., :3])
        cv.unlink()
    check("determinism: igif lossy LZW, two runs byte-identical", sha(runs["lossy1"][0]) == sha(runs["lossy2"][0]))
    b_lossy, b_lossless = runs["lossy1"][0].stat().st_size, runs["lossless"][0].stat().st_size
    check(f"igif lossy LZW is smaller than lossless at quality {q}", b_lossy < b_lossless,
          f"{b_lossless:,d} -> {b_lossy:,d} B")
    for name in ("lossy1", "lossless"):
        ok, detail, ff = decoders_agree(runs[name][0], W, H, N)
        same = ok and bool((ff == runs[name][1]).all())
        check(f"igif {name}: encoder canvas == ffmpeg == Pillow on every frame", same, detail)
    roi = np.logical_and.accumulate(np.stack([f[..., 3] >= 230 for f in read_frames(ref["path"], W, H)]), axis=0)
    diff = (runs["lossy1"][1] != runs["lossless"][1]).any(axis=3)
    check("igif lossy LZW: pixels in the ROI (I >= 0.9) since frame 0 bit-identical to lossless",
          roi.any() and not diff[roi].any(),
          f"ROI px {int(roi.sum()):,d}, changed in ROI {int(diff[roi].sum())}, changed outside {int(diff[~roi].sum()):,d}")


def test_igif_parity(exe, clip, ref, tmp, label):
    try:
        check_loader_parity(exe, clip, ref, reset_dir(tmp / f"parity_{clip['name']}"))
        check(f"igif loader == reference frames ({label})", True)
    except PipelineError as e:
        check(f"igif loader == reference frames ({label})", False, str(e))


def test_real_mask_formats(exe, clip, tmp):
    d = reset_dir(tmp / "maskfmt")
    src = clip["mask"]["path"]
    (d / "seq").mkdir()
    run([FFMPEG, "-v", "error", "-y", "-i", src, d / "seq" / "m_%05d.png"])
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-c:v", "dnxhd", "-profile:v", "dnxhr_hq", "-pix_fmt", "yuv422p",
         "-color_range", "tv", d / "mask_dnxhr.mov"])
    for label, mask in (("PNG sequence", {"type": "sequence", "path": d / "seq" / "m_%05d.png"}),
                        ("DNxHR HQ .mov", {"type": "video", "path": d / "mask_dnxhr.mov"})):
        c = {**clip, "name": f"maskfmt_{mask['type']}", "mask": mask}
        try:
            ref = make_reference(c, d / f"ref_{mask['type']}", log=lambda *_: None)
            lo, hi = round(ref["mask_min"] * 255), round(ref["mask_max"] * 255)
            check(f"user mask {label}: full range after load", lo <= 2 and hi >= 253, f"min/max {lo},{hi}")
            check_loader_parity(exe, c, ref, d)
            check(f"user mask {label}: igif loader == reference", True)
        except PipelineError as e:
            check(f"user mask {label}: loads and matches", False, str(e)[-300:])


def test_speed_alignment(exe, tmp):
    from PIL import Image

    d = reset_dir(tmp / "speed")
    W, H, N, src_fps = 256, 144, 61, 30
    n = np.arange(N)
    rgb = np.stack([4 * n, 255 - 4 * n, n], axis=1).astype(np.uint8)
    src = d / "count.mkv"
    p = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(src_fps), "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(src)],
                         stdin=subprocess.PIPE)
    p.communicate(b"".join(np.broadcast_to(c, (H, W, 3)).tobytes() for c in rgb))
    (d / "seq").mkdir()
    for i in range(N):
        Image.fromarray(np.full((H, W), 4 * i, np.uint8), "L").save(d / "seq" / f"m_{i:05d}.png")
    run([FFMPEG, "-v", "error", "-y", "-framerate", str(src_fps), "-i", d / "seq" / "m_%05d.png",
         "-c:v", "dnxhd", "-profile:v", "dnxhr_hq", "-pix_fmt", "yuv422p", "-color_range", "tv", d / "mask_dnxhr.mov"])

    cases = [("1.0, PNG sequence", 1.0, 0, {"type": "sequence", "path": d / "seq" / "m_%05d.png"}),
             ("1/0.6, PNG sequence", 1 / 0.6, 0, {"type": "sequence", "path": d / "seq" / "m_%05d.png"}),
             ("1/0.6, DNxHR HQ", 1 / 0.6, 0, {"type": "video", "path": d / "mask_dnxhr.mov"}),
             ("1/0.6, start_frame=7", 1 / 0.6, 7, {"type": "sequence", "path": d / "seq" / "m_%05d.png"}),
             ("1.5 (uneven drops)", 1.5, 0, {"type": "sequence", "path": d / "seq" / "m_%05d.png"})]
    for k, (label, speed, start, mask) in enumerate(cases):
        clip = {"name": f"speed{k}", "video": src, "fps": 10, "width": W, "start_frame": start, "num_frames": None,
                "speed": speed, "mask": mask}
        try:
            ref = make_reference(clip, d / f"ref{k}", log=lambda *_: None)
        except PipelineError as e:
            check(f"speed {label}: reference renders", False, str(e)[-300:])
            continue
        fr = np.stack(list(read_frames(ref["path"], W, H)))
        r, g, b, a = (fr[..., c].astype(int) for c in range(4))
        vid = r[:, 0, 0] // 4
        flat = all(bool((fr[:, ..., c] == fr[:, :1, :1, c]).all()) for c in range(4))
        unblended = flat and bool(((r == 4 * vid[:, None, None]) & (g == 255 - r) & (b == vid[:, None, None])).all())
        msk = np.rint(a[:, 0, 0] / 4).astype(int)
        r_ = src_fps * speed / 10
        want = start + np.ceil((np.arange(len(vid)) + 0.5) * r_).astype(int) - 1
        check(f"speed {label}: video == mask source frame on every output frame", bool((vid == msk).all()),
              f"{len(vid)} frames, video {vid[:6].tolist()}..., mask {msk[:6].tolist()}...")
        check(f"speed {label}: frames dropped only (no blending), expected frame pick",
              unblended and bool((vid == want).all()), f"picked {vid.tolist()}")
        try:
            check_loader_parity(exe, clip, ref, d)
            check(f"speed {label}: igif loader == reference", True)
        except PipelineError as e:
            check(f"speed {label}: igif loader == reference", False, str(e)[-300:])


def test_igif_determinism_and_decode(exe, clip, ref, tmp):
    d = reset_dir(tmp / "igif")
    for sampler in ("hist", "alias"):
        shas = []
        for i in (1, 2):
            gif = d / f"{sampler}{i}.gif"
            rc, out, err = run_igif(exe, [*clip_args(clip), "--quality", "0.5", "--sampler", sampler, "-o", str(gif)])
            if rc != 0:
                check(f"igif --sampler {sampler} runs", False, err.strip()[-300:])
                return
            shas.append(sha(gif))
        check(f"determinism: igif --sampler {sampler}, two runs byte-identical", shas[0] == shas[1])
    gif = d / "hist1.gif"
    try:
        check_gif(gif, ref)
        check("igif gif: frame count, 1/fps delays, infinite loop", True)
    except PipelineError as e:
        check("igif gif: frame count, 1/fps delays, infinite loop", False, str(e))
    ok, detail, _ = decoders_agree(gif, ref["width"], ref["height"], ref["frames"])
    check("igif gif: ffmpeg == Pillow on every frame", ok, detail)

    sizes = []
    for q in ("0", "1"):
        run_igif(exe, [*clip_args(clip), "--quality", q, "-o", str(d / f"q{q}.gif")])
        sizes.append((d / f"q{q}.gif").stat().st_size)
    cap = round((sizes[0] + sizes[1]) / 2e6, 3)
    rc, out, err = run_igif(exe, [*clip_args(clip), "--target-mb", f"{cap}", "-o", str(d / "rc.gif")])
    res = parse_result(out) or {}
    n_search = out.count("SEARCH ")
    size_ok = (rc == 0 and res.get("status") == "ok" and (d / "rc.gif").stat().st_size <= cap * 1e6
               and int(res["bytes"]) == (d / "rc.gif").stat().st_size)
    check(f"igif rate control: fits <= {cap} MB via bisection", size_ok and n_search > 2,
          f"quality={res.get('quality')} bytes={res.get('bytes')}, {n_search} encodes")


def test_static_roundtrip(exe, tmp):
    d = reset_dir(tmp / "static")
    W, H, N = 160, 96, 5
    levels = np.array([0, 85, 170, 255], np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    k = ((yy // 8) * 7 + (xx // 8) * 3) % 64
    img = np.stack([levels[k % 4], levels[(k // 4) % 4], levels[k // 16]], axis=2)
    src = d / "static.mkv"
    p = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", "10", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(src)], stdin=subprocess.PIPE)
    p.communicate(img.tobytes() * N)
    gif = d / "static.gif"
    rc, out, err = run_igif(exe, ["--video", str(src), "--width", str(W), "--fps", "10", "--quality", "1",
                                  "-o", str(gif)])
    if rc != 0:
        check("static frame round-trip is exact", False, err.strip()[-300:])
        return
    ok, detail, ff = decoders_agree(gif, W, H, N)
    exact = ok and bool((ff == img[None]).all())
    check("static frame round-trip is exact (ffmpeg + Pillow)", exact,
          f"{detail}, {gif.stat().st_size} B, max diff {int(np.abs(ff.astype(int) - img[None]).max())}")


def test_reference_determinism(clip, tmp):
    a = make_reference(clip, tmp / "refA", log=lambda *_: None)
    b = make_reference(clip, tmp / "refB", log=lambda *_: None)
    check("determinism: reference frames identical across renders", frames_hash(a) == frames_hash(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--clip", default="synthetic")
    ap.add_argument("--proc-clip", default="F", help="clip with a procedural mask for the loader parity check")
    ap.add_argument("--tmp", default="results/selftest")
    args = ap.parse_args()
    tmp = reset_dir(Path(args.tmp).resolve())
    clip = next(c for c in load_manifest(args.manifest) if c["name"] == args.clip)

    print("reference")
    ref = make_reference(clip, tmp / "ref")
    test_reference_determinism(clip, tmp)
    print("metrics")
    test_identity(ref)
    print("mask handling")
    test_mask_range(tmp)
    test_procedural(tmp)
    print("baseline")
    test_baseline_determinism_and_decode(ref, tmp)

    print("igif (phase 1)")
    try:
        exe = igif_exe()
    except PipelineError as e:
        check("igif build present", False, str(e))
    else:
        test_lzw_roundtrip(tmp)
        test_igif_parity(exe, clip, ref, tmp, f"{clip['name']}, video mask")
        manifest = load_manifest(args.manifest)
        proc = next((c for c in manifest if c["name"] == args.proc_clip), None)
        if proc is not None:
            test_igif_parity(exe, proc, make_reference(proc, tmp / "ref_proc", log=lambda *_: None), tmp,
                             f"{proc['name']}, procedural mask")
        test_real_mask_formats(exe, clip, tmp)
        test_speed_alignment(exe, tmp)
        rc, _, err = run_igif(exe, [*clip_args(clip), "--tau-roi", "3.5", "--quality", "0", "-o", str(tmp / "x.gif")])
        check("igif rejects --tau-roi > 3 (ROI clamp cap)", rc == 2 and "tau-roi" in err, f"rc={rc}")
        test_igif_determinism_and_decode(exe, clip, ref, tmp)
        test_static_roundtrip(exe, tmp)
        print("igif (phase 2: lossy LZW)")
        test_lossy_igif(exe, clip, ref, tmp)

    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
