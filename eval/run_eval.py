"""Rate-distortion evaluation: every method at every size cap for every manifest clip, on the decoded GIF.

  python eval/run_eval.py [--methods baseline prev ours] [--manifest samples/clips.json] [--out results] [--caps 1.0 1.5 1.9]

Per method: results/<method>/<clip>/{runs.csv,search.csv,<method>_<cap>MB.gif} and results/<method>/summary.csv.
RD plots for all methods found under results/ go to results/plots/. `infeasible` (nothing <= cap) is a valid result.
"""
import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

from baseline import build_stage1, build_stage1_prev, cached_gif, cached_lossy, reset_dir, roi_bbox, search_lossy
from media import PipelineError, load_manifest, make_reference
from metrics import check_gif, evaluate

MB = 1_000_000
FIELDS = ["clip", "method", "cap_mb", "cap_bytes", "status", "param", "bytes", "frames", "src_width", "src_height",
          "width", "height", "fps", "masked_ssim", "bg_ssim", "full_ssim", "flicker_out", "flicker_src",
          "flicker_delta", "roi_frac"]
PREV_FIXED_LOSSY = 150  # the previous workflow's own gifsicle setting, reported as an extra (uncapped) point


def fmt(v):
    return f"{v:.6f}" if isinstance(v, float) else v


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


def encode_baseline(clip, ref, caps, work, args):
    """Yields (cap, status, param, bytes, gif_path or None); writes search.csv."""
    bbox = roi_bbox(ref, args.roi_thresh)
    print(f"  roi bbox (I>{args.roi_thresh}): x={bbox[0]} y={bbox[1]} w={bbox[2]} h={bbox[3]}")
    _, stage1 = build_stage1(ref, bbox, work, args.bayer_scale)
    check_gif(stage1, ref)
    cache = {}
    for cap in caps:
        n = search_lossy(stage1, work / "lossy", int(round(cap * MB)), cache, args.lossy_max, args.neighborhood)
        if n is None:
            yield cap, "infeasible", args.lossy_max, cache[args.lossy_max], None
        else:
            yield cap, "ok", n, cache[n], cached_gif(work / "lossy", n)
    write_csv(work.parent / "search.csv", [{"lossy": k, "bytes": v} for k, v in sorted(cache.items())], ["lossy", "bytes"])


def encode_prev(clip, ref, caps, work, args):
    """Previous workflow: same rate control over gifsicle --lossy, plus its fixed --lossy=150 point (cap=None)."""
    _, stage1 = build_stage1_prev(ref, work)
    check_gif(stage1, ref)
    cache = {}
    for cap in caps:
        n = search_lossy(stage1, work / "lossy", int(round(cap * MB)), cache, args.lossy_max, args.neighborhood)
        if n is None:
            yield cap, "infeasible", args.lossy_max, cache[args.lossy_max], None
        else:
            yield cap, "ok", n, cache[n], cached_gif(work / "lossy", n)
    n = PREV_FIXED_LOSSY
    yield None, "fixed", n, cached_lossy(stage1, work / "lossy", cache, n), cached_gif(work / "lossy", n)
    write_csv(work.parent / "search.csv", [{"lossy": k, "bytes": v} for k, v in sorted(cache.items())], ["lossy", "bytes"])


def encode_ours(clip, ref, caps, work, args):
    from ours import encode_ours as enc
    yield from enc(clip, ref, caps, work, args)


METHODS = {"baseline": encode_baseline, "prev": encode_prev, "ours": encode_ours}


def run_clip(method, clip, out, caps, args):
    name = clip["name"]
    ref = make_reference(clip, out / "refs" / name)
    src = ref["src"]
    print(f"[{method}/{name}] src {src['width']}x{src['height']} -> {ref['width']}x{ref['height']} @ {ref['fps']} fps, "
          f"{ref['frames']} frames")
    clip_dir = out / method / name
    work = reset_dir(clip_dir / "work")
    for old in clip_dir.glob(f"{method}_*MB.gif"):
        old.unlink()

    t0 = time.perf_counter()
    rows = []
    for cap, status, param, nbytes, gif in METHODS[method](clip, ref, caps, work, args):
        row = {"clip": name, "method": method, "cap_mb": "fixed" if cap is None else f"{cap:g}",
               "cap_bytes": "" if cap is None else int(round(cap * MB)),
               "status": status, "param": param, "bytes": nbytes, "frames": ref["frames"],
               "src_width": src["width"], "src_height": src["height"], "width": ref["width"],
               "height": ref["height"], "fps": ref["fps"]}
        if gif is None:
            print(f"  cap {cap} MB: INFEASIBLE (most aggressive setting {param} -> {nbytes:,d} B)")
            rows.append(row)
            continue
        dst = clip_dir / (f"{method}_fixed.gif" if cap is None else f"{method}_{cap:.1f}MB.gif")
        cap = "fixed" if cap is None else cap
        shutil.copyfile(gif, dst)
        check_gif(dst, ref)
        m = evaluate(ref, dst)
        if m["nonopaque_px"]:
            print(f"  [warn] decoded GIF has {m['nonopaque_px']} non-opaque pixels")
        rows.append({**row, **m})
        print(f"  cap {cap} MB: param={param:<6} {nbytes:>9,d} B  maskedSSIM={m['masked_ssim']:.4f} "
              f"bgSSIM={m['bg_ssim']:.4f} fullSSIM={m['full_ssim']:.4f} flicker={m['flicker_out']:.3f} (src {m['flicker_src']:.3f}, "
              f"delta {m['flicker_delta']:+.3f})")
    print(f"  {time.perf_counter() - t0:.1f}s")
    write_csv(clip_dir / "runs.csv", rows, FIELDS)
    return rows


def main(argv=None, default_methods=("baseline", "prev", "ours")):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=list(default_methods), choices=sorted(METHODS))
    ap.add_argument("--manifest", default="samples/clips.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--caps", type=float, nargs="+", default=[1.0, 1.5, 1.9], help="size caps in MB (1 MB = 10^6 B)")
    ap.add_argument("--clips", nargs="*", help="subset of clip names")
    ap.add_argument("--roi-thresh", type=float, default=0.05, help="baseline: mask level defining the palettegen crop")
    ap.add_argument("--bayer-scale", type=int, default=2, help="baseline: paletteuse bayer_scale")
    ap.add_argument("--lossy-max", type=int, default=10000, help="baseline: largest gifsicle --lossy tried")
    ap.add_argument("--neighborhood", type=int, default=4, help="baseline: extra N values tried around the bisection")
    ap.add_argument("--igif", default=None, help="ours: path to igif executable (default: build/bin/igif[.exe])")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    clips = load_manifest(args.manifest)
    if args.clips:
        unknown = set(args.clips) - {c["name"] for c in clips}
        if unknown:
            sys.exit(f"unknown clips: {sorted(unknown)}")
        clips = [c for c in clips if c["name"] in args.clips]

    for method in args.methods:
        rows = []
        for clip in clips:
            rows += run_clip(method, clip, out, sorted(args.caps), args)
        # Merge into summary.csv, replacing rows of the clips run now.
        summary = out / method / "summary.csv"
        done = {c["name"] for c in clips}
        kept = []
        if summary.exists():
            with open(summary, newline="", encoding="utf-8") as f:
                kept = [r for r in csv.DictReader(f) if r["clip"] not in done]
        write_csv(summary, kept + rows, FIELDS)
        print(f"wrote {summary}")

    if not args.no_plot:
        from plot_rd import plot_all
        for p in plot_all(out, out / "plots"):
            print(f"wrote {p}")


if __name__ == "__main__":
    try:
        main()
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
