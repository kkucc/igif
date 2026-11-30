"""Quality metrics on a decoded output vs the clip reference (RGB + mask in alpha).

masked SSIM : SSIM map (Gaussian sigma=1.5, 11x11, K1/K2 defaults, mean of R/G/B maps) averaged over
              pixels with I > 0.5, pooled over all frames. A 5 px border (half window) is excluded.
full SSIM   : same map averaged over all interior pixels.
bg SSIM     : same map averaged over pixels with I < 0.1 (background).
flicker     : mean |X_t - X_{t-1}| (0..255, mean over RGB) over pixels with I > 0.5 in both t and t-1;
              reported for output and source, delta = out - src (lower is better).
"""
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from media import PipelineError, probe, read_frames

SSIM_SIGMA = 1.5
BORDER = 5  # (win_size - 1) // 2 for sigma=1.5, truncate=3.5
ROI_LEVEL = 128  # I > 0.5 on the 8-bit mask; 128/255 = 0.502
BG_LEVEL = 25    # I < 0.1 on the 8-bit mask; 25/255 = 0.098


def ssim_map(a, b):
    _, s = structural_similarity(a, b, channel_axis=2, data_range=255, gaussian_weights=True,
                                 sigma=SSIM_SIGMA, use_sample_covariance=False, full=True)
    return s.mean(axis=2)


def _zip_exact(a, b, what):
    try:
        yield from zip(a, b, strict=True)
    except ValueError as e:
        raise PipelineError(f"{what}: frame count differs from reference ({e})") from None


def evaluate(ref_meta, out_path):
    W, H = ref_meta["width"], ref_meta["height"]
    info = probe(out_path, count_frames=False)
    if (info["width"], info["height"]) != (W, H):
        raise PipelineError(f"{out_path}: {info['width']}x{info['height']} != reference {W}x{H}")

    b = BORDER
    ssim_roi_sum = ssim_roi_n = 0.0
    ssim_full_sum = ssim_full_n = 0.0
    ssim_bg_sum = ssim_bg_n = 0.0
    fl_out = fl_src = fl_n = 0
    roi_px = nonopaque = frames = 0
    prev = None
    refs = read_frames(ref_meta["path"], W, H, "rgba")
    outs = read_frames(out_path, W, H, "rgba")
    for r, o in _zip_exact(refs, outs, out_path):
        roi = r[..., 3] >= ROI_LEVEL
        nonopaque += int((o[..., 3] != 255).sum())
        rr, oo = r[..., :3], o[..., :3]

        s = ssim_map(rr, oo)[b:-b, b:-b]
        m = roi[b:-b, b:-b]
        ssim_roi_sum += float(s[m].sum())
        ssim_roi_n += int(m.sum())
        ssim_full_sum += float(s.sum())
        ssim_full_n += s.size
        mb = r[b:-b, b:-b, 3] <= BG_LEVEL
        ssim_bg_sum += float(s[mb].sum())
        ssim_bg_n += int(mb.sum())
        roi_px += int(roi.sum())

        if prev is not None:
            pr, po, proi = prev
            both = roi & proi
            # Integer sums: exact and order-independent.
            fl_out += int(np.abs(oo.astype(np.int16) - po).sum(axis=2, dtype=np.int64)[both].sum())
            fl_src += int(np.abs(rr.astype(np.int16) - pr).sum(axis=2, dtype=np.int64)[both].sum())
            fl_n += int(both.sum())
        prev = (rr, oo, roi)
        frames += 1

    if frames != ref_meta["frames"]:
        raise PipelineError(f"{out_path}: {frames} frames != reference {ref_meta['frames']}")
    flicker_out = fl_out / (3 * fl_n) if fl_n else float("nan")
    flicker_src = fl_src / (3 * fl_n) if fl_n else float("nan")
    return {
        "frames": frames,
        "masked_ssim": ssim_roi_sum / ssim_roi_n if ssim_roi_n else float("nan"),
        "full_ssim": ssim_full_sum / ssim_full_n,
        "bg_ssim": ssim_bg_sum / ssim_bg_n if ssim_bg_n else float("nan"),
        "flicker_out": flicker_out,
        "flicker_src": flicker_src,
        "flicker_delta": flicker_out - flicker_src,
        "roi_frac": roi_px / (frames * W * H),
        "nonopaque_px": nonopaque,
    }


def gif_info(path):
    """Independent (Pillow) parse: frame count, per-frame delays in ms, loop count."""
    with Image.open(path) as im:
        if im.format != "GIF":
            raise PipelineError(f"{path} is not a GIF")
        loop = im.info.get("loop")
        delays = []
        for i in range(im.n_frames):
            im.seek(i)
            delays.append(im.info.get("duration"))
    return {"frames": len(delays), "delays_ms": delays, "loop": loop}


def pillow_frames(path):
    with Image.open(path) as im:
        for i in range(im.n_frames):
            im.seek(i)
            yield np.asarray(im.convert("RGB"))


def check_gif(path, ref_meta):
    """Fail loudly unless the GIF has the reference frame count, constant 1/fps delays and infinite loop."""
    gi = gif_info(path)
    want = 1000 // ref_meta["fps"]
    problems = []
    if gi["frames"] != ref_meta["frames"]:
        problems.append(f"{gi['frames']} frames != {ref_meta['frames']}")
    bad = sorted({d for d in gi["delays_ms"] if d != want})
    if bad:
        problems.append(f"delays {bad} ms != {want} ms")
    if gi["loop"] != 0:
        problems.append(f"loop={gi['loop']} (want 0 = infinite)")
    if problems:
        raise PipelineError(f"{path}: " + "; ".join(problems))
    return gi
