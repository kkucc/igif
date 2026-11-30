# igif

Importance-guided video-to-GIF encoder (CUDA + C++17) built for 2Mb limit in Steam Workshop. Instead of spending palette entries and frame-diff bytes evenly across the whole screen, it reads a grayscale importance map `I(x, y, t) ∈ [0, 1]` and allocates palette precision, dithering, and temporal stability to the region of interest (weapon skin) while letting the background freeze cleanly.

## How it works

1. **Unified input pipe:** `ffmpeg` merges the source clip and importance mask (`alphamerge`, explicit full-range normalization for YUV inputs) into a single raw RGBA stream. Masks can be a static PNG, PNG sequence, `DNxHR HQ` video, or a procedural feathered ellipse.
2. **Deterministic global palette (CUDA):** Accumulates a 5-bit-per-channel (`32³`) weighted 3D histogram across all frames using fixed-point `uint64` atomics, followed by weighted median cut and GPU k-means (`255` colors + `1` reserved transparent index). An optional `--sampler alias` mode uses fixed-seed alias-table sampling from my CUDA path tracer.
3. **ROI-gated dithering & temporal freeze (CUDA):** Applies 8×8 ordered Bayer dithering scaled by `I` (zero dither on the background) and compares incoming pixels against the **decoder's displayed canvas** rather than the raw source frame. Pixels within `tau(I)` stay frozen and emit as transparent in the frame diff, bounded by a 10-frame max staleness cap and full refreshes on `>= 30%` background motion to avoid trailing ghosts.
4. **GIF89a writer (C++):** Custom LZW encoder outputting minimal per-frame bounding boxes with disposal method `1` and `NETSCAPE2.0` looping. Rate control runs bisection over `--quality` to land under the byte cap (`1 MB = 10⁶ B`).

## Evaluation & metrics

All methods (`baseline`, `prev`, `ours`) start from the exact same `636×358 @ 10 fps` (`1.0×` speed) reference frames, and all metrics are computed on the **decoded output GIF** rather than intermediate buffers:

- **Masked SSIM:** Mean RGB SSIM inside `I > 0.5` (skin quality).
- **Background SSIM:** Mean RGB SSIM inside `I < 0.1`.
- **Flicker Δ:** Mean absolute frame-to-frame difference inside the mask minus the source's frame-to-frame difference (closer to `0` or negative means less artificial shimmer; large positive values mean dither/lossy boiling).

Baselines:
- `baseline`: `ffmpeg` `palettegen=stats_mode=diff` cropped to the ROI bbox + full-frame Bayer `paletteuse` + `gifsicle -O3 --lossy=N` (bisection up to `N=10000`).
- `prev`: `unsharp=3:3:0.5`, 64-color `palettegen`, `bayer_scale=3`, `gifsicle -O3 --lossy=N`.

## Ablation (1.9 MB target)

Each step adds to the previous one (`over` = smallest achievable size exceeded the cap).

| Clip | Step | Size | Masked SSIM | Bg SSIM | Flicker Δ |
|---|---|---:|---:|---:|---:|
| `F` | a) weighted palette | 1.47 MB | 0.890 | 0.881 | +0.018 |
| `F` | b) + no bg dither | 1.45 MB | **0.897** | **0.955** | +0.018 |
| `F` | c) + temporal freeze | 1.45 MB | 0.897 | 0.955 | +0.018 |
| `F` | d) + bg blur | 1.28 MB | 0.893 | 0.732 | +0.010 |
| `F` | e) + bg quantization | 1.26 MB | 0.891 | 0.704 | +0.007 |
| `float` | a) weighted palette | 4.07 MB (over) | 0.863 | 0.855 | +0.025 |
| `float` | b) + no bg dither | 3.87 MB (over) | 0.878 | 0.981 | +0.025 |
| `float` | c0) freeze, no ghosting fixes | 1.898 MB | 0.884 | 0.965 | −0.024 |
| `float` | c) freeze + ghosting fixes | 1.898 MB | **0.898** | **0.972** | **−0.135** |
| `float` | d) + bg blur | 1.898 MB | 0.895 | 0.920 | −0.122 |
| `float` | e) + bg quantization | 1.889 MB | 0.887 | 0.862 | −0.080 |
| `shooy` | a) weighted palette | 4.95 MB (over) | 0.907 | 0.861 | −0.047 |
| `shooy` | b) + no bg dither | 4.76 MB (over) | 0.914 | 0.967 | −0.045 |
| `shooy` | c0) freeze, no ghosting fixes | 3.07 MB (over) | 0.912 | 0.813 | −0.664 |
| `shooy` | c) freeze + ghosting fixes | 3.43 MB (over) | 0.920 | 0.849 | −0.508 |
| `shooy` | d) + bg blur | 3.07 MB (over) | 0.917 | 0.724 | −0.709 |
| `shooy` | e) + bg quantization | 3.10 MB (over) | 0.915 | 0.707 | −0.703 |

Key takeaways from the ablation:
- **Dropping background dither** saves ~200 KB while improving *both* masked SSIM and background SSIM (`0.855 → 0.981` on `float`).
- **Ghosting fixes matter:** on `float`, staleness limits and smooth `tau` falloff raise masked SSIM by `+0.015` and cut flicker (`−0.024 → −0.135`).
- **Background blur and coarse quantization are off by default (`--blur 0 --bg-quant 1`).** At equal file size (`float`, 1.9 MB), blur cuts ~10–12% bytes but lowers both masked SSIM (`−0.003`) and background SSIM (`−0.052`), smearing shelf and UI details. Quantization degrades both further.

![float ablation comparison](results/ablation/float_frames.png)

## Results vs baselines (full-length clips)

Cells report `Masked SSIM / Background SSIM / Flicker Δ`. `infeasible` notes the smallest achievable size in parentheses.

| Clip | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---:|---|---|---|
| `F` (3.2 s, 32 fr) | 1.0 MB | 0.742 / 0.714 / +0.52 | 0.880 / 0.886 / +0.37 *(0.97 MB)* | **0.905 / 0.946 / −0.13** |
| `F` (3.2 s, 32 fr) | 1.5 MB | 0.836 / 0.835 / +0.03 | 0.880 *(0.97 MB)* | **0.897 / 0.955 / +0.02** *(1.45 MB)* |
| `F` (3.2 s, 32 fr) | 1.9 MB | 0.838 / 0.836 / +0.02 | 0.880 *(0.97 MB)* | **0.897 / 0.955 / +0.02** *(1.45 MB)* |
| `float` (9.9 s, 99 fr) | 1.0 MB | infeasible *(2.01 MB)* | infeasible *(1.18 MB)* | infeasible *(1.64 MB)* |
| `float` (9.9 s, 99 fr) | 1.5 MB | infeasible | 0.587 / 0.532 / +6.02 | infeasible |
| `float` (9.9 s, 99 fr) | 1.9 MB | infeasible | 0.716 / 0.616 / +3.27 | **0.898 / 0.972 / −0.14** |
| `shooy` (4.9 s, 49 fr) | 1.0–1.5 MB | infeasible *(2.17 MB)* | infeasible *(1.59 MB)* | infeasible *(3.43 MB)* |
| `shooy` (4.9 s, 49 fr) | 1.9 MB | infeasible | **0.755 / 0.759 / +1.73** | infeasible |

Notes on current gaps:
- Under `prev` rate control, pushing the 9.9 s `float` clip under 1.5–1.9 MB requires `--lossy=1398..3550`, producing severe temporal boiling (`+3.27` to `+6.02` flicker). `ours` preserves clean skin and background detail at 1.9 MB (`0.898` masked SSIM, `−0.14` flicker).
- `shooy` currently bottoms out at 3.43 MB without lossy LZW because the temporary procedural ellipse covers ~44% of the frame during camera recoil. Tighter tracked masks from DaVinci Resolve and importance-weighted lossy LZW are next.

## Figures

![baseline (top) vs igif (bottom), both 1.00 MB](docs/hero.gif)

Figure 1. Rate-matched comparison at the 1.00 MB target budget (F, 636×358, 10 fps). Top: ROI-palette ffmpeg + gifsicle --lossy baseline. bottom: igif. Both panels show decoded frames directly from the final output GIFs.

The two GIFs together use 507 colours per frame, so a single-palette side-by-side would re-quantize both. The panels are instead redrawn as separate sub-images with their own local colour tables, alternating every 50 ms, and `eval/make_docs.py` checks every panel pixel-exact against the source GIFs. Rendered from the run in the table above (1.0× speed, `tau_roi` 8).

| source | baseline (1.00 MB) | **igif (1.00 MB)** |
|---|---|---|
| ![source](docs/crop_source.png) | ![baseline](docs/crop_baseline.png) | ![igif](docs/crop_igif.png) |

Figure 2. lossy-compression artifacts in the baseline vs igif.

`F`, frame 16, window 150×120 at (285, 155), 3× nearest-neighbour zoom. PSNR of the crop vs source: baseline 30.15 dB, igif 35.37 dB. Same run as Figure 1.

## Experiment log

### Exp 1: playback speed 1/0.6 and `tau_roi` cap (2026-11-30)

**What changed.**
- `--speed` in igif and a per-clip `speed` in `clips.json`. `F`, `float` and `shooy` use `1/0.6`, which is the speed of my real workflow. `synthetic` stays at 1.0. Speed is applied to the video and the mask before `alphamerge`, then `fps=10` drops frames. No frames are blended. Baselines and metrics use the same sped-up reference frames, and igif's loaded frames are checked bit-identical to them on every run.
- `tau_roi` cap. Where `I ≥ 0.9` the clamp tolerance is at most `(1 − q) · 3`, so 0 at quality 1 and 3 at quality 0. The default `--tau-roi` went from 8 to 3, and values above 3 are rejected. Background tau is unchanged.

**Loader finding.** The first version used `setpts=PTS/S` on both inputs. A self-test with frame-index-coded video and mask showed the mask one source frame off the video after speed-up. Each stream is rounded to its own timebase after `setpts`, a PNG sequence has a 1/30 s timebase, and the `fps` filter then picks different source frames for video and mask. Fix: for `S ≠ 1` timestamps are rebuilt from the frame index on one fine timebase (`settb=AVTB,setpts=N/(src_fps*S*TB)`), so mask frame N always lands on video frame N. The 1.0× chain is unchanged and its frames are bit-identical to before. The `fps` filter keeps the last source frame that rounds into each output slot, at 1/0.6 from 30 fps that is source frames 2, 7, 12, … Self-tests: 43/43, including 15 speed checks (PNG sequence and DNxHR HQ masks, speeds 1.0, 1/0.6 and 1.5, with and without `start_frame`).

**Results, speed 1/0.6 (main setting).** Cells report `Masked SSIM / Background SSIM / Flicker Δ`, `infeasible` notes the smallest achievable size. Coverage is the mean fraction of pixels with `I > 0.5` (procedural ellipses).

| Clip | Coverage | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---:|---:|---|---|---|
| `F` (1.9 s, 19 fr) | 42.4% | 1.0 MB | 0.819 / 0.818 / +0.10 | 0.878 / 0.889 / +0.36 *(0.71 MB)* | **0.896 / 0.953 / +0.01** |
| `F` (1.9 s, 19 fr) | 42.4% | 1.5–1.9 MB | 0.838 / 0.838 / +0.03 *(1.17 MB)* | 0.878 / 0.889 / +0.36 *(0.71 MB)* | **0.896 / 0.955 / +0.01** *(1.09 MB)* |
| `float` (5.9 s, 59 fr) | 29.8% | 1.0 MB | infeasible *(1.30 MB)* | 0.623 / 0.560 / +6.36 | infeasible *(1.51 MB)* |
| `float` (5.9 s, 59 fr) | 29.8% | 1.5 MB | 0.546 / 0.500 / +7.07 | 0.792 / 0.691 / +2.91 | infeasible *(1.51 MB)* |
| `float` (5.9 s, 59 fr) | 29.8% | 1.9 MB | 0.653 / 0.570 / +4.34 | 0.853 / 0.782 / +1.24 | **0.878 / 0.971 / +0.01** |
| `shooy` (2.9 s, 29 fr) | 43.6% | 1.0 MB | infeasible *(1.37 MB)* | 0.681 / 0.709 / +2.44 | infeasible *(2.35 MB)* |
| `shooy` (2.9 s, 29 fr) | 43.6% | 1.5 MB | 0.718 / 0.669 / +1.46 | 0.816 / 0.816 / +1.32 | infeasible *(2.35 MB)* |
| `shooy` (2.9 s, 29 fr) | 43.6% | 1.9 MB | 0.786 / 0.720 / +0.69 | **0.864 / 0.859 / +1.04** | infeasible *(2.35 MB)* |

What fits at 1/0.6:

| Clip | 1.0 MB | 1.5 MB | 1.9 MB |
|---|---|---|---|
| `F` | baseline, prev, ours | all | all |
| `float` | prev | baseline, prev | all |
| `shooy` | prev | baseline, prev | baseline, prev |

`prev` with its own fixed `--lossy=150` (no cap): `F` 0.70 MB / 0.874, `float` 2.13 MB / 0.873, `shooy` 2.08 MB / 0.881.

![F rate-distortion, speed 1/0.6](results/plots/F_rd.png)

Figure 3. `F` at speed 1/0.6. Left: file size vs masked SSIM. Right: file size vs masked flicker Δ. Crosses under the axis mark caps where a method does not fit.

![float rate-distortion, speed 1/0.6](results/plots/float_rd.png)

Figure 4. `float` at speed 1/0.6, same layout as Figure 3.

![shooy rate-distortion, speed 1/0.6](results/plots/shooy_rd.png)

Figure 5. `shooy` at speed 1/0.6, same layout as Figure 3. `ours` does not fit any cap.

**Results, speed 1.0 (stress test).** Same layout. Plots in `results/stress_1x/plots/`.

| Clip | Coverage | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---:|---:|---|---|---|
| `F` (3.2 s, 32 fr) | 42.4% | 1.0 MB | 0.742 / 0.714 / +0.52 | **0.880 / 0.886 / +0.37** *(0.97 MB)* | infeasible *(1.06 MB)* |
| `F` (3.2 s, 32 fr) | 42.4% | 1.5 MB | 0.836 / 0.835 / +0.03 | 0.880 / 0.886 / +0.37 *(0.97 MB)* | **0.897 / 0.955 / +0.02** *(1.45 MB)* |
| `F` (3.2 s, 32 fr) | 42.4% | 1.9 MB | 0.838 / 0.836 / +0.02 | 0.880 / 0.886 / +0.37 *(0.97 MB)* | **0.897 / 0.955 / +0.02** *(1.45 MB)* |
| `float` (9.9 s, 99 fr) | 29.8% | 1.0 MB | infeasible *(2.01 MB)* | infeasible *(1.18 MB)* | infeasible *(2.15 MB)* |
| `float` (9.9 s, 99 fr) | 29.8% | 1.5 MB | infeasible | 0.586 / 0.532 / +6.02 | infeasible |
| `float` (9.9 s, 99 fr) | 29.8% | 1.9 MB | infeasible | **0.716 / 0.616 / +3.27** | infeasible |
| `shooy` (4.9 s, 49 fr) | 43.6% | 1.0–1.5 MB | infeasible *(2.17 MB)* | infeasible *(1.59 MB)* | infeasible *(3.68 MB)* |
| `shooy` (4.9 s, 49 fr) | 43.6% | 1.9 MB | infeasible | **0.755 / 0.759 / +1.73** | infeasible |

**Effect of the `tau_roi` cap.** The 1.0× frames are bit-identical to the earlier run, so the differences between this table and the *Results vs baselines* table come from the cap alone.
- The quality-0 floor of `ours` went up: `F` from under 1.00 MB to 1.06 MB, `float` 1.64 → 2.15 MB (+31%), `shooy` 3.43 → 3.68 MB (+7%).
- `ours` lost `F` at 1.0 MB (was 0.905) and `float` at 1.9 MB (was 0.898) at 1.0×.
- At quality 1 nothing changes (`F` 1.45 MB, 0.897).
- Masked flicker Δ moved from about −0.13 to about +0.01. The ROI now follows the source instead of freezing below it.
- The freeze inside the ROI was the main byte saver on these clips. At 1/0.6 `F` and `float` still fit, `shooy` does not.

**Open after Exp 1.**
- `shooy` at 1/0.6 bottoms out at 2.35 MB. The ellipse covers 43.6% of the frame. Next: the tracked mask (`samples/shooy_mask.mov`, checked with `eval/validate_mask.py`), then lossy LZW.
- The stage ablation above is from the old defaults (1.0×, `tau_roi` 8) and has not been re-run.
- Figures 1 and 2 are from the old defaults too.

## Build & usage

Requirements: Windows, MSVC (VS 2022), CUDA Toolkit (`nvcc`), CMake, `ffmpeg` on `PATH` (and `gifsicle` + Python `venv` for `eval/`).

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Encode a clip to fit under 1.9 MB:

```bash
./build/Release/igif.exe --video samples/F.mov --mask samples/F_mask.mov --target-mb 1.9 -o out.gif
```

To reproduce the full benchmark and ablation:

```bash
.venv/Scripts/python.exe eval/run_eval.py
.venv/Scripts/python.exe eval/ablation.py
```


