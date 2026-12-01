# igif

Importance-guided video-to-GIF encoder (CUDA + C++17) built for 2Mb limit in Steam Workshop. Instead of spending palette entries and frame-diff bytes evenly across the whole screen, it reads a grayscale importance map `I(x, y, t) ∈ [0, 1]` and allocates palette precision, dithering, and temporal stability to the region of interest (weapon skin) while letting the background freeze cleanly.



*How igif works now:*
- One ffmpeg pipe merges video and mask (`alphamerge`). Speed is per clip (1/0.6 for the real clips), then 10 fps, 636 px wide (Exp 1).
- One global 255-colour palette from a mask-weighted GPU histogram (integer atomics, bit-identical runs), median cut + k-means.
- 8×8 Bayer dither scaled by `I`, none on the background. No background blur or quantisation (ablation, Exp 5).
- Temporal freeze against what the decoder shows: tolerance `(1 − q) · 48` on the background down to `(1 − q) · 3` inside the ROI (`I ≥ 0.9`, Exp 1), per-pixel refresh bound 24 on the background (Exp 3), max-stale 10 frames.
- Lossy LZW: tolerance `0.5 × tau` on the background, 0 inside the ROI, the canvas tracks every substitution (Exp 4).
- Rate control: bisection over one quality knob, largest file under the cap.

Latest results, speed 1/0.6 (Exp 4). Cells: `Masked SSIM / Background SSIM / Flicker Δ`.

| Clip | Cap | `baseline` | `prev` | `ours` |
|---|---:|---|---|---|
| `F` | 1.0 MB | 0.819 / 0.818 / +0.10 | 0.878 / 0.889 / +0.36 | **0.896 / 0.953 / +0.01** |
| `F` | 1.5–1.9 MB | 0.838 / 0.838 / +0.03 | 0.878 / 0.889 / +0.36 | **0.896 / 0.955 / +0.01** |
| `float` | 1.0 MB | infeasible *(1.30 MB)* | 0.623 / 0.560 / +6.36 | infeasible *(1.27 MB)* |
| `float` | 1.5 MB | 0.546 / 0.500 / +7.07 | 0.792 / 0.691 / +2.91 | **0.881 / 0.935 / −0.02** |
| `float` | 1.9 MB | 0.653 / 0.570 / +4.34 | 0.853 / 0.782 / +1.24 | **0.878 / 0.969 / +0.02** |
| `shooy` | 1.0 MB | infeasible *(1.36 MB)* | 0.660 / 0.702 / +1.40 | infeasible *(1.43 MB)* |
| `shooy` | 1.5 MB | 0.724 / 0.707 / +0.48 | 0.807 / 0.819 / +1.57 | **0.940 / 0.842 / −0.09** |
| `shooy` | 1.9 MB | 0.800 / 0.764 / +0.25 | 0.881 / 0.860 / +1.45 | **0.939 / 0.904 / −0.08** |

Where to read more: Exp 1 (speed 1/0.6, `tau_roi` cap), Exp 2 (tracked mask for `shooy`), Exp 3 (per-pixel refresh), Exp 4 (lossy LZW, these numbers, 1.0× stress test), Exp 5 (ablation under the current defaults). Still open: tracked masks for `F` and `float`, `float` and `shooy` at 1.0 MB.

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

![float ablation comparison, zoomed](docs/zoom_ablation_float.png)

`float` frame 49 at 1.0× (2 frames after the biggest background move), crop window x=270 y=6, 72×54 px, 3× nearest-neighbour zoom. One tile per ablation step, sizes on the tiles. [Full contact sheet](results/ablation/float_frames.png).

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

![baseline (top) vs igif (bottom), both 1.00 MB](docs/exp4_F_1MB_pair.gif)

Figure 1. Rate-matched comparison at the 1.00 MB target budget (`F`, 636×358, 10 fps, speed 1/0.6, Exp 4 run). Top: ROI-palette ffmpeg + gifsicle --lossy baseline (999,824 B). Bottom: igif (999,704 B). Both panels show decoded frames directly from the final output GIFs.

The two GIFs together use more than 256 colours per frame, so a single-palette side-by-side would re-quantize both. The panels are instead redrawn as separate sub-images with their own local colour tables, alternating every 50 ms, and `eval/make_docs.py` checks every panel pixel-exact against the source GIFs.

History (2026-12-01): the first version of Figure 1 was the same layout rendered in the table above (1.0× speed, `tau_roi` 8). That file was overwritten when `docs/hero.gif` became the README hero, and it cannot be rebuilt: the current build rejects `--tau-roi` above 3. Figure 1 now points to its own file from the Exp 4 run, and `docs/hero.gif` (the plain `shooy` 1.9 MB output) is only used by the README.

| source | baseline (1.00 MB) | **igif (1.00 MB)** |
|---|---|---|
| <img src="docs/crop_source.png" width="258" alt="source"> | <img src="docs/crop_baseline.png" width="258" alt="baseline"> | <img src="docs/crop_igif.png" width="258" alt="igif"> |

Figure 2. lossy-compression artifacts in the baseline vs igif.

`F` at 1.0 MB, frame 9, crop window x=317 y=183, 86×64 px, 3× nearest-neighbour zoom, all three tiles 258×192 px. PSNR of the crop vs source: baseline 32.28 dB, igif 34.67 dB. From the Exp 4 runs (speed 1/0.6). The first version of this figure was `F` at 1.0×, frame 16, window 150×120 at (285, 155), PSNR baseline 30.15 dB, igif 35.37 dB.

| source | **igif (1.90 MB)** | prev (1.90 MB) | baseline (1.90 MB) |
|---|---|---|---|
| <img src="docs/compare_shooy_source.png" width="198" alt="source"> | <img src="docs/compare_shooy_ours.png" width="198" alt="igif"> | <img src="docs/compare_shooy_prev.png" width="198" alt="prev"> | <img src="docs/compare_shooy_baseline.png" width="198" alt="baseline"> |

Figure 12. `shooy` frame 20 (the frame with the largest mask area) from the three 1.9 MB GIFs of Exp 4: igif (1,898,236 B), prev (1,899,918 B), ffmpeg + gifsicle (1,899,936 B). Crop window x=315 y=164, 66×50 px (the weapon), 3× nearest-neighbour zoom, all tiles 198×150 px. PSNR of the crop vs source: igif 35.21 dB, prev 27.50 dB, baseline 29.61 dB. [Full frames](docs/compare_shooy.png).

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

![F rate-distortion, speed 1/0.6](docs/exp1_F_rd.png)

Figure 3. `F` at speed 1/0.6. Left: file size vs masked SSIM. Right: file size vs masked flicker Δ. Crosses under the axis mark caps where a method does not fit.

![float rate-distortion, speed 1/0.6](docs/exp1_float_rd.png)

Figure 4. `float` at speed 1/0.6, same layout as Figure 3.

![shooy rate-distortion, speed 1/0.6](docs/exp1_shooy_rd.png)

Figure 5. `shooy` at speed 1/0.6, same layout as Figure 3. `ours` does not fit any cap.

Figures 3–5 were regenerated on 2026-12-01 from the Exp 1 data in `results/exp1/` (`ours` re-run with `--refresh frame --lzw-scale 0`, which gives the same bytes as the Exp 1 build, `baseline` and `prev` rows copied from that run).

**Results, speed 1.0 (stress test).** Same layout. Plots in `results/stress_1x/plots/` (those files now show the Exp 4 data, the Exp 1 1.0× plots were not kept).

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
- `shooy` at 1/0.6 bottoms out at 2.35 MB. The ellipse covers 43.6% of the frame. Next: the tracked mask (`samples/shooy_mask.mov`, checked with `eval/validate_mask.py`), then lossy LZW. **Resolved in Exp 2 (tracked mask) and Exp 4 (fits 1.5 and 1.9 MB).**
- The stage ablation above is from the old defaults (1.0×, `tau_roi` 8) and has not been re-run. **Resolved in Exp 5.**
- Figures 1 and 2 are from the old defaults too. **Resolved 2026-12-01:** both now come from the Exp 4 run (see the Figure 1 history note).

### Exp 2: tracked mask for `shooy` (2026-11-30)

**What changed.** `shooy` now uses the hand-made DaVinci mask `samples/shooy_mask.mov` instead of the ellipse. `shooy.mov` was re-rendered from the same timeline as the mask, so the clip went from 146 to 144 source frames (old source kept as `shooy_orig.mov`). Everything else is the same as Exp 1.

**Mask check** (`eval/validate_mask.py`): 1920x1080 @ 30 fps, 144 frames, same as the video. DNxHR HQ 10-bit, tagged limited range, 0..255 after conversion to full range. Coverage (`I > 0.5`) 3.7% mean, 2.0% to 6.8% per frame, plus 9.0% soft edge (`0.1 ≤ I ≤ 0.5`). At output size (636x358) coverage is 3.8%.

The ROI is now just the weapon, so masked SSIM measures the weapon only. These numbers can't be compared one to one with the ellipse numbers in Exp 1.

**Results.** Same layout as Exp 1.

| Clip | Speed | Coverage | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---|---:|---:|---|---|---|
| `shooy` (2.9 s, 29 fr) | 1/0.6 | 3.8% | 1.0 MB | infeasible *(1.36 MB)* | 0.660 / 0.702 / +1.40 | infeasible *(2.25 MB)* |
| `shooy` (2.9 s, 29 fr) | 1/0.6 | 3.8% | 1.5 MB | 0.724 / 0.707 / +0.48 | 0.807 / 0.819 / +1.57 | infeasible *(2.25 MB)* |
| `shooy` (2.9 s, 29 fr) | 1/0.6 | 3.8% | 1.9 MB | 0.800 / 0.764 / +0.25 | **0.881 / 0.860 / +1.45** | infeasible *(2.25 MB)* |
| `shooy` (4.8 s, 48 fr) | 1.0 | 3.8% | 1.0–1.5 MB | infeasible *(2.16 MB)* | infeasible *(1.59 MB)* | infeasible *(2.79 MB)* |
| `shooy` (4.8 s, 48 fr) | 1.0 | 3.8% | 1.9 MB | infeasible | **0.731 / 0.761 / +1.89** | infeasible *(2.79 MB)* |

What fits: at 1/0.6, `prev` at 1.0 MB, `baseline` and `prev` at 1.5 and 1.9 MB. At 1.0×, only `prev` at 1.9 MB. `ours` fits nothing.

`prev` with its own fixed `--lossy=150` (no cap): 2.08 MB / 0.912 at 1/0.6, 3.20 MB / 0.913 at 1.0×.

![shooy rate-distortion, tracked mask, speed 1/0.6](docs/exp2_shooy_rd.png)

Figure 6. `shooy` with the tracked mask at speed 1/0.6, same layout as Figure 3. Regenerated on 2026-12-01 from the Exp 2 data in `results/exp2/` (`ours` re-run with `--refresh frame --lzw-scale 0`, 2,253,650 B at quality 0 as in the original run). The Exp 2 1.0× plot was not kept (`results/stress_1x/plots/shooy_rd.png` now shows Exp 4).

**Why `ours` still does not fit.** The ROI shrank from 43.6% to 3.8%, but the smallest `ours` file only went from 2.35 to 2.25 MB at 1/0.6 (3.68 → 2.79 MB at 1.0×). The igif log shows the camera-motion refresh firing on 14 of 29 frames (13 of 48 at 1.0×). On those frames tau is 0 over the whole frame, so half the GIF is full repaints and the mask does not matter there. Quality-0 sizes with other refresh settings (sizes only, no metrics):

| Setting | 1/0.6 | 1.0× |
|---|---|---|
| defaults (`--motion-refresh 0.3`) | 2.25 MB, 14/29 refresh frames | 2.79 MB, 13/48 |
| `--motion-refresh 0.5` | 1.45 MB, 0/29 | not run |
| `--motion-refresh 0` (off) | 1.45 MB | 2.25 MB |
| `--motion-refresh 0 --max-stale 0` | 1.32 MB | not run |

With the refresh off, `ours` would fit 1.5 and 1.9 MB at 1/0.6. The refresh was added to stop background ghosting on camera moves, how much quality is lost without it was not measured yet.

**Open after Exp 2.**
- Camera-motion refresh on `shooy`: raise the threshold, refresh only pixels that really moved, or keep it and wait for lossy LZW. The default is part of Decision 6 in STATUS.md, so changing it needs a decision first. **Resolved in Exp 3 / Decision 6 (per-pixel refresh).**
- Measure quality (not just size) for whichever refresh setting is picked. **Resolved in Exp 3 (metrics and contact sheets).**
- `F` and `float` still use ellipses. Still open.

### Exp 3: per-pixel refresh instead of whole-frame refresh (2026-11-30)

**What changed.** The whole-frame camera-motion refresh is replaced by an error-bounded refresh per pixel (`--refresh pixel`, now the default). The old behaviour is still there as `--refresh frame` and gives the same bytes as before. `--refresh off` turns both off. `--max-stale 10` stays as a safety cap in all modes.

The clamp already measures, for every pixel in every frame, the error between what the decoder shows (`palette[canvas]`) and the intended frame. The per-pixel refresh adds a second limit on that error that does not depend on quality: `refresh_tau(I) = 3 + (24 − 3) · (1 − I)²`. That is 24 on the background, 3 at the mask edge, and inside the ROI (`I ≥ 0.9`) the existing cap `(1 − q) · 3` stays as it was. A pixel is re-sent when its error goes over `min(tau(I, q), refresh_tau(I))`. The value 24 is half of `tau_bg` and was picked before running anything. It was not tuned to make `shooy` fit.

Since `tau` on the background is `(1 − q) · 48`, the new limit only matters below quality 0.5.

**Results, speed 1/0.6.** Cells: `Masked SSIM / Background SSIM / Flicker Δ`. Quality 0 is the most aggressive setting, where ghosting is worst.

| Clip | Setting | a) whole-frame 0.3 (old default) | b) off | c) per-pixel 24 (new default) |
|---|---|---|---|---|
| `shooy` | 1.0 MB | infeasible *(2.25 MB)* | infeasible *(1.45 MB)* | infeasible *(1.95 MB)* |
| `shooy` | 1.5 MB | infeasible | 0.939 / 0.793 / −0.11 | infeasible |
| `shooy` | 1.9 MB | infeasible | 0.939 / 0.881 / −0.09 | infeasible |
| `shooy` | quality 0 | 0.939 / **0.933** / −0.10 *(2.25 MB)* | 0.939 / 0.780 / −0.12 *(1.45 MB)* | 0.940 / 0.889 / −0.11 *(1.95 MB)* |
| `float` | 1.9 MB | 0.878 / 0.971 / +0.01 | same file as a) | same file as a) |
| `float` | quality 0 | 0.889 / 0.972 / −0.14 *(1.51 MB)* | same file as a) | 0.890 / 0.972 / −0.12 *(1.56 MB)* |
| `F` | 1.0 MB | 0.896 / 0.953 / +0.01 | same file as a) | same file as a) |
| `F` | 1.5–1.9 MB | 0.896 / 0.955 / +0.01 *(1.09 MB)* | same file as a) | same file as a) |
| `F` | quality 0 | 0.900 / 0.942 / −0.07 *(0.75 MB)* | same file as a) | 0.900 / 0.942 / −0.06 *(0.77 MB)* |

`float` at 1.0 and 1.5 MB does not fit in any variant (1.51, 1.51, 1.56 MB).

What this shows:
- `F` and `float` have no real camera moves (at most 1% of the background moves between frames). The whole-frame refresh never fires, and rate control ends at quality 0.79 or higher, where the per-pixel limit does nothing. So all three variants give the same file at every cap. No loss, no gain.
- On `shooy` masked SSIM is the same in all three (0.939–0.940). The ROI is protected by its own cap anyway. The difference is all in the background: at quality 0, whole-frame 0.933, per-pixel 0.889, off 0.780.
- Per-pixel at quality 0 (1.95 MB, bg 0.889) is almost the same as off at 1.9 MB (quality 0.465, bg 0.881). That makes sense: at quality 0.465 the background tolerance is about 26, close to 24. So the per-pixel limit works like a ceiling on background `tau`. On `shooy` it mostly takes away the cheap end of the range, where off reaches 1.5 MB with bg SSIM 0.793.
- Per-pixel misses 1.9 MB on `shooy` by 45 KB.
- `prev` on `shooy` at 1.9 MB for reference: 0.881 / 0.860 / +1.45.

![shooy right after the biggest camera move, refresh variants, zoomed](docs/zoom_refresh_shooy.png)

Figure 7. `shooy` frame 9, right after the biggest camera move (frame 8, 48% of the background moved). Crop window x=141 y=288, 72×54 px, 3× nearest-neighbour zoom. Columns: source, a) whole-frame, b) off, c) per-pixel. Each tile is the 1.9 MB result, or the quality-0 result where that variant does not fit (`q0` on the tile). [Full contact sheet](results/refresh/shooy_moves.png) with all three big moves (frames 2, 8 and 14) and the frame after each. The `F` and `float` sheets only show that the variants are identical there and are not kept in git.

**Open after Exp 3.**
- Judge ghosting by eye in Figure 7. **Resolved 2026-12-01 / Decision 6:** per-pixel refresh approved after the visual check.
- Camera-shake frames are what lossy LZW is supposed to fix. **Resolved in Exp 4 (`shooy` fits 1.5 and 1.9 MB).**
- The main and stress tables in Exp 1 and Exp 2 were run with the old whole-frame refresh. `F` and `float` are unchanged under the new default, `shooy` goes from 2.25 to 1.95 MB at quality 0. **Resolved in Exp 4:** all tables re-run under the current defaults.

### Exp 4: importance-weighted lossy LZW

**What changed.** The LZW encoder can now send a different palette index than the exact one, as long as the decoder ends up close enough to the intended frame. It works like this:
- The clamp kernel decides the indices for a frame and also writes a tolerance for every pixel. The CPU runs LZW over the frame. Whenever the exact next index is not in the dictionary, it tries the other indices that would continue the current string and accepts one if it passes the rule below. Among the accepted ones it takes the one that lets the string run longest (looking up to 32 pixels ahead), then the one with the smallest error.
- Rule: the candidate's colour is what the decoder would show (`palette[canvas]` for the transparent index, `palette[idx]` otherwise). It is accepted if its distance to the intended frame is within the tolerance. This is the same rule the temporal clamp uses.
- Tolerance: `0.5 × tau` on the background (capped by the 24 refresh bound), 0 inside the ROI (`I ≥ 0.9`), so the weapon always gets the exact index. `--quality` scales the clamp and the LZW tolerance together. `--lzw-scale` sets the 0.5, and 0 turns lossy LZW off.
- Pixels re-sent by max-stale are always sent exact. On the first frame, the transparent index is not allowed because there is no canvas yet.
- After LZW, a second kernel updates the canvas from what was really sent, so the next frame is compared against what the decoder shows.
- One change to max-stale: a pixel whose shown colour is within the LZW tolerance of the current frame counts as up to date, the same as a pixel showing the exact index. Without it, substitutes never match the exact index, so they age out after 10 frames and get re-sent. That made lossy LZW bigger than lossless on static clips (synthetic +1.5%, float +2% at quality 0).
- Why 0.5 and not 1: a substitute can sit right at its tolerance, so any drift in the next frame forces a re-send. At 1 the max-stale change above would also cover every kept pixel and max-stale would never fire. Sizes at 0.5 and 1 are within 0.5% of each other on all clips.

**Checks.** With `--lzw-scale 0` the output is byte-identical to the binary on 5 test cases. In a random test frame all 2,686 substitutions obey the rule. igif's own canvas is the same as what ffmpeg and Pillow decode on every frame. Pixels that stay in the ROI are bit-identical to a lossless run at the same quality. Two runs give identical bytes. 51/51 self-tests pass.

**Lossless vs lossy, same defaults, speed 1/0.6.**

| Clip | Quality-0 size, lossless → lossy | Caps that fit, lossless → lossy |
|---|---|---|
| `synthetic` | 1.39 → 1.36 MB (−2%) | not run |
| `F` | 0.77 → 0.69 MB (−10%) | all → all |
| `float` | 1.56 → 1.27 MB (−19%) | 1.9 → 1.5, 1.9 |
| `shooy` | 1.95 → 1.43 MB (−27%) | none → 1.5, 1.9 |

- On a single frame lossy LZW saves 24% (`F`), 35% (`float`) and 43% (`shooy`). Over a whole clip the saving is smaller because the substitutes interact with the temporal clamp.
- Part of the saving is the max-stale change, not the LZW itself. On `float`, lossless with `--max-stale 0` is 1.24 MB at quality 0, about the same as lossy (1.27 MB).
- Masked SSIM does not change, since ROI pixels are never substituted. Background SSIM at quality 0 drops: `F` 0.942 → 0.830, `float` 0.972 → 0.816, `shooy` 0.889 → 0.821. At the caps the saved bytes go into a higher quality setting, so the background comes back up.

**Results vs baselines, speed 1/0.6 (main setting).** Cells: `Masked SSIM / Background SSIM / Flicker Δ`. `baseline` and `prev` are the same runs as in Exp 1 and Exp 2.

| Clip | Coverage | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---:|---:|---|---|---|
| `F` (19 fr) | 42.4% | 1.0 MB | 0.819 / 0.818 / +0.10 | 0.878 / 0.889 / +0.36 *(0.71 MB)* | **0.896 / 0.953 / +0.01** |
| `F` | 42.4% | 1.5–1.9 MB | 0.838 / 0.838 / +0.03 *(1.17 MB)* | 0.878 / 0.889 / +0.36 *(0.71 MB)* | **0.896 / 0.955 / +0.01** *(1.09 MB)* |
| `float` (59 fr) | 29.8% | 1.0 MB | infeasible *(1.30 MB)* | 0.623 / 0.560 / +6.36 | infeasible *(1.27 MB)* |
| `float` | 29.8% | 1.5 MB | 0.546 / 0.500 / +7.07 | 0.792 / 0.691 / +2.91 | **0.881 / 0.935 / −0.02** |
| `float` | 29.8% | 1.9 MB | 0.653 / 0.570 / +4.34 | 0.853 / 0.782 / +1.24 | **0.878 / 0.969 / +0.02** |
| `shooy` (29 fr) | 3.8% | 1.0 MB | infeasible *(1.36 MB)* | 0.660 / 0.702 / +1.40 | infeasible *(1.43 MB)* |
| `shooy` | 3.8% | 1.5 MB | 0.724 / 0.707 / +0.48 | 0.807 / 0.819 / +1.57 | **0.940 / 0.842 / −0.09** |
| `shooy` | 3.8% | 1.9 MB | 0.800 / 0.764 / +0.25 | 0.881 / 0.860 / +1.45 | **0.939 / 0.904 / −0.08** |

What fits at 1/0.6: `F` all methods at all caps. `float` and `shooy`: only `prev` at 1.0 MB, all methods at 1.5 and 1.9 MB.

At 1.9 MB, the main target, `ours` now has the best masked SSIM, background SSIM and flicker on all three clips. Masked SSIM better than the baseline at all three sizes, flicker not worse holds at every cap where the baseline fits. At 1.0 MB `float` and `shooy` fit neither `ours` nor the baseline, only `prev`.

**Results, speed 1.0 (stress test).** Same layout.

| Clip | Coverage | Cap | `baseline` (ROI palette) | `prev` | `ours` |
|---|---:|---:|---|---|---|
| `F` (32 fr) | 42.4% | 1.0 MB | 0.742 / 0.714 / +0.52 | 0.880 / 0.886 / +0.37 *(0.97 MB)* | **0.898 / 0.891 / −0.01** |
| `F` | 42.4% | 1.5–1.9 MB | 0.836–0.838 / 0.835–0.836 / +0.02–0.03 | 0.880 / 0.886 / +0.37 *(0.97 MB)* | **0.897 / 0.955 / +0.02** *(1.45 MB)* |
| `float` (99 fr) | 29.8% | 1.0–1.5 MB | infeasible *(2.01 MB)* | infeasible at 1.0 *(1.18 MB)*, 0.586 / 0.532 / +6.02 at 1.5 | infeasible *(1.60 MB)* |
| `float` | 29.8% | 1.9 MB | infeasible | 0.716 / 0.616 / +3.27 | **0.881 / 0.932 / −0.00** |
| `shooy` (48 fr) | 3.8% | 1.0–1.5 MB | infeasible *(2.16 MB)* | infeasible *(1.59 MB)* | infeasible *(2.14 MB)* |
| `shooy` | 3.8% | 1.9 MB | infeasible | **0.731 / 0.761 / +1.89** | infeasible *(2.14 MB)* |

At 1.0× `ours` now fits `F` at 1.0 MB and `float` at 1.9 MB (both did not fit in Exp 1). `shooy` at 1.0× still does not fit.

![F rate-distortion with lossy LZW, speed 1/0.6](docs/exp4_F_rd.png)

Figure 8. `F` at speed 1/0.6 with lossy LZW, same layout as Figure 3.

![float rate-distortion with lossy LZW, speed 1/0.6](docs/exp4_float_rd.png)

Figure 9. `float` at speed 1/0.6 with lossy LZW.

![shooy rate-distortion with lossy LZW, speed 1/0.6](docs/exp4_shooy_rd.png)

Figure 10. `shooy` (tracked mask) at speed 1/0.6 with lossy LZW.

![shooy right after the biggest camera move, lossless vs lossy LZW, zoomed](docs/zoom_lzw_shooy.png)

Figure 11. `shooy` frame 9, right after the biggest camera move (frame 8). Crop window x=181 y=269, 96×72 px, 3× nearest-neighbour zoom. Columns: source, lossless LZW, lossy LZW. Each tile is the 1.9 MB result, or quality 0 where it does not fit (`q0` on the tile). [Full contact sheet](results/lzw/shooy_moves.png) with all three big moves and the frame after each.

Note: Figures 3, 4 and 6 point to the same plot files as Figures 8, 9 and 10, so they now show the Exp 4 curves too. The Exp 1 and Exp 2 numbers are in the tables above. **Resolved 2026-12-01:** every experiment now has its own plot files (`docs/exp1_*`, `docs/exp2_*`, `docs/exp4_*`), Figures 3–6 show their own data again (Decision 11).

**Open after Exp 4.**
- `float` and `shooy` at 1.0 MB, and `shooy` at 1.0×, still do not fit. Still open.

### Exp 5: ablation under the current defaults (2026-12-01)

**What changed.** Same stage-by-stage ablation at 1.9 MB, but with the current defaults: speed 1/0.6, `tau_roi` ≤ 3, per-pixel refresh, the tracked mask on `shooy`. Lossy LZW is now on by default, so it got its own step `l)` between the freeze and the blur. Steps `c0)` and `c)` are run lossless so the LZW gain shows separately. Results in `results/ablation_exp5/` (`eval/ablation.py --out results/ablation_exp5`)

| Clip | Step | Size | Masked SSIM | Bg SSIM | Flicker Δ |
|---|---|---:|---:|---:|---:|
| `F` | a) weighted palette | 1.11 MB | 0.890 | 0.883 | +0.014 |
| `F` | b) + no bg dither | 1.09 MB | **0.896** | **0.955** | +0.014 |
| `F` | c0) freeze, no ghosting fixes | 1.09 MB | 0.896 | 0.955 | +0.014 |
| `F` | c) freeze + ghosting fixes | 1.09 MB | 0.896 | 0.955 | +0.014 |
| `F` | l) + lossy LZW | 1.09 MB | 0.896 | 0.955 | +0.014 |
| `F` | d) + bg blur | 0.94 MB | 0.893 | 0.732 | −0.008 |
| `F` | e) + bg quantisation | 0.92 MB | 0.891 | 0.706 | −0.001 |
| `float` | a) weighted palette | 3.41 MB (over) | 0.863 | 0.855 | +0.021 |
| `float` | b) + no bg dither | 3.21 MB (over) | 0.878 | 0.981 | +0.021 |
| `float` | c0) freeze, no ghosting fixes | 1.894 MB | **0.879** | **0.971** | **+0.002** |
| `float` | c) freeze + ghosting fixes | 1.900 MB | 0.878 | 0.971 | +0.013 |
| `float` | l) + lossy LZW | 1.892 MB | 0.878 | 0.969 | +0.016 |
| `float` | d) + bg blur | 1.897 MB | 0.877 | 0.919 | +0.014 |
| `float` | e) + bg quantisation | 1.899 MB | 0.872 | 0.859 | +0.042 |
| `shooy` | a) weighted palette | 3.26 MB (over) | 0.937 | 0.884 | −0.077 |
| `shooy` | b) + no bg dither | 2.99 MB (over) | 0.939 | 0.967 | −0.076 |
| `shooy` | c0) freeze, no ghosting fixes | 1.900 MB | 0.939 | 0.893 | −0.092 |
| `shooy` | c) freeze + ghosting fixes | 1.95 MB (over) | 0.940 | 0.889 | −0.109 |
| `shooy` | l) + lossy LZW | 1.898 MB | 0.939 | **0.904** | −0.079 |
| `shooy` | d) + bg blur | 1.898 MB | 0.937 | 0.754 | −0.197 |
| `shooy` | e) + bg quantisation | 1.897 MB | 0.933 | 0.724 | −0.261 |

Rows marked `(over)` are the smallest file that step can make, so their scores are not at 1.9 MB.

What this shows, compared with the ablation:
- `F` fits 1.9 MB at quality 1 from step b) on, so the freeze and lossy LZW change nothing there. Dropping background dither is still the biggest single win (bg SSIM 0.883 → 0.955).
- The freeze is still what makes `float` and `shooy` fit at all (3.2–3.0 MB → 1.9 MB).
- The ghosting fixes no longer pay off in the numbers. On `float`, without them, masked SSIM is 0.879 against 0.878 and flicker +0.002 against +0.013.They gave +0.015 masked SSIM. The difference is the `tau_roi` cap from Exp 1: the ROI no longer freezes, which is where the fixes used to help. On `shooy` the fixes cost enough bytes that the lossless freeze no longer fits (1.95 MB), lossy LZW gets it back under the cap with the best background SSIM (0.904 vs 0.893 without the fixes).
- SSIM does not measure ghosting, the reason the fixes exist. Figure 13 shows the frame 2 after the biggest camera move on `shooy`.
- Blur and quantisation still make the background much worse (`shooy` bg 0.904 → 0.754 → 0.724) and the skin slightly worse, so they stay off.

![shooy ablation under the current defaults, zoomed](docs/exp5_zoom_ablation_shooy.png)

Figure 13. `shooy` frame 14 (2 frames after the biggest background move), crop window x=74 y=171, 72×54 px, 3× nearest-neighbour zoom. One tile per step, sizes on the tiles (steps over 1.9 MB show their smallest file). [Full contact sheet](results/ablation_exp5/shooy_frames.png).

**Open after Exp 5.**
- Keep the ghosting fixes (max-stale, per-pixel refresh, `tau` ramp) although they do not help SSIM any more? Check Figure 13 and the full sheet for ghosting with `c0)`.

## Build & usage

Requirements: Windows, MSVC (VS 2022), CUDA Toolkit (`nvcc`), CMake, `ffmpeg` on `PATH` (and `gifsicle` + Python `venv` for `eval/`).

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Encode a clip to fit under 1.9 MB:

```bash
./build/bin/Release/igif.exe --video samples/F.mov --mask-ellipse 0.64,0.74,0.36,0.44,0.12 --speed 1.6666666666666667 --target-mb 1.9 -o out.gif
```

`F` has no tracked mask yet, so it uses the same procedural ellipse as `samples/clips.json`. With a tracked mask (e.g. `shooy`): `--mask samples/shooy_mask.mov`.

To reproduce the full benchmark and ablation:

```bash
.venv/Scripts/python.exe eval/run_eval.py
.venv/Scripts/python.exe eval/ablation.py --out results/ablation_exp5
```


