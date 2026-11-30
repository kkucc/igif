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


