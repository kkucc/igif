# igif

![CUDA](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![Status](https://img.shields.io/badge/status-WIP-orange)
![License](https://img.shields.io/badge/license-MIT-green)

Steam Workshop wants your preview GIF under 2 MB. Standard encoders spend most of that budget on the background behind your artwork. `igif` is a "importance"-gif, standard idea lets do more things on whats actually important using mask.

![baseline (top) vs igif (bottom), both 1.00 MB](docs/hero.gif)

Figure 1. Rate-matched comparison at the 1.00 MB target budget (F, 636×358, 10 fps). Top: ROI-palette ffmpeg + gifsicle --lossy baseline. bottom: igif. Both panels show decoded frames directly from the final output GIFs.

## the problem

`ffmpeg` → `gifsicle` treats every pixel equally. In a 3D showcase or gameplay preview, half of the 256-color palette and most of the frame-diff bytes go to walls, camera jitter, and the actual artwork gets banding or lossy streaks once you force it under 2 MB.

But the background is like half the picture, and nobody opens a preview to admire the crates.

## the idea

You give igif the video plus a grayscale **importance mask**: white = the subject, gray = kinda matters (hands, props), black = who cares. Static PNG, PNG sequence, DNxHR video or a soft procedural ellipse all work. Then:

 **the palette goes to the subject.** One global palette for the whole clip, from a GPU histogram weighted by the mask (integer atomics, so it's bit-identical every run). Most of the 255 colors (+1 transparent index) describe the subject, the background is leftovers.



The GIF89a/LZW encoder is written from scratch, because the freeze has to know exactly what's on the decoder's screen, and because building gifsicle with MSVC sounded like a bad weekend.

## does it work?

Mostly yes. Test clips are three of my CS2 weapon skin previews (`F`, `float`, `shooy`). All methods get the exact same frames (636×358, 10 fps), and every metric is measured on the **decoded GIF**, not some internal buffer:

- **masked SSIM**: quality inside the mask (higher = better)
- **flicker Δ**: extra shimmer the GIF adds on the subject compared to the source (lower = better, big positive = boiling dither)

Compared against:
- **baseline**: a properly tuned `ffmpeg` (palette from the ROI crop, Bayer) + `gifsicle -O3 --lossy`, rate-controlled to the cap
- **prev**: my old script, the one I actually used before this

| clip | cap | baseline | prev (my old script) | **igif** |
|---|---|---|---|---|
| `F` (3.2 s) | 1.0 MB | 0.742 / +0.52 | 0.880 / +0.37 | **0.905 / −0.13** |
| `float` (9.9 s) | 1.9 MB | doesn't fit | 0.716 / +3.27 | **0.898 / −0.14** |
| `shooy` (4.9 s) | 1.9 MB | doesn't fit | 0.755 / +1.73 | doesn't fit yet (3.4 MB)  |

*(masked SSIM / flicker Δ, full tables and RD curves in [`results/`](results/))*

On `F`, igif at 1 MB beats the tuned baseline at 1.9 MB (0.838) on the skin. On `float`, the old script only fits by cranking `--lossy` past 1300, and the skin boils, igif stays calm. `shooy` (shooting + camera recoil) is still too fat, that's what lossy LZW is for.

| source | baseline (1.00 MB) | **igif (1.00 MB)** |
|---|---|---|
| ![source](docs/crop_source.png) | ![baseline](docs/crop_baseline.png) | ![igif](docs/crop_igif.png) |

Figure 2.  lossy-compression artifacts in the baseline vs igif.

### the blur

Originally the plan was to blur the background into a pretty bokeh. I looked at the results, it looked weird, so I ran an ablation. Blur saves ~10% of bytes and makes both the background *and* the skin worse at equal size. The real wins are the weighted palette, no background dither and the freeze. So blur is off by default (`--blur` is still there if you like the look).

## build & run

Needs: Windows, MSVC (VS 2022), CUDA toolkit, CMake, `ffmpeg` on PATH, `gifsicle`. I'm on an RTX 30-series (`sm_86`).

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Encode:

```bash
.\build\Release\igif.exe --video preview.mov --mask mask.mov --target-mb 1.9 -o preview.gif
```

Evaluation:

```bash
python -m venv .venv
.venv\Scripts\pip install -r eval/requirements.txt
.venv\Scripts\python eval/selftest.py    # sanity checks
.venv\Scripts\python eval/run_eval.py    # all methods, tables + plots → results/
```


<!-- ### making a mask in DaVinci (free version)

Power window around the subject + tracker on the Color page (or planar tracker in Fusion), feather the edges, make it a bit bigger than the subject. Export as **PNG sequence or DNxHR HQ** at the clip's exact resolution and fps. Not H.264, its compression blocks turn into noise in the mask. Make it on the original-speed timeline, igif will speed up video and mask together.

## what's next

- [ ] speed-up flag (because I couldn't make DaVinci speed things up properly, so my old script did `setpts=0.6` lol)
- [ ] real tracked masks instead of the ellipse (it covers ~44% of the frame on `shooy`, way too generous)
- [ ] importance-weighted lossy LZW: `gifsicle --lossy` uses one error threshold for the whole frame, igif will allow 0 error on the subject and a lot on the background
- [ ] actually upload one to the Workshop and see what Steam does to it -->

## notes

 Masked SSIM doesn't see the background, so check the GIFs with your eyes too. That's literally how the blur thing got caught.


## license

[MIT](LICENSE)