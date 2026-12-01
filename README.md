# igif

![CUDA](https://img.shields.io/badge/CUDA-13.5-76B900?logo=nvidia&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![Status](https://img.shields.io/badge/status-WIP-orange)
![License](https://img.shields.io/badge/license-MIT-green)

Steam Workshop wants your preview GIF under 2 MB. Standard encoders spend most of that budget on the background behind your artwork. `igif` is a "importance"-gif, standard idea lets do more things on whats actually important using mask.

![igif output, shooy, 1.9 MB](docs/hero.gif)

Figure 1. igif output for `shooy` at the 1.9 MB target.

| | tree | truck and houses | gun |
|---|---|---|---|
| my Steam GIF (1.89 MB) | <img src="docs/regions_shooy_tree_extra.png" width="240" alt="tree, Steam GIF"> | <img src="docs/regions_shooy_truck_extra.png" width="240" alt="truck, Steam GIF"> | <img src="docs/regions_shooy_gun_extra.png" width="240" alt="gun, Steam GIF"> |
| **igif (1.90 MB)** | <img src="docs/regions_shooy_tree_ours.png" width="240" alt="tree, igif"> | <img src="docs/regions_shooy_truck_ours.png" width="240" alt="truck, igif"> | <img src="docs/regions_shooy_gun_ours.png" width="240" alt="gun, igif"> |

Figure 2. My old Steam GIF vs igif, `shooy`.

![igif output](docs/exp4_F_1MB_pair.gif)

Figure 3. Rate-matched comparison at the 1.00 MB target budget. Top: ROI-palette ffmpeg + gifsicle --lossy baseline. bottom: igif. Both panels show decoded frames directly from the final output GIFs.
## the problem

`ffmpeg` → `gifsicle` treats every pixel equally. In a 3D showcase or gameplay preview, half of the 256-color palette and most of the frame-diff bytes go to walls, camera jitter, and the actual artwork gets banding or lossy streaks once you force it under 2 MB.

But the background is like half the picture, and nobody opens a preview to admire the crates.

| source | baseline (1.00 MB) | **igif (1.00 MB)** |
|---|---|---|
| <img src="docs/crop_source.png" width="258" alt="source"> | <img src="docs/crop_baseline.png" width="258" alt="baseline"> | <img src="docs/crop_igif.png" width="258" alt="igif"> |

Figure 4.  lossy-compression artifacts in the baseline vs igif. `F` at 1.0 MB, frame 9, crop window x=317 y=183, 86×64 px, 3× nearest neighbour.
## the idea

You give igif the video plus a grayscale **importance mask**: white = the subject, gray = kinda matters (hands, props), black = who cares. Static PNG, PNG sequence, DNxHR video or a soft procedural ellipse all work. Then:

 **the palette goes to the subject.** One global palette for the whole clip, from a GPU histogram weighted by the mask (integer atomics, so it's bit-identical every run). Most of the 255 colors (+1 transparent index) describe the subject, the background is leftovers.



The GIF89a/LZW encoder is written from scratch, because the freeze has to know exactly what's on the decoder's screen, and because building gifsicle with MSVC sounded like a bad weekend.


## does it work?

Mostly yes. Test clips are three of my CS2 weapon skin previews (`F`, `float`, `shooy`). All methods get the exact same frames (636×358, 10 fps, sped up 1/0.6 like my real workflow), and every metric is measured on the **decoded GIF**, not some internal buffer:

- **masked SSIM**: quality inside the mask (higher = better)
- **flicker Δ**: extra shimmer the GIF adds on the subject compared to the source (lower = better, big positive = boiling dither)

Compared against:
- **baseline**: a properly tuned `ffmpeg` (palette from the ROI crop, Bayer) + `gifsicle -O3 --lossy`, rate-controlled to the cap
- **prev**: my old script, the one I actually used before this

| clip | cap | baseline | prev (my old script) | **igif** |
|---|---|---|---|---|
| `F` (1.9 s) | 1.0 MB | 0.819 / +0.10 | 0.878 / +0.36 | **0.896 / +0.01** |
| `F` | 1.5 MB | 0.838 / +0.03 | 0.878 / +0.36 | **0.896 / +0.01** |
| `F` | 1.9 MB | 0.838 / +0.03 | 0.878 / +0.36 | **0.896 / +0.01** |
| `float` (5.9 s) | 1.0 MB | doesn't fit (1.30 MB) | 0.623 / +6.36 | doesn't fit (1.27 MB) |
| `float` | 1.5 MB | 0.546 / +7.07 | 0.792 / +2.91 | **0.881 / −0.02** |
| `float` | 1.9 MB | 0.653 / +4.34 | 0.853 / +1.24 | **0.878 / +0.02** |
| `shooy` (2.9 s) | 1.0 MB | doesn't fit (1.36 MB) | 0.660 / +1.40 | doesn't fit (1.43 MB) |
| `shooy` | 1.5 MB | 0.724 / +0.48 | 0.807 / +1.57 | **0.940 / −0.09** |
| `shooy` | 1.9 MB | 0.800 / +0.25 | 0.881 / +1.45 | **0.939 / −0.08** |

*(masked SSIM / flicker Δ, "doesn't fit" = smallest file it can make, full tables and RD curves in [`results/`](results/))*

On `F`, igif at 1 MB beats the tuned baseline at 1.9 MB (0.838) on the skin. On `float`, the old script needs `--lossy` 707 to get under 1.5 MB (2950 for 1 MB), and the skin boils (+2.91), igif stays calm. `shooy` (shooting + camera recoil) fits now at 1.5 and 1.9 MB (see lossy LZW below), but not at 1 MB, there only my old script gets in.

At normal speed (1.0×, the stress test, clips ~1.7× longer) igif still fits `F` at every cap and `float` at 1.9 MB, `shooy` doesn't fit for igif at all (2.14 MB), only my old script gets it under 1.9 MB.

| source | **igif (1.90 MB)** | prev (1.90 MB) | baseline (1.90 MB) |
|---|---|---|---|
| <img src="docs/compare_shooy_source.png" width="198" alt="source"> | <img src="docs/compare_shooy_ours.png" width="198" alt="igif"> | <img src="docs/compare_shooy_prev.png" width="198" alt="prev"> | <img src="docs/compare_shooy_baseline.png" width="198" alt="baseline"> |

Figure 5. Same frame of `shooy` (frame 20) from the three 1.9 MB GIFs: igif (1,898,236 B), prev (1,899,918 B), ffmpeg + gifsicle (1,899,936 B). Crop window x=315 y=164, 66×50 px (the weapon), 3× nearest neighbour. [Full frames](docs/compare_shooy.png).



### the blur

Originally the plan was to blur the background into a pretty bokeh. I looked at the results, it looked weird, so I ran an ablation. Blur saves ~10% of bytes and makes both the background and the art worse at equal size. The real wins are the weighted palette, no background dither and the freeze. So blur is off by default (`--blur` is still there if you like the look).

### lossy LZW

GIF compresses by remembering runs of pixels it has already seen: the longer the run matches, the fewer bytes. Lossy LZW cheats a little. If the next pixel would break the run, but a nearly identical(67 is in but we have 68) color would keep it going, use that(67) color instead.

![shooy ablation under the current defaults, zoomed](docs/exp5_zoom_ablation_shooy.png)

Figure 6. `shooy` frame 14 (2 frames after the biggest background move), crop window x=74 y=171, 72×54 px, 3× nearest-neighbour zoom. One tile per step, sizes on the tiles (steps over 1.9 MB show their smallest file). [Full contact sheet](results/ablation_exp5/shooy_frames.png).

`gifsicle --lossy` cheats the same amount everywhere. igif reads the mask: zero cheating on the art, some on the background. It also remembers what's actually on screen after every swap, so small errors don't pile up.

Tests: on a single frame it saves 24–43%. Over a whole clip it's less, the smallest file igif can make drops 10% (`F`), 19% (`float`), 27% (`shooy`). And part of that isn't the LZW at all. Also a background pixel within the LZW tolerance now counts as up to date instead of being re-sent every 10 frames. On `float`, just switching the 10-frame refresh off gets about the same size (1.24 vs 1.27 MB). The skin doesn't care either way, but the background at the lowest quality its SSIM drops to ~0.82, but under a real cap the saved bytes buy a higher quality setting.

## build & run

Needs: Windows, MSVC (VS 2022), CUDA toolkit, CMake, `ffmpeg` on PATH, `gifsicle`. I'm on an RTX 30-series (`sm_86`).

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Encode:

```bash
.\build\bin\Release\igif.exe --video preview.mov --mask mask.mov --target-mb 1.9 -o preview.gif
```

Evaluation:

```bash
python -m venv .venv
.venv\Scripts\pip install -r eval/requirements.txt
.venv\Scripts\python eval/selftest.py    # sanity checks
.venv\Scripts\python eval/run_eval.py    # all methods, tables + plots → results/
```



## notes

 Masked SSIM doesn't see the background, so check the GIFs with your eyes too. That's literally how the blur thing got caught.


## license

[MIT](LICENSE)