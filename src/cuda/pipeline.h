// GPU stages: background simplification, weighted histogram, k-means, Bayer mapping, canvas clamp + frame emit.
#pragma once
#include <cstdint>
#include <vector>

#include "../app/loader.h"
#include "../app/palette.h"
#include "../encoder/gif.h"

struct Params {
    float blur_sigma = 0.0f;  // background blur (output px), strength (1 - I); off by default (ablation: hurts at equal size)
    int bg_quant = 1;         // background channel quantisation step at I = 0 (1 = off; ablation: hurts at equal size)
    float dither_amp = 12.0f; // Bayer amplitude (0..255 units, peak-to-peak) at I = 1; 0 at I = 0
    float w_min = 0.05f;      // histogram weight w = w_min + alpha * I
    float alpha = 1.0f;
    float tau_bg = 48.0f;     // clamp tolerance (RGB distance) at I = 0 and quality 0
    float tau_roi = 8.0f;     // clamp tolerance at I = 1 and quality 0
    float tau_gamma = 2.0f;   // tau(I) = tau_roi + (tau_bg - tau_roi) * (1 - I)^gamma  (1 = linear ramp)
    int max_stale = 10;       // force-refresh a kept pixel after this many frames (0 = never)
    float motion_refresh = 0.3f;  // frames where this fraction of the background moved are clamped with tau = 0
    int motion_delta = 12;    // per-channel change counted as "moved" by the motion detector
    bool dither_uniform = false;  // ablation only: Bayer amplitude independent of I
    int kmeans_iters = 16;
    bool alias_sampler = false;
    uint64_t seed = 1;
    int samples = 1 << 18;
};

struct GpuClip {
    int W = 0, H = 0, N = 0;
    uint8_t* src = nullptr;     // N*H*W RGBA, A = I
    uint8_t* proc = nullptr;    // simplified frames, RGBA
    uint8_t* idx = nullptr;     // N*H*W palette indices (dithered mapping)
    uint8_t* canvas = nullptr;  // H*W displayed indices (decoder state)
    uint16_t* age = nullptr;    // H*W frames since the displayed pixel was last refreshed
    std::vector<float> motion;  // per frame: fraction of background pixels that moved since t-1
    uint8_t* out = nullptr;     // H*W indices to emit; 255 = transparent (unchanged)
    int* bbox = nullptr;        // minx, miny, maxx, maxy of emitted pixels
    int K = 0;                  // palette entries in use (<= 255)
};

void gpu_upload(GpuClip& g, const Clip& c);
void gpu_free(GpuClip& g);
void gpu_preprocess(GpuClip& g, const Params& p);
Histogram gpu_histogram(const GpuClip& g, const Params& p);
Points gpu_alias_samples(const GpuClip& g, const Clip& c, const Params& p);
// Weighted Lloyd iterations on the GPU, integer accumulation; returns the refined 8.8 palette.
std::vector<Fixed3> gpu_kmeans(const Points& pts, std::vector<Fixed3> pal, int iters, int* iters_run);
void gpu_map(GpuClip& g, const gif::Palette& pal, int K, const Params& p);
// Encodes all frames with the temporal clamp at the given quality (0..1); returns the GIF bytes.
std::vector<uint8_t> gpu_encode(GpuClip& g, double quality, const Params& p, int delay_cs, const gif::Palette& pal);
// Download the simplified frames (RGBA) for debugging/tests.
std::vector<uint8_t> gpu_download_proc(const GpuClip& g);

// Fixed-point weight constants derived from Params (shared by histogram and alias sampler).
inline int weight_min_q(const Params& p) { return static_cast<int>(p.w_min * 255.0f * 16.0f + 0.5f); }
inline int weight_alpha_q(const Params& p) { return static_cast<int>(p.alpha * 16.0f + 0.5f); }
