#pragma once
#include <cstdint>
#include <vector>

#include "../app/loader.h"
#include "../app/palette.h"
#include "../encoder/gif.h"

enum class Refresh { Pixel, Frame, Off };

struct Params {
    float blur_sigma = 0.0f;
    int bg_quant = 1;
    float dither_amp = 12.0f;
    float w_min = 0.05f;
    float alpha = 1.0f;
    float tau_bg = 48.0f;
    float tau_roi = 3.0f;
    float tau_gamma = 2.0f;
    int max_stale = 10;
    Refresh refresh = Refresh::Pixel;
    float refresh_tau = 24.0f;
    float lzw_scale = 0.5f;
    float motion_refresh = 0.3f;
    int motion_delta = 12;
    bool dither_uniform = false;
    int kmeans_iters = 16;
    bool alias_sampler = false;
    uint64_t seed = 1;
    int samples = 1 << 18;
};

constexpr float kTauRoiMax = 3.0f;
constexpr int kRoiLevel = 230;

struct GpuClip {
    int W = 0, H = 0, N = 0;
    uint8_t* src = nullptr;
    uint8_t* proc = nullptr;
    uint8_t* idx = nullptr;
    uint8_t* canvas = nullptr;
    uint16_t* age = nullptr;
    uint16_t* tol = nullptr;
    std::vector<float> motion;
    uint8_t* out = nullptr;
    int* bbox = nullptr;
    int K = 0;
};

void gpu_upload(GpuClip& g, const Clip& c);
void gpu_free(GpuClip& g);
void gpu_preprocess(GpuClip& g, const Params& p);
Histogram gpu_histogram(const GpuClip& g, const Params& p);
Points gpu_alias_samples(const GpuClip& g, const Clip& c, const Params& p);
std::vector<Fixed3> gpu_kmeans(const Points& pts, std::vector<Fixed3> pal, int iters, int* iters_run);
void gpu_map(GpuClip& g, const gif::Palette& pal, int K, const Params& p);
std::vector<uint8_t> gpu_encode(GpuClip& g, double quality, const Params& p, int delay_cs, const gif::Palette& pal,
                                std::vector<uint8_t>* canvas_rgba = nullptr);
std::vector<uint8_t> gpu_download_proc(const GpuClip& g);

inline int weight_min_q(const Params& p) { return static_cast<int>(p.w_min * 255.0f * 16.0f + 0.5f); }
inline int weight_alpha_q(const Params& p) { return static_cast<int>(p.alpha * 16.0f + 0.5f); }
