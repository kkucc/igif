#include "pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace igif_gpu {

void check(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e) + " at pipeline.cu:" +
                                 std::to_string(line) + " (" + what + ")");
}
#define CK(x) check((x), #x, __LINE__)
#define CK_LAUNCH() check(cudaGetLastError(), "kernel launch", __LINE__)

constexpr int kMaxRadius = 16;
__constant__ float c_gauss[2 * kMaxRadius + 1];
__constant__ int c_pal[255 * 3];
__constant__ float c_bayer[64];
__constant__ int c_tau2[256];
__constant__ int c_lzw2[256];

const int kBayer8[64] = {0,  32, 8,  40, 2,  34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4,  36, 14, 46,
                         6,  38, 60, 28, 52, 20, 62, 30, 54, 22, 3,  35, 11, 43, 1,  33, 9,  41, 51, 19, 59, 27,
                         49, 17, 57, 25, 15, 47, 7,  39, 13, 45, 5,  37, 63, 31, 55, 23, 61, 29, 53, 21};

dim3 grid2d(int W, int H, dim3 b) { return dim3((W + b.x - 1) / b.x, (H + b.y - 1) / b.y); }

__global__ void blur_h(const uchar4* __restrict__ src, float4* __restrict__ tmp, int W, int H, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float4 s = make_float4(0, 0, 0, 0);
    for (int k = -r; k <= r; ++k) {
        const uchar4 p = src[y * W + min(max(x + k, 0), W - 1)];
        const float g = c_gauss[k + r];
        s.x += g * p.x;
        s.y += g * p.y;
        s.z += g * p.z;
    }
    tmp[y * W + x] = s;
}

__global__ void blur_v_simplify(const uchar4* __restrict__ src, const float4* __restrict__ tmp,
                                uchar4* __restrict__ dst, int W, int H, int r, int bg_quant) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float bx = 0, by = 0, bz = 0;
    for (int k = -r; k <= r; ++k) {
        const float4 t = tmp[min(max(y + k, 0), H - 1) * W + x];
        const float g = c_gauss[k + r];
        bx += g * t.x;
        by += g * t.y;
        bz += g * t.z;
    }
    const uchar4 o = src[y * W + x];
    const float bg = 1.0f - o.w / 255.0f;
    const float step = 1.0f + bg * (bg_quant - 1);
    const float c[3] = {o.x + (bx - o.x) * bg, o.y + (by - o.y) * bg, o.z + (bz - o.z) * bg};
    unsigned char q[3];
    for (int a = 0; a < 3; ++a) q[a] = static_cast<unsigned char>(fminf(fmaxf(rintf(rintf(c[a] / step) * step), 0.f), 255.f));
    dst[y * W + x] = make_uchar4(q[0], q[1], q[2], o.w);
}

__global__ void histogram_kernel(const uchar4* __restrict__ px, size_t n, int wmin, int walpha,
                                 unsigned long long* hw, unsigned long long* hr, unsigned long long* hg,
                                 unsigned long long* hb) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uchar4 p = px[i];
        const int bin = ((p.x >> 3) << 10) | ((p.y >> 3) << 5) | (p.z >> 3);
        const unsigned long long w = static_cast<unsigned long long>(wmin + walpha * p.w);
        atomicAdd(&hw[bin], w);
        atomicAdd(&hr[bin], w * p.x);
        atomicAdd(&hg[bin], w * p.y);
        atomicAdd(&hb[bin], w * p.z);
    }
}

__global__ void point_centroids(const unsigned long long* w, const unsigned long long* r, const unsigned long long* g,
                                const unsigned long long* b, int n, int3* c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long ww = w[i];
    c[i] = make_int3(static_cast<int>((r[i] * 256 + ww / 2) / ww), static_cast<int>((g[i] * 256 + ww / 2) / ww),
                     static_cast<int>((b[i] * 256 + ww / 2) / ww));
}

__global__ void kmeans_assign(const int3* __restrict__ pc, const unsigned long long* __restrict__ w,
                              const unsigned long long* __restrict__ r, const unsigned long long* __restrict__ g,
                              const unsigned long long* __restrict__ b, int n, const int3* __restrict__ centres,
                              int K, int* labels, unsigned long long* acc, unsigned int* changed) {
    __shared__ int3 sc[255];
    for (int k = threadIdx.x; k < K; k += blockDim.x) sc[k] = centres[k];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int3 p = pc[i];
    long long best_d = LLONG_MAX;
    int best = 0;
    for (int k = 0; k < K; ++k) {
        const long long dx = p.x - sc[k].x, dy = p.y - sc[k].y, dz = p.z - sc[k].z;
        const long long d = dx * dx + dy * dy + dz * dz;
        if (d < best_d) {
            best_d = d;
            best = k;
        }
    }
    if (labels[i] != best) {
        labels[i] = best;
        atomicAdd(changed, 1u);
    }
    atomicAdd(&acc[best * 4 + 0], w[i]);
    atomicAdd(&acc[best * 4 + 1], r[i]);
    atomicAdd(&acc[best * 4 + 2], g[i]);
    atomicAdd(&acc[best * 4 + 3], b[i]);
}

__global__ void map_kernel(const uchar4* __restrict__ proc, uint8_t* __restrict__ idx, int W, int H, int K,
                           float amp, bool uniform) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const int f = blockIdx.z;
    if (x >= W || y >= H) return;
    const size_t i = (static_cast<size_t>(f) * H + y) * W + x;
    const uchar4 p = proc[i];
    const float off = c_bayer[(y & 7) * 8 + (x & 7)] * amp * (uniform ? 1.0f : p.w / 255.0f);
    const float cr = p.x + off, cg = p.y + off, cb = p.z + off;
    float best_d = 3.4e38f;
    int best = 0;
    for (int k = 0; k < K; ++k) {
        const float dr = cr - c_pal[k * 3], dg = cg - c_pal[k * 3 + 1], db = cb - c_pal[k * 3 + 2];
        const float d = dr * dr + dg * dg + db * db;
        if (d < best_d) {
            best_d = d;
            best = k;
        }
    }
    idx[i] = static_cast<uint8_t>(best);
}

__global__ void motion_kernel(const uchar4* __restrict__ proc, int W, int H, int delta, unsigned int* moved,
                              unsigned int* bg) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const int f = blockIdx.z + 1;
    if (x >= W || y >= H) return;
    const size_t px = static_cast<size_t>(W) * H, i = static_cast<size_t>(y) * W + x;
    const uchar4 a = proc[f * px + i], b = proc[(f - 1) * px + i];
    if (a.w >= 128) return;
    atomicAdd(&bg[f], 1u);
    if (abs(a.x - b.x) > delta || abs(a.y - b.y) > delta || abs(a.z - b.z) > delta) atomicAdd(&moved[f], 1u);
}

__global__ void clamp_kernel(const uchar4* __restrict__ proc, const uint8_t* __restrict__ idx,
                             const uint8_t* __restrict__ canvas, const uint16_t* __restrict__ age,
                             uint8_t* __restrict__ out, uint16_t* __restrict__ tol, int* bbox, int W, int H, bool first,
                             bool refresh, int max_stale) {
    __shared__ int sb[4];
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        sb[0] = W;
        sb[1] = H;
        sb[2] = -1;
        sb[3] = -1;
    }
    __syncthreads();
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < W && y < H) {
        const int i = y * W + x;
        const uint8_t n = idx[i];
        const uchar4 p = proc[i];
        bool emit, stale = false;
        if (first) {
            emit = true;
        } else {
            const uint8_t cur = canvas[i];
            if (n == cur) {
                emit = false;
            } else if (refresh || (max_stale > 0 && age[i] >= max_stale)) {
                emit = stale = true;
            } else {
                const int dr = p.x - c_pal[cur * 3], dg = p.y - c_pal[cur * 3 + 1], db = p.z - c_pal[cur * 3 + 2];
                emit = dr * dr + dg * dg + db * db > c_tau2[p.w];
            }
        }
        tol[i] = stale ? 0 : static_cast<uint16_t>(c_lzw2[p.w] | (first ? gif::kNoKeep : 0));
        if (emit) {
            out[i] = n;
            atomicMin(&sb[0], x);
            atomicMin(&sb[1], y);
            atomicMax(&sb[2], x);
            atomicMax(&sb[3], y);
        } else {
            out[i] = gif::kTransparent;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && sb[2] >= 0) {
        atomicMin(&bbox[0], sb[0]);
        atomicMin(&bbox[1], sb[1]);
        atomicMax(&bbox[2], sb[2]);
        atomicMax(&bbox[3], sb[3]);
    }
}

__global__ void apply_kernel(const uchar4* __restrict__ proc, const uint8_t* __restrict__ idx,
                             const uint8_t* __restrict__ out, uint8_t* __restrict__ canvas, uint16_t* __restrict__ age,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t o = out[i];
    if (o != gif::kTransparent) {
        canvas[i] = o;
        age[i] = 0;
        return;
    }
    const uint8_t cur = canvas[i];
    bool fresh = idx[i] == cur;
    if (!fresh) {
        const uchar4 p = proc[i];
        const int t2 = c_lzw2[p.w];
        const int dr = p.x - c_pal[cur * 3], dg = p.y - c_pal[cur * 3 + 1], db = p.z - c_pal[cur * 3 + 2];
        fresh = t2 > 0 && dr * dr + dg * dg + db * db <= t2;
    }
    if (fresh) age[i] = 0;
    else if (age[i] < 65535) ++age[i];
}

__device__ unsigned long long splitmix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__global__ void alias_sample_kernel(const float* __restrict__ prob, const unsigned int* __restrict__ alias,
                                    unsigned long long n, const uchar4* __restrict__ proc, int S,
                                    unsigned long long seed, uchar4* __restrict__ out) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    const unsigned long long h = splitmix64(seed * 0xD1B54A32D192ED03ull + static_cast<unsigned long long>(s));
    const unsigned long long i = ((h >> 32) * n) >> 32;
    const float u = static_cast<float>(h & 0xFFFFFFull) / 16777216.0f;
    out[s] = proc[u < prob[i] ? i : alias[i]];
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

}
using namespace igif_gpu;

void gpu_upload(GpuClip& g, const Clip& c) {
    g.W = c.width;
    g.H = c.height;
    g.N = c.frames;
    const size_t px = static_cast<size_t>(g.W) * g.H, all = px * g.N;
    g.src = dalloc<uint8_t>(all * 4);
    g.proc = dalloc<uint8_t>(all * 4);
    g.idx = dalloc<uint8_t>(all);
    g.canvas = dalloc<uint8_t>(px);
    g.age = dalloc<uint16_t>(px);
    g.tol = dalloc<uint16_t>(px);
    CK(cudaMemset(g.canvas, 0, px));
    CK(cudaMemset(g.age, 0, px * sizeof(uint16_t)));
    g.out = dalloc<uint8_t>(px);
    g.bbox = dalloc<int>(4);
    CK(cudaMemcpy(g.src, c.rgba.data(), all * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(c_bayer, [] {
        static float b[64];
        for (int i = 0; i < 64; ++i) b[i] = (kBayer8[i] + 0.5f) / 64.0f - 0.5f;
        return b;
    }(), sizeof(float) * 64));
}

void gpu_free(GpuClip& g) {
    for (void* p : {static_cast<void*>(g.src), static_cast<void*>(g.proc), static_cast<void*>(g.idx),
                    static_cast<void*>(g.canvas), static_cast<void*>(g.age), static_cast<void*>(g.tol),
                    static_cast<void*>(g.out),
                    static_cast<void*>(g.bbox)})
        if (p) cudaFree(p);
    g = GpuClip{};
}

void gpu_preprocess(GpuClip& g, const Params& p) {
    const int r = p.blur_sigma > 0 ? std::min(kMaxRadius, static_cast<int>(std::ceil(3.0f * p.blur_sigma))) : 0;
    float gk[2 * kMaxRadius + 1] = {};
    double sum = 0;
    for (int k = -r; k <= r; ++k) sum += r ? std::exp(-0.5 * k * k / (p.blur_sigma * p.blur_sigma)) : 1.0;
    for (int k = -r; k <= r; ++k)
        gk[k + r] = static_cast<float>((r ? std::exp(-0.5 * k * k / (p.blur_sigma * p.blur_sigma)) : 1.0) / sum);
    CK(cudaMemcpyToSymbol(c_gauss, gk, sizeof(gk)));
    const size_t px = static_cast<size_t>(g.W) * g.H;
    float4* tmp = dalloc<float4>(px);
    const dim3 b(32, 8), gr = grid2d(g.W, g.H, b);
    for (int f = 0; f < g.N; ++f) {
        const uchar4* s = reinterpret_cast<const uchar4*>(g.src) + f * px;
        blur_h<<<gr, b>>>(s, tmp, g.W, g.H, r);
        blur_v_simplify<<<gr, b>>>(s, tmp, reinterpret_cast<uchar4*>(g.proc) + f * px, g.W, g.H, r,
                                   std::max(1, p.bg_quant));
    }
    CK_LAUNCH();
    CK(cudaDeviceSynchronize());
    cudaFree(tmp);

    g.motion.assign(g.N, 0.0f);
    if (g.N > 1) {
        unsigned int* d = dalloc<unsigned int>(2 * static_cast<size_t>(g.N));
        CK(cudaMemset(d, 0, 2 * static_cast<size_t>(g.N) * sizeof(unsigned int)));
        motion_kernel<<<dim3(gr.x, gr.y, g.N - 1), b>>>(reinterpret_cast<const uchar4*>(g.proc), g.W, g.H,
                                                        p.motion_delta, d, d + g.N);
        CK_LAUNCH();
        std::vector<unsigned int> h(2 * static_cast<size_t>(g.N));
        CK(cudaMemcpy(h.data(), d, h.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        cudaFree(d);
        for (int f = 1; f < g.N; ++f) g.motion[f] = h[g.N + f] ? static_cast<float>(h[f]) / h[g.N + f] : 0.0f;
    }
}

Histogram gpu_histogram(const GpuClip& g, const Params& p) {
    unsigned long long* d = dalloc<unsigned long long>(4 * static_cast<size_t>(kBins));
    CK(cudaMemset(d, 0, 4 * static_cast<size_t>(kBins) * sizeof(unsigned long long)));
    const size_t n = static_cast<size_t>(g.W) * g.H * g.N;
    histogram_kernel<<<1024, 256>>>(reinterpret_cast<const uchar4*>(g.proc), n, weight_min_q(p), weight_alpha_q(p),
                                    d, d + kBins, d + 2 * kBins, d + 3 * kBins);
    CK_LAUNCH();
    std::vector<uint64_t> all(4 * static_cast<size_t>(kBins));
    CK(cudaMemcpy(all.data(), d, all.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaFree(d);
    Histogram h;
    h.w.assign(all.begin(), all.begin() + kBins);
    h.r.assign(all.begin() + kBins, all.begin() + 2 * kBins);
    h.g.assign(all.begin() + 2 * kBins, all.begin() + 3 * kBins);
    h.b.assign(all.begin() + 3 * kBins, all.end());
    return h;
}

Points gpu_alias_samples(const GpuClip& g, const Clip& c, const Params& p) {
    const size_t n = static_cast<size_t>(g.W) * g.H * g.N;
    std::vector<uint32_t> weights(n);
    const int wmin = weight_min_q(p), walpha = weight_alpha_q(p);
    for (size_t i = 0; i < n; ++i) weights[i] = static_cast<uint32_t>(wmin + walpha * c.rgba[i * 4 + 3]);
    const AliasTable t = build_alias(weights);
    float* dprob = dalloc<float>(n);
    unsigned int* dalias = dalloc<unsigned int>(n);
    uchar4* dout = dalloc<uchar4>(p.samples);
    CK(cudaMemcpy(dprob, t.prob.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dalias, t.alias.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    alias_sample_kernel<<<(p.samples + 255) / 256, 256>>>(dprob, dalias, n, reinterpret_cast<const uchar4*>(g.proc),
                                                          p.samples, p.seed, dout);
    CK_LAUNCH();
    std::vector<uchar4> s(p.samples);
    CK(cudaMemcpy(s.data(), dout, s.size() * sizeof(uchar4), cudaMemcpyDeviceToHost));
    cudaFree(dprob);
    cudaFree(dalias);
    cudaFree(dout);
    Points pts;
    for (const uchar4& q : s) {
        pts.w.push_back(1);
        pts.r.push_back(q.x);
        pts.g.push_back(q.y);
        pts.b.push_back(q.z);
    }
    return pts;
}

std::vector<Fixed3> gpu_kmeans(const Points& pts, std::vector<Fixed3> pal, int iters, int* iters_run) {
    const int n = static_cast<int>(pts.w.size()), K = static_cast<int>(pal.size());
    if (iters_run) *iters_run = 0;
    if (n == 0 || K == 0) return pal;
    unsigned long long* dp = dalloc<unsigned long long>(4 * static_cast<size_t>(n));
    for (int a = 0; a < 4; ++a) {
        const auto& v = a == 0 ? pts.w : a == 1 ? pts.r : a == 2 ? pts.g : pts.b;
        CK(cudaMemcpy(dp + static_cast<size_t>(a) * n, v.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    }
    int3* dc = dalloc<int3>(n);
    int3* dcent = dalloc<int3>(K);
    int* dlab = dalloc<int>(n);
    unsigned long long* dacc = dalloc<unsigned long long>(4 * static_cast<size_t>(K));
    unsigned int* dchg = dalloc<unsigned int>(1);
    CK(cudaMemset(dlab, 0xFF, n * sizeof(int)));
    point_centroids<<<(n + 255) / 256, 256>>>(dp, dp + n, dp + 2 * n, dp + 3 * n, n, dc);
    CK_LAUNCH();
    std::vector<uint64_t> acc(4 * static_cast<size_t>(K));
    for (int it = 0; it < iters; ++it) {
        CK(cudaMemcpy(dcent, pal.data(), K * sizeof(int3), cudaMemcpyHostToDevice));
        CK(cudaMemset(dacc, 0, acc.size() * sizeof(uint64_t)));
        CK(cudaMemset(dchg, 0, sizeof(unsigned int)));
        kmeans_assign<<<(n + 255) / 256, 256>>>(dc, dp, dp + n, dp + 2 * n, dp + 3 * n, n, dcent, K, dlab, dacc, dchg);
        CK_LAUNCH();
        unsigned int changed = 0;
        CK(cudaMemcpy(acc.data(), dacc, acc.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&changed, dchg, sizeof(changed), cudaMemcpyDeviceToHost));
        for (int k = 0; k < K; ++k) {
            const uint64_t w = acc[k * 4];
            if (w == 0) continue;
            for (int a = 0; a < 3; ++a) pal[k][a] = static_cast<int32_t>((acc[k * 4 + 1 + a] * 256 + w / 2) / w);
        }
        if (iters_run) *iters_run = it + 1;
        if (changed == 0) break;
    }
    for (void* q : {static_cast<void*>(dp), static_cast<void*>(dc), static_cast<void*>(dcent),
                    static_cast<void*>(dlab), static_cast<void*>(dacc), static_cast<void*>(dchg)})
        cudaFree(q);
    return pal;
}

void gpu_map(GpuClip& g, const gif::Palette& pal, int K, const Params& p) {
    int ip[255 * 3];
    for (int i = 0; i < 255 * 3; ++i) ip[i] = pal[i];
    CK(cudaMemcpyToSymbol(c_pal, ip, sizeof(ip)));
    g.K = K;
    const dim3 b(32, 8), gr(grid2d(g.W, g.H, b).x, grid2d(g.W, g.H, b).y, g.N);
    map_kernel<<<gr, b>>>(reinterpret_cast<const uchar4*>(g.proc), g.idx, g.W, g.H, K, p.dither_amp,
                          p.dither_uniform);
    CK_LAUNCH();
    CK(cudaDeviceSynchronize());
}

std::vector<uint8_t> gpu_encode(GpuClip& g, double quality, const Params& p, int delay_cs, const gif::Palette& pal,
                                std::vector<uint8_t>* canvas_rgba) {
    int tau2[256], lzw2[256];
    bool lossy = false;
    for (int i = 0; i < 256; ++i) {
        const double I = i / 255.0;
        const double ramp = (1.0 - quality) * (p.tau_roi + (p.tau_bg - p.tau_roi) * std::pow(1.0 - I, p.tau_gamma));
        double tau = ramp, lzw = 0.0;
        if (i >= kRoiLevel) {
            tau = std::min(tau, (1.0 - quality) * kTauRoiMax);
        } else {
            const double bound = p.refresh == Refresh::Pixel
                                     ? kTauRoiMax + (p.refresh_tau - kTauRoiMax) * std::pow(1.0 - I, p.tau_gamma)
                                     : 1e9;
            tau = std::min(tau, bound);
            lzw = std::min(ramp * p.lzw_scale, bound);
        }
        tau2[i] = static_cast<int>(std::floor(tau * tau));
        lzw2[i] = static_cast<int>(std::min(32767.0, std::floor(lzw * lzw)));
        lossy = lossy || lzw2[i] > 0;
    }
    CK(cudaMemcpyToSymbol(c_tau2, tau2, sizeof(tau2)));
    CK(cudaMemcpyToSymbol(c_lzw2, lzw2, sizeof(lzw2)));

    std::vector<uint8_t> bytes;
    gif::write_header(bytes, g.W, g.H, pal);
    const size_t px = static_cast<size_t>(g.W) * g.H;
    std::vector<uint8_t> rect(px), rgba, canvas, cv;
    std::vector<uint16_t> tol;
    if (lossy) {
        rgba.resize(px * 4);
        canvas.resize(px);
        tol.resize(px);
    }
    if (canvas_rgba) canvas_rgba->clear();
    const dim3 b(32, 8), gr = grid2d(g.W, g.H, b);
    for (int f = 0; f < g.N; ++f) {
        const int init[4] = {g.W, g.H, -1, -1};
        CK(cudaMemcpy(g.bbox, init, sizeof(init), cudaMemcpyHostToDevice));
        const bool refresh = p.refresh == Refresh::Frame && p.motion_refresh > 0 && g.motion[f] >= p.motion_refresh;
        const uint8_t* proc_f = g.proc + f * px * 4;
        clamp_kernel<<<gr, b>>>(reinterpret_cast<const uchar4*>(proc_f), g.idx + f * px, g.canvas, g.age, g.out,
                                g.tol, g.bbox, g.W, g.H, f == 0, refresh, p.max_stale);
        CK_LAUNCH();
        int bb[4];
        CK(cudaMemcpy(bb, g.bbox, sizeof(bb), cudaMemcpyDeviceToHost));
        gif::Rect r;
        std::vector<uint8_t> lzw;
        if (bb[2] < 0) {
            r = {0, 0, 1, 1};
            rect[0] = gif::kTransparent;
            lzw = gif::lzw_encode(rect.data(), 1, 8);
        } else {
            r = {bb[0], bb[1], bb[2] - bb[0] + 1, bb[3] - bb[1] + 1};
            const size_t off = static_cast<size_t>(r.y) * g.W + r.x, n = static_cast<size_t>(r.w) * r.h;
            CK(cudaMemcpy2D(rect.data(), r.w, g.out + off, g.W, r.w, r.h, cudaMemcpyDeviceToHost));
            if (lossy) {
                CK(cudaMemcpy2D(rgba.data(), r.w * 4, proc_f + off * 4, g.W * 4, r.w * 4, r.h, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy2D(canvas.data(), r.w, g.canvas + off, g.W, r.w, r.h, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy2D(tol.data(), r.w * sizeof(uint16_t), g.tol + off, g.W * sizeof(uint16_t),
                                r.w * sizeof(uint16_t), r.h, cudaMemcpyDeviceToHost));
                lzw = gif::lzw_encode_lossy(rect.data(), n, {rgba.data(), canvas.data(), tol.data(), &pal});
                CK(cudaMemcpy2D(g.out + off, g.W, rect.data(), r.w, r.w, r.h, cudaMemcpyHostToDevice));
            } else {
                lzw = gif::lzw_encode(rect.data(), n, 8);
            }
        }
        apply_kernel<<<static_cast<unsigned>((px + 255) / 256), 256>>>(
            reinterpret_cast<const uchar4*>(proc_f), g.idx + f * px, g.out, g.canvas, g.age, static_cast<int>(px));
        CK_LAUNCH();
        gif::write_frame_lzw(bytes, lzw, r, delay_cs);
        if (canvas_rgba) {
            cv.resize(px);
            CK(cudaMemcpy(cv.data(), g.canvas, px, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < px; ++i) {
                canvas_rgba->insert(canvas_rgba->end(), pal.begin() + cv[i] * 3, pal.begin() + cv[i] * 3 + 3);
                canvas_rgba->push_back(255);
            }
        }
    }
    gif::write_trailer(bytes);
    return bytes;
}

std::vector<uint8_t> gpu_download_proc(const GpuClip& g) {
    std::vector<uint8_t> v(static_cast<size_t>(g.W) * g.H * g.N * 4);
    CK(cudaMemcpy(v.data(), g.proc, v.size(), cudaMemcpyDeviceToHost));
    return v;
}
