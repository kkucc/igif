#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../cuda/pipeline.h"
#include "../encoder/gif.h"
#include "loader.h"
#include "palette.h"

namespace {

constexpr int kQualitySteps = 1000;

void usage() {
    std::fprintf(stderr,
                 "usage: igif --video FILE [mask options] (--target-mb MB | --quality Q) -o OUT.gif [options]\n"
                 "mask:   --mask FILE  (image -> static; contains %% -> PNG sequence; else video)\n"
                 "        --mask-type auto|image|video|sequence   --mask-range auto|full|limited\n"
                 "        --mask-ellipse cx,cy,rx,ry[,feather]    --mask-box cx,cy,w,h[,feather]  (normalised)\n"
                 "clip:   --width 636 --fps 10 --start-frame 0 --num-frames N --speed 1.0\n"
                 "        (start/num frames count source frames at original speed; speed drops frames, never blends)\n"
                 "rate:   --target-mb MB (largest size <= MB*10^6 bytes)  |  --quality 0..1\n"
                 "tuning: --blur 0 --bg-quant 1 --dither 12 --w-min 0.05 --alpha 1 --tau-bg 48 --tau-roi 3 (max 3)\n"
                 "        --tau-gamma 2 --max-stale 10 --refresh pixel|frame|off --refresh-tau 24 (min 3)\n"
                 "        --motion-refresh 0.3 --motion-delta 12 (frame mode only)\n"
                 "        --lzw-scale 0.5 (lossy LZW tolerance = scale * clamp tolerance, 0 = lossless, ROI always exact)\n"
                 "        --kmeans-iters 16 --sampler hist|alias --seed 1 --samples 262144\n"
                 "ablation: --dither-mode gated|uniform (uniform = same Bayer amplitude everywhere)\n"
                 "debug:  --dump-raw FILE (loaded RGBA frames)  --dump-proc FILE (simplified RGBA frames)\n"
                 "        --dump-canvas FILE (RGBA frames the decoder shows, for the written GIF)\n");
}

std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t c = s.find(',', pos);
        v.push_back(std::atof(s.substr(pos, c - pos).c_str()));
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    return v;
}

bool has_suffix(std::string s, const std::string& suf) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}

int main(int argc, char** argv) {
    LoadOptions lo;
    Params prm;
    std::string out_path, mask_type = "auto", dump_raw, dump_proc, dump_canvas;
    double target_mb = 0, quality = -1;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--video") lo.video = val();
            else if (a == "--mask") lo.mask.path = val();
            else if (a == "--mask-type") mask_type = val();
            else if (a == "--mask-range") lo.mask.range = val();
            else if (a == "--mask-ellipse" || a == "--mask-box") {
                const auto v = parse_list(val());
                if (v.size() < 4) throw std::runtime_error(a + " needs at least 4 values");
                lo.mask.type = a == "--mask-ellipse" ? MaskSpec::Type::Ellipse : MaskSpec::Type::Box;
                lo.mask.cx = v[0];
                lo.mask.cy = v[1];
                lo.mask.rx = lo.mask.w = v[2];
                lo.mask.ry = lo.mask.h = v[3];
                if (v.size() > 4) lo.mask.feather = v[4];
            } else if (a == "--width") lo.width = std::atoi(val().c_str());
            else if (a == "--fps") lo.fps = std::atoi(val().c_str());
            else if (a == "--start-frame") lo.start_frame = std::atoi(val().c_str());
            else if (a == "--num-frames") lo.num_frames = std::atoi(val().c_str());
            else if (a == "--speed") lo.speed = std::strtod(val().c_str(), nullptr);
            else if (a == "--target-mb") target_mb = std::atof(val().c_str());
            else if (a == "--quality") quality = std::atof(val().c_str());
            else if (a == "-o" || a == "--output") out_path = val();
            else if (a == "--blur") prm.blur_sigma = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--bg-quant") prm.bg_quant = std::atoi(val().c_str());
            else if (a == "--dither") prm.dither_amp = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--w-min") prm.w_min = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--alpha") prm.alpha = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--tau-bg") prm.tau_bg = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--tau-roi") prm.tau_roi = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--tau-gamma") prm.tau_gamma = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--max-stale") prm.max_stale = std::atoi(val().c_str());
            else if (a == "--refresh") {
                const std::string s = val();
                if (s == "pixel") prm.refresh = Refresh::Pixel;
                else if (s == "frame") prm.refresh = Refresh::Frame;
                else if (s == "off") prm.refresh = Refresh::Off;
                else throw std::runtime_error("--refresh must be pixel, frame or off");
            } else if (a == "--refresh-tau") prm.refresh_tau = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--lzw-scale") prm.lzw_scale = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--motion-refresh") prm.motion_refresh = static_cast<float>(std::atof(val().c_str()));
            else if (a == "--motion-delta") prm.motion_delta = std::atoi(val().c_str());
            else if (a == "--dither-mode") {
                const std::string s = val();
                if (s != "gated" && s != "uniform") throw std::runtime_error("--dither-mode must be gated or uniform");
                prm.dither_uniform = s == "uniform";
            } else if (a == "--kmeans-iters") prm.kmeans_iters = std::atoi(val().c_str());
            else if (a == "--sampler") {
                const std::string s = val();
                if (s != "hist" && s != "alias") throw std::runtime_error("--sampler must be hist or alias");
                prm.alias_sampler = s == "alias";
            } else if (a == "--seed") prm.seed = std::strtoull(val().c_str(), nullptr, 10);
            else if (a == "--samples") prm.samples = std::atoi(val().c_str());
            else if (a == "--dump-raw") dump_raw = val();
            else if (a == "--dump-proc") dump_proc = val();
            else if (a == "--dump-canvas") dump_canvas = val();
            else if (a == "-h" || a == "--help") {
                usage();
                return 0;
            } else throw std::runtime_error("unknown argument " + a);
        }
        if (lo.video.empty() || (out_path.empty() && dump_raw.empty()))
            throw std::runtime_error("--video and -o are required");
        if (!lo.mask.path.empty()) {
            using T = MaskSpec::Type;
            if (mask_type == "image") lo.mask.type = T::Image;
            else if (mask_type == "video") lo.mask.type = T::Video;
            else if (mask_type == "sequence") lo.mask.type = T::Sequence;
            else if (mask_type == "auto")
                lo.mask.type = lo.mask.path.find('%') != std::string::npos ? T::Sequence
                               : (has_suffix(lo.mask.path, ".png") || has_suffix(lo.mask.path, ".jpg") ||
                                  has_suffix(lo.mask.path, ".jpeg") || has_suffix(lo.mask.path, ".bmp") ||
                                  has_suffix(lo.mask.path, ".tif") || has_suffix(lo.mask.path, ".tiff"))
                                   ? T::Image
                                   : T::Video;
            else throw std::runtime_error("bad --mask-type " + mask_type);
        }
        if (prm.tau_roi < 0 || prm.tau_roi > kTauRoiMax)
            throw std::runtime_error("--tau-roi must be in [0, 3] (ROI clamp tolerance is capped at 3)");
        if (prm.refresh_tau < kTauRoiMax) throw std::runtime_error("--refresh-tau must be >= 3");
        if (prm.lzw_scale < 0) throw std::runtime_error("--lzw-scale must be >= 0");
        if (lo.mask.range != "auto" && lo.mask.range != "full" && lo.mask.range != "limited")
            throw std::runtime_error("--mask-range must be auto, full or limited");
        if (!out_path.empty() && (target_mb > 0) == (quality >= 0))
            throw std::runtime_error("give exactly one of --target-mb or --quality");
        if (lo.mask.type == MaskSpec::Type::None) std::fprintf(stderr, "  [warn] no mask: I = 1 everywhere\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        usage();
        return 2;
    }

    try {
        auto t0 = std::chrono::steady_clock::now();
        const Clip clip = load_clip(lo);
        std::fprintf(stderr, "  load %.2fs\n", seconds_since(t0));
        if (!dump_raw.empty() && !gif::write_file(dump_raw, clip.rgba)) throw std::runtime_error("cannot write " + dump_raw);
        if (out_path.empty()) return 0;

        t0 = std::chrono::steady_clock::now();
        GpuClip g;
        gpu_upload(g, clip);
        gpu_preprocess(g, prm);
        if (!dump_proc.empty() && !gif::write_file(dump_proc, gpu_download_proc(g)))
            throw std::runtime_error("cannot write " + dump_proc);
        const Histogram h = gpu_histogram(g, prm);
        const Points hp = histogram_points(h);
        std::vector<Fixed3> pal = median_cut(hp, 255);
        int iters = 0;
        const Points kp = prm.alias_sampler ? gpu_alias_samples(g, clip, prm) : hp;
        pal = gpu_kmeans(kp, pal, prm.kmeans_iters, &iters);
        gif::Palette gp{};
        for (size_t k = 0; k < pal.size(); ++k)
            for (int a = 0; a < 3; ++a) gp[k * 3 + a] = static_cast<uint8_t>(std::min(255, std::max(0, (pal[k][a] + 128) >> 8)));
        const int K = static_cast<int>(pal.size());
        gpu_map(g, gp, K, prm);
        if (prm.refresh == Refresh::Frame) {
            int refresh_frames = 0;
            for (float m : g.motion) refresh_frames += prm.motion_refresh > 0 && m >= prm.motion_refresh;
            std::fprintf(stderr, "  refresh: frame, camera-motion refresh frames: %d/%d\n", refresh_frames, g.N);
        } else if (prm.refresh == Refresh::Pixel) {
            std::fprintf(stderr, "  refresh: pixel, background error bound %.1f\n", prm.refresh_tau);
        } else {
            std::fprintf(stderr, "  refresh: off\n");
        }
        std::fprintf(stderr, "  palette: %zu non-empty bins, %d colours, %s k-means %d iters (%zu points); gpu %.2fs\n",
                     hp.w.size(), K, prm.alias_sampler ? "alias-sampled" : "histogram", iters, kp.w.size(),
                     seconds_since(t0));

        const int delay = 100 / clip.fps;
        t0 = std::chrono::steady_clock::now();
        std::string status = "ok";
        double q_used = quality;
        std::vector<uint8_t> best;
        if (quality >= 0) {
            best = gpu_encode(g, quality, prm, delay, gp);
        } else {
            const size_t cap = static_cast<size_t>(target_mb * 1e6 + 0.5);
            std::map<int, std::vector<uint8_t>> cache;
            auto size = [&](int qi) -> size_t {
                auto it = cache.find(qi);
                if (it == cache.end()) {
                    it = cache.emplace(qi, gpu_encode(g, static_cast<double>(qi) / kQualitySteps, prm, delay, gp)).first;
                    std::printf("SEARCH quality=%.3f bytes=%zu\n", static_cast<double>(qi) / kQualitySteps, it->second.size());
                }
                return it->second.size();
            };
            int pick = -1;
            if (size(kQualitySteps) <= cap) {
                pick = kQualitySteps;
            } else if (size(0) <= cap) {
                int lo_q = 0, hi_q = kQualitySteps;
                while (hi_q - lo_q > 1) {
                    const int mid = (lo_q + hi_q) / 2;
                    (size(mid) <= cap ? lo_q : hi_q) = mid;
                }
                for (int q = std::max(1, lo_q - 4); q <= std::min(kQualitySteps - 1, lo_q + 4); ++q) size(q);
                size_t best_size = 0;
                for (const auto& [q, b] : cache)
                    if (b.size() <= cap && b.size() >= best_size) {
                        best_size = b.size();
                        pick = q;
                    }
            }
            if (pick < 0) {
                status = "infeasible";
                q_used = 0;
                best = cache[0];
            } else {
                q_used = static_cast<double>(pick) / kQualitySteps;
                best = cache[pick];
            }
            std::fprintf(stderr, "  rate control: %zu encodes, %.2fs\n", cache.size(), seconds_since(t0));
        }
        if (!dump_canvas.empty()) {
            std::vector<uint8_t> canvas;
            if (gpu_encode(g, q_used, prm, delay, gp, &canvas) != best)
                throw std::runtime_error("re-encode for --dump-canvas differs from the written GIF");
            if (!gif::write_file(dump_canvas, canvas)) throw std::runtime_error("cannot write " + dump_canvas);
        }
        gpu_free(g);
        if (status == "ok" && !gif::write_file(out_path, best)) throw std::runtime_error("cannot write " + out_path);
        std::printf("RESULT status=%s quality=%.3f bytes=%zu frames=%d width=%d height=%d src_width=%d src_height=%d\n",
                    status.c_str(), q_used, best.size(), clip.frames, clip.width, clip.height, clip.src.width,
                    clip.src.height);
        return status == "ok" ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
