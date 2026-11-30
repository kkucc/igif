#include "loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

namespace {

std::string quote(const std::string& s) { return "\"" + s + "\""; }

FILE* open_pipe(const std::string& cmd, const char* mode) {
#ifdef _WIN32
    return popen(("\"" + cmd + "\"").c_str(), mode);
#else
    return popen(cmd.c_str(), mode);
#endif
}

std::string ffmpeg_bin() {
    const char* e = std::getenv("FFMPEG");
    return e ? e : "ffmpeg";
}
std::string ffprobe_bin() {
    const char* e = std::getenv("FFPROBE");
    return e ? e : "ffprobe";
}

std::string fps_str(const VideoInfo& v) {
    const int g = std::gcd(v.fps_num, v.fps_den), n = v.fps_num / g, d = v.fps_den / g;
    return d == 1 ? std::to_string(n) : std::to_string(n) + "/" + std::to_string(d);
}

void procedural_mask(const MaskSpec& m, int W, int H, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(W) * H);
    const double feather_px = std::max(m.feather * H, 1e-6);
    for (int py = 0; py < H; ++py)
        for (int px = 0; px < W; ++px) {
            const double x = (px + 0.5) / W, y = (py + 0.5) / H;
            double sd;
            if (m.type == MaskSpec::Type::Ellipse) {
                const double r = std::hypot((x - m.cx) / m.rx, (y - m.cy) / m.ry);
                sd = (r - 1.0) * std::min(m.rx * W, m.ry * H);
            } else {
                const double dx = std::abs(x - m.cx) * W - m.w * W / 2, dy = std::abs(y - m.cy) * H - m.h * H / 2;
                sd = std::hypot(std::max(dx, 0.0), std::max(dy, 0.0)) + std::min(std::max(dx, dy), 0.0);
            }
            const double v = std::clamp(0.5 - sd / feather_px, 0.0, 1.0) * m.value;
            out[static_cast<size_t>(py) * W + px] = static_cast<uint8_t>(std::floor(v * 255 + 0.5));
        }
}

}

VideoInfo probe(const std::string& path, const std::string& input_args) {
    const std::string cmd = ffprobe_bin() + " -v error " + input_args +
                            " -select_streams v:0 -count_frames -show_entries "
                            "stream=width,height,r_frame_rate,nb_read_frames,pix_fmt,color_range "
                            "-of default=noprint_wrappers=1 " + quote(path);
    FILE* p = open_pipe(cmd, "r");
    if (!p) throw std::runtime_error("cannot run ffprobe");
    VideoInfo v;
    char line[512];
    while (std::fgets(line, sizeof(line), p)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        const size_t eq = s.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = s.substr(0, eq), val = s.substr(eq + 1);
        if (k == "width") v.width = std::atoi(val.c_str());
        else if (k == "height") v.height = std::atoi(val.c_str());
        else if (k == "nb_read_frames") v.frames = std::atoi(val.c_str());
        else if (k == "pix_fmt") v.pix_fmt = val;
        else if (k == "color_range") v.color_range = val;
        else if (k == "r_frame_rate") {
            const size_t sl = val.find('/');
            v.fps_num = std::atoi(val.substr(0, sl).c_str());
            v.fps_den = sl == std::string::npos ? 1 : std::atoi(val.substr(sl + 1).c_str());
        }
    }
    if (pclose(p) != 0 || v.width <= 0 || v.height <= 0 || v.fps_num <= 0 || v.fps_den <= 0)
        throw std::runtime_error("ffprobe failed for " + path);
    return v;
}

std::vector<std::string> mask_range_warnings(int amin, int amax) {
    std::vector<std::string> out;
    if (amin >= 12 && amin <= 20 && amax >= 230 && amax <= 240)
        out.push_back("mask spans " + std::to_string(amin) + ".." + std::to_string(amax) +
                      ": looks like limited range tagged as full; use --mask-range limited");
    if (amax < 230) out.push_back("mask never reaches ~1 (max " + std::to_string(amax) + "/255)");
    if (amin > 25) out.push_back("mask never reaches ~0 (min " + std::to_string(amin) + "/255)");
    return out;
}

Clip load_clip(const LoadOptions& opt, bool verbose) {
    if (opt.fps <= 0 || 100 % opt.fps != 0) throw std::runtime_error("--fps must divide 100 (GIF delays are centiseconds)");
    if (!(opt.speed > 0)) throw std::runtime_error("--speed must be > 0");
    Clip clip;
    clip.src = probe(opt.video);
    const VideoInfo& src = clip.src;
    const int W = std::min(opt.width, src.width);
    const int H = static_cast<int>(std::floor(static_cast<double>(W) * src.height / src.width / 2 + 0.5)) * 2;
    clip.width = W;
    clip.height = H;
    clip.fps = opt.fps;

    const std::string Ws = std::to_string(W), Hs = std::to_string(H);
    std::string timing = "setpts=PTS-STARTPTS,trim=start_frame=" + std::to_string(opt.start_frame);
    if (opt.num_frames > 0) timing += ":end_frame=" + std::to_string(opt.start_frame + opt.num_frames);
    timing += ",setpts=PTS-STARTPTS";
    if (opt.speed != 1.0) {
        char sp[128];
        std::snprintf(sp, sizeof(sp), ",settb=AVTB,setpts=N/(%s*%.17g*TB)", fps_str(src).c_str(), opt.speed);
        timing += sp;
    }
    timing += ",fps=" + std::to_string(opt.fps);
    const std::string vchain = timing + ",scale=" + Ws + ":" + Hs + ":flags=lanczos+accurate_rnd+full_chroma_int,format=rgba";
    const std::string mscale = "scale=" + Ws + ":" + Hs + ":flags=bilinear:in_range=" + opt.mask.range +
                               ":out_range=full,format=gray";

    using T = MaskSpec::Type;
    const T mt = opt.mask.type;
    std::string mask_in, graph;
    if (mt == T::Image) {
        const VideoInfo m = probe(opt.mask.path);
        if (m.width != src.width || m.height != src.height)
            throw std::runtime_error("mask " + std::to_string(m.width) + "x" + std::to_string(m.height) + " != video " +
                                     std::to_string(src.width) + "x" + std::to_string(src.height));
        mask_in = " -loop 1 -framerate " + fps_str(src) + " -i " + quote(opt.mask.path);
        graph = "[0:v]" + vchain + "[v];[1:v]" + mscale + "[m];[v][m]alphamerge=shortest=1[o]";
    } else if (mt == T::Video || mt == T::Sequence) {
        const std::string seq = mt == T::Sequence ? "-framerate " + fps_str(src) : "";
        const VideoInfo m = probe(opt.mask.path, seq);
        std::string problems;
        if (m.width != src.width || m.height != src.height) problems += " size differs;";
        if (mt == T::Video && (m.fps_num * src.fps_den != src.fps_num * m.fps_den)) problems += " fps differs;";
        if (m.frames != src.frames)
            problems += " frames " + std::to_string(m.frames) + " != " + std::to_string(src.frames) + ";";
        if (!problems.empty()) throw std::runtime_error("mask does not match video:" + problems);
        if (verbose)
            std::fprintf(stderr, "  mask: %s pix_fmt=%s range_tag=%s range_mode=%s\n", opt.mask.path.c_str(),
                         m.pix_fmt.c_str(), m.color_range.c_str(), opt.mask.range.c_str());
        mask_in = " " + seq + " -i " + quote(opt.mask.path);
        graph = "[0:v]" + vchain + "[v];[1:v]" + timing + "," + mscale + "[m];[v][m]alphamerge=shortest=1[o]";
    } else {
        graph = "[0:v]" + vchain + "[o]";
    }

    const std::string cmd = ffmpeg_bin() + " -v error -nostdin -i " + quote(opt.video) + mask_in +
                            " -filter_complex " + quote(graph) +
                            " -map [o] -an -sn -fps_mode passthrough -f rawvideo -pix_fmt rgba -";
    FILE* p = open_pipe(cmd, "rb");
    if (!p) throw std::runtime_error("cannot run ffmpeg");
    const size_t frame_bytes = static_cast<size_t>(W) * H * 4;
    std::vector<uint8_t> buf(frame_bytes);
    for (;;) {
        size_t got = 0;
        while (got < frame_bytes) {
            const size_t n = std::fread(buf.data() + got, 1, frame_bytes - got, p);
            if (n == 0) break;
            got += n;
        }
        if (got == 0) break;
        if (got != frame_bytes) {
            pclose(p);
            throw std::runtime_error("partial frame from ffmpeg (" + std::to_string(got) + " bytes)");
        }
        clip.rgba.insert(clip.rgba.end(), buf.begin(), buf.end());
        ++clip.frames;
    }
    if (pclose(p) != 0) throw std::runtime_error("ffmpeg failed: " + cmd);
    if (clip.frames == 0) throw std::runtime_error("no frames decoded");

    const int n_src = opt.num_frames > 0 ? opt.num_frames : src.frames - opt.start_frame;
    const double expected = static_cast<double>(n_src) * opt.fps * src.fps_den / src.fps_num / opt.speed;
    if (std::abs(clip.frames - expected) > 1.0)
        throw std::runtime_error("decoded " + std::to_string(clip.frames) + " frames, expected ~" +
                                 std::to_string(expected) + " (mask shorter than video?)");

    const size_t px = static_cast<size_t>(W) * H;
    if (mt == T::Ellipse || mt == T::Box || mt == T::None) {
        std::vector<uint8_t> m;
        if (mt == T::None) m.assign(px, 255);
        else procedural_mask(opt.mask, W, H, m);
        for (int f = 0; f < clip.frames; ++f)
            for (size_t i = 0; i < px; ++i) clip.rgba[(f * px + i) * 4 + 3] = m[i];
    }
    int amin = 255, amax = 0;
    for (size_t i = 3; i < clip.rgba.size(); i += 4) {
        amin = std::min<int>(amin, clip.rgba[i]);
        amax = std::max<int>(amax, clip.rgba[i]);
    }
    clip.mask_min = amin;
    clip.mask_max = amax;
    if (verbose) {
        std::fprintf(stderr,
                     "  loaded %dx%d @ %d fps, speed %.4gx, %d frames (src %dx%d @ %s, %d frames); mask min=%.3f max=%.3f\n",
                     W, H, opt.fps, opt.speed, clip.frames, src.width, src.height, fps_str(src).c_str(), src.frames,
                     amin / 255.0, amax / 255.0);
        if (mt != T::None)
            for (const auto& w : mask_range_warnings(amin, amax)) std::fprintf(stderr, "  [warn] %s\n", w.c_str());
    }
    return clip;
}
