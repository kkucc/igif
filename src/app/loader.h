// ffprobe + single ffmpeg pipe (video + mask merged with alphamerge, raw RGBA on stdout).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct VideoInfo {
    int width = 0, height = 0;
    int fps_num = 0, fps_den = 1;
    int frames = 0;
    std::string pix_fmt, color_range;
};

struct MaskSpec {
    enum class Type { None, Image, Video, Sequence, Ellipse, Box } type = Type::None;
    std::string path;
    std::string range = "auto";  // auto | full | limited
    // Procedural masks, normalised frame coordinates; feather is a fraction of frame height.
    double cx = 0.5, cy = 0.5, rx = 0.25, ry = 0.25, w = 0.5, h = 0.5, feather = 0.02, value = 1.0;
};

struct LoadOptions {
    std::string video;
    MaskSpec mask;
    int width = 636;  // capped at the source width
    int fps = 10;     // must divide 100
    int start_frame = 0;
    int num_frames = 0;  // 0 = to the end
};

struct Clip {
    int width = 0, height = 0, fps = 0, frames = 0;
    VideoInfo src;
    std::vector<uint8_t> rgba;  // frames * height * width * 4; alpha = importance I
    int mask_min = 0, mask_max = 0;
};

VideoInfo probe(const std::string& path, const std::string& input_args = "");
// Throws std::runtime_error on any mismatch (sizes, fps, frame counts, short reads, ffmpeg failure).
Clip load_clip(const LoadOptions& opt, bool verbose = true);
std::vector<std::string> mask_range_warnings(int amin, int amax);
