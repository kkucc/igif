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
    std::string range = "auto";
    double cx = 0.5, cy = 0.5, rx = 0.25, ry = 0.25, w = 0.5, h = 0.5, feather = 0.02, value = 1.0;
};

struct LoadOptions {
    std::string video;
    MaskSpec mask;
    int width = 636;
    int fps = 10;
    int start_frame = 0;
    int num_frames = 0;
    double speed = 1.0;
};

struct Clip {
    int width = 0, height = 0, fps = 0, frames = 0;
    VideoInfo src;
    std::vector<uint8_t> rgba;
    int mask_min = 0, mask_max = 0;
};

VideoInfo probe(const std::string& path, const std::string& input_args = "");
Clip load_clip(const LoadOptions& opt, bool verbose = true);
std::vector<std::string> mask_range_warnings(int amin, int amax);
