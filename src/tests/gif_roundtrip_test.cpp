// Writes GIFs from known index data plus the expected composited RGB frames, for an external
// decoder (ffmpeg, Pillow) to check: <dir>/<case>.gif, <dir>/<case>.rgb, <dir>/cases.txt.
//   gif_roundtrip_test <out_dir>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../encoder/gif.h"

namespace {

uint64_t g_state = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {  // splitmix64, fixed seed
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}

gif::Palette test_palette() {
    gif::Palette p{};
    for (int i = 0; i < 256; ++i) {  // red channel = index, so every entry is unique
        p[i * 3 + 0] = static_cast<uint8_t>(i);
        p[i * 3 + 1] = static_cast<uint8_t>((i * 7) & 255);
        p[i * 3 + 2] = static_cast<uint8_t>((i * 13) & 255);
    }
    return p;
}

struct Frame {
    gif::Rect r;
    std::vector<uint8_t> idx;
};

struct Case {
    std::string name;
    int w, h;
    std::vector<Frame> frames;
};

// Full frame of random indices drawn from [0, alphabet).
Frame random_full(int w, int h, int alphabet) {
    Frame f{{0, 0, w, h}, std::vector<uint8_t>(static_cast<size_t>(w) * h)};
    for (auto& v : f.idx) v = static_cast<uint8_t>(rnd() % alphabet);
    return f;
}

bool emit(const std::string& dir, const Case& c, FILE* list) {
    const gif::Palette pal = test_palette();
    std::vector<uint8_t> bytes;
    gif::write_header(bytes, c.w, c.h, pal);
    std::vector<uint8_t> canvas(static_cast<size_t>(c.w) * c.h, 0), rgb;
    for (const Frame& f : c.frames) {
        gif::write_frame(bytes, f.idx.data(), f.r, 10);
        for (int y = 0; y < f.r.h; ++y)
            for (int x = 0; x < f.r.w; ++x) {
                const uint8_t v = f.idx[static_cast<size_t>(y) * f.r.w + x];
                if (v != gif::kTransparent) canvas[static_cast<size_t>(f.r.y + y) * c.w + f.r.x + x] = v;
            }
        for (uint8_t v : canvas) rgb.insert(rgb.end(), {pal[v * 3], pal[v * 3 + 1], pal[v * 3 + 2]});
    }
    gif::write_trailer(bytes);
    if (!gif::write_file(dir + "/" + c.name + ".gif", bytes) || !gif::write_file(dir + "/" + c.name + ".rgb", rgb))
        return false;
    std::fprintf(list, "%s %d %d %zu\n", c.name.c_str(), c.w, c.h, c.frames.size());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: gif_roundtrip_test <out_dir>\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::vector<Case> cases;
    cases.push_back({"one_pixel", 1, 1, {Frame{{0, 0, 1, 1}, {7}}}});
    cases.push_back({"constant", 300, 200, {Frame{{0, 0, 300, 200}, std::vector<uint8_t>(300 * 200, 42)}}});
    cases.push_back({"random255", 640, 360, {random_full(640, 360, 255)}});  // many table resets
    for (int a : {2, 3, 5, 17, 64}) cases.push_back({"alphabet" + std::to_string(a), 257, 131, {random_full(257, 131, a)}});
    {
        Frame g{{0, 0, 512, 64}, std::vector<uint8_t>(512 * 64)};
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 512; ++x) g.idx[y * 512 + x] = static_cast<uint8_t>((x / 2 + y) % 255);
        cases.push_back({"gradient", 512, 64, {g}});
    }
    // Lengths around code-width boundaries: n distinct-ish symbols so the table grows by ~1 per code.
    for (int n : {254, 255, 256, 257, 258, 509, 510, 511, 512, 513, 1021, 1022, 1023, 1024, 1025, 2045, 2046,
                  2047, 2048, 2049, 4093, 4094, 4095, 4096, 4097, 8191, 8192, 8193}) {
        Frame f{{0, 0, n, 1}, std::vector<uint8_t>(n)};
        for (int i = 0; i < n; ++i) f.idx[i] = static_cast<uint8_t>((i * 37 + i / 255) % 255);
        cases.push_back({"len" + std::to_string(n), n, 1, {f}});
    }
    {
        // Animation: full frame, then sub-rectangles with transparent holes, then a 1x1 no-op frame.
        Case c{"anim", 200, 120, {random_full(200, 120, 255)}};
        for (int k = 0; k < 4; ++k) {
            Frame f{{10 + 20 * k, 5 + 7 * k, 90, 60}, std::vector<uint8_t>(90 * 60)};
            for (auto& v : f.idx) v = (rnd() % 3 == 0) ? gif::kTransparent : static_cast<uint8_t>(rnd() % 255);
            c.frames.push_back(f);
        }
        c.frames.push_back(Frame{{0, 0, 1, 1}, {gif::kTransparent}});
        cases.push_back(c);
    }

    FILE* list = std::fopen((dir + "/cases.txt").c_str(), "w");
    if (!list) return 1;
    for (const Case& c : cases)
        if (!emit(dir, c, list)) return 1;
    std::fclose(list);
    std::printf("wrote %zu cases to %s\n", cases.size(), dir.c_str());
    return 0;
}
