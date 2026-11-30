// Compact GIF89a writer: one global 256-entry palette, index 255 reserved as transparent,
// NETSCAPE2.0 infinite loop, GCE with disposal 1 (do not dispose) on every frame.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gif {

constexpr uint8_t kTransparent = 255;

struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
};

using Palette = std::array<uint8_t, 256 * 3>;

void write_header(std::vector<uint8_t>& out, int width, int height, const Palette& palette);
// `indices` is r.w * r.h bytes, row-major, covering rect r of the logical screen.
void write_frame(std::vector<uint8_t>& out, const uint8_t* indices, Rect r, int delay_cs);
void write_trailer(std::vector<uint8_t>& out);

// Variable-width LZW (GIF flavour, max 12-bit codes, clear emitted when the table fills).
std::vector<uint8_t> lzw_encode(const uint8_t* data, size_t n, int min_code_size = 8);

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes);

}  // namespace gif
