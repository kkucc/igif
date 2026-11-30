#include "gif.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace gif {
namespace {

void put_u16(std::vector<uint8_t>& out, int v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

struct BitWriter {
    std::vector<uint8_t>& out;
    uint32_t acc = 0;
    int nbits = 0;
    void put(uint32_t code, int width) {
        acc |= code << nbits;
        nbits += width;
        while (nbits >= 8) {
            out.push_back(static_cast<uint8_t>(acc & 0xFF));
            acc >>= 8;
            nbits -= 8;
        }
    }
    void flush() {
        if (nbits > 0) out.push_back(static_cast<uint8_t>(acc & 0xFF));
        acc = 0;
        nbits = 0;
    }
};

// Open-addressing map (prefix code, byte) -> code. 8192 slots for at most 4096 - 258 live entries.
struct Dict {
    static constexpr int kSlots = 8192;
    int32_t keys[kSlots];
    uint16_t vals[kSlots];
    void clear() { std::memset(keys, 0xFF, sizeof(keys)); }
    static uint32_t slot(int32_t key) { return (static_cast<uint32_t>(key) * 2654435761u) >> 19; }
    int find(int prefix, uint8_t c) const {
        const int32_t key = (prefix << 8) | c;
        for (uint32_t s = slot(key);; s = (s + 1) & (kSlots - 1)) {
            if (keys[s] == key) return vals[s];
            if (keys[s] < 0) return -1;
        }
    }
    void insert(int prefix, uint8_t c, int code) {
        const int32_t key = (prefix << 8) | c;
        uint32_t s = slot(key);
        while (keys[s] >= 0) s = (s + 1) & (kSlots - 1);
        keys[s] = key;
        vals[s] = static_cast<uint16_t>(code);
    }
};

}  // namespace

std::vector<uint8_t> lzw_encode(const uint8_t* data, size_t n, int min_code_size) {
    std::vector<uint8_t> out;
    out.reserve(n / 2 + 16);
    BitWriter bw{out};
    static thread_local Dict dict;
    const int clear = 1 << min_code_size, eoi = clear + 1;
    int width = min_code_size + 1, next = eoi + 1;
    dict.clear();
    bw.put(clear, width);
    if (n == 0) {
        bw.put(eoi, width);
        bw.flush();
        return out;
    }
    int cur = data[0];
    for (size_t i = 1; i < n; ++i) {
        const uint8_t c = data[i];
        const int found = dict.find(cur, c);
        if (found >= 0) {
            cur = found;
            continue;
        }
        bw.put(cur, width);
        dict.insert(cur, c, next++);
        // The decoder builds its table one code behind the encoder, so the width grows when
        // `next` passes 2^width, and a clear is sent as soon as code 4095 has been assigned.
        if (next == 4096) {
            bw.put(clear, width);
            dict.clear();
            width = min_code_size + 1;
            next = eoi + 1;
        } else if (next > (1 << width)) {
            ++width;
        }
        cur = c;
    }
    bw.put(cur, width);
    // After reading the last code the decoder adds one more entry, which may widen the EOI code.
    if (next == (1 << width) && width < 12) ++width;
    bw.put(eoi, width);
    bw.flush();
    return out;
}

void write_header(std::vector<uint8_t>& out, int width, int height, const Palette& palette) {
    const char sig[] = "GIF89a";
    out.insert(out.end(), sig, sig + 6);
    put_u16(out, width);
    put_u16(out, height);
    out.push_back(0xF7);  // global table, 8-bit colour resolution, 256 entries
    out.push_back(0);     // background index
    out.push_back(0);     // aspect
    out.insert(out.end(), palette.begin(), palette.end());
    const uint8_t netscape[] = {0x21, 0xFF, 0x0B, 'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0',
                                0x03, 0x01, 0x00, 0x00, 0x00};
    out.insert(out.end(), netscape, netscape + sizeof(netscape));
}

void write_frame(std::vector<uint8_t>& out, const uint8_t* indices, Rect r, int delay_cs) {
    const uint8_t gce[] = {0x21, 0xF9, 0x04, (1 << 2) | 1, 0, 0, kTransparent, 0x00};
    out.insert(out.end(), gce, gce + sizeof(gce));
    out[out.size() - 4] = static_cast<uint8_t>(delay_cs & 0xFF);
    out[out.size() - 3] = static_cast<uint8_t>((delay_cs >> 8) & 0xFF);

    out.push_back(0x2C);
    put_u16(out, r.x);
    put_u16(out, r.y);
    put_u16(out, r.w);
    put_u16(out, r.h);
    out.push_back(0x00);  // no local table, not interlaced

    out.push_back(8);  // LZW minimum code size
    const std::vector<uint8_t> lzw = lzw_encode(indices, static_cast<size_t>(r.w) * r.h, 8);
    for (size_t i = 0; i < lzw.size(); i += 255) {
        const size_t len = std::min<size_t>(255, lzw.size() - i);
        out.push_back(static_cast<uint8_t>(len));
        out.insert(out.end(), lzw.begin() + i, lzw.begin() + i + len);
    }
    out.push_back(0x00);
}

void write_trailer(std::vector<uint8_t>& out) { out.push_back(0x3B); }

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

}  // namespace gif
