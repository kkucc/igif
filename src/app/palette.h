// Host-side palette construction pieces: weighted median cut (initialisation) and Vose alias table.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

constexpr int kBins = 32 * 32 * 32;  // 5 bits per channel; bin = (r>>3)<<10 | (g>>3)<<5 | (b>>3)

// Integer fixed-point weights: w = w_min + alpha * I, in units of 1/(255*16).
struct Histogram {
    std::vector<uint64_t> w, r, g, b;  // per bin: total weight and weighted channel sums
};

// Weighted points for k-means: centroid = (r, g, b) / w.
struct Points {
    std::vector<uint64_t> w, r, g, b;
};

using Fixed3 = std::array<int32_t, 3>;  // 8.8 fixed-point RGB

Points histogram_points(const Histogram& h);
// Split the box with the largest weighted SSE at the weighted median of its widest axis, until k boxes.
std::vector<Fixed3> median_cut(const Points& pts, int k);

struct AliasTable {
    std::vector<float> prob;
    std::vector<uint32_t> alias;
};
AliasTable build_alias(const std::vector<uint32_t>& weights);
