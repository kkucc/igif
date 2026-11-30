#pragma once
#include <array>
#include <cstdint>
#include <vector>

constexpr int kBins = 32 * 32 * 32;

struct Histogram {
    std::vector<uint64_t> w, r, g, b;
};

struct Points {
    std::vector<uint64_t> w, r, g, b;
};

using Fixed3 = std::array<int32_t, 3>;

Points histogram_points(const Histogram& h);
std::vector<Fixed3> median_cut(const Points& pts, int k);

struct AliasTable {
    std::vector<float> prob;
    std::vector<uint32_t> alias;
};
AliasTable build_alias(const std::vector<uint32_t>& weights);
