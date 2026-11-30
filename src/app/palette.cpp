#include "palette.h"

#include <algorithm>
#include <cmath>
#include <numeric>

Points histogram_points(const Histogram& h) {
    Points p;
    for (int i = 0; i < kBins; ++i) {
        if (h.w[i] == 0) continue;
        p.w.push_back(h.w[i]);
        p.r.push_back(h.r[i]);
        p.g.push_back(h.g[i]);
        p.b.push_back(h.b[i]);
    }
    return p;
}

namespace {

struct Box {
    int begin, end;  // range in the permutation
    double sse;      // weighted sum of squared distances to the box centroid
    int axis;        // channel with the largest weighted SSE
};

}  // namespace

std::vector<Fixed3> median_cut(const Points& pts, int k) {
    const int n = static_cast<int>(pts.w.size());
    std::vector<std::array<double, 3>> c(n);
    for (int i = 0; i < n; ++i) {
        const double w = static_cast<double>(pts.w[i]);
        c[i] = {pts.r[i] / w, pts.g[i] / w, pts.b[i] / w};
    }
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    auto make_box = [&](int b, int e) {
        double wsum = 0, mean[3] = {0, 0, 0};
        for (int i = b; i < e; ++i) {
            const int j = perm[i];
            const double w = static_cast<double>(pts.w[j]);
            wsum += w;
            for (int a = 0; a < 3; ++a) mean[a] += w * c[j][a];
        }
        double sse[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a) mean[a] /= wsum;
        for (int i = b; i < e; ++i) {
            const int j = perm[i];
            for (int a = 0; a < 3; ++a) {
                const double d = c[j][a] - mean[a];
                sse[a] += static_cast<double>(pts.w[j]) * d * d;
            }
        }
        const int axis = static_cast<int>(std::max_element(sse, sse + 3) - sse);
        return Box{b, e, sse[0] + sse[1] + sse[2], axis};
    };

    std::vector<Box> boxes;
    if (n > 0) boxes.push_back(make_box(0, n));
    while (static_cast<int>(boxes.size()) < k) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(boxes.size()); ++i)
            if (boxes[i].end - boxes[i].begin >= 2 && boxes[i].sse > 0 && (best < 0 || boxes[i].sse > boxes[best].sse))
                best = i;
        if (best < 0) break;
        const Box bx = boxes[best];
        const int a = bx.axis;
        std::sort(perm.begin() + bx.begin, perm.begin() + bx.end,
                  [&](int x, int y) { return c[x][a] != c[y][a] ? c[x][a] < c[y][a] : x < y; });
        uint64_t total = 0;
        for (int i = bx.begin; i < bx.end; ++i) total += pts.w[perm[i]];
        uint64_t cum = 0;
        int split = bx.begin + 1;  // first index of the right half
        for (int i = bx.begin; i < bx.end - 1; ++i) {
            cum += pts.w[perm[i]];
            split = i + 1;
            if (2 * cum >= total) break;
        }
        boxes[best] = make_box(bx.begin, split);
        boxes.push_back(make_box(split, bx.end));
    }

    std::vector<Fixed3> out;
    for (const Box& bx : boxes) {
        uint64_t w = 0, s[3] = {0, 0, 0};
        for (int i = bx.begin; i < bx.end; ++i) {
            const int j = perm[i];
            w += pts.w[j];
            s[0] += pts.r[j];
            s[1] += pts.g[j];
            s[2] += pts.b[j];
        }
        Fixed3 f;
        for (int a = 0; a < 3; ++a) f[a] = static_cast<int32_t>((s[a] * 256 + w / 2) / w);
        out.push_back(f);
    }
    return out;
}

AliasTable build_alias(const std::vector<uint32_t>& weights) {
    const size_t n = weights.size();
    AliasTable t;
    t.prob.assign(n, 1.0f);
    t.alias.resize(n);
    std::iota(t.alias.begin(), t.alias.end(), 0u);
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    if (n == 0 || total <= 0) return t;
    std::vector<double> scaled(n);
    std::vector<uint32_t> small, large;
    for (size_t i = 0; i < n; ++i) {
        scaled[i] = weights[i] * static_cast<double>(n) / total;
        (scaled[i] < 1.0 ? small : large).push_back(static_cast<uint32_t>(i));
    }
    while (!small.empty() && !large.empty()) {
        const uint32_t s = small.back(), l = large.back();
        small.pop_back();
        large.pop_back();
        t.prob[s] = static_cast<float>(scaled[s]);
        t.alias[s] = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        (scaled[l] < 1.0 ? small : large).push_back(l);
    }
    // Leftovers (rounding) keep prob = 1 and alias = self.
    return t;
}
