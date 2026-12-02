#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  FibonacciPyramid<Levels, ...>:
//    Unified Templatized Fibonacci Prime Pyramid!
//    Supports BOTH:
//      - 2D Isotropic Golden-Angle Visual Pyramid:  1597 -> 987 -> 610 -> 377 -> 233 (5 levels)
//      - 1D Monotonic Helical Auditory Pyramid:      233 -> 144 ->  89 ->  55 ->  34 -> 21 -> 13 (7 levels)
//    Topologies:
//      - T0_OpenLoop   : Pure feedforward
//      - T1_Linear1Hop : Immediate parent feedback
//      - T2_MultiLevel : Multi-level ancestral feedback (Theta/Alpha 6-10 Hz resonator)
//      - T3_MetaEffer  : Efference of an Efference (Gamma 40 Hz band-pass + click immunity!)
//    100% pure-integer runtime, uniform B4 AVX2 neurons (`AVX2 == Scalar` bit-exact!).
// ============================================================================
enum class PyrTopo : uint8_t {
    T0_OpenLoop   = 0,
    T1_Linear1Hop = 1,
    T2_MultiLevel = 2,
    T3_MetaEffer  = 3
};

enum class PyrGeomMode : uint8_t {
    Disk2D_Golden = 0, // 2D phyllotactic golden-angle disk (Vision / Retina)
    Helix1D_Mono  = 1  // 1D monotonic helical tonotopy (Audition / Cochlea)
};

template <int... Ns>
class FibonacciPyramid {
public:
    static constexpr int kLevels = static_cast<int>(sizeof...(Ns));
    static constexpr std::array<int, kLevels> kFibN = { Ns... };

    PyrTopo     topo        = PyrTopo::T2_MultiLevel;
    PyrGeomMode geom_mode   = PyrGeomMode::Disk2D_Golden;
    bool        lateral_inh = true;

    // Build-time coordinates (2D disk normalized [-1..+1])
    std::vector<float> pos_x[kLevels];
    std::vector<float> pos_y[kLevels];
    std::vector<float> pos_r[kLevels];

    // Precomputed pure-integer topology tables (ZERO float at runtime!)
    std::vector<int16_t> child0[kLevels];
    std::vector<int16_t> child1[kLevels];
    std::vector<int16_t> anc_parent[kLevels][kLevels];
    std::vector<int16_t> lat_nbr0[kLevels];
    std::vector<int16_t> lat_nbr1[kLevels];

    NeuronParams     params[kLevels];
    NeuronParams     eff_params[kLevels - 1];
    RetinotopicLayer lvl[kLevels];
    RetinotopicLayer eff[kLevels - 1];

    uint64_t tick_count = 0;

    explicit FibonacciPyramid(PyrTopo t = PyrTopo::T2_MultiLevel,
                              PyrGeomMode gm = PyrGeomMode::Disk2D_Golden)
        : topo(t), geom_mode(gm) {
        build_geometry();
        for (int l = 0; l < kLevels; ++l) {
            NeuronParams p{};
            p.base_theta     = 108;
            p.w_prox         = 85;
            p.w_dist         = 75;
            p.delta_ca       = 44;
            p.leak_v_shift   = 3;
            p.leak_ca_shift  = 5;
            p.weber_shift    = 3;
            p.ca_theta_shift = 3;
            params[l] = p;
            lvl[l] = RetinotopicLayer(kFibN[l], 1, p.base_theta);
            in_a_[l].resize(static_cast<size_t>(kFibN[l]), 0);
            in_b_[l].resize(static_cast<size_t>(kFibN[l]), 0);
            in_d_[l].resize(static_cast<size_t>(kFibN[l]), 0);
            prev_sp_[l].assign(static_cast<size_t>(kFibN[l]), 0);
        }
        for (int k = 0; k < kLevels - 1; ++k) {
            eff_params[k] = params[k + 1];
            eff_params[k].base_theta = 80;
            eff[k] = RetinotopicLayer(kFibN[k + 1], 1, eff_params[k].base_theta);
            eff_a_[k].resize(static_cast<size_t>(kFibN[k + 1]), 0);
            eff_d_[k].resize(static_cast<size_t>(kFibN[k + 1]), 0);
            prev_eff_sp_[k].assign(static_cast<size_t>(kFibN[k + 1]), 0);
        }
    }

    size_t total_neurons() const noexcept {
        size_t tot = 0;
        for (int l = 0; l < kLevels; ++l) tot += lvl[l].count;
        if (topo == PyrTopo::T3_MetaEffer) {
            for (int k = 0; k < kLevels - 1; ++k) tot += eff[k].count;
        }
        return tot;
    }

    void reset() noexcept {
        for (int l = 0; l < kLevels; ++l) {
            lvl[l].reset(params[l].base_theta);
            std::fill(prev_sp_[l].begin(), prev_sp_[l].end(), 0);
        }
        for (int k = 0; k < kLevels - 1; ++k) {
            eff[k].reset(eff_params[k].base_theta);
            std::fill(prev_eff_sp_[k].begin(), prev_eff_sp_[k].end(), 0);
        }
        tick_count = 0;
    }

    // Step 1 ms: accepts either analog integer drive `ext_l0` (added to v_pos/v_neg)
    // and/or spike array `ext_sp_l0` (fed into proximal port A) + optional top-down apex distal spikes!
    void step(const int16_t* ext_l0,
              const int8_t*  ext_sp_l0 = nullptr,
              const int8_t*  apex_dist = nullptr,
              bool           use_avx2  = true) noexcept {
        for (int l = 0; l < kLevels; ++l) {
            std::memcpy(prev_sp_[l].data(), lvl[l].spike.data(), static_cast<size_t>(kFibN[l]));
        }
        if (topo == PyrTopo::T3_MetaEffer) {
            for (int k = 0; k < kLevels - 1; ++k) {
                std::memcpy(prev_eff_sp_[k].data(), eff[k].spike.data(), static_cast<size_t>(kFibN[k + 1]));
            }
            for (int k = 0; k < kLevels - 1; ++k) {
                const int nk = kFibN[k + 1];
                int8_t* ea = eff_a_[k].data();
                int8_t* ed = eff_d_[k].data();
                for (int i = 0; i < nk; ++i) {
                    ea[i] = prev_sp_[k + 1][i];
                    if (k + 1 < kLevels - 1) {
                        ed[i] = prev_eff_sp_[k + 1][anc_parent[k + 1][k + 2][i]];
                    } else {
                        ed[i] = apex_dist ? apex_dist[i] : int8_t(0);
                    }
                }
                if (use_avx2) eff[k].step_avx2(eff_params[k], ea, nullptr, ed);
                else          eff[k].step_scalar(eff_params[k], ea, nullptr, ed);
            }
        }

        for (int l = 0; l < kLevels; ++l) {
            const int nl = kFibN[l];
            int8_t*  pa = in_a_[l].data();
            int8_t*  pb = in_b_[l].data();
            int8_t*  pd = in_d_[l].data();
            int16_t* vp = lvl[l].v_pos.data();
            int16_t* vn = lvl[l].v_neg.data();

            if (l == 0) {
                if (ext_sp_l0) {
                    std::memcpy(pa, ext_sp_l0, static_cast<size_t>(nl));
                } else {
                    std::memset(pa, 0, static_cast<size_t>(nl));
                }
                if (ext_l0) {
                    for (int i = 0; i < nl; ++i) {
                        if (ext_l0[i] > 0)      vp[i] = RetinotopicLayer::sat_add_i16(vp[i], ext_l0[i]);
                        else if (ext_l0[i] < 0) vn[i] = RetinotopicLayer::sat_add_i16(vn[i], static_cast<int16_t>(-ext_l0[i]));
                    }
                }
            } else {
                const int8_t* ch = prev_sp_[l - 1].data();
                const int16_t wp = params[l].w_prox;
                for (int i = 0; i < nl; ++i) {
                    const int8_t c0 = ch[child0[l][i]];
                    const int8_t c1 = ch[child1[l][i]];
                    pa[i] = c0;
                    if (c1 > 0)      vp[i] = RetinotopicLayer::sat_add_i16(vp[i], wp);
                    else if (c1 < 0) vn[i] = RetinotopicLayer::sat_add_i16(vn[i], wp);
                }
            }

            if (lateral_inh) {
                const int8_t* self = prev_sp_[l].data();
                for (int i = 0; i < nl; ++i) {
                    int s = static_cast<int>(self[lat_nbr0[l][i]]) + static_cast<int>(self[lat_nbr1[l][i]]);
                    pb[i] = (s > 0) ? int8_t(1) : ((s < 0) ? int8_t(-1) : int8_t(0));
                }
            } else {
                std::memset(pb, 0, in_b_[l].size());
            }

            // Distal efference feedback according to topology
            if (l == kLevels - 1) {
                if (apex_dist) std::memcpy(pd, apex_dist, static_cast<size_t>(nl));
                else           std::memset(pd, 0, static_cast<size_t>(nl));
            } else if (topo == PyrTopo::T0_OpenLoop) {
                std::memset(pd, 0, static_cast<size_t>(nl));
            } else if (topo == PyrTopo::T1_Linear1Hop) {
                const int8_t* up = prev_sp_[l + 1].data();
                for (int i = 0; i < nl; ++i) pd[i] = up[anc_parent[l][l + 1][i]];
            } else if (topo == PyrTopo::T2_MultiLevel) {
                // Multi-level ancestral efference (L_{l+1} + L_{l+2} + apex -> Theta/Alpha band!)
                for (int i = 0; i < nl; ++i) {
                    int s = 0;
                    for (int m = l + 1; m < kLevels; ++m) {
                        s += prev_sp_[m][anc_parent[l][m][i]];
                    }
                    pd[i] = (s > 0) ? int8_t(1) : ((s < 0) ? int8_t(-1) : int8_t(0));
                }
            } else { // T3_MetaEffer
                const int8_t* er = prev_eff_sp_[l].data();
                for (int i = 0; i < nl; ++i) pd[i] = er[anc_parent[l][l + 1][i]];
            }

            if (use_avx2) lvl[l].step_avx2(params[l], pa, pb, pd);
            else          lvl[l].step_scalar(params[l], pa, pb, pd);
        }
        ++tick_count;
    }

private:
    void build_geometry() {
        for (int l = 0; l < kLevels; ++l) {
            const int nl = kFibN[l];
            pos_x[l].resize(static_cast<size_t>(nl));
            pos_y[l].resize(static_cast<size_t>(nl));
            pos_r[l].resize(static_cast<size_t>(nl));
            lat_nbr0[l].resize(static_cast<size_t>(nl));
            lat_nbr1[l].resize(static_cast<size_t>(nl));

            if (geom_mode == PyrGeomMode::Disk2D_Golden) {
                const double inv_n = 1.0 / static_cast<double>(nl);
                for (int i = 0; i < nl; ++i) {
                    double r  = std::sqrt((static_cast<double>(i) + 0.5) * inv_n);
                    double th = static_cast<double>(i) * FibConsts::kGoldenAngle;
                    pos_r[l][i] = static_cast<float>(r);
                    pos_x[l][i] = static_cast<float>(r * std::cos(th));
                    pos_y[l][i] = static_cast<float>(r * std::sin(th));
                }
                // Fast local parastichy lateral neighbors (exact Fibonacci offsets +-F_k or Euclidean)
                // For large N (e.g. 1597), parastichy neighbors are ALWAYS within +-55 index hops!
                const int search_win = (nl > 400) ? 144 : nl;
                for (int i = 0; i < nl; ++i) {
                    int b0 = (i + 1) % nl, b1 = (i + nl - 1) % nl;
                    float d0 = 1e9f, d1 = 1e9f;
                    int j_lo = (search_win == nl) ? 0 : std::max(0, i - search_win);
                    int j_hi = (search_win == nl) ? nl : std::min(nl, i + search_win + 1);
                    for (int j = j_lo; j < j_hi; ++j) {
                        if (j == i) continue;
                        float dx = pos_x[l][i] - pos_x[l][j];
                        float dy = pos_y[l][i] - pos_y[l][j];
                        float d2 = dx * dx + dy * dy;
                        if (d2 < d0) { d1 = d0; b1 = b0; d0 = d2; b0 = j; }
                        else if (d2 < d1) { d1 = d2; b1 = j; }
                    }
                    lat_nbr0[l][i] = static_cast<int16_t>(b0);
                    lat_nbr1[l][i] = static_cast<int16_t>(b1);
                }
            } else {
                // 1D Monotonic Helical Tonotopy (Cochlea): preserves exact frequency ordering
                for (int i = 0; i < nl; ++i) {
                    pos_r[l][i] = static_cast<float>(i) / static_cast<float>(std::max(1, nl - 1));
                    pos_x[l][i] = pos_r[l][i] * 2.0f - 1.0f;
                    pos_y[l][i] = 0.0f;
                    lat_nbr0[l][i] = static_cast<int16_t>(std::max(0, i - 1));
                    lat_nbr1[l][i] = static_cast<int16_t>(std::min(nl - 1, i + 1));
                }
            }
        }

        // Parent -> 2 children inclusion
        for (int l = 1; l < kLevels; ++l) {
            const int np = kFibN[l];
            const int nc = kFibN[l - 1];
            child0[l].resize(static_cast<size_t>(np));
            child1[l].resize(static_cast<size_t>(np));
            if (geom_mode == PyrGeomMode::Disk2D_Golden) {
                for (int p = 0; p < np; ++p) {
                    int b0 = 0, b1 = 1;
                    float d0 = 1e9f, d1 = 1e9f;
                    // Nearest children lie close in radial index (r_p ~= r_c => i_c ~= p * nc / np)
                    int center = (p * nc) / np;
                    int win = (nc > 400) ? 233 : nc;
                    int lo = (win == nc) ? 0 : std::max(0, center - win);
                    int hi = (win == nc) ? nc : std::min(nc, center + win + 1);
                    for (int c = lo; c < hi; ++c) {
                        float dx = pos_x[l][p] - pos_x[l - 1][c];
                        float dy = pos_y[l][p] - pos_y[l - 1][c];
                        float d2 = dx * dx + dy * dy;
                        if (d2 < d0) { d1 = d0; b1 = b0; d0 = d2; b0 = c; }
                        else if (d2 < d1) { d1 = d2; b1 = c; }
                    }
                    child0[l][p] = static_cast<int16_t>(b0);
                    child1[l][p] = static_cast<int16_t>(b1);
                }
            } else {
                for (int p = 0; p < np; ++p) {
                    int lo = (p * nc) / np;
                    int hi = std::min(nc - 1, lo + 1);
                    child0[l][p] = static_cast<int16_t>(lo);
                    child1[l][p] = static_cast<int16_t>(hi);
                }
            }
        }

        // Ancestor lookup for every level pair (l < m)
        for (int l = 0; l < kLevels; ++l) {
            for (int m = l + 1; m < kLevels; ++m) {
                const int nl = kFibN[l];
                const int nm = kFibN[m];
                anc_parent[l][m].resize(static_cast<size_t>(nl));
                if (geom_mode == PyrGeomMode::Disk2D_Golden) {
                    for (int i = 0; i < nl; ++i) {
                        int best = 0;
                        float bd2 = 1e9f;
                        int center = (i * nm) / nl;
                        int win = (nm > 400) ? 233 : nm;
                        int lo = (win == nm) ? 0 : std::max(0, center - win);
                        int hi = (win == nm) ? nm : std::min(nm, center + win + 1);
                        for (int j = lo; j < hi; ++j) {
                            float dx = pos_x[l][i] - pos_x[m][j];
                            float dy = pos_y[l][i] - pos_y[m][j];
                            float d2 = dx * dx + dy * dy;
                            if (d2 < bd2) { bd2 = d2; best = j; }
                        }
                        anc_parent[l][m][i] = static_cast<int16_t>(best);
                    }
                } else {
                    for (int i = 0; i < nl; ++i) {
                        anc_parent[l][m][i] = static_cast<int16_t>(std::min(nm - 1, (i * nm) / nl));
                    }
                }
            }
        }
    }

    AlignedBuffer<int8_t> in_a_[kLevels];
    AlignedBuffer<int8_t> in_b_[kLevels];
    AlignedBuffer<int8_t> in_d_[kLevels];
    AlignedBuffer<int8_t> eff_a_[kLevels - 1];
    AlignedBuffer<int8_t> eff_d_[kLevels - 1];
    std::vector<int8_t>   prev_sp_[kLevels];
    std::vector<int8_t>   prev_eff_sp_[kLevels - 1];
};

// Canonical B4 v1.0 Sensory Pyramids!
using VisualPyramid1597   = FibonacciPyramid<1597, 987, 610, 377, 233>;
using AuditoryPyramid233  = FibonacciPyramid<233, 144, 89, 55, 34, 21, 13>;

} // namespace b4v1
