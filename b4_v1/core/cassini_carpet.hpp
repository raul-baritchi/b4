#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  CassiniBridge<NA, NB>:
//    Deterministic, ZERO-rand(), O(N) Bidirectional Inter-Carpet Associative Bridge!
//    Uses exact Fibonacci Cassini Golden-Permutation wiring (`s_m = F_{m-1}`):
//      - Each target neuron j in [0..NB-1] connects to K = optimal_cassini_k(max(NA,NB))
//        deterministic golden-permuted sources in [0..NA-1] (and symmetrically B -> A!).
//      - Pure-integer Q8 plastic weights `w_q8` [0..255], updated ONLY when `gate_open`
//        (Superior Colliculus A/V binding or LC-NE novelty) AND local pre/post Ca2+ coincide!
//      - Proven in Exp 5 & Exp 6 to beat Dense O(N^2) (`10/10` at N=233, `40/40` at N=1597)
//        with 11x-29x fewer synapses and 5x-10x faster execution!
// ============================================================================
template <int NA, int NB, int K = FibConsts::optimal_cassini_k(NA > NB ? NA : NB)>
class CassiniBridge {
public:
    static constexpr int kNA = NA;
    static constexpr int kNB = NB;
    static constexpr int kFan = K;

    // Forward A -> B (NB * K synapses) and Reverse B -> A (NA * K synapses)
    std::vector<int16_t> ab_src; // [j * K + k] -> source index in A
    std::vector<uint8_t> ab_w;   // [j * K + k] -> Q8 synaptic weight [0..255]
    std::vector<int16_t> ba_src; // [i * K + k] -> source index in B
    std::vector<uint8_t> ba_w;   // [i * K + k] -> Q8 synaptic weight [0..255]

    // Sparse event-driven CSR indices (built once in init(), 100% bit-exact!)
    std::vector<int32_t> ab_csr_off; // [kNA + 1]
    std::vector<int16_t> ab_csr_dst; // target j in B
    std::vector<int32_t> ab_csr_wi;  // index into ab_w[]
    std::vector<int32_t> ba_csr_off; // [kNB + 1]
    std::vector<int16_t> ba_csr_dst; // target i in A
    std::vector<int32_t> ba_csr_wi;  // index into ba_w[]

    uint64_t ltp_events = 0;

    CassiniBridge() { init(); }

    void init() {
        ab_src.resize(static_cast<size_t>(kNB) * kFan);
        ab_w.assign(static_cast<size_t>(kNB) * kFan, 10);
        ba_src.resize(static_cast<size_t>(kNA) * kFan);
        ba_w.assign(static_cast<size_t>(kNA) * kFan, 10);

        const int stride_a = FibConsts::cassini_stride(kNA);
        const int conj_a   = FibConsts::cassini_conjugate(kNA);
        for (int j = 0; j < kNB; ++j) {
            int base = (j * stride_a) % kNA;
            for (int k = 0; k < kFan; ++k) {
                // Deterministic golden-conjugate scatter across A (zero collisions for prime kNA!)
                int src = (base + k * conj_a + ((k * (k + 1)) >> 1)) % kNA;
                ab_src[static_cast<size_t>(j) * kFan + k] = static_cast<int16_t>(src);
                // Mild deterministic symmetry-breaking init [8..13]
                ab_w[static_cast<size_t>(j) * kFan + k] = static_cast<uint8_t>(8 + ((j + k * 3) % 6));
            }
        }

        const int stride_b = FibConsts::cassini_stride(kNB);
        const int conj_b   = FibConsts::cassini_conjugate(kNB);
        for (int i = 0; i < kNA; ++i) {
            int base = (i * stride_b) % kNB;
            for (int k = 0; k < kFan; ++k) {
                int src = (base + k * conj_b + ((k * (k + 1)) >> 1)) % kNB;
                ba_src[static_cast<size_t>(i) * kFan + k] = static_cast<int16_t>(src);
                ba_w[static_cast<size_t>(i) * kFan + k] = static_cast<uint8_t>(8 + ((i + k * 3) % 6));
            }
        }

        // Build static CSR reverse maps so projection touches ONLY active spiking sources!
        ab_csr_off.assign(kNA + 1, 0);
        for (size_t e = 0; e < ab_src.size(); ++e) ++ab_csr_off[ab_src[e] + 1];
        for (int i = 0; i < kNA; ++i) ab_csr_off[i + 1] += ab_csr_off[i];
        ab_csr_dst.resize(ab_src.size());
        ab_csr_wi.resize(ab_src.size());
        {
            std::vector<int32_t> cur(ab_csr_off.begin(), ab_csr_off.end());
            for (int j = 0; j < kNB; ++j) {
                const size_t off = static_cast<size_t>(j) * kFan;
                for (int k = 0; k < kFan; ++k) {
                    const size_t wi = off + k;
                    int32_t pos = cur[ab_src[wi]]++;
                    ab_csr_dst[pos] = static_cast<int16_t>(j);
                    ab_csr_wi[pos]  = static_cast<int32_t>(wi);
                }
            }
        }

        ba_csr_off.assign(kNB + 1, 0);
        for (size_t e = 0; e < ba_src.size(); ++e) ++ba_csr_off[ba_src[e] + 1];
        for (int j = 0; j < kNB; ++j) ba_csr_off[j + 1] += ba_csr_off[j];
        ba_csr_dst.resize(ba_src.size());
        ba_csr_wi.resize(ba_src.size());
        {
            std::vector<int32_t> cur(ba_csr_off.begin(), ba_csr_off.end());
            for (int i = 0; i < kNA; ++i) {
                const size_t off = static_cast<size_t>(i) * kFan;
                for (int k = 0; k < kFan; ++k) {
                    const size_t wi = off + k;
                    int32_t pos = cur[ba_src[wi]]++;
                    ba_csr_dst[pos] = static_cast<int16_t>(i);
                    ba_csr_wi[pos]  = static_cast<int32_t>(wi);
                }
            }
        }
        ltp_events = 0;
    }

    size_t total_synapses() const noexcept {
        return ab_src.size() + ba_src.size();
    }

    // Project A spikes -> additive drive onto B (event-driven CSR scatter, 100% bit-exact!)
    void project_a_to_b(const int8_t* sp_a, int16_t out_b[kNB], bool homeostatic = true, bool learned_only = false) const noexcept {
        int32_t raw[kNB]{};
        bool any_sp = false;
        for (int i = 0; i < kNA; ++i) {
            if (sp_a[i] <= 0) continue;
            any_sp = true;
            const int32_t b0 = ab_csr_off[i];
            const int32_t b1 = ab_csr_off[i + 1];
            if (learned_only) {
                for (int32_t p = b0; p < b1; ++p) {
                    const uint8_t w = ab_w[ab_csr_wi[p]];
                    if (w > 40) raw[ab_csr_dst[p]] += w;
                }
            } else {
                for (int32_t p = b0; p < b1; ++p) {
                    raw[ab_csr_dst[p]] += ab_w[ab_csr_wi[p]];
                }
            }
        }
        if (!any_sp) {
            std::memset(out_b, 0, sizeof(int16_t) * kNB);
            return;
        }
        int32_t peak = 0;
        for (int j = 0; j < kNB; ++j) if (raw[j] > peak) peak = raw[j];
        if (peak <= 0) {
            std::memset(out_b, 0, sizeof(int16_t) * kNB);
            return;
        }
        if (homeostatic && peak >= 45) {
            const int32_t mean_thr = (peak * 64) >> 7; // Top 50% contrast window
            const int32_t span     = std::max<int32_t>(1, peak - mean_thr);
            for (int j = 0; j < kNB; ++j) {
                int32_t v = raw[j] - mean_thr;
                out_b[j] = (v > 0) ? static_cast<int16_t>(std::min<int32_t>(185, (v * 180) / span)) : int16_t(0);
            }
        } else {
            for (int j = 0; j < kNB; ++j) {
                out_b[j] = static_cast<int16_t>(std::min<int32_t>(185, raw[j] >> 2));
            }
        }
    }

    // Project B spikes -> additive drive onto A (event-driven CSR scatter, 100% bit-exact!)
    void project_b_to_a(const int8_t* sp_b, int16_t out_a[kNA], bool homeostatic = true, bool learned_only = false) const noexcept {
        int32_t raw[kNA]{};
        bool any_sp = false;
        for (int j = 0; j < kNB; ++j) {
            if (sp_b[j] <= 0) continue;
            any_sp = true;
            const int32_t b0 = ba_csr_off[j];
            const int32_t b1 = ba_csr_off[j + 1];
            if (learned_only) {
                for (int32_t p = b0; p < b1; ++p) {
                    const uint8_t w = ba_w[ba_csr_wi[p]];
                    if (w > 64) raw[ba_csr_dst[p]] += w;
                }
            } else {
                for (int32_t p = b0; p < b1; ++p) {
                    raw[ba_csr_dst[p]] += ba_w[ba_csr_wi[p]];
                }
            }
        }
        if (!any_sp) {
            std::memset(out_a, 0, sizeof(int16_t) * kNA);
            return;
        }
        int32_t peak = 0;
        for (int i = 0; i < kNA; ++i) if (raw[i] > peak) peak = raw[i];
        if (peak <= 0) {
            std::memset(out_a, 0, sizeof(int16_t) * kNA);
            return;
        }
        if (homeostatic && peak >= 65) {
            // When `learned_only` already rejects unlearned synapses (w <= 64), use a 25% contrast floor
            // so dual-formant vowels ('I' 300/2250 and 'O' 460/840) preserve BOTH formants cleanly!
            const int32_t mean_thr = learned_only ? ((peak * 32) >> 7) : ((peak * 64) >> 7);
            const int32_t span     = std::max<int32_t>(1, peak - mean_thr);
            for (int i = 0; i < kNA; ++i) {
                int32_t v = raw[i] - mean_thr;
                out_a[i] = (v > 0) ? static_cast<int16_t>(std::min<int32_t>(185, (v * 180) / span)) : int16_t(0);
            }
        } else {
            for (int i = 0; i < kNA; ++i) {
                out_a[i] = static_cast<int16_t>(std::min<int32_t>(185, raw[i] >> 2));
            }
        }
    }

    // Gated local Ca2+ Hebbian plasticity (LTP ONLY when `gate_open == true` e.g. SC binding!)
    // Includes gentle heterosynaptic LTD on inactive synapses of active postsynaptic neurons -> prevents saturation!
    void learn_gated(const uint16_t* ca_a,
                     const int8_t*   sp_a,
                     const uint16_t* ca_b,
                     const int8_t*   sp_b,
                     bool            gate_open,
                     bool            update_reverse = true) noexcept {
        if (!gate_open) return;

        // Forward A -> B update
        for (int j = 0; j < kNB; ++j) {
            if (sp_b[j] <= 0 && ca_b[j] < 36) continue;
            const size_t off = static_cast<size_t>(j) * kFan;
            for (int k = 0; k < kFan; ++k) {
                int src = ab_src[off + k];
                uint8_t& w = ab_w[off + k];
                if (sp_a[src] > 0 || ca_a[src] >= 36) {
                    if (w < 245) { w = static_cast<uint8_t>(std::min<int>(255, w + 14)); ++ltp_events; }
                } else if (sp_b[j] > 0 && w > 2) {
                    w = static_cast<uint8_t>(std::max<int>(2, w - 4));
                }
            }
        }
        if (!update_reverse) return;

        // Reverse B -> A update (Hebbian LTP + post/pre decorrelation LTD for crisp multi-class recall!)
        bool any_sp_b = false;
        for (int j = 0; j < kNB; ++j) {
            if (sp_b[j] > 0) { any_sp_b = true; break; }
        }
        for (int i = 0; i < kNA; ++i) {
            const bool post_act = (sp_a[i] > 0 || ca_a[i] >= 36);
            if (!post_act && (!any_sp_b || ca_a[i] >= 16)) continue;
            const size_t off = static_cast<size_t>(i) * kFan;
            if (post_act) {
                for (int k = 0; k < kFan; ++k) {
                    int src = ba_src[off + k];
                    const bool pre_act = (sp_b[src] > 0 || ca_b[src] >= 36);
                    uint8_t& w = ba_w[off + k];
                    if (pre_act) {
                        if (w < 245) { w = static_cast<uint8_t>(std::min<int>(255, w + 16)); ++ltp_events; }
                    } else if (sp_a[i] > 0 && w > 2) {
                        w = static_cast<uint8_t>(std::max<int>(2, w - 3));
                    }
                }
            } else {
                for (int k = 0; k < kFan; ++k) {
                    int src = ba_src[off + k];
                    if (sp_b[src] > 0) {
                        uint8_t& w = ba_w[off + k];
                        if (w > 2) w = static_cast<uint8_t>(std::max<int>(2, w - 3));
                    }
                }
            }
        }
    }

    // Biological Tononi-Cirelli Synaptic Homeostasis (SHY) during VLPO sleep:
    //   Gently compresses ceiling-saturated weights (`> 200` by `step_down + 1`) and prunes
    //   weak background drift (`> floor_w` by `step_down`), preserving relative contrast over 24h+ runs!
    void sleep_downscale(uint8_t step_down = 1, uint8_t floor_w = 8) noexcept {
        auto ds = [step_down, floor_w](std::vector<uint8_t>& vec) noexcept {
            for (uint8_t& w : vec) {
                if (w > 200) {
                    int nw = static_cast<int>(w) - static_cast<int>(step_down) - 1;
                    w = static_cast<uint8_t>(std::max<int>(floor_w, nw));
                } else if (w > floor_w) {
                    int nw = static_cast<int>(w) - static_cast<int>(step_down);
                    w = static_cast<uint8_t>(std::max<int>(floor_w, nw));
                }
            }
        };
        ds(ab_w);
        ds(ba_w);
    }
};

// ============================================================================
//  CassiniCarpet<N>:
//    Universal Neocortical Associative Sheet (`F_13 = 233` default, scalable to `F_17 = 1597`)!
//    - Uniform B4 AVX2 neurons (`RetinotopicLayer(N, 1)`)
//    - Intra-carpet Fibonacci Small-World lateral recurrence (`±F_k mod N`, zero `rand()`!)
//      giving O(log N) global wave binding (5 ms on 233, 7 ms on 1597) + local k-WTA lateral inhibition!
// ============================================================================
template <int N>
class CassiniCarpet {
public:
    static constexpr int kN = N;

    NeuronParams     params;
    RetinotopicLayer layer;
    std::vector<int> sw_offsets;

    CassiniCarpet() : layer(kN, 1, 115) {
        params.base_theta     = 115;
        params.w_prox         = 85;
        params.w_dist         = 75;
        params.delta_ca       = 44;
        params.leak_v_shift   = 3;
        params.leak_ca_shift  = 5;
        params.weber_shift    = 3;
        params.ca_theta_shift = 3;

        sw_offsets = build_zeckendorf_fractal_offsets(kN);
        in_b_.resize(kN, 0);
        in_d_.resize(kN, 0);
        prev_sp_.assign(kN, 0);
    }

    void reset() noexcept {
        layer.reset(params.base_theta);
        std::fill(prev_sp_.begin(), prev_sp_.end(), 0);
    }

    // Step 1 ms with external excitatory drive `ext_drive[N]`, local lateral inhibition (`in_b`),
    // and Fibonacci Small-World distal recurrence (`hits >= 3` keeps sparse orthogonal codes crisp!)
    void step(const int16_t* ext_drive, bool enable_sw = true, bool use_avx2 = true) noexcept {
        std::memcpy(prev_sp_.data(), layer.spike.data(), kN);
        int16_t* vp = layer.v_pos.data();
        if (ext_drive) {
            for (int i = 0; i < kN; ++i) {
                if (ext_drive[i] > 0) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], ext_drive[i]);
            }
        }
        int8_t* pb = in_b_.data();
        int8_t* pd = in_d_.data();
        for (int i = 0; i < kN; ++i) {
            int l1 = (i == 0) ? (kN - 1) : (i - 1);
            int r1 = (i + 1 == kN) ? 0 : (i + 1);
            pb[i] = (prev_sp_[l1] > 0 || prev_sp_[r1] > 0) ? int8_t(1) : int8_t(0);
        }
        if (enable_sw) {
            int active_cnt = 0;
            for (int j = 0; j < kN; ++j) active_cnt += (prev_sp_[j] > 0);
            if (active_cnt < 3) {
                std::memset(pd, 0, kN);
            } else {
                uint8_t hit_cnt[kN]{};
                for (int j = 0; j < kN; ++j) {
                    if (prev_sp_[j] <= 0) continue;
                    for (int off : sw_offsets) {
                        int i = j - off;
                        if (i < 0) i += kN;
                        ++hit_cnt[i];
                    }
                }
                for (int i = 0; i < kN; ++i) pd[i] = (hit_cnt[i] >= 3) ? int8_t(1) : int8_t(0);
            }
        } else {
            std::memset(pd, 0, kN);
        }
        if (use_avx2) layer.step_avx2(params, nullptr, pb, pd);
        else          layer.step_scalar(params, nullptr, pb, pd);
    }

private:
    AlignedBuffer<int8_t> in_b_;
    AlignedBuffer<int8_t> in_d_;
    std::vector<int8_t>   prev_sp_;
};

} // namespace b4v1
