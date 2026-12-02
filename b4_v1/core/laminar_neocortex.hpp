#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"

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
//  LaminarSheet<N>:
//    Canonical 4-Layer Neocortical Columnar Sheet (`F_13 = 233` PRIME default)!
//    100% uniform B4 AVX2 neurons (`4 * N = 932` neurons per hemisphere):
//      - L4   (Granular Input)       : Receives thalamic / sensory-pyramid drive -> projects 1:1 to L2/3 & L6
//      - L2/3 (Supragranular Assoc.) : Intra-area Fibonacci Small-World (`±F_k`) + local lateral inh (`in_b`)
//                                      + Origin/Target of Corpus Callosum commissure! -> projects 1:1 to L5
//      - L5   (Infragranular Output) : Drives motor/subcortical targets (`Spt`, `PAG`, `SC`) + feeds L6
//      - L6   (Corticothalamic FB)   : Driven by L4 + L5 -> projects top-down predictive spotlight to `TRN`!
// ============================================================================
template <int N>
class LaminarSheet {
public:
    static constexpr int kN = N;

    NeuronParams     p_l4;
    NeuronParams     p_l23;
    NeuronParams     p_l5;
    NeuronParams     p_l6;

    RetinotopicLayer l4;   // Thalamic / sensory pyramid input
    RetinotopicLayer l23;  // Associative + Small-World + Callosal layer
    RetinotopicLayer l5;   // Motor / subcortical output
    RetinotopicLayer l6;   // Corticothalamic feedback to TRN

    std::vector<int> sw_offsets;

    LaminarSheet()
        : l4(kN, 1, 105),
          l23(kN, 1, 108),
          l5(kN, 1, 105),
          l6(kN, 1, 110) {
        auto init_p = [](NeuronParams& p, int16_t th, uint8_t lv, uint8_t lca) {
            p.base_theta     = th;
            p.w_prox         = 85;
            p.w_dist         = 75;
            p.delta_ca       = 44;
            p.leak_v_shift   = lv;
            p.leak_ca_shift  = lca;
            p.weber_shift    = 3;
            p.ca_theta_shift = 3;
        };
        init_p(p_l4,  105, 3, 5);
        init_p(p_l23, 108, 3, 5);
        init_p(p_l5,  105, 2, 5); // leak_v_shift=2, w_dist=22 -> direct Thalamus->L5 bypass alone V_eq=88 < 105 (0 hallu!)
        p_l5.w_dist = 22;
        init_p(p_l6,  110, 4, 6); // Slower sustained corticothalamic spotlight to TRN!

        sw_offsets = build_zeckendorf_fractal_offsets(kN);
        l23_pa_.resize(kN, 0);
        l23_pb_.resize(kN, 0);
        l23_pd_.resize(kN, 0);
        l5_pa_.resize(kN, 0);
        l5_pd_.resize(kN, 0);
        l6_pa_.resize(kN, 0);
        l6_pd_.resize(kN, 0);
        prev_l23_.assign(kN, 0);
    }

    // Asymmetric Sampling in Time (Poeppel AST 2003 / Nespor 2003):
    //   - Left  Hemisphere (`configure_gamma_fast`): 20-40 ms Gamma integration -> Consonants & lexical transitions!
    //   - Right Hemisphere (`configure_theta_slow`): 150-250 ms Theta integration -> Vowels, rhythm & prosody!
    void configure_gamma_fast() noexcept {
        p_l4.leak_v_shift  = 2; p_l4.leak_ca_shift  = 4;
        p_l23.leak_v_shift = 2; p_l23.leak_ca_shift = 4;
        p_l5.leak_v_shift  = 2; p_l5.leak_ca_shift  = 4;
    }

    void configure_theta_slow() noexcept {
        p_l4.leak_v_shift  = 4; p_l4.leak_ca_shift  = 6;
        p_l23.leak_v_shift = 5; p_l23.leak_ca_shift = 7; // Slow ~128-200 ms Theta vocalic/prosodic envelope!
        p_l5.leak_v_shift  = 4; p_l5.leak_ca_shift  = 6;
    }

    size_t total_neurons() const noexcept {
        return l4.count + l23.count + l5.count + l6.count;
    }

    void reset() noexcept {
        l4.reset(p_l4.base_theta);
        l23.reset(p_l23.base_theta);
        l5.reset(p_l5.base_theta);
        l6.reset(p_l6.base_theta);
        std::fill(prev_l23_.begin(), prev_l23_.end(), 0);
    }

    // Step 1 ms of the complete canonical 4-layer cortical column:
    //   `thal_l4_drive[N]`     : feedforward sensory/thalamic excitation into L4
    //   `assoc_l23_drive[N]`   : lateral/cross-modal/callosal excitation into L2/3
    //   `callosal_l23_sp[N]`   : optional contralateral callosal spikes into L2/3 distal port
    //   `thal_l5_bypass_pd[N]` : optional direct Thalamus->L5 long-range Bayesian confirmation (Constantinople & Bruno 2013!)
    //   `subthr_l5_drive[N]`   : optional direct basal L5 drive (for testing borderline sub-threshold confirmation!)
    void step(const int16_t* thal_l4_drive,
              const int16_t* assoc_l23_drive,
              const int8_t*  callosal_l23_sp,
              bool           enable_sw,
              bool           use_avx2 = true,
              const int8_t*  thal_l5_bypass_pd = nullptr,
              const int16_t* subthr_l5_drive = nullptr) noexcept {
        std::memcpy(prev_l23_.data(), l23.spike.data(), kN);

        // 1. L4 (Granular Input)
        if (thal_l4_drive) {
            int16_t* vp = l4.v_pos.data();
            for (int i = 0; i < kN; ++i) {
                if (thal_l4_drive[i] > 0) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], thal_l4_drive[i]);
            }
        }
        if (use_avx2) l4.step_avx2(p_l4, nullptr, nullptr, nullptr);
        else          l4.step_scalar(p_l4, nullptr, nullptr, nullptr);

        // 2. L2/3 (Supragranular Associative + Fibonacci Small-World + Callosal integration!)
        int16_t* v23 = l23.v_pos.data();
        int8_t*  pa23 = l23_pa_.data();
        int8_t*  pb23 = l23_pb_.data();
        int8_t*  pd23 = l23_pd_.data();
        uint8_t sw_hits[kN]{};
        if (enable_sw) {
            int active_cnt = 0;
            for (int j = 0; j < kN; ++j) active_cnt += (prev_l23_[j] > 0);
            if (active_cnt >= 3) {
                for (int j = 0; j < kN; ++j) {
                    if (prev_l23_[j] <= 0) continue;
                    for (int off : sw_offsets) {
                        int i = j - off;
                        if (i < 0) i += kN;
                        ++sw_hits[i];
                    }
                }
            }
        }
        for (int i = 0; i < kN; ++i) {
            pa23[i] = l4.spike[i];
            if (l4.spike[i] > 0) v23[i] = RetinotopicLayer::sat_add_i16(v23[i], 65);
            if (assoc_l23_drive && assoc_l23_drive[i] > 0) {
                v23[i] = RetinotopicLayer::sat_add_i16(v23[i], assoc_l23_drive[i]);
            }
            // Local nearest-neighbor lateral inhibition keeps sparse orthogonal assemblies
            int l1 = (i == 0) ? (kN - 1) : (i - 1);
            int r1 = (i + 1 == kN) ? 0 : (i + 1);
            pb23[i] = (prev_l23_[l1] > 0 || prev_l23_[r1] > 0) ? int8_t(1) : int8_t(0);

            int8_t d_sp = (callosal_l23_sp && callosal_l23_sp[i] > 0) ? int8_t(1) : int8_t(0);
            if (d_sp == 0 && sw_hits[i] >= 3) d_sp = 1;
            pd23[i] = d_sp;
        }
        if (use_avx2) l23.step_avx2(p_l23, pa23, pb23, pd23);
        else          l23.step_scalar(p_l23, pa23, pb23, pd23);

        // 3. L5 (Infragranular Subcortical / Motor Output, driven by L2/3 + L4 + Direct Thalamus->L5 Bypass!)
        int16_t* v5  = l5.v_pos.data();
        int8_t*  pa5 = l5_pa_.data();
        int8_t*  pd5 = l5_pd_.data();
        for (int i = 0; i < kN; ++i) {
            pa5[i] = l23.spike[i];
            pd5[i] = (thal_l5_bypass_pd && thal_l5_bypass_pd[i] != 0) ? int8_t(1) : int8_t(0);
            if (l23.spike[i] > 0) v5[i] = RetinotopicLayer::sat_add_i16(v5[i], 65);
            if (l4.spike[i] > 0)  v5[i] = RetinotopicLayer::sat_add_i16(v5[i], 35);
            if (subthr_l5_drive && subthr_l5_drive[i] > 0) {
                v5[i] = RetinotopicLayer::sat_add_i16(v5[i], subthr_l5_drive[i]);
            }
        }
        if (use_avx2) l5.step_avx2(p_l5, pa5, nullptr, pd5);
        else          l5.step_scalar(p_l5, pa5, nullptr, pd5);

        // 4. L6 (Corticothalamic Feedback Layer, driven by L5 + L4 -> projects to TRN!)
        int16_t* v6  = l6.v_pos.data();
        int8_t*  pa6 = l6_pa_.data();
        int8_t*  pd6 = l6_pd_.data();
        for (int i = 0; i < kN; ++i) {
            pa6[i] = l5.spike[i];
            pd6[i] = l4.spike[i];
            if (l5.spike[i] > 0) v6[i] = RetinotopicLayer::sat_add_i16(v6[i], 45);
        }
        if (use_avx2) l6.step_avx2(p_l6, pa6, nullptr, pd6);
        else          l6.step_scalar(p_l6, pa6, nullptr, pd6);
    }

private:
    AlignedBuffer<int8_t> l23_pa_;
    AlignedBuffer<int8_t> l23_pb_;
    AlignedBuffer<int8_t> l23_pd_;
    AlignedBuffer<int8_t> l5_pa_;
    AlignedBuffer<int8_t> l5_pd_;
    AlignedBuffer<int8_t> l6_pa_;
    AlignedBuffer<int8_t> l6_pd_;
    std::vector<int8_t>   prev_l23_;
};

// ============================================================================
//  CorpusCallosum<N>:
//    Bidirectional Inter-Hemispheric Commissure (`hemi_L.L23 <-> hemi_R.L23`)!
//    - 2 × N uniform B4 AVX2 callosal relay neurons (`cc_l2r`, `cc_r2l`)
//    - Biological `kDelayMs = 6 ms` inter-hemispheric axonal conduction ring buffer
//    - Homotopic direct transfer + plastic deterministic Cassini O(N) heterotopic bridge
//    - `enabled` flag allows clean Sperry split-brain experiments (intact vs severed)!
// ============================================================================
template <int N>
class CorpusCallosum {
public:
    static constexpr int kN       = N;
    static constexpr int kDelayMs = 6; // Biological mammalian callosal conduction delay (~6 ms)

    NeuronParams        p_cc;
    RetinotopicLayer    cc_l2r; // Left  -> Right callosal axon population
    RetinotopicLayer    cc_r2l; // Right -> Left  callosal axon population
    CassiniBridge<N, N> bridge; // Plastic heterotopic Cassini O(N) inter-hemispheric synapses!

    bool     enabled            = true;
    uint64_t total_l2r_spikes   = 0;
    uint64_t total_r2l_spikes   = 0;

    // Delayed spike rings & output drive buffers
    std::array<int8_t, kN>  ring_l2r[kDelayMs]{};
    std::array<int8_t, kN>  ring_r2l[kDelayMs]{};
    int                     wr_idx = 0;

    int8_t  out_to_r_sp[kN]{};
    int8_t  out_to_l_sp[kN]{};
    int16_t out_to_r_drv[kN]{};
    int16_t out_to_l_drv[kN]{};

    CorpusCallosum() : cc_l2r(kN, 1, 95), cc_r2l(kN, 1, 95) {
        p_cc.base_theta     = 95;
        p_cc.w_prox         = 85;
        p_cc.w_dist         = 75;
        p_cc.delta_ca       = 36;
        p_cc.leak_v_shift   = 2;
        p_cc.leak_ca_shift  = 5;
        p_cc.weber_shift    = 4;
        p_cc.ca_theta_shift = 4;
        in_l_.resize(kN, 0);
        in_r_.resize(kN, 0);
        reset();
    }

    size_t total_neurons() const noexcept { return cc_l2r.count + cc_r2l.count; }
    size_t total_synapses() const noexcept { return bridge.total_synapses(); }

    void reset() noexcept {
        cc_l2r.reset(p_cc.base_theta);
        cc_r2l.reset(p_cc.base_theta);
        for (int d = 0; d < kDelayMs; ++d) {
            ring_l2r[d].fill(0);
            ring_r2l[d].fill(0);
        }
        wr_idx = 0;
        std::memset(out_to_r_sp, 0, sizeof(out_to_r_sp));
        std::memset(out_to_l_sp, 0, sizeof(out_to_l_sp));
        std::memset(out_to_r_drv, 0, sizeof(out_to_r_drv));
        std::memset(out_to_l_drv, 0, sizeof(out_to_l_drv));
        total_l2r_spikes = 0;
        total_r2l_spikes = 0;
    }

    // Step 1 ms of Corpus Callosum:
    //   Reads spikes that departed 6 ms ago -> delivers to contralateral hemisphere;
    //   Enqueues current `l23_L` & `l23_R` relay spikes; optionally learns heterotopic Cassini links!
    void step(const int8_t*   l23_l_sp,
              const uint16_t* l23_l_ca,
              const int8_t*   l23_r_sp,
              const uint16_t* l23_r_ca,
              bool            learn_gate,
              bool            use_avx2 = true) noexcept {
        if (!enabled) {
            std::memset(out_to_r_sp, 0, sizeof(out_to_r_sp));
            std::memset(out_to_l_sp, 0, sizeof(out_to_l_sp));
            std::memset(out_to_r_drv, 0, sizeof(out_to_r_drv));
            std::memset(out_to_l_drv, 0, sizeof(out_to_l_drv));
            return;
        }

        // 1. Read delayed spikes arriving from the opposite hemisphere (6 ms transit!)
        const int rd = (wr_idx + 1) % kDelayMs;
        std::memcpy(out_to_r_sp, ring_l2r[rd].data(), kN);
        std::memcpy(out_to_l_sp, ring_r2l[rd].data(), kN);

        // Homotopic drive + learned heterotopic Cassini projection across the commissure!
        bridge.project_a_to_b(out_to_r_sp, out_to_r_drv, true, true);
        bridge.project_b_to_a(out_to_l_sp, out_to_l_drv, true, true);
        for (int i = 0; i < kN; ++i) {
            if (out_to_r_sp[i] > 0) out_to_r_drv[i] = static_cast<int16_t>(std::min<int32_t>(185, out_to_r_drv[i] + 125));
            if (out_to_l_sp[i] > 0) out_to_l_drv[i] = static_cast<int16_t>(std::min<int32_t>(185, out_to_l_drv[i] + 125));
        }

        // 2. Step callosal relay neurons from current ipsilateral L2/3 spikes
        for (int i = 0; i < kN; ++i) {
            in_l_[i] = (l23_l_sp && l23_l_sp[i] > 0) ? int8_t(1) : int8_t(0);
            in_r_[i] = (l23_r_sp && l23_r_sp[i] > 0) ? int8_t(1) : int8_t(0);
            if (in_l_[i] > 0) cc_l2r.v_pos[i] = RetinotopicLayer::sat_add_i16(cc_l2r.v_pos[i], 40);
            if (in_r_[i] > 0) cc_r2l.v_pos[i] = RetinotopicLayer::sat_add_i16(cc_r2l.v_pos[i], 40);
        }
        if (use_avx2) {
            cc_l2r.step_avx2(p_cc, in_l_.data(), nullptr, nullptr);
            cc_r2l.step_avx2(p_cc, in_r_.data(), nullptr, nullptr);
        } else {
            cc_l2r.step_scalar(p_cc, in_l_.data(), nullptr, nullptr);
            cc_r2l.step_scalar(p_cc, in_r_.data(), nullptr, nullptr);
        }

        for (int i = 0; i < kN; ++i) {
            ring_l2r[wr_idx][i] = cc_l2r.spike[i];
            ring_r2l[wr_idx][i] = cc_r2l.spike[i];
            if (cc_l2r.spike[i] > 0) ++total_l2r_spikes;
            if (cc_r2l.spike[i] > 0) ++total_r2l_spikes;
        }
        wr_idx = rd;

        // 3. Optional gated heterotopic callosal plasticity
        if (learn_gate && l23_l_ca && l23_l_sp && l23_r_ca && l23_r_sp) {
            bridge.learn_gated(l23_l_ca, l23_l_sp, l23_r_ca, l23_r_sp, true);
        }
    }

private:
    AlignedBuffer<int8_t> in_l_;
    AlignedBuffer<int8_t> in_r_;
};

} // namespace b4v1
