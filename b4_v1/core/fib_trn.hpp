#pragma once

#include "../../src/neuron.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  ClosedLoopTRN<N>:
//    Canonical Briggs & Usrey Thalamic Reticular Nucleus on any Fibonacci base N
//    (N = 1597 visual, N = 233 auditory)!
//    Features:
//      1. Center-Surround Cortico-Thalamic spotlight (`ct_spot[N]`):
//         - Attended center: TRN disinhibited + contrast-gain facilitation (`out_fac > 0` ONLY where input > 0!)
//         - Unattended surround/distractors: strong GABA_A shunting (`75x` suppression!)
//      2. 1-to-1 Vocal Corollary Discharge (`corollary_mask[N]`):
//         - On `TRN_aud(233)`, `motor_tract` directly excites TRN on the EXACT bands currently
//           spoken by the brain -> suppresses self-echo while leaving all other bands open to hear the user!
//      3. Automatic Global Gain Control: prevents epileptic runaway without creating hallucinations!
//      4. Strictly shunting (`v_neg <= v_pos`): ZERO hallucinations in silence!
// ============================================================================
template <int N>
class ClosedLoopTRN {
public:
    static constexpr int kN = N;

    NeuronParams     p_trn;
    RetinotopicLayer trn;
    uint64_t         total_trn_spikes = 0;

    ClosedLoopTRN() : trn(kN, 1, 105) {
        p_trn.base_theta     = 105;
        p_trn.w_prox         = 75;
        p_trn.w_dist         = 60;
        p_trn.delta_ca       = 36;
        p_trn.leak_v_shift   = 4;
        p_trn.leak_ca_shift  = 6;
        p_trn.weber_shift    = 4;
        p_trn.ca_theta_shift = 3;
        in_a_.resize(kN, 0);
        in_d_.resize(kN, 0);
    }

    void reset() noexcept {
        trn.reset(p_trn.base_theta);
        total_trn_spikes = 0;
    }

    // Step TRN from previous relay spikes `l0_sp[N]`, optional top-down spotlight `ct_spot[N]` (0/1),
    // optional 1-to-1 motor corollary discharge `corollary_q8[N]` (0..255, e.g. from `InverseCochlearVocal`),
    // and optional VLPO circadian sleep gate `sleep_gate_q8` (0 = awake, 1..255 = tonic/spindle sleep closure!).
    void step(const int8_t*  l0_sp,
              const uint8_t* ct_spot,
              bool           any_ct_spot,
              const int32_t* corollary_q8,
              int16_t        out_inh[kN],
              int16_t        out_fac[kN],
              bool           use_avx2 = true,
              int16_t        sleep_gate_q8 = 0) noexcept {
        int16_t* vp = trn.v_pos.data();
        int16_t* vn = trn.v_neg.data();
        int8_t*  pa = in_a_.data();
        int8_t*  pd = in_d_.data();
        const bool    sleep_mode = (sleep_gate_q8 > 0);
        const int16_t sleep_drv  = sleep_mode
            ? static_cast<int16_t>(std::min<int32_t>(115, (sleep_gate_q8 >> 1) + 32))
            : int16_t(0);

        int l0_act = 0;
        if (l0_sp) {
            for (int i = 0; i < kN; ++i) if (l0_sp[i] != 0) ++l0_act;
        }
        // Global saturation threshold (~10% of map firing simultaneously)
        const int sat_thr = std::max(6, kN / 10);
        const int16_t glob_drive = (l0_act >= sat_thr)
            ? static_cast<int16_t>(std::min(48, ((l0_act - sat_thr) * 32) / std::max(1, sat_thr) + 12))
            : int16_t(0);

        for (int i = 0; i < kN; ++i) {
            const bool sp_i     = (l0_sp && l0_sp[i] != 0);
            const bool attended = (!sleep_mode && ct_spot && ct_spot[i] != 0);
            const bool cor_act  = (corollary_q8 && corollary_q8[i] > 24);

            // Local surround check (Fibonacci offsets +-2, +-5 mod N)
            bool in_sur = false;
            if (!sleep_mode && any_ct_spot && !attended && ct_spot) {
                int i_m2 = (i - 2 + kN) % kN;
                int i_p2 = (i + 2) % kN;
                int i_m5 = (i - 5 + kN) % kN;
                int i_p5 = (i + 5) % kN;
                in_sur = (ct_spot[i_m2] | ct_spot[i_p2] | ct_spot[i_m5] | ct_spot[i_p5]) != 0;
            }

            pa[i] = sp_i ? int8_t(1) : int8_t(0);
            pd[i] = (in_sur || cor_act || sleep_mode) ? int8_t(1) : int8_t(0);

            if (sleep_mode) {
                // VLPO circadian sleep closure: tonically & rhythmically drives inhibitory TRN shell!
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], sleep_drv);
            } else if (in_sur) {
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], 48);
            } else if (any_ct_spot && !attended) {
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], sp_i ? int16_t(48) : int16_t(28));
            }
            if (cor_act) {
                // 1-to-1 corollary discharge strongly drives TRN on the brain's own spoken bands!
                int16_t cdrv = static_cast<int16_t>(std::min<int32_t>(110, (corollary_q8[i] >> 1) + 28));
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], cdrv);
            }
            if (glob_drive > 0) {
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], glob_drive);
            }
            if (attended && !cor_act) {
                // Disinhibit TRN at attended center (Briggs & Usrey spotlight)
                vn[i] = vp[i];
            }
        }

        if (use_avx2) trn.step_avx2(p_trn, pa, nullptr, pd);
        else          trn.step_scalar(p_trn, pa, nullptr, pd);

        const int8_t*   tsp = trn.spike.data();
        const uint16_t* tca = trn.ca.data();
        for (int i = 0; i < kN; ++i) {
            const bool attended = (!sleep_mode && ct_spot && ct_spot[i] != 0);
            const bool cor_act  = (corollary_q8 && corollary_q8[i] > 24);
            if (tsp[i] > 0) ++total_trn_spikes;

            if (sleep_mode) {
                // Nightfall sensory gating: strong shunting GABA_A closure onto LGN / MGN (0 hallucinations!)
                int32_t inh = static_cast<int32_t>(sleep_gate_q8) + (tsp[i] > 0 ? 115 : 0) + (static_cast<int32_t>(tca[i]) >> 1);
                out_inh[i] = static_cast<int16_t>(std::min<int32_t>(360, inh));
                out_fac[i] = 0;
            } else if (cor_act) {
                // Band-selective self-echo shunting!
                int32_t inh = 95 + (tsp[i] > 0 ? 110 : 0) + (static_cast<int32_t>(tca[i]) >> 1);
                out_inh[i] = static_cast<int16_t>(std::min<int32_t>(360, inh));
                out_fac[i] = 0;
            } else if (attended) {
                out_inh[i] = (l0_act >= sat_thr && l0_sp && l0_sp[i] > 0) ? int16_t(36) : int16_t(0);
                out_fac[i] = 28; // Contrast-gain facilitation (caller applies ONLY where input > 0!)
            } else {
                int32_t inh = (tsp[i] > 0 ? 125 : 0) + (static_cast<int32_t>(tca[i]) >> 1) +
                              (any_ct_spot ? 96 : 0);
                out_inh[i] = static_cast<int16_t>(std::min<int32_t>(360, inh));
                out_fac[i] = 0;
            }
        }
    }

    // Helper: apply strictly shunting GABA_A inhibition & contrast-gain facilitation onto an input drive buffer
    static inline void gate_drive(int16_t drive[kN],
                                  const int16_t inh[kN],
                                  const int16_t fac[kN]) noexcept {
        for (int i = 0; i < kN; ++i) {
            if (drive[i] > 0) {
                int32_t v = static_cast<int32_t>(drive[i]) + static_cast<int32_t>(fac[i]) - static_cast<int32_t>(inh[i]);
                drive[i] = (v > 0) ? static_cast<int16_t>(std::min<int32_t>(260, v)) : int16_t(0);
            } else if (drive[i] < 0) {
                int32_t mag = -static_cast<int32_t>(drive[i]) + static_cast<int32_t>(fac[i]) - static_cast<int32_t>(inh[i]);
                drive[i] = (mag > 0) ? static_cast<int16_t>(-std::min<int32_t>(260, mag)) : int16_t(0);
            }
        }
    }

private:
    AlignedBuffer<int8_t> in_a_;
    AlignedBuffer<int8_t> in_d_;
};

} // namespace b4v1
