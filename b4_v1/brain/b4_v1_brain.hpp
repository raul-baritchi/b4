#pragma once

#include "../core/fib_geometry.hpp"
#include "../core/fib_pyramid.hpp"
#include "../core/fib_trn.hpp"
#include "../core/cassini_carpet.hpp"
#include "../core/laminar_neocortex.hpp"
#include "../core/executive_bg_sys2.hpp"
#include "../core/visual_hierarchy.hpp"
#include "../core/language_cortex_v1.hpp"
#include "../core/scalable_neocortex.hpp"
#include "../core/topo_atlas.hpp"
#include "../core/thalamo_a1.hpp"
#include "../core/circadian_sleep.hpp"
#include "../core/hippocampus_v1.hpp"
#include "../core/nautilus_ganglia.hpp"
#include "../sensory/fib_retina.hpp"
#include "../sensory/helical_cochlea_wasapi.hpp"
#include "../motor/inverse_cochlear_wasapi.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace b4v1 {

// ============================================================================
//  Pulvinar13:
//    Trans-Thalamic Higher-Order Standing-Wave Resonant Tuner (`F_7 = 13` Pulvinar + `13` TRN_Pulv
//    uniform B4 AVX2 neurons = 26 n)!
//    - Bridges wide Visual Apex (`pyr_vis L4 = 233` + `VisualHelix34`), Auditory Pyramid (`L2 = 89`
//      + `L6 = 13`), and Superior Colliculus (`SC = 89`) WITHOUT narrowing cortex into a bottleneck.
//    - Lateral `BG (GPi / D1-Go / STN-Stop) -> trn_pulv (13)` "guitar fretboard" shunts competing
//      off-mode channels while disinhibiting the winning cross-modal resonant mode(s).
//    - `20 ms` Bayesian distal standing-wave echo cavity (`w_dist * 2^leak_v_shift = 20 * 4 = 80 < 90`,
//      mathematically 0 hallucinations in silence!) locks constructive Vis <-> Aud collisions and
//      synchronizes `DualNautilus` (`naut_vis <-> naut_aud`) + `TRN_vis/aud` L6 attention spotlight!
// ============================================================================
class Pulvinar13 {
public:
    static constexpr int kN      = 13; // F_7 PRIME
    static constexpr int kEchoMs = 20; // ~50 Hz Gamma / 25 Hz Beta standing-wave cavity

    NeuronParams     params;
    NeuronParams     p_trn;
    RetinotopicLayer layer;
    RetinotopicLayer trn_pulv;

    bool     bg_trn_tuning_enabled = true; // Causal ablation toggle (tested in T55!)
    bool     cross_modal_lock      = false;
    int32_t  resonant_lock_q8      = 0;
    int32_t  active_modes          = 0;
    uint64_t total_spikes          = 0;
    uint64_t total_cross_locks     = 0;
    uint64_t total_trn_shunts      = 0;

    Pulvinar13() : layer(kN, 1, 90), trn_pulv(kN, 1, 80) {
        // Pulvinar relay neurons: Bayesian distal inequality `10 * (1 << 3) = 80 < 90` -> 0 hallucinations!
        params.base_theta     = 90;
        params.w_prox         = 85;
        params.w_dist         = 10;
        params.delta_ca       = 40;
        params.leak_v_shift   = 3;
        params.leak_ca_shift  = 5;
        params.weber_shift    = 3;
        params.ca_theta_shift = 3;

        // Lateral GABAergic Pulvinar-sector TRN ("guitar fretboard"): fast 1-tick shunting response!
        p_trn.base_theta      = 80;
        p_trn.w_prox          = 95;
        p_trn.w_dist          = 0;
        p_trn.delta_ca        = 10;
        p_trn.leak_v_shift    = 2;
        p_trn.leak_ca_shift   = 5;
        p_trn.weber_shift     = 4;
        p_trn.ca_theta_shift  = 5;

        in_a_.resize(kN, 0);
        in_d_.resize(kN, 0);
        trn_in_.resize(kN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return layer.count + trn_pulv.count;
    }

    void reset() noexcept {
        layer.reset(params.base_theta);
        trn_pulv.reset(p_trn.base_theta);
        std::memset(echo_ring_, 0, sizeof(echo_ring_));
        echo_ptr_         = 0;
        cross_modal_lock  = false;
        resonant_lock_q8  = 0;
        active_modes      = 0;
        total_spikes      = 0;
        total_cross_locks = 0;
        total_trn_shunts  = 0;
    }

    // Step Pulvinar from Visual Apex (233), Auditory Pyramid L2(89)+L6(13), SC WHERE (89),
    // optional VisualHelix34 (34), and executive BG (STN-Stop / D1-Go) + VLPO sleep state.
    void step(const int8_t* vis_apex_233,
              const int8_t* aud_mid_89,
              const int8_t* aud_apex_13,
              const int8_t* sc_89,
              bool use_avx2 = true,
              const int8_t* vhelix_34 = nullptr,
              bool bg_stn_stop = false,
              bool bg_d1_go = false,
              bool is_sleeping = false) noexcept {
        int32_t vis_bin[kN]{};
        int32_t vh_bin[kN]{};
        int32_t aud_bin[kN]{};
        int32_t sc_bin[kN]{};

        if (vis_apex_233) {
            for (int i = 0; i < 233; ++i) if (vis_apex_233[i] != 0) ++vis_bin[i % kN];
        }
        if (vhelix_34) {
            for (int i = 0; i < 34; ++i) if (vhelix_34[i] > 0) ++vh_bin[i % kN];
        }
        if (aud_mid_89) {
            for (int i = 0; i < 89; ++i) if (aud_mid_89[i] != 0) ++aud_bin[i % kN];
        }
        if (sc_89) {
            for (int s = 0; s < 89; ++s) if (sc_89[s] > 0) ++sc_bin[s % kN];
        }

        int32_t drv[kN]{};
        bool    has_vis[kN]{};
        bool    has_aud[kN]{};
        int32_t peak_drv = 0;
        for (int h = 0; h < kN; ++h) {
            const bool hv = (vis_bin[h] > 0 || vh_bin[h] > 0);
            const bool ha = (aud_bin[h] > 0 || (aud_apex_13 && aud_apex_13[h] != 0));
            has_vis[h] = hv;
            has_aud[h] = ha;
            int32_t dv = std::min<int32_t>(110, vis_bin[h] * 32 + vh_bin[h] * 26);
            int32_t da = std::min<int32_t>(85,  aud_bin[h] * 28);
            int32_t ds = std::min<int32_t>(90,  sc_bin[h]  * 45);
            int32_t xb = (hv && ha) ? 24 : 0; // Constructive cross-modal coincidence
            drv[h] = dv + da + ds + xb;
            int32_t cmp = drv[h] + ((aud_apex_13 && aud_apex_13[h] != 0) ? 45 : 0);
            if (cmp > peak_drv) peak_drv = cmp;
        }

        // 1. Executive BG -> TRN_Pulv lateral "guitar fretboard" shunting
        int8_t* tin = trn_in_.data();
        const int32_t wta_thr = (peak_drv * (bg_d1_go ? 4 : 3)) >> 3; // 50% (D1-Go) or 37.5% of peak
        for (int h = 0; h < kN; ++h) {
            if (bg_stn_stop || is_sleeping) {
                tin[h] = 1; // Global STN Hyperdirect Stop / VLPO sleep quench!
            } else if (bg_trn_tuning_enabled && peak_drv >= 70) {
                int32_t cmp = drv[h] + ((aud_apex_13 && aud_apex_13[h] != 0) ? 45 : 0);
                tin[h] = (cmp < wta_thr) ? int8_t(1) : int8_t(0);
            } else {
                tin[h] = 0;
            }
        }
        if (use_avx2) trn_pulv.step_avx2(p_trn, tin, nullptr, nullptr);
        else          trn_pulv.step_scalar(p_trn, tin, nullptr, nullptr);

        // 2. Pulvinar13 relay step with TRN shunting + 20 ms Bayesian distal standing-wave echo
        int16_t* vp = layer.v_pos.data();
        int16_t* vn = layer.v_neg.data();
        int8_t*  pa = in_a_.data();
        int8_t*  pd = in_d_.data();
        const int rd = echo_ptr_;

        for (int h = 0; h < kN; ++h) {
            if (trn_pulv.spike[h] > 0) {
                // GABAergic shunting collapses off-mode / STN-stopped channel cleanly (0 positive or negative spikes)
                vp[h] = 0;
                vn[h] = 0;
                pa[h] = 0;
                pd[h] = 0;
                ++total_trn_shunts;
            } else {
                pa[h] = (aud_apex_13 && aud_apex_13[h] != 0) ? int8_t(1) : int8_t(0);
                pd[h] = (bg_trn_tuning_enabled && echo_ring_[rd][h] > 0) ? int8_t(1) : int8_t(0);
                if (drv[h] > 0) {
                    vp[h] = RetinotopicLayer::sat_add_i16(vp[h], static_cast<int16_t>(std::min<int32_t>(220, drv[h])));
                }
            }
        }
        if (use_avx2) layer.step_avx2(params, pa, nullptr, pd);
        else          layer.step_scalar(params, pa, nullptr, pd);

        // 3. Record echo ring & compute pure-integer Cross-Modal Resonant Lock telemetry
        int32_t act = 0;
        int32_t xlock_cnt = 0;
        for (int h = 0; h < kN; ++h) {
            const bool sp = (layer.spike[h] > 0);
            echo_ring_[echo_ptr_][h] = (sp && !bg_stn_stop && !is_sleeping) ? int8_t(1) : int8_t(0);
            if (sp) {
                ++act;
                ++total_spikes;
                if (has_vis[h] && has_aud[h]) ++xlock_cnt;
            }
        }
        if (bg_stn_stop || is_sleeping) {
            std::memset(echo_ring_, 0, sizeof(echo_ring_));
        }
        echo_ptr_ = (echo_ptr_ + 1) % kEchoMs;

        active_modes     = act;
        cross_modal_lock = (xlock_cnt > 0);
        if (cross_modal_lock) ++total_cross_locks;
        const int32_t tgt = cross_modal_lock ? std::min<int32_t>(255, 110 + xlock_cnt * 30) : 0;
        resonant_lock_q8 += (tgt - resonant_lock_q8) >> (cross_modal_lock ? 2 : 4);
    }

private:
    AlignedBuffer<int8_t> in_a_;
    AlignedBuffer<int8_t> in_d_;
    AlignedBuffer<int8_t> trn_in_;
    int8_t                echo_ring_[kEchoMs][kN]{};
    int                   echo_ptr_ = 0;
};

// ============================================================================
//  MotorSeqBridge233:
//    Local Fibonacci Temporal Ca2+ Sequence Memory on `L0_motor (233)` (Exp 1 & Exp 7C)!
//    - Sparse Fibonacci parastichy + Cassini hops (`kFan = 21` per motor node -> 4,893 synapses)
//    - Learns asymmetric temporal transitions `prev_ca(t - 15..35 ms) -> cur_spike(t)` so the
//      brain can naturally chain practiced syllables/diphthongs (e.g., `'A' -> 'I'`, `'S' -> 'A'`)!
// ============================================================================
class MotorSeqBridge233 {
public:
    static constexpr int kN   = CochlearHelixGeom::kN; // 233
    static constexpr int kFan = 21;                    // F_8

    std::vector<int16_t> src_idx;
    std::vector<uint8_t> w_q8;
    int32_t              trace_q8[kN]{}; // Delayed presynaptic Ca2+ eligibility trace (~24 ms)
    uint64_t             seq_ltp = 0;

    MotorSeqBridge233() { init(); }

    void init() {
        src_idx.resize(static_cast<size_t>(kN) * kFan);
        w_q8.assign(static_cast<size_t>(kN) * kFan, 0);
        const int stride = FibConsts::cassini_stride(kN);    // 144
        const int conj   = FibConsts::cassini_conjugate(kN); // 89
        for (int j = 0; j < kN; ++j) {
            int base = (j * stride) % kN;
            for (int k = 0; k < kFan; ++k) {
                int s = (base + k * conj + ((k * (k + 1)) >> 1)) % kN;
                if (s == j) s = (s + 13) % kN; // Exclude self-loop so sequences advance forward!
                src_idx[static_cast<size_t>(j) * kFan + k] = static_cast<int16_t>(s);
            }
        }
        reset_trace();
        seq_ltp = 0;
    }

    void reset_trace() noexcept { std::memset(trace_q8, 0, sizeof(trace_q8)); }
    size_t total_synapses() const noexcept { return src_idx.size(); }

    // Update delayed eligibility trace + learn asymmetric `trace(t-dt) -> cur_spike(t)` when enabled!
    void step_and_learn(const int8_t* cur_sp, bool learn_on) noexcept {
        if (learn_on && cur_sp) {
            for (int j = 0; j < kN; ++j) {
                if (cur_sp[j] <= 0) continue;
                const size_t off = static_cast<size_t>(j) * kFan;
                for (int k = 0; k < kFan; ++k) {
                    int s = src_idx[off + k];
                    // Only strengthen transitions from RECENTLY ACTIVE DIFFERENT nodes (non-self!);
                    // Apply gentle competitive heterosynaptic LTD on inactive precursors to prevent 24h saturation!
                    uint8_t& w = w_q8[off + k];
                    if (trace_q8[s] >= 48 && cur_sp[s] == 0) {
                        if (w < 240) { w = static_cast<uint8_t>(std::min<int>(240, w + 14)); ++seq_ltp; }
                    } else if (trace_q8[s] < 16 && w > 0) {
                        w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - 2));
                    }
                }
            }
        }
        // Decay eligibility trace (~24 ms) and refresh from current spikes
        for (int i = 0; i < kN; ++i) {
            trace_q8[i] -= (trace_q8[i] + 23) >> 4;
            if (cur_sp && cur_sp[i] > 0) {
                trace_q8[i] = std::min<int32_t>(255, trace_q8[i] + 95);
            }
        }
    }

    // Biological Synaptic SHY Downscaling during VLPO sleep (prevents wideband vocal chatter over 10h+ runs!)
    void sleep_downscale(uint8_t step_down = 1) noexcept {
        for (uint8_t& w : w_q8) {
            if (w > 180) {
                w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - static_cast<int>(step_down) - 1));
            } else if (w > 0) {
                w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - static_cast<int>(step_down)));
            }
        }
    }

    // Project predicted next-syllable motor drive from current trace!
    void predict_next(int16_t out_drive[kN]) const noexcept {
        int32_t raw[kN]{};
        int32_t peak = 0;
        for (int j = 0; j < kN; ++j) {
            const size_t off = static_cast<size_t>(j) * kFan;
            int32_t acc = 0;
            for (int k = 0; k < kFan; ++k) {
                uint8_t w = w_q8[off + k];
                if (w > 40 && trace_q8[src_idx[off + k]] >= 48) acc += w;
            }
            raw[j] = acc;
            if (acc > peak) peak = acc;
        }
        if (peak < 80) {
            std::memset(out_drive, 0, sizeof(int16_t) * kN);
            return;
        }
        const int32_t thr  = (peak * 36) >> 7;
        const int32_t span = std::max<int32_t>(1, peak - thr);
        for (int j = 0; j < kN; ++j) {
            int32_t v = raw[j] - thr;
            out_drive[j] = (v > 0) ? static_cast<int16_t>(std::min<int32_t>(175, (v * 170) / span)) : int16_t(0);
        }
    }
};

// ============================================================================
//  SelfBabbleCalibrator (`466 n` uniform B4 AVX2 + `9,786` Cassini synapses):
//    Closes the Infant Audiomotor Babbling Loop WITHOUT speaker-mic parrot feedback!
//      - `reaff_ear` (`233 n`): unmuted acoustic reafference heard ONLY while `vocal.is_speaking()`
//      - `reaff_err` (`233 n`, bipolar B4!): compares actual heard reafference (`v_pos`) against
//        motor efference copy (`vocal.tract_coupled_q8` on `v_neg`) -> `+1` / `-1` / `0`!
//      - `aud_to_motor_cal` (`CassiniBridge<233, 233, 21>`): autonomously learns the inverse
//        acoustic-to-motor map (`reaff_ear <-> vocal.motor_tract`) during spontaneous babbling!
// ============================================================================
class SelfBabbleCalibrator {
public:
    static constexpr int kN = CochlearHelixGeom::kN; // 233

    NeuronParams                p_ear;
    NeuronParams                p_err;
    RetinotopicLayer            reaff_ear;        // 233 n: acoustic reafference during self-vocalization
    RetinotopicLayer            reaff_err;        // 233 n: bipolar error (heard - efference_copy)
    CassiniBridge<kN, kN, 21>   aud_to_motor_cal; // 9,786 plastic synapses: heard sound -> motor tract!

    int      last_reaff_sp   = 0;
    int      last_err_pos_sp = 0;
    int      last_err_neg_sp = 0;
    uint64_t total_reaff_sp  = 0;
    uint64_t total_cal_ticks = 0;

    SelfBabbleCalibrator()
        : reaff_ear(kN, 1, 96),
          reaff_err(kN, 1, 95) {
        p_ear.base_theta     = 96;
        p_ear.w_prox         = 0;
        p_ear.w_dist         = 0;
        p_ear.delta_ca       = 40;
        p_ear.leak_v_shift   = 3;
        p_ear.leak_ca_shift  = 5;
        p_ear.weber_shift    = 4;
        p_ear.ca_theta_shift = 3;

        p_err.base_theta     = 95;
        p_err.w_prox         = 0;
        p_err.w_dist         = 0;
        p_err.delta_ca       = 36;
        p_err.leak_v_shift   = 2;
        p_err.leak_ca_shift  = 4;
        p_err.weber_shift    = 4;
        p_err.ca_theta_shift = 3;
        reset();
    }

    size_t total_neurons() const noexcept { return reaff_ear.count + reaff_err.count; }
    size_t total_synapses() const noexcept { return aud_to_motor_cal.total_synapses(); }

    void reset_activity() noexcept {
        reaff_ear.reset(p_ear.base_theta);
        reaff_err.reset(p_err.base_theta);
        last_reaff_sp   = 0;
        last_err_pos_sp = 0;
        last_err_neg_sp = 0;
    }

    void reset() noexcept {
        reset_activity();
        aud_to_motor_cal.init();
        total_reaff_sp  = 0;
        total_cal_ticks = 0;
    }

    // Step 1 ms of closed-loop audiomotor self-monitoring & inverse babbling calibration!
    void step(const HelicalFrame& aud_frame,
              const InverseCochlearVocal& vocal,
              bool in_self_babble,
              bool allow_learn,
              bool use_avx2 = true) noexcept {
        int16_t* evp = reaff_ear.v_pos.data();
        if (in_self_babble) {
            int32_t gsum = 0;
            for (int i = 0; i < kN; ++i) gsum += aud_frame.tract_env[i];
            const int32_t gmean = gsum / kN;
            for (int i = 0; i < kN; ++i) {
                int32_t v = aud_frame.tract_env[i] - gmean;
                if (v >= 12) {
                    evp[i] = RetinotopicLayer::sat_add_i16(evp[i], static_cast<int16_t>(std::min<int32_t>(185, v * 2)));
                }
            }
        }
        if (use_avx2) reaff_ear.step_avx2(p_ear, nullptr, nullptr, nullptr);
        else          reaff_ear.step_scalar(p_ear, nullptr, nullptr, nullptr);

        int16_t* rvp = reaff_err.v_pos.data();
        int16_t* rvn = reaff_err.v_neg.data();
        if (in_self_babble) {
            for (int i = 0; i < kN; ++i) {
                if (reaff_ear.spike[i] > 0) {
                    rvp[i] = RetinotopicLayer::sat_add_i16(rvp[i], 140);
                }
                int32_t eff_copy = std::min<int32_t>(145, vocal.tract_coupled_q8[i]);
                if (eff_copy >= 24) {
                    rvn[i] = RetinotopicLayer::sat_add_i16(rvn[i], static_cast<int16_t>(eff_copy));
                }
            }
        }
        if (use_avx2) reaff_err.step_avx2(p_err, nullptr, nullptr, nullptr);
        else          reaff_err.step_scalar(p_err, nullptr, nullptr, nullptr);

        int rsp = 0, ep = 0, en = 0;
        for (int i = 0; i < kN; ++i) {
            if (reaff_ear.spike[i] > 0) ++rsp;
            if (reaff_err.spike[i] > 0) ++ep;
            else if (reaff_err.spike[i] < 0) ++en;
        }
        last_reaff_sp   = rsp;
        last_err_pos_sp = ep;
        last_err_neg_sp = en;
        total_reaff_sp += static_cast<uint64_t>(rsp);

        if (in_self_babble && allow_learn && rsp > 0) {
            ++total_cal_ticks;
            aud_to_motor_cal.learn_gated(reaff_ear.ca.data(), reaff_ear.spike.data(),
                                         vocal.motor_tract.ca.data(), vocal.motor_tract.spike.data(), true);
        }
    }
};

// ============================================================================
//  B4v1Brain:
//    The COMPLETE Unified B4 v1.0 Autonomous Multimodal Brain!
//    Unifies ALL 8 verified laboratory discoveries:
//      1. Stereo Fibonacci Retina `F_17 = 1597` (Dual Streams: Ventral Parvo/Konio + Dorsal Magno/Stereo)
//      2. Stereo Helical Cochlea `F_13 = 233, F_oct = 34` + Licklider F0 + Whistle Detector + CN->SOC->IC
//      3. Superior Colliculus `SC (89)` pure-coincidence WHERE gate (Magno+Near x Audio -> 0 false LTP!)
//      4. Closed-Loop Briggs & Usrey `TRN_vis (1597)` & `TRN_aud (233)` with REAL L6 spotlight & 1:1 corollary!
//      5. Dual Fibonacci Pyramids (`VisualPyramid1597` T3 Gamma 40 Hz + `AuditoryPyramid233` T2/T3)
//      6. `Pulvinar13` (`F_7 = 13`) Trans-Thalamic Routing Hub + `WHAT (233)` Cassini O(N) Associative Sheet
//      7. `MotorSeqBridge233` local temporal Ca2+ sequence chaining (`'A' -> 'I'`, `'S' -> 'A'`)
//      8. `Spt` Turn-Taking (Speech + Whistles!) + Cerebellar Theta Smoother + `InverseCochlearVocal` + `PAG34`
// ============================================================================
class B4v1Brain {
public:
    static constexpr int kVisN   = FibRetina1597::kN;       // 1597 (F_17 PRIME)
    static constexpr int kAudN   = CochlearHelixGeom::kN;   // 233  (F_13 PRIME)
    static constexpr int kPitchN = CochlearHelixGeom::kPitchN; // 68
    static constexpr int kSCN    = FibRetina1597::kSCN;     // 89   (F_11 PRIME)
    static constexpr int kWhatN  = 233;                     // F_13 PRIME

    // 1. Sensory & Lower CNS (Prewired)
    FibRetina1597     retina;
    HelicalCochlea    cochlea;
    AuditoryBrainstem brainstem;
    NeuronParams      p_sc;
    RetinotopicLayer  sc; // Superior Colliculus WHERE coincidence gate (89 n)

    // 2. Closed-Loop Thalamic Reticular Nuclei + LGN/Konio->Parvo/4x-Fovea V1 + Pulvinar Hub
    ClosedLoopTRN<kVisN> trn_vis;
    ClosedLoopTRN<kAudN> trn_aud;
    VisualThalamoV1      thalamo_v1;   // 8,417 n: LGN Magno L/R + Konio(144)->Parvo(377) + 4x Foveal V1 + V1 L6!
    VisualHelix34        visual_helix; //    34 n: Scale-invariant Log-Polar Retinal Hologram (isomorphic to F_oct=34!)
    ThalamoA1            thalamo_a1;   // 1,733 n: MGB Magno + Konio(34)->Parvo(233) + 4x A1 STRF + EE/EI + A1 L6!
    Pulvinar13           pulvinar;

    // 3. Sensory Fibonacci Pyramids + Higher Visual Streams (`V2 Stripes + Dorsal MT + Ventral V4/IT + LIP`)!
    VisualPyramid1597  pyr_vis;
    AuditoryPyramid233 pyr_aud;
    VisualHierarchyV1  vis_hier;

    // 4. TRUE DUAL-HEMISPHERE LAMINAR NEOCORTEX (`L4 / L2-3 / L5 / L6`) + CASSINI CORPUS CALLOSUM
    //    + SCALABLE 6-LAYER MULTI-CORE NEOCORTEX SHEET (`164,352` uniform AVX2 n + `TileSleep`)!
    //      - `hemi_L` (Left Hemisphere: Right visual hemifield + Speech/Vocal dominance -> Spt!)
    //      - `hemi_R` (Right Hemisphere: Left visual hemifield + Prosody/Depth/Spatial dominance!)
    //      - `callosum` (`CorpusCallosum<233>`: 6 ms axonal delay + Cassini O(N) commissure!)
    //      - `neocortex` (`ScalableNeocortex6L`: 64x64 6-layer multi-core cortical sheet + 82,139 Cassini syn!)
    LaminarSheet<kWhatN>           hemi_L;
    LaminarSheet<kWhatN>           hemi_R;
    CorpusCallosum<kWhatN>         callosum;
    ScalableNeocortex6L            neocortex;
    CassiniCarpet<kWhatN>          what_carpet;
    CassiniBridge<kWhatN, kWhatN>  vis_what_bridge;    // Vis Apex L4(233) <-> WHAT(233)
    CassiniBridge<kAudN,  kWhatN>  aud_what_bridge;    // Aud Tract L0(233) <-> WHAT(233)
    CassiniBridge<kPitchN, kWhatN> src_what_bridge;    // Aud Source L0(68) <-> WHAT(233)
    CassiniBridge<89,     kWhatN>  aud_l2_what_bridge; // Aud Pyramid L2(89) <-> WHAT(233)
    CassiniBridge<kAudN, VisualHelix34::kN, 21> vhelix_aud_bridge; // Aud Tract(233) <-> Scale-Invariant VisualHelix34(34)!

    // 5. FULL EXECUTIVE BASAL GANGLIA (D1-Go/D2-NoGo + Motor-D1 + Tonic GPi/SNr + STN Stop)
    //    + SYSTEM II CORTEX & NEURAL EPISTEMIC CURIOSITY (Larkum BAC + L6_WM + MD + TRN_PFC + ACC + FEF + LC-NE)
    //    + HICKOK & POEPPEL LANGUAGE CORTEX (Wernicke pSTG 610 + Broca BA44 377 + Broca BA45 89)!
    BasalGangliaV1       bg;
    System2EpistemicV1   sys2;
    LanguageCortexV1     lang;
    CircadianSleepV1     circadian; // 102 n: 100% sensor-driven SCN <-> VLPO sleep-wake flip-flop + theta memory!
    HippocampusV1        hipp;      // 1,686 n: EC(233)->DG(610)->CA3(377)->CA1(2x233) + VLPO SWR Sleep Replay!
    DualNautilusCoupler  nautilus;  // 5,550 n: Coupled Visual <-> Auditory 5-chamber Nautilus Spirals + Cross-Siphuncle!

    // 6. 100% NEURONAL Working Memory (`wm_tract/wm_source`), Sensorimotor Mirror (`Spt`),
    //    Premotor/Cerebellar Circuit (`pm_tract + pm_inh_tract`, `pm_source + pm_inh_source`),
    //    Temporal Sequence Bridge, Inverse Vocalizer & `PAG34`!
    NeuronParams         p_wm;
    NeuronParams         p_spt;
    NeuronParams         p_pm;
    NeuronParams         p_pm_cons;     // Fast Gamma (20-40 ms) Consonant Attack / Fricative / Burst premotor!
    NeuronParams         p_pm_inh;

    RetinotopicLayer     wm_tract;      // 233 n: Ca2+ (~128 ms) working memory
    RetinotopicLayer     wm_source;     //  68 n: Ca2+ (~128 ms) pitch working memory
    RetinotopicLayer     spt_tract;     // 233 n: Area Spt sensorimotor mirror
    RetinotopicLayer     spt_source;    //  68 n: Area Spt pitch mirror
    RetinotopicLayer     pm_tract;      // 233 n: Slow Theta (~32 ms) Vocalic / Rhythm premotor!
    RetinotopicLayer     pm_cons;       // 233 n: Fast Gamma (~4 ms) Consonant / Onset / Fricative premotor!
    RetinotopicLayer     pm_inh_tract;  // 233 n: Local basket/chandelier inhibitory peak-competition interneurons!
    RetinotopicLayer     pm_source;     //  68 n: Premotor pitch smoother
    RetinotopicLayer     pm_inh_source; //  68 n: Global WTA inhibitory pitch interneurons!
    MotorSeqBridge233    motor_seq;
    InverseCochlearVocal vocal;
    PAG34                pag;
    ArticulatoryGanglion art_ganglion; // 89 n: 34 Konio phase cores + 55 Parvo place/manner satellites!
    SelfBabbleCalibrator babble_cal;   // 466 n + 9,786 syn: closed-loop infant self-hearing calibration!

    // Ordered Temporal Working-Memory Buffer (preserves C -> V chronological sequence, e.g. 'S' THEN 'A',
    // preventing consonants and vowels from smearing simultaneously on top of each other!)
    static constexpr int kWmSeqCap = 240; // Up to 240 ms syllable echo in exact chronological order
    struct WmSeqFrame {
        int8_t  tract_sp[kAudN]{};
        int8_t  delta_sp[kAudN]{};
        int8_t  src_sp[kPitchN]{};
        uint8_t unvoiced_breath = 0;
    };
    std::vector<WmSeqFrame> wm_seq_buf;
    int  wm_rec_len   = 0;
    int  wm_play_pos  = 0;
    bool wm_replaying = false;
    bool was_ext_hearing_ = false;

    // Aligned AVX2 spike-routing buffers for pure-neuronal inhibitory/excitatory connections
    b4::AlignedBuffer<int8_t> spt_gpi_inh_t_;
    b4::AlignedBuffer<int8_t> spt_gpi_inh_s_;
    b4::AlignedBuffer<int8_t> pm_lat_inh_t_;
    b4::AlignedBuffer<int8_t> pm_lat_inh_s_;

    // Pure-tone whistle memory, Top-Down L6 Spotlight & Neuromodulation
    int      spt_tonal_hold_idx   = -1;
    int      spt_tonal_hold_ms    = 0;
    uint8_t  l6_vis_spot[kVisN]{};        // Real top-down L6 + MD spotlight onto TRN_vis!
    uint8_t  l6_aud_spot[kAudN]{};        // Real top-down L6 + MD spotlight onto TRN_aud!
    int32_t  aud_noise_floor_q8   = 0;
    int32_t  lc_ne_q8             = 0;    // Mirrored directly from 100% neuronal `sys2.lc_arousal_q8`!
    int32_t  loom_q8              = 0;
    int      self_echo_guard_ms   = 0;    // Acoustic room-reverb guard after speaking
    int      saccade_hold_ms      = 0;    // Saccade plasticity suppression window into BG D2-NoGo
    int      last_sc_binds            = 0;
    uint64_t total_sc_binds           = 0;
    uint64_t total_corticotectal_binds = 0;
    uint64_t tick_count               = 0;

    // Runtime feature switches
    bool     enable_learning           = true;
    bool     enable_wake_neocortex_ltp = true; // Set false only to isolate pure Hippocampus->Neocortex sleep consolidation!
    bool     enable_seq_learning       = true;
    bool     enable_mirror             = true;
    bool     enable_corollary          = true;
    bool     enable_l6_attention       = true;
    uint64_t total_sleep_consol_ltp    = 0;

    // Latest diagnostic buffers (for HUD / tests)
    int16_t  last_vis_binoc[kVisN]{};
    int16_t  last_sc_vis[kSCN]{};
    int16_t  last_sc_aud[kSCN]{};
    int16_t  last_trn_vis_inh[kVisN]{};
    int16_t  last_trn_vis_fac[kVisN]{};
    int16_t  last_trn_aud_inh[kAudN]{};
    int16_t  last_trn_aud_fac[kAudN]{};

    explicit B4v1Brain(int audio_fs = 48000)
        : cochlea(audio_fs),
          sc(kSCN, 1, 165),
          pyr_vis(PyrTopo::T3_MetaEffer, PyrGeomMode::Disk2D_Golden),
          pyr_aud(PyrTopo::T2_MultiLevel, PyrGeomMode::Helix1D_Mono),
          wm_tract(kAudN, 1, 105),
          wm_source(kPitchN, 1, 105),
          spt_tract(kAudN, 1, 108),
          spt_source(kPitchN, 1, 105),
          pm_tract(kAudN, 1, 105),
          pm_cons(kAudN, 1, 92),
          pm_inh_tract(kAudN, 1, 90),
          pm_source(kPitchN, 1, 105),
          pm_inh_source(kPitchN, 1, 90),
          vocal(audio_fs),
          wm_seq_buf(kWmSeqCap) {
        // Fundamental Temporal-Hemispheric Decussation (AST: Poeppel 2003 / Nespor 2003):
        //   Left  Hemisphere (`hemi_L`): Fast Gamma (20-40 ms) -> Consonants, rapid transitions & meaning!
        //   Right Hemisphere (`hemi_R`): Slow Theta (150-250 ms) -> Vowels, rhythm, prosody & punctuation!
        hemi_L.configure_gamma_fast();
        hemi_R.configure_theta_slow();
        // SC pure coincidence: single modality max V = 2*75 = 150 < 165 (0 false binds!),
        // A+V coincidence hits 225 > 165 immediately!
        p_sc.base_theta     = 165;
        p_sc.w_prox         = 75;
        p_sc.w_dist         = 75;
        p_sc.delta_ca       = 40;
        p_sc.leak_v_shift   = 1;
        p_sc.leak_ca_shift  = 5;
        p_sc.weber_shift    = 4;
        p_sc.ca_theta_shift = 3;

        // Working Memory (`wm_tract` / `wm_source`): slow Ca2+ decay (~128 ms, shift 7!) holds heard speech!
        p_wm.base_theta     = 105;
        p_wm.w_prox         = 85;
        p_wm.w_dist         = 75;
        p_wm.delta_ca       = 64;
        p_wm.leak_v_shift   = 4;
        p_wm.leak_ca_shift  = 7; // ~128 ms intracellular Ca2+ memory!
        p_wm.weber_shift    = 4;
        p_wm.ca_theta_shift = 4;

        p_spt.base_theta     = 105;
        p_spt.w_prox         = 140; // Strong proximal inhibition from GPi when external speaker talks!
        p_spt.w_dist         = 75;
        p_spt.delta_ca       = 40;
        p_spt.leak_v_shift   = 3;
        p_spt.leak_ca_shift  = 5;
        p_spt.weber_shift    = 3;
        p_spt.ca_theta_shift = 16;  // No rate compression -> preserves true formant ratios into pm_tract!

        // Premotor/Cerebellar Theta Smoother (`leak_v_shift = 5` -> ~32 ms temporal smoothing!)
        // Linear readout (`ca_theta_shift = 16`, `base_theta = 105`) preserves both F1 and F2 cleanly!
        p_pm.base_theta     = 105;
        p_pm.w_prox         = 60;  // Gentle basket sharpening (sculpts side-lobes without suppressing F1/F2 of 'O'!)
        p_pm.w_dist         = 60;
        p_pm.delta_ca       = 48;
        p_pm.leak_v_shift   = 5;
        p_pm.leak_ca_shift  = 5;
        p_pm.weber_shift    = 4;
        p_pm.ca_theta_shift = 16;

        // Fast Gamma Consonant Attack / Burst Premotor (`leak_v_shift = 2`, ~4 ms -> crisp 20-40 ms consonants!)
        p_pm_cons.base_theta     = 92;
        p_pm_cons.w_prox         = 75;
        p_pm_cons.w_dist         = 60;
        p_pm_cons.delta_ca       = 44;
        p_pm_cons.leak_v_shift   = 2;
        p_pm_cons.leak_ca_shift  = 4;
        p_pm_cons.weber_shift    = 4;
        p_pm_cons.ca_theta_shift = 4;

        // Fast Basket/Chandelier Inhibitory Interneurons (`pm_inh_tract` / `pm_inh_source`)
        p_pm_inh.base_theta     = 90;
        p_pm_inh.w_prox         = 85;
        p_pm_inh.w_dist         = 60;
        p_pm_inh.delta_ca       = 28;
        p_pm_inh.leak_v_shift   = 2;
        p_pm_inh.leak_ca_shift  = 4;
        p_pm_inh.weber_shift    = 4;
        p_pm_inh.ca_theta_shift = 4;

        spt_gpi_inh_t_.resize(kAudN, 0);
        spt_gpi_inh_s_.resize(kPitchN, 0);
        pm_lat_inh_t_.resize(kAudN, 0);
        pm_lat_inh_s_.resize(kPitchN, 0);

        // HelicalCochlea already applies sharp longitudinal contrast inhibition; avoid double-canceling in pyr_aud!
        pyr_aud.lateral_inh = false;
        reset();
    }

    size_t total_neurons() const noexcept {
        return retina.rgc[0].count + retina.rgc[1].count +
               retina.rgc_parvo[0].count + retina.rgc_parvo[1].count +
               retina.rgc_konio[0].count + retina.rgc_konio[1].count +
               retina.v1_depth.count + retina.v1_looming.count +
               cochlea.ic_pitch.count + brainstem.total_neurons() +
               cochlea.l0_source.count + cochlea.l0_tract.count + cochlea.l0_delta.count +
               sc.count + trn_vis.trn.count + trn_aud.trn.count +
               thalamo_v1.total_neurons() + visual_helix.total_neurons() + thalamo_a1.total_neurons() + pulvinar.total_neurons() +
               pyr_vis.total_neurons() + pyr_aud.total_neurons() + vis_hier.total_neurons() +
               hemi_L.total_neurons() + hemi_R.total_neurons() + callosum.total_neurons() +
               neocortex.total_neurons() +
               bg.total_neurons() + sys2.total_neurons() + lang.total_neurons() +
               circadian.total_neurons() + hipp.total_neurons() + nautilus.total_neurons() +
               what_carpet.layer.count +
               wm_tract.count + wm_source.count +
               spt_tract.count + spt_source.count +
               pm_tract.count + pm_cons.count + pm_inh_tract.count + pm_source.count + pm_inh_source.count +
               vocal.motor_source.count + vocal.motor_tract.count + pag.layer.count +
               art_ganglion.total_neurons() + babble_cal.total_neurons();
    }

    size_t total_plastic_synapses() const noexcept {
        return vis_what_bridge.total_synapses() +
               aud_what_bridge.total_synapses() +
               src_what_bridge.total_synapses() +
               aud_l2_what_bridge.total_synapses() +
               vhelix_aud_bridge.total_synapses() +
               callosum.total_synapses() +
               neocortex.total_synapses() +
               sys2.total_synapses() +
               vis_hier.total_synapses() +
               lang.total_synapses() +
               hipp.total_synapses() +
               nautilus.total_plastic_synapses() +
               motor_seq.total_synapses() +
               babble_cal.total_synapses();
    }

    void reset() noexcept {
        retina.reset();
        cochlea.reset();
        brainstem.reset();
        sc.reset(p_sc.base_theta);
        trn_vis.reset();
        trn_aud.reset();
        thalamo_v1.reset();
        visual_helix.reset();
        thalamo_a1.reset();
        pulvinar.reset();
        pyr_vis.reset();
        pyr_aud.reset();
        vis_hier.reset();
        hemi_L.reset();
        hemi_R.reset();
        callosum.reset();
        neocortex.reset();
        bg.reset();
        sys2.reset();
        lang.reset();
        circadian.reset();
        hipp.reset();
        nautilus.reset();
        total_sleep_consol_ltp = 0;
        what_carpet.reset();
        vhelix_aud_bridge.init();
        wm_tract.reset(p_wm.base_theta);
        wm_source.reset(p_wm.base_theta);
        spt_tract.reset(p_spt.base_theta);
        spt_source.reset(p_spt.base_theta);
        pm_tract.reset(p_pm.base_theta);
        pm_cons.reset(p_pm_cons.base_theta);
        pm_inh_tract.reset(p_pm_inh.base_theta);
        pm_source.reset(p_pm.base_theta);
        pm_inh_source.reset(p_pm_inh.base_theta);
        motor_seq.reset_trace();
        vocal.reset();
        pag.reset();
        art_ganglion.reset();
        babble_cal.reset_activity();
        wm_rec_len = 0;
        wm_play_pos = 0;
        wm_replaying = false;
        was_ext_hearing_ = false;
        spt_tonal_hold_idx = -1;
        spt_tonal_hold_ms  = 0;
        std::memset(l6_vis_spot, 0, sizeof(l6_vis_spot));
        std::memset(l6_aud_spot, 0, sizeof(l6_aud_spot));
        std::memset(last_vis_binoc, 0, sizeof(last_vis_binoc));
        std::memset(last_sc_vis, 0, sizeof(last_sc_vis));
        std::memset(last_sc_aud, 0, sizeof(last_sc_aud));
        std::memset(last_trn_vis_inh, 0, sizeof(last_trn_vis_inh));
        std::memset(last_trn_vis_fac, 0, sizeof(last_trn_vis_fac));
        std::memset(last_trn_aud_inh, 0, sizeof(last_trn_aud_inh));
        std::memset(last_trn_aud_fac, 0, sizeof(last_trn_aud_fac));
        aud_noise_floor_q8 = 0;
        lc_ne_q8 = 0;
        loom_q8 = 0;
        self_echo_guard_ms = 0;
        saccade_hold_ms = 0;
        last_sc_binds = 0;
        total_sc_binds = 0;
        total_corticotectal_binds = 0;
        tick_count = 0;
    }

    // Core 1000 Hz Unified Brain Tick (works identically for BGRA live hardware AND offline tests!)
    void step_tick_from_inputs(const int16_t* vis_drive_1597,
                               const int16_t* sc_vis_89,
                               const HelicalFrame& aud_frame,
                               int32_t rms_r_opt,
                               bool has_stereo_mic,
                               bool use_avx2 = true,
                               const HelicalFrame* aud_r_opt = nullptr) noexcept {
        // 1. EXACT TOPOGRAPHICALLY ALIGNED Closed-Loop L6 + 6L Sheet + MD Thalamus -> TRN Spotlight!
        //    ZERO arbitrary modulo (`i % 233`, `i & 255`) — every feedback signal returns to its EXACT `(x, y)`!
        const auto& atlas = FibTopoAtlas::instance();
        bool any_v_spot = false;
        bool any_a_spot = false;
        std::memset(l6_vis_spot, 0, sizeof(l6_vis_spot));
        std::memset(l6_aud_spot, 0, sizeof(l6_aud_spot));
        if (enable_l6_attention) {
            for (int i = 0; i < kVisN; ++i) {
                const int v2_i  = atlas.ret_to_v2[i];
                const int mac_i = atlas.ret_to_macro[i];
                const int md_i  = atlas.ret_to_md[i];
                const int sc_i  = atlas.ret_to_sc[i];
                const bool v1_l6 = (thalamo_v1.v1_l6_fb.spike[i] > 0 || thalamo_v1.v1_l6_fb.ca[i] >= 24);
                const bool ctx_l6 = (hemi_L.l6.spike[v2_i] > 0 || hemi_R.l6.spike[v2_i] > 0 ||
                                     hemi_L.l6.ca[v2_i] >= 24  || hemi_R.l6.ca[v2_i] >= 24  ||
                                     neocortex.l6_ct_map[mac_i] >= 48 ||
                                     sys2.md_sector_spot[md_i] != 0);
                if ((last_sc_binds > 0 && sc.spike[sc_i] > 0) ||
                    (v1_l6 && ctx_l6) ||
                    (ctx_l6 && sc.ca[sc_i] >= 28)) {
                    l6_vis_spot[i] = 1; any_v_spot = true;
                }
            }
            if (last_sc_binds > 0 || sys2.md_attn_active) {
                // Focus auditory TRN spotlight on cortical L6 + Pulvinar + MD attended channels,
                // PLUS bottom-up sensory capture for strong new speech formant peaks (`tract_env >= 90`)
                // so TRN_aud suppresses quiet background distractors without locking deaf onto a
                // previous vowel when a new syllable/word arrives!
                const int32_t cur_fl   = aud_noise_floor_q8 >> 8;
                const int32_t cur_thr  = cur_fl + (cur_fl >> 1) + 28;
                const bool    live_aud = (!vocal.is_speaking() && self_echo_guard_ms == 0 && aud_frame.total_rms > cur_thr);
                for (int i = 0; i < kAudN; ++i) {
                    bool l6_a = (hemi_L.l6.spike[i] > 0 || hemi_L.l6.ca[i] >= 24 ||
                                 sys2.md_sector_spot[atlas.v2_to_md[i]] != 0);
                    bool salient_new = (live_aud && aud_frame.tract_env[i] >= 90);
                    if (salient_new || (l6_a && cochlea.l0_tract.ca[i] >= 32)) {
                        l6_aud_spot[i] = 1; any_a_spot = true;
                    }
                }
            }
        }

        // 1b. 100% SENSOR-DRIVEN CIRCADIAN & SLEEP-WAKE FLIP-FLOP (`SCN <-> VLPO` -> TRN Gate!):
        //     Subcortical arousal pathways BYPASS cortical TRN so dawn blue light (`ipRGC ~480 nm`)
        //     or high-frequency sounds (`> 1.3 kHz`) trigger the SCN wake pulse even during deep sleep!
        const int32_t blue_mel_q8 = retina.compute_iprgc_blue_q8();
        int32_t hi_aud_q8 = 0;
        {
            const bool cur_echo = (vocal.is_speaking() || self_echo_guard_ms > 0);
            const int32_t cur_fl = aud_noise_floor_q8 >> 8;
            const int32_t cur_thr = cur_fl + (cur_fl >> 1) + 28;
            if (!cur_echo && aud_frame.total_rms > cur_thr) {
                int32_t hi_peak = 0;
                int32_t hi_sum  = 0;
                int32_t hi_cnt  = 0;
                for (int i = 135; i < kAudN; ++i) {
                    int32_t e = static_cast<int32_t>(aud_frame.tract_env[i]);
                    if (e > hi_peak) hi_peak = e;
                    hi_sum += e;
                    ++hi_cnt;
                }
                int32_t hi_avg = (hi_cnt > 0) ? (hi_sum / hi_cnt) : 0;
                hi_aud_q8 = std::min<int32_t>(255, (hi_peak * 2) + hi_avg);
                if (aud_frame.is_tonal && aud_frame.tonal_peak_idx >= 120) {
                    hi_aud_q8 = std::max<int32_t>(hi_aud_q8, 160);
                }
            }
        }
        int32_t ctx_act_cnt = 0;
        for (int i = 0; i < kWhatN; ++i) {
            if (hemi_L.l23.spike[i] > 0 || hemi_R.l23.spike[i] > 0 || what_carpet.layer.spike[i] > 0) {
                ++ctx_act_cnt;
            }
        }
        const int32_t cortical_act_q8 = std::min<int32_t>(255, ctx_act_cnt * 4);
        // Process-S Neural Saturation / Overload Pressure [0..255]:
        //   Combines Hippocampal CA3 fullness (0..128) + Cortical/Motor theta[i] saturation (0..128)
        //   so an overtired infant brain naturally initiates a restorative daytime nap (Process S > SCN)!
        int32_t overload_q8 = 0;
        {
            const int32_t ca3_load = std::min<int32_t>(128, (hipp.ca3_primed_count * 128) / 110);
            int32_t sat_cnt = 0;
            int32_t sat_tot = 0;
            auto count_sat = [&](const RetinotopicLayer& L, int16_t base_th) noexcept {
                const int16_t* th = L.theta.data();
                const size_t   n  = L.count;
                for (size_t i = 0; i < n; ++i) {
                    int32_t d = static_cast<int32_t>(th[i]) - static_cast<int32_t>(base_th);
                    if (d <= -12 || d >= 12) ++sat_cnt;
                }
                sat_tot += static_cast<int32_t>(n);
            };
            count_sat(pm_tract,          p_pm.base_theta);
            count_sat(spt_tract,         p_spt.base_theta);
            count_sat(what_carpet.layer, what_carpet.params.base_theta);
            count_sat(hemi_L.l23,        hemi_L.p_l23.base_theta);
            count_sat(hemi_R.l23,        hemi_R.p_l23.base_theta);
            count_sat(lang.wernicke,     lang.p_wern.base_theta);
            count_sat(lang.ba44,         lang.p_ba44.base_theta);
            const int32_t th_load = (sat_tot > 0) ? std::min<int32_t>(128, (sat_cnt * 160) / sat_tot) : 0;
            overload_q8 = std::min<int32_t>(255, ca3_load + th_load);
        }
        circadian.step(blue_mel_q8, hi_aud_q8, cortical_act_q8, use_avx2, overload_q8);

        // 2. Thalamic Reticular Nuclei (`TRN_vis` & `TRN_aud` w/ exact topographic L6 spotlight, 1:1 corollary
        //    & VLPO nightfall sensory sleep gate!)
        //    Covert global distractor suppression on `TRN_vis` engages when cross-modal `SC` locks attention
        //    (so newly appearing visual shapes are never blinded before V1 L6 adapts, while `thalamo_v1` always
        //    receives 1:1 V1 L6 center-facilitation and `l6_vis_spot` tracks the exact topographic return!).
        const bool trn_vis_covert = any_v_spot && (last_sc_binds > 0) && !circadian.is_sleeping;
        trn_vis.step(thalamo_v1.v1_bino_l4.spike.data(),
                     trn_vis_covert ? l6_vis_spot : nullptr, trn_vis_covert, nullptr,
                     last_trn_vis_inh, last_trn_vis_fac, use_avx2, circadian.vlpo_sleep_gate_q8);
        const int32_t* cor_ptr = enable_corollary ? vocal.tract_coupled_q8 : nullptr;
        trn_aud.step(cochlea.l0_tract.spike.data(),
                     (any_a_spot && !circadian.is_sleeping) ? l6_aud_spot : nullptr,
                     any_a_spot && !circadian.is_sleeping, cor_ptr,
                     last_trn_aud_inh, last_trn_aud_fac, use_avx2, circadian.vlpo_sleep_gate_q8);

        // 3. True LGN (Magno L/R + Konio(144)->Parvo(377)) -> Binocular V1 + 4x Foveal Orientations + V1 L6!
        //    Then TRN-gated binocular drive -> VisualPyramid1597 (T3 Meta-Efference Gamma 40 Hz)!
        int16_t gated_vis[kVisN]{};
        int32_t vis_energy = 0;
        if (vis_drive_1597) {
            std::memcpy(gated_vis, vis_drive_1597, sizeof(gated_vis));
            ClosedLoopTRN<kVisN>::gate_drive(gated_vis, last_trn_vis_inh, last_trn_vis_fac);
            for (int i = 0; i < kVisN; ++i) vis_energy += (gated_vis[i] >= 0 ? gated_vis[i] : -gated_vis[i]);
        }
        // Step ocular-segregated LGN + Konio->Parvo + 4x Fovea V1 (using BGRA pathways when active, else vis_drive!)
        thalamo_v1.step(vis_drive_1597, vis_drive_1597,
                        retina.parvo_drv[0].data(), retina.konio_drv[0].data(),
                        last_trn_vis_inh, last_trn_vis_fac, use_avx2);
        // Dynamic Visual Fovea Static-Contour Rescue (homolog of auditory MOC -> OHC Q-sharpening!):
        //   Activates ONLY on sub-threshold static chromatic/Parvo foveal contours (`|gated_vis[i]| < 45`
        //   AND active `lgn_parvo_rg` + `v1_fov_orient`), leaving moving/grayscale `PyrVis` inputs 100% untouched!
        if (visual_helix.foveal_q_boost > 0 && !circadian.is_sleeping) {
            const int16_t qb = static_cast<int16_t>(visual_helix.foveal_q_boost + 52);
            for (int i = 0; i < VisualThalamoV1::kFoveaN; ++i) {
                if (last_trn_vis_inh[i] >= 140) continue;
                if (std::abs(static_cast<int>(gated_vis[i])) >= 45) continue;
                if (thalamo_v1.lgn_parvo_rg.spike[i] == 0) continue;
                int8_t osp = thalamo_v1.v1_fov_orient[0].spike[i] | thalamo_v1.v1_fov_orient[1].spike[i] |
                             thalamo_v1.v1_fov_orient[2].spike[i] | thalamo_v1.v1_fov_orient[3].spike[i];
                if (osp != 0) {
                    int16_t sgn = (thalamo_v1.lgn_parvo_rg.spike[i] < 0) ? int16_t(-1) : int16_t(1);
                    gated_vis[i] = static_cast<int16_t>(sgn * qb);
                }
            }
        }
        pyr_vis.step(gated_vis, nullptr, nullptr, use_avx2);

        // 3a. Direct Monosynaptic `LGN (Konio 144 + Foveal Parvo 377) -> V4 / L5` Bayesian Bypass!
        //     Mapped strictly via `FibTopoAtlas` exact `(x, y)` coordinates (0 hallucinations alone;
        //     rescues borderline sub-threshold V4 & L5 activations via B4's native distal Ca2+ port!).
        int8_t lgn_bypass_233[kWhatN]{};
        for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
            if (thalamo_v1.konio_kernel.spike[k] != 0) lgn_bypass_233[atlas.konio_to_v2[k]] = 1;
        }
        for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
            if (thalamo_v1.lgn_parvo_rg.spike[i] != 0) lgn_bypass_233[atlas.ret_to_v2[i]] = 1;
        }

        // 3b. Higher Visual Hierarchy: V2 CO Stripes + Dorsal MT + Ventral V4/IT (w/ LGN->V4 bypass!) + LIP!
        int16_t mag_abs_1597[kVisN]{};
        for (int i = 0; i < kVisN; ++i) {
            int32_t m0 = std::abs(static_cast<int32_t>(retina.magno_drv[0][i]));
            int32_t m1 = std::abs(static_cast<int32_t>(retina.magno_drv[1][i]));
            mag_abs_1597[i] = static_cast<int16_t>(std::max(m0, m1));
        }
        const float gaze_nx = std::clamp((static_cast<float>(retina.gaze_x) - 160.0f) / 160.0f, -1.0f, 1.0f);
        const float gaze_ny = std::clamp((static_cast<float>(retina.gaze_y) - 120.0f) / 120.0f, -1.0f, 1.0f);
        vis_hier.step(pyr_vis.lvl[4].spike.data(),
                      retina.rgc_parvo[0].spike.data(),
                      retina.rgc_konio[0].spike.data(),
                      mag_abs_1597,
                      retina.v1_depth.spike.data(),
                      gaze_nx, gaze_ny,
                      (saccade_hold_ms > 0),
                      enable_learning && bg.plasticity_gate,
                      use_avx2,
                      lgn_bypass_233);
        // 3c. Scale-Invariant Log-Polar Retinal Hologram (`VisualHelix34`, F_9 = 34 n, isomorphic to F_oct = 34!):
        visual_helix.step(thalamo_v1,
                          retina.rgc_parvo[0].spike.data(), retina.rgc_parvo[0].ca.data(),
                          retina.rgc_konio[0].spike.data(), retina.rgc_konio[0].ca.data(),
                          retina.cur_rg[0].data(), retina.cur_by[0].data(),
                          vis_hier.v2_junction.spike.data(), vis_hier.v2_junction.ca.data(),
                          VisualHierarchyV1::kN, use_avx2);

        // 3b. Adaptive Room Ambient Noise Floor & Acoustic Speaker-Echo Guard!
        //     - Breaks infinite Speaker -> Mic room-reverb feedback (`self_echo_guard_ms = 220 ms`)
        //     - Suppresses steady room hiss (`eff_rms_l == 0`) BEFORE auditory neurons fire -> 0 noise hiss & 0 false LTP!
        if (vocal.is_speaking()) {
            self_echo_guard_ms = 220;
        } else if (self_echo_guard_ms > 0) {
            --self_echo_guard_ms;
        }
        const bool in_self_echo = (self_echo_guard_ms > 0);

        const int32_t rms_l_q8 = aud_frame.total_rms << 8;
        const int32_t cur_fl   = aud_noise_floor_q8 >> 8;
        if (!in_self_echo) {
            if (rms_l_q8 < aud_noise_floor_q8) {
                aud_noise_floor_q8 += (rms_l_q8 - aud_noise_floor_q8) >> 4;
            } else if (aud_frame.total_rms < cur_fl + 90) {
                // Smoothly absorb steady room fan/AC hum into floor (live startup snap is done in b4_v1_live.cpp!)
                aud_noise_floor_q8 += (rms_l_q8 - aud_noise_floor_q8) >> 6;
            }
        }
        const int32_t floor_rms = aud_noise_floor_q8 >> 8;
        const int32_t floor_thr = floor_rms + (floor_rms >> 1) + 28;
        const int32_t eff_rms_l = in_self_echo ? 0 : std::max<int32_t>(0, aud_frame.total_rms - floor_thr);
        const int32_t eff_rms_r = in_self_echo ? 0 : std::max<int32_t>(0, rms_r_opt - floor_thr);
        // Require energy strictly ABOVE room ambient floor (blocks quiet periodic PC fan hum!)
        const bool aud_above_floor = (!in_self_echo && eff_rms_l > 0);

        // 4. Auditory Path: TRN-gated HelicalCochlea -> Superior Olivary Complex (`LSO/MNTB + Bayesian MSO -> Decussated IC`)
        //    -> ThalamoA1 -> AuditoryPyramid233 (7 levels: 233->144->89->55->34->21->13!)
        //    When audio is below ambient room floor (or during self-echo reverb), shunt room hiss cleanly!
        static const HelicalFrame kSilentFrame{};
        const HelicalFrame& eff_aud_frame = aud_above_floor ? aud_frame : kSilentFrame;
        const HelicalFrame* eff_aud_r_ptr = (has_stereo_mic && aud_r_opt)
                                                ? ((eff_rms_r > 0) ? aud_r_opt : &kSilentFrame)
                                                : nullptr;
        cochlea.step_neural_from_frame(eff_aud_frame,
                                       last_trn_aud_inh, last_trn_aud_fac, use_avx2);
        // 4a. Lower CNS Superior Olivary Complex (`LSO_L/R + MNTB + Bayesian MSO -> Decussated IC_L/R -> SC`)!
        brainstem.step_binaural_1ms(eff_aud_frame, eff_aud_r_ptr, eff_rms_l, eff_rms_r, has_stereo_mic, last_sc_aud, use_avx2);
        // 4b. Mammalian Auditory Thalamus (`MGB Magno / Konio(34) -> Parvo(233)`) -> Primary Auditory Cortex `A1`
        //     (`4x STRF`: 0 deg Sustained, 90 deg Burst, +45 deg SweepUp, -45 deg SweepDown + Binaural EE/EI + A1 L6)!
        thalamo_a1.step(eff_aud_frame, last_trn_aud_inh, last_trn_aud_fac,
                        eff_rms_l, eff_rms_r, has_stereo_mic, use_avx2,
                        brainstem.binaural_active ? brainstem.lso_L.spike.data() : nullptr,
                        brainstem.binaural_active ? brainstem.lso_R.spike.data() : nullptr,
                        brainstem.binaural_active ? brainstem.mso_bino.spike.data() : nullptr);

        // 4c. Closed-Loop Self-Hearing & Autonomous Babbling Calibration (ZERO speaker-mic echo loop!):
        //     While `in_self_echo` keeps external imitation (`wm_seq_buf`) and `SC` clean, `babble_cal`
        //     actively hears the brain's OWN unmuted acoustic reafference during vocalization/babbling,
        //     computes bipolar reafference error (`heard - efference_copy`), and calibrates `aud_to_motor_cal`!
        const bool in_self_babble = (vocal.is_speaking() && !circadian.is_sleeping && aud_frame.total_rms > floor_thr);
        babble_cal.step(aud_frame, vocal, in_self_babble, enable_learning, use_avx2);
        if (in_self_babble && enable_learning && (tick_count & 3u) == 0u) {
            IntrinsicEngramPlasticity::step_layer_wake(pm_tract,  p_pm.base_theta,  true, circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_wake(spt_tract, p_spt.base_theta, true, circadian.engram_stats);
        }
        int16_t aud_l0_drv[kAudN]{};
        for (int i = 0; i < kAudN; ++i) {
            if (cochlea.l0_tract.spike[i] > 0) aud_l0_drv[i] = 65;
        }
        pyr_aud.step(aud_l0_drv, cochlea.l0_tract.spike.data(), nullptr, use_avx2);

        // 5. Descending Corticotectal Tract (`V2/V4 Figure & Foveal Color -> SC`) -> Superior Colliculus `SC (89)`!
        //    Emergent static foveal object attention: `V2 Border-Ownership` rejects static walls (Background),
        //    while foveal foreground objects (`v4_form` / `v2_bown > 0` / strong chromatic foveal figure) project down
        //    via exact `FibTopoAtlas::v2_to_sc` to coincide with Audio in `SC` (ZERO shaking needed)!
        int16_t ct_sc[kSCN]{};
        if (!vis_hier.mt_surge_active && !circadian.is_sleeping) {
            const int8_t*   v4sp = vis_hier.v4_form.spike.data();
            const uint16_t* v4ca = vis_hier.v4_form.ca.data();
            const int8_t*   bosp = vis_hier.v2_bown.spike.data();
            for (int i = 0; i < kWhatN; ++i) {
                if (atlas.disk_v2.pos_r[i] > 0.45f) continue; // Strictly central foveal object zone!
                if (v4sp[i] > 0 || (bosp[i] > 0 && v4ca[i] >= 24)) {
                    int s = atlas.v2_to_sc[i];
                    ct_sc[s] = static_cast<int16_t>(std::min<int32_t>(95, ct_sc[s] + 48));
                }
            }
            // Also allow strong foveal chromatic blobs (smooth colored balls!) from LGN Parvo/Konio -> V2 Thin -> SC
            // (Strictly requires high chromatic saturation so neutral gray/white walls produce 0!)
            const int8_t* psp = thalamo_v1.lgn_parvo_rg.spike.data();
            for (int r = 0; r < FibTopoAtlas::kFoveaN; ++r) {
                if (psp[r] != 0 && std::abs(static_cast<int32_t>(retina.cur_rg[0][r])) >= 42) {
                    int s = atlas.ret_to_sc[r];
                    ct_sc[s] = static_cast<int16_t>(std::min<int32_t>(95, ct_sc[s] + 45));
                }
            }
            const int8_t* ksp = thalamo_v1.konio_kernel.spike.data();
            for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
                if (atlas.disk_konio.pos_r[k] <= 0.48f && ksp[k] != 0) {
                    int rn = atlas.konio_to_ret[k];
                    if (std::abs(static_cast<int32_t>(retina.cur_by[0][rn])) >= 48) {
                        int s = atlas.ret_to_sc[rn];
                        ct_sc[s] = static_cast<int16_t>(std::min<int32_t>(95, ct_sc[s] + 45));
                    }
                }
            }
        }
        int8_t sc_prox[kSCN]{};
        int8_t sc_dist[kSCN]{};
        for (int s = 0; s < kSCN; ++s) {
            int16_t sv_ret = sc_vis_89 ? sc_vis_89[s] : int16_t(0);
            int16_t sv     = std::max<int16_t>(sv_ret, ct_sc[s]);
            int16_t sa     = last_sc_aud[s];
            last_sc_vis[s] = sv;
            sc_prox[s] = (sv >= 35) ? int8_t(1) : int8_t(0);
            sc_dist[s] = (sa >= 25) ? int8_t(1) : int8_t(0);
        }
        if (use_avx2) sc.step_avx2(p_sc, sc_prox, nullptr, sc_dist);
        else          sc.step_scalar(p_sc, sc_prox, nullptr, sc_dist);

        int binds = 0;
        for (int s = 0; s < kSCN; ++s) {
            if (sc.spike[s] > 0) {
                ++binds;
                if (ct_sc[s] >= 35 && (!sc_vis_89 || sc_vis_89[s] < 35)) ++total_corticotectal_binds;
            }
        }
        last_sc_binds = binds;
        total_sc_binds += static_cast<uint64_t>(binds);

        // 6. Higher-Order Trans-Thalamic Standing-Wave Tuner `Pulvinar13`
        //    (Vis Apex 233 + VisualHelix34 + Aud L2(89)+L6(13) + SC 89 + BG->TRN_Pulv lateral gating!)
        //    Note: During external speech (`aud_above_floor`), STN pauses vocal *motor* output (turn-taking),
        //    while perceptual `Pulvinar13` stays OPEN to bind Vis+Aud; global quench fires on MT motion surge,
        //    non-speech STN conflict, or VLPO sleep!
        const bool pulv_stn_quench = vis_hier.mt_surge_active || (bg.stn_stop_active && !aud_above_floor && !was_ext_hearing_);
        pulvinar.step(pyr_vis.lvl[4].spike.data(), pyr_aud.lvl[2].spike.data(), pyr_aud.lvl[6].spike.data(), sc.spike.data(), use_avx2,
                      visual_helix.helix_34.spike.data(), pulv_stn_quench, (bg.plasticity_gate || !bg.gpi_locked), circadian.is_sleeping);

        // 7. TRUE DUAL-HEMISPHERE LAMINAR NEOCORTEX (`hemi_L`, `hemi_R`) + CORPUS CALLOSUM (`6 ms`)!
        //    Optic Chiasm contralateral visual split (with biological ±0.12 foveal overlap):
        //      - Right visual hemifield (pos_x >= -0.12) + Speech/Auditory -> Left Hemisphere (`hemi_L`)
        //      - Left  visual hemifield (pos_x <= +0.12) + Prosody/Depth   -> Right Hemisphere (`hemi_R`)
        int16_t from_aud[kWhatN]{};
        int16_t from_src[kWhatN]{};
        int16_t from_aud_l2[kWhatN]{};
        aud_what_bridge.project_a_to_b(cochlea.l0_tract.spike.data(), from_aud, true, true);
        src_what_bridge.project_a_to_b(cochlea.l0_source.spike.data(), from_src, false, true);
        aud_l2_what_bridge.project_a_to_b(pyr_aud.lvl[2].spike.data(), from_aud_l2, false, true);

        int16_t l4_drv_L[kWhatN]{};
        int16_t l4_drv_R[kWhatN]{};
        int16_t what_drv[kWhatN]{};
        constexpr int kCassStride = FibConsts::cassini_stride(kWhatN); // 144 (for associative WHAT ONLY!)
        const int8_t* vis_apex = pyr_vis.lvl[4].spike.data();
        for (int i = 0; i < kWhatN; ++i) {
            if (vis_apex[i] != 0) {
                int j = (i * kCassStride) % kWhatN;
                what_drv[j] = 165;
                // EXACT RETINOTOPIC INDEX `i` into `hemi_L` & `hemi_R` so L6 -> TRN_vis & 6L Neocortex
                // loops close back on the EXACT SAME spatial `(pos_x, pos_y)` coordinate!
                float vx = pyr_vis.pos_x[4][i];
                if (vx >= -0.12f) l4_drv_L[i] = 165; // Contralateral: Right hemifield -> Left Hemisphere!
                if (vx <=  0.12f) l4_drv_R[i] = 165; // Contralateral: Left  hemifield -> Right Hemisphere!
            }
        }

        // Exact topographic binocular stereo depth pooling across ALL 1597 nodes -> Right Hemisphere!
        int16_t depth_v2[kWhatN]{};
        for (int r = 0; r < kVisN; ++r) {
            if (retina.v1_depth.spike[r] != 0) {
                depth_v2[atlas.ret_to_v2[r]] = 60;
            }
        }

        // Hemispheric Temporal-Functional Decussation (AST):
        //   Left  L2/3 (Fast Gamma): speech consonants/transitions (`cochlea.l0_delta`) + speech streams + callosal!
        //   Right L2/3 (Slow Theta): sustained vowels (`cochlea.l0_tract`) + prosody/F0 + stereo depth + callosal!
        int16_t assoc_L[kWhatN]{};
        int16_t assoc_R[kWhatN]{};
        for (int i = 0; i < kWhatN; ++i) {
            int32_t cons_d = (cochlea.l0_delta.spike[i] != 0) ? 95 : 0;
            int32_t vow_d  = (cochlea.l0_tract.spike[i] > 0)  ? 65 : 0;
            int32_t sL = static_cast<int32_t>(from_aud[i]) + (from_aud_l2[i] >> 1) + cons_d + callosum.out_to_l_drv[i];
            int32_t sR = static_cast<int32_t>(from_src[i]) + vow_d + callosum.out_to_r_drv[i] + depth_v2[i];
            assoc_L[i] = static_cast<int16_t>(std::min<int32_t>(210, sL));
            assoc_R[i] = static_cast<int16_t>(std::min<int32_t>(210, sR));

            int32_t sw = static_cast<int32_t>(what_drv[i]) + static_cast<int32_t>(from_aud[i]) +
                         (from_src[i] >> 2) + (from_aud_l2[i] >> 2);
            what_drv[i] = static_cast<int16_t>(std::min<int32_t>(220, sw));
        }

        // Direct Thalamus -> L5 Bayesian Confirmation Bypass (Constantinople & Bruno 2013),
        // strictly chiasm-split so Sperry split-brain isolation remains airtight!
        int8_t l5_bypass_L[kWhatN]{};
        int8_t l5_bypass_R[kWhatN]{};
        for (int i = 0; i < kWhatN; ++i) {
            if (lgn_bypass_233[i] > 0) {
                float vx = atlas.disk_v2.pos_x[i];
                if (vx >= -0.12f) l5_bypass_L[i] = 1;
                if (vx <=  0.12f) l5_bypass_R[i] = 1;
            }
        }

        const bool sw_gate = (pulvinar.layer.spike[0] > 0 || binds > 0);
        hemi_L.step(l4_drv_L, assoc_L, callosum.out_to_l_sp, sw_gate, use_avx2, l5_bypass_L);
        hemi_R.step(l4_drv_R, assoc_R, callosum.out_to_r_sp, sw_gate, use_avx2, l5_bypass_R);
        callosum.step(hemi_L.l23.spike.data(), hemi_L.l23.ca.data(),
                      hemi_R.l23.spike.data(), hemi_R.l23.ca.data(),
                      enable_learning && (binds > 0) && bg.plasticity_gate && ((tick_count & 3u) == 0u), use_avx2);

        // Unified Ventral Readout `what_carpet`:
        //   1. Hemispheric L5 output (aligned with `vis_apex` Cassini stride 144)
        //   2. Biological V4 Segregated Color Globs (Conway et al. 2007) — `4 x 29 = 116` neurons
        //      on an 8-stride even-only lattice (`j = color_id * 2 + b * 8`, `b in [0..28]`, `gcd(8, 233) = 1`):
        //        - RED    glob (+R): j = 0 + b * 8  (29 disjoint neurons, >=2 gap -> 0 lateral pb[i] crosstalk!)
        //        - GREEN  glob (-G): j = 2 + b * 8  (29 disjoint neurons, 0% overlap, odd guard indices!)
        //        - BLUE   glob (+B): j = 4 + b * 8  (29 disjoint neurons, uniform across ALL 233 audio bands!)
        //        - YELLOW glob (-Y): j = 6 + b * 8  (29 disjoint neurons, uniform in CassiniBridge 144-basis!)
        int foveal_color_votes = 0;
        int16_t color_what_drv[kWhatN]{};
        {
            // Primate V4 Color x IT Scale-Invariant Shape Conjunction (`4 colors x 29 even slots`!):
            //   - Each color occupies its own disjoint even sub-lattice (`0+8b` Red, `2+8b` Green,
            //     `4+8b` Blue, `6+8b` Yellow -> 0% inter-color overlap for `T42`!).
            //   - Within the winning color glob, active `VisualHelix34` shape/topology neurons `h in [0..25]`
            //     select the EXACT scale-invariant sub-slots `color*2 + h*8`, so same-color letters
            //     (`Red 'E'` vs `Red 'O'`) stay sharply separated AND 2.2x zoom-invariant directly in `WHAT`!
            int32_t r_votes = 0, g_votes = 0, b_votes = 0, y_votes = 0;
            const int8_t* psp = thalamo_v1.lgn_parvo_rg.spike.data();
            for (int r = 0; r < FibTopoAtlas::kFoveaN; ++r) {
                if (psp[r] == 0) continue;
                int32_t rg = static_cast<int32_t>(retina.cur_rg[0][r]);
                if (rg >= 42)       ++r_votes;
                else if (rg <= -42) ++g_votes;
            }
            const int8_t* ksp = thalamo_v1.konio_kernel.spike.data();
            for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
                if (ksp[k] == 0 || atlas.disk_konio.pos_r[k] > 0.50f) continue;
                int rn = atlas.konio_to_ret[k];
                int32_t by = static_cast<int32_t>(retina.cur_by[0][rn]);
                if (by >= 48)                                                        b_votes += 3;
                else if (by <= -48 && std::abs(static_cast<int32_t>(retina.cur_rg[0][rn])) < 45) y_votes += 3;
            }
            foveal_color_votes = r_votes + g_votes + b_votes + y_votes;

            // Check if `VisualHelix34` has active scale-invariant shape neurons (`h in [0..25]`)
            int vh_shape_cnt = 0;
            for (int h = 0; h < 26; ++h) {
                if (visual_helix.helix_34.spike[h] > 0 || visual_helix.helix_34.ca[h] >= 28) ++vh_shape_cnt;
            }
            auto stamp_color_glob = [&](int col_id) {
                if (vh_shape_cnt >= 2) {
                    // Scale-invariant Color x Shape conjunction: exact `VisualHelix34` shape slots `0..25`!
                    for (int h = 0; h < 26; ++h) {
                        if (visual_helix.helix_34.spike[h] > 0 || visual_helix.helix_34.ca[h] >= 28) {
                            color_what_drv[col_id * 2 + h * 8] = 175;
                        }
                    }
                }
            };
            if (r_votes >= 6) stamp_color_glob(0); // RED
            if (g_votes >= 6) stamp_color_glob(1); // GREEN
            if (b_votes >= 6) stamp_color_glob(2); // BLUE
            if (y_votes >= 6) stamp_color_glob(3); // YELLOW
        }
        const bool strong_foveal_color = (foveal_color_votes >= 6);
        for (int i = 0; i < kWhatN; ++i) {
            if (strong_foveal_color) {
                // Keep shared monochrome silhouette sub-threshold alone so V4 Color Globs + IT separate cleanly!
                what_drv[i] = static_cast<int16_t>(what_drv[i] >> 4);
            }
            if (color_what_drv[i] > 0) {
                what_drv[i] = static_cast<int16_t>(std::min<int32_t>(220, what_drv[i] + color_what_drv[i]));
            }
            if (hemi_L.l5.spike[i] > 0 || hemi_R.l5.spike[i] > 0) {
                int j = (i * kCassStride) % kWhatN;
                if (!strong_foveal_color) {
                    what_drv[j] = static_cast<int16_t>(std::min<int32_t>(220, what_drv[j] + 45));
                }
            }
        }
        what_carpet.step(what_drv, sw_gate && !strong_foveal_color, use_avx2);

        // 8. System II Executive Cortex & Neural Epistemic Curiosity (`Larkum BAC + L6_WM + MD + TRN_PFC + ACC + FEF + LC-NE`)!
        int32_t vis_mean = vis_energy / kVisN;
        int32_t exp_loom = std::clamp<int32_t>((vis_mean > 24) ? (vis_mean - 24) * 4 : 0, 0, 255);
        // Wide-field Dorsal MT motion surge (e.g. standing up) is NOT a focused approaching object -> zero false loom!
        loom_q8 = vis_hier.mt_surge_active ? 0 : std::max(exp_loom, retina.looming_q8);

        const bool ext_hearing_now = (!in_self_echo && eff_rms_l > 8);
        if (saccade_hold_ms > 0) --saccade_hold_ms;
        const bool in_saccade = (saccade_hold_ms > 0);

        sys2.step(pyr_vis.lvl[4].spike.data(), pyr_vis.lvl[4].ca.data(),
                  hemi_L.l23.spike.data(), hemi_R.l23.spike.data(),
                  what_carpet.layer.spike.data(), what_carpet.layer.ca.data(),
                  loom_q8, ext_hearing_now, false, use_avx2,
                  (circadian.wake_pulse_ms > 0) ? 95 : 0, circadian.is_sleeping);
        lc_ne_q8 = sys2.lc_arousal_q8;

        // 9. 100% NEURONAL Working Memory (`wm_tract` / `wm_source`) + Chronological C->V Sequence Buffer!
        if (ext_hearing_now) {
            if (!was_ext_hearing_) {
                wm_rec_len = 0;
                wm_play_pos = 0;
                wm_replaying = false;
            }
            if (wm_rec_len < kWmSeqCap) {
                auto& f = wm_seq_buf[static_cast<size_t>(wm_rec_len++)];
                std::memcpy(f.tract_sp, cochlea.l0_tract.spike.data(), kAudN);
                std::memcpy(f.delta_sp, cochlea.l0_delta.spike.data(), kAudN);
                std::memcpy(f.src_sp,   cochlea.l0_source.spike.data(), kPitchN);
                f.unvoiced_breath = (aud_frame.best_pitch_idx < 0 && !aud_frame.is_tonal && eff_rms_l > 8) ? 1u : 0u;
            }
        } else if (was_ext_hearing_ && wm_rec_len >= 16) {
            // External utterance ended -> queue ordered chronological replay (e.g., 'S' THEN 'A'!)
            wm_play_pos = 0;
            wm_replaying = true;
        }
        was_ext_hearing_ = ext_hearing_now;

        for (int i = 0; i < kAudN; ++i) {
            if (ext_hearing_now && cochlea.l0_tract.spike[i] > 0) {
                wm_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(wm_tract.v_pos[i], 145);
            }
        }
        for (int p = 0; p < kPitchN; ++p) {
            if (ext_hearing_now && cochlea.l0_source.spike[p] > 0) {
                wm_source.v_pos[p] = RetinotopicLayer::sat_add_i16(wm_source.v_pos[p], 150);
            }
        }
        if (use_avx2) {
            wm_tract.step_avx2(p_wm, nullptr, nullptr, nullptr);
            wm_source.step_avx2(p_wm, nullptr, nullptr, nullptr);
        } else {
            wm_tract.step_scalar(p_wm, nullptr, nullptr, nullptr);
            wm_source.step_scalar(p_wm, nullptr, nullptr, nullptr);
        }

        int16_t rec_tract[kAudN]{};
        int16_t rec_src[kPitchN]{};
        aud_what_bridge.project_b_to_a(what_carpet.layer.spike.data(), rec_tract, true, true);
        src_what_bridge.project_b_to_a(what_carpet.layer.spike.data(), rec_src, true, true);

        // Scale-Invariant VisualHelix34 (nodes 0..29, masking out scale-carrier 30..33!) -> Auditory Formant Recall!
        // Enables zoom-invariant naming of same-color letters (e.g. Red 'E' vs Red 'O' at unseen 2.2x scale!)
        int8_t   vh_inv_sp[VisualHelix34::kN]{};
        uint16_t vh_inv_ca[VisualHelix34::kN]{};
        for (int h = 0; h < 30; ++h) {
            vh_inv_sp[h] = visual_helix.helix_34.spike[h];
            vh_inv_ca[h] = visual_helix.helix_34.ca[h];
        }
        int16_t rec_tract_vh[kAudN]{};
        if (!circadian.is_sleeping && vhelix_aud_bridge.ltp_events > 0) {
            int16_t base_peak = 0;
            for (int i = 0; i < kAudN; ++i) if (rec_tract[i] > base_peak) base_peak = rec_tract[i];
            // Achromatic/scale-invariant fallback when `what_carpet` has no direct recall peak!
            if (base_peak <= 45) {
                vhelix_aud_bridge.project_b_to_a(vh_inv_sp, rec_tract_vh, true, true);
                int vh_bands = 0;
                int16_t vh_peak = 0;
                for (int i = 0; i < kAudN; ++i) {
                    if (rec_tract_vh[i] > 40) { ++vh_bands; if (rec_tract_vh[i] > vh_peak) vh_peak = rec_tract_vh[i]; }
                }
                if (vh_peak > 45 && vh_bands >= 1 && vh_bands <= 65) {
                    std::memcpy(rec_tract, rec_tract_vh, sizeof(rec_tract));
                }
            }
        }

        int16_t seq_next[kAudN]{};
        motor_seq.predict_next(seq_next);

        if (ext_hearing_now && aud_frame.is_tonal && aud_frame.tonal_peak_idx >= 0) {
            spt_tonal_hold_idx = aud_frame.tonal_peak_idx;
            spt_tonal_hold_ms  = 220;
        }

        // Anti-Synesthesia Spectral Coherence Gate:
        //   - Genuine recalled vowels/phonemes have sharp sparse formant bands (<= 80 bands out of 233);
        //   - Wide-field visual clutter / dense superposition produces broadband mush -> rejected cleanly!
        int rec_act_bands = 0;
        int16_t rec_peak  = 0;
        bool wm_mirror_intent = (enable_mirror && ((spt_tonal_hold_ms > 0 && spt_tonal_hold_idx >= 0) || wm_replaying));
        for (int i = 0; i < kAudN; ++i) {
            if (rec_tract[i] > 40) {
                ++rec_act_bands;
                if (rec_tract[i] > rec_peak) rec_peak = rec_tract[i];
            }
            if (enable_mirror && wm_tract.ca[i] >= 36) wm_mirror_intent = true;
        }
        const bool coherent_rec = (!vis_hier.mt_surge_active && rec_peak > 45 && rec_act_bands >= 1 && rec_act_bands <= 80);
        if (!coherent_rec) {
            std::memset(rec_tract, 0, sizeof(rec_tract));
            std::memset(rec_src, 0, sizeof(rec_src));
        }

        bool vocal_intent = wm_mirror_intent || coherent_rec;
        if (!vocal_intent) {
            for (int i = 0; i < kAudN; ++i) {
                if (seq_next[i] > 60) { vocal_intent = true; break; }
            }
        }

        // 10. FULL EXECUTIVE BASAL GANGLIA (`D1-Go/D2-NoGo + Motor-D1 + Tonic GPi/SNr + STN Hyperdirect Stop`)!
        //     Wide-field Dorsal MT motion surge (`vis_hier.mt_surge_active`) fires STN Hyperdirect Freeze;
        //     VLPO sleep (`circadian.is_sleeping`) engages motor atonia & locks out external noise LTP!
        bg.step(binds > 0, lc_ne_q8, sys2.last_acc_spikes, in_saccade, in_self_echo,
                ext_hearing_now, vocal_intent, use_avx2, vis_hier.mt_surge_active, circadian.is_sleeping);

        // Strict SC x BG D1-Go Plasticity Gate: ZERO LTP on noise, saccades, or self-echo!
        const bool ltp_gate = enable_learning && (binds > 0) && bg.plasticity_gate;
        if (ltp_gate && enable_wake_neocortex_ltp) {
            vis_what_bridge.learn_gated(pyr_vis.lvl[4].ca.data(), pyr_vis.lvl[4].spike.data(),
                                        what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
            aud_what_bridge.learn_gated(cochlea.l0_tract.ca.data(), cochlea.l0_tract.spike.data(),
                                        what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
            src_what_bridge.learn_gated(cochlea.l0_source.ca.data(), cochlea.l0_source.spike.data(),
                                        what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
            aud_l2_what_bridge.learn_gated(pyr_aud.lvl[2].ca.data(), pyr_aud.lvl[2].spike.data(),
                                           what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
            vhelix_aud_bridge.learn_gated(cochlea.l0_tract.ca.data(), cochlea.l0_tract.spike.data(),
                                          vh_inv_ca, vh_inv_sp, true, true);
            sys2.fam_bridge.learn_gated(pyr_vis.lvl[4].ca.data(), pyr_vis.lvl[4].spike.data(),
                                        what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true, false);
        }

        // 10a2. MAMMALIAN HIPPOCAMPUS (`EC -> DG -> CA3 -> CA1`) + VLPO SLEEP SWR SYSTEMS CONSOLIDATION!
        //       - WAKE  : runs on biological 4 ms Gamma cadence (250 Hz, zero overhead on 1000 Hz real-time budget!)
        //       - SLEEP : runs every 1 ms during VLPO spindles -> SWR replays `ca1_vis` + `ca1_aud` internally
        //                 into `what_carpet` -> consolidates slow Neocortical `vis/aud_what_bridge`
        //                 while `TRN` blocks external noise and `GPi` holds motor atonia (ZERO sleep-talking)!
        if (circadian.is_sleeping || ((tick_count & 3u) == 0u)) {
            hipp.step(circadian.is_sleeping ? nullptr : pyr_vis.lvl[4].spike.data(),
                      circadian.is_sleeping ? nullptr : cochlea.l0_tract.spike.data(),
                      circadian.is_sleeping ? nullptr : what_carpet.layer.spike.data(),
                      ltp_gate, circadian.is_sleeping, circadian.spindle_crest, circadian.spindle_tick, use_avx2,
                      circadian.is_sleeping ? nullptr : pyr_vis.lvl[4].ca.data(),
                      circadian.is_sleeping ? nullptr : cochlea.l0_tract.ca.data());
        }

        if (circadian.is_sleeping && hipp.swr_active && enable_learning) {
            int16_t swr_what_drv[kWhatN]{};
            bool any_swr_v = false;
            bool any_swr_a = false;
            for (int i = 0; i < kWhatN; ++i) {
                if (hipp.ca1_vis.spike[i] > 0) {
                    int j = (i * kCassStride) % kWhatN;
                    swr_what_drv[j] = 175;
                    any_swr_v = true;
                }
                if (hipp.ca1_aud.spike[i] > 0) any_swr_a = true;
            }
            if (any_swr_v && any_swr_a) {
                what_carpet.step(swr_what_drv, true, use_avx2);
                const uint64_t ltp0 = vis_what_bridge.ltp_events + aud_what_bridge.ltp_events;
                vis_what_bridge.learn_gated(hipp.ca1_vis.ca.data(), hipp.ca1_vis.spike.data(),
                                            what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
                aud_what_bridge.learn_gated(hipp.ca1_aud.ca.data(), hipp.ca1_aud.spike.data(),
                                            what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true);
                sys2.fam_bridge.learn_gated(hipp.ca1_vis.ca.data(), hipp.ca1_vis.spike.data(),
                                            what_carpet.layer.ca.data(), what_carpet.layer.spike.data(), true, false);
                total_sleep_consol_ltp += (vis_what_bridge.ltp_events + aud_what_bridge.ltp_events - ltp0);
            }
        }

        // 10a3. DUAL COUPLED NAUTILUS SPIRALS (`Visual 34->233 <-> Auditory 34->233` + Cross-Modal Siphuncle!):
        //       Runs on biological 4 ms Gamma cadence (`~10 us/tick` amortized):
        //         - Visual core (34)  : exact `FibTopoAtlas::v2_to_md` spatial sectors from `pyr_vis.lvl[4]`
        //         - Auditory core (34): exact `F_oct = 34` helical octave chroma from `cochlea.l0_tract`
        //         - Cross-Modal Siphuncle (`89, 144, 233`) binds coincident Vis <-> Aud waves when `ltp_gate` opens!
        if ((tick_count & 3u) == 0u) {
            int16_t vis_naut_34[DualNautilusCoupler::kCh0]{};
            int16_t aud_naut_34[DualNautilusCoupler::kCh0]{};
            if (!circadian.is_sleeping) {
                const int8_t*   vsp = pyr_vis.lvl[4].spike.data();
                const uint16_t* vca = pyr_vis.lvl[4].ca.data();
                const int8_t*   asp = cochlea.l0_tract.spike.data();
                const uint16_t* aca = cochlea.l0_tract.ca.data();
                for (int i = 0; i < kWhatN; ++i) {
                    if (vsp[i] != 0 || vca[i] >= 32) {
                        int s = atlas.v2_to_md[i];
                        vis_naut_34[s] = static_cast<int16_t>(std::min<int32_t>(185, vis_naut_34[s] + 75));
                    }
                    if (asp[i] > 0 || aca[i] >= 32) {
                        int c = i % DualNautilusCoupler::kCh0; // Exact helical octave chroma `F_oct = 34`!
                        aud_naut_34[c] = static_cast<int16_t>(std::min<int32_t>(185, aud_naut_34[c] + 85));
                    }
                }
                // Direct 1:1 coupling of `VisualHelix34` (scale-invariant visual hologram, F_9=34) into `naut_vis` ch0
                // when `pyr_vis` spatial sectors are sparse/static (leaves dense grayscale `pyr_vis` patterns intact)!
                int pv_naut_cnt = 0;
                int pa_naut_cnt = 0;
                for (int s = 0; s < DualNautilusCoupler::kCh0; ++s) {
                    if (vis_naut_34[s] > 0) ++pv_naut_cnt;
                    if (aud_naut_34[s] > 0) ++pa_naut_cnt;
                }
                if (pv_naut_cnt < 6) {
                    for (int s = 0; s < DualNautilusCoupler::kCh0; ++s) {
                        if (visual_helix.helix_34.spike[s] > 0 || visual_helix.helix_34.ca[s] >= 28) {
                            vis_naut_34[s] = static_cast<int16_t>(std::min<int32_t>(185, vis_naut_34[s] + 75));
                            ++pv_naut_cnt;
                        }
                    }
                }
                // Stage 4: `BG -> TRN_Pulv -> Pulvinar13` -> L1/Apical Distal Cross-Cortical Phase-Lock!
                //   Strictly delivers Bayesian distal confirmation (`pulv_sync_13`) ONLY when BOTH modalities
                //   are active (`pv_naut_cnt > 0 && pa_naut_cnt > 0`) and Pulvinar is cross-modally locked!
                //   Zero sensory distortion (preserves T39/T42/T54 100%), zero hallucinations in silence!
                int8_t pulv_sync_13[Pulvinar13::kN]{};
                bool use_pulv_sync = false;
                if (pulvinar.bg_trn_tuning_enabled && pv_naut_cnt > 0 && pa_naut_cnt > 0 &&
                    (pulvinar.cross_modal_lock || pulvinar.resonant_lock_q8 >= 48)) {
                    for (int h = 0; h < Pulvinar13::kN; ++h) {
                        if (pulvinar.layer.spike[h] > 0 || pulvinar.layer.ca[h] >= 20) {
                            pulv_sync_13[h] = 1;
                            use_pulv_sync = true;
                        }
                    }
                }
                nautilus.step(vis_naut_34, aud_naut_34, ltp_gate, circadian.is_sleeping, use_avx2, true,
                              use_pulv_sync ? pulv_sync_13 : nullptr);
            } else {
                nautilus.step(vis_naut_34, aud_naut_34, ltp_gate, circadian.is_sleeping, use_avx2, true, nullptr);
            }
        }

        // 10b. HICKOK & POEPPEL LANGUAGE CORTEX (`Wernicke pSTG 610 + Broca BA44 377 + BA45 89`)!
        int8_t imit_cue_sp[kAudN]{};
        if (enable_mirror) {
            for (int i = 0; i < kAudN; ++i) imit_cue_sp[i] = (wm_tract.ca[i] >= 36) ? int8_t(1) : int8_t(0);
        }
        const bool lang_learn = enable_learning && !in_self_echo && !vis_hier.mt_surge_active && (ext_hearing_now || ltp_gate);
        lang.step(cochlea.l0_tract.spike.data(), cochlea.l0_tract.ca.data(),
                  rec_tract, imit_cue_sp, bg.gpi_locked, lang_learn, use_avx2);

        // 10b2. DESCENDING CORTICOFUGAL AUDITORY FOVEA (`Hemi_L L5 + Wernicke/Broca -> SOC/MOC -> OHC Q-factor`)!
        //       Descends BELOW TRN_aud straight to the Superior Olivary Complex (`moc_efferent 233 n`)
        //       and dynamically sharpens BOTH Cochlear & Vocal OHC Q around the 2 attended spectral anchors!
        brainstem.step_moc_fovea(hemi_L.l5.spike.data(), lang.wern_recalled, lang.ba44_motor_plan,
                                 cochlea.l0_tract.spike.data(), use_avx2);
        cochlea.apply_moc_fovea(brainstem.moc_q_scale_q8);
        vocal.apply_moc_fovea(brainstem.moc_q_scale_q8);

        // 10c. SCALABLE 6-LAYER MULTI-CORE NEOCORTEX SHEET (`164,352` uniform AVX2 n + `TileSleep` + Callosal Seam
        //      + Direct LGN Konio(144) -> L1 Umbrellas matrix confirmation!)
        neocortex.step(hemi_L.l4.spike.data(), hemi_R.l4.spike.data(),
                       vis_hier.it_vwfa.spike.data(), vis_hier.it_vwfa.ca.data(),
                       what_carpet.layer.spike.data(), what_carpet.layer.ca.data(),
                       lang.wernicke.spike.data(), lang.wernicke.ca.data(),
                       lang.ba44.spike.data(), lang.ba44.ca.data(),
                       callosum.enabled, ltp_gate, use_avx2,
                       thalamo_v1.konio_kernel.spike.data());

        // 10c2. LEVEL-3 MEMORY: INTRINSIC EXCITABILITY PLASTICITY ON `theta[i]` (Engram Allocation + Sleep Renorm)!
        //       Operates directly on B4's native per-neuron `theta[i]` (0 extra RAM, bit-exact AVX2 == Scalar):
        //         - WAKE  : gated coherent firing lowers `theta[i]` ("primed engram" surviving after Ca2+ decays!)
        //         - SLEEP : VLPO spindle cadence gently renormalizes `theta[i]` toward `base_theta` (SHY homeostasis!)
        if (!circadian.is_sleeping) {
            if ((tick_count & 3u) == 0u) {
                const bool assoc_gate = ltp_gate;
                const bool speech_gate = lang_learn;
                IntrinsicEngramPlasticity::step_layer_wake(what_carpet.layer, what_carpet.params.base_theta, assoc_gate, circadian.engram_stats);
                IntrinsicEngramPlasticity::step_layer_wake(vis_hier.it_vwfa,  vis_hier.p_it.base_theta,      assoc_gate, circadian.engram_stats);
                IntrinsicEngramPlasticity::step_layer_wake(hemi_L.l23,        hemi_L.p_l23.base_theta,       assoc_gate || speech_gate, circadian.engram_stats);
                IntrinsicEngramPlasticity::step_layer_wake(hemi_R.l23,        hemi_R.p_l23.base_theta,       assoc_gate || speech_gate, circadian.engram_stats);
                IntrinsicEngramPlasticity::step_layer_wake(lang.wernicke,     lang.p_wern.base_theta,        speech_gate, circadian.engram_stats);
                IntrinsicEngramPlasticity::step_layer_wake(lang.ba44,         lang.p_ba44.base_theta,        speech_gate, circadian.engram_stats);
            }
        } else if ((circadian.spindle_tick & 15u) == 0u) {
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(what_carpet.layer, what_carpet.params.base_theta, circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(vis_hier.it_vwfa,  vis_hier.p_it.base_theta,      circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(hemi_L.l23,        hemi_L.p_l23.base_theta,       circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(hemi_R.l23,        hemi_R.p_l23.base_theta,       circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(lang.wernicke,     lang.p_wern.base_theta,        circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(lang.ba44,         lang.p_ba44.base_theta,        circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(pm_tract,          p_pm.base_theta,               circadian.engram_stats);
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(spt_tract,         p_spt.base_theta,              circadian.engram_stats);
        }
        // Biological Synaptic SHY Downscaling during VLPO sleep (slow cadence: every 512 / 1024 ms of sleep!)
        // Prevents 10h+ ceiling saturation on motor_seq, callosum, language & neocortex while preserving contrast!
        if (circadian.is_sleeping && circadian.spindle_tick > 0u) {
            if ((circadian.spindle_tick & 511u) == 511u) {
                motor_seq.sleep_downscale(1);
                callosum.bridge.sleep_downscale(1, 8);
                lang.aud_to_wern.sleep_downscale(1, 8);
                lang.wern_seq.sleep_downscale(1, 8);
                lang.cue_to_ba44.sleep_downscale(1, 8);
                lang.ba44_seq.sleep_downscale(1, 8);
                babble_cal.aud_to_motor_cal.sleep_downscale(1, 8);
                neocortex.macro_assoc.sleep_downscale(1, 8);
                neocortex.it_macro.sleep_downscale(1, 8);
                neocortex.what_macro.sleep_downscale(1, 8);
                neocortex.wern_macro.sleep_downscale(1, 8);
                neocortex.ba44_macro.sleep_downscale(1, 8);
            }
            if ((circadian.spindle_tick & 1023u) == 1023u) {
                vis_what_bridge.sleep_downscale(1, 8);
                aud_what_bridge.sleep_downscale(1, 8);
                src_what_bridge.sleep_downscale(1, 8);
                aud_l2_what_bridge.sleep_downscale(1, 8);
                vhelix_aud_bridge.sleep_downscale(1, 8);
                sys2.fam_bridge.sleep_downscale(1, 8);
                vis_hier.v4_it_bridge.sleep_downscale(1, 8);
                nautilus.siph_89.sleep_downscale(1, 8);
                nautilus.siph_144.sleep_downscale(1, 8);
                nautilus.siph_233.sleep_downscale(1, 8);
            }
        }
        if ((tick_count & 31u) == 0u) {
            int32_t primed = 0, sum_d = 0, cnt = 0;
            IntrinsicEngramPlasticity::measure_layer(what_carpet.layer, what_carpet.params.base_theta, primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(vis_hier.it_vwfa,  vis_hier.p_it.base_theta,      primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(hemi_L.l23,        hemi_L.p_l23.base_theta,       primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(hemi_R.l23,        hemi_R.p_l23.base_theta,       primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(lang.wernicke,     lang.p_wern.base_theta,        primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(lang.ba44,         lang.p_ba44.base_theta,        primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(pm_tract,          p_pm.base_theta,               primed, sum_d, cnt);
            IntrinsicEngramPlasticity::measure_layer(spt_tract,         p_spt.base_theta,              primed, sum_d, cnt);
            circadian.engram_stats.last_primed_neurons = primed;
            circadian.engram_stats.last_mean_delta_q8  = (cnt > 0) ? ((sum_d << 8) / cnt) : 0;
        }

        // Clear waking echo playback cleanly when VLPO sleep engages (no sleep-talking or stale dawn echo!)
        if (circadian.is_sleeping) {
            wm_replaying = false;
            wm_rec_len   = 0;
        }
        const bool gpi_inhibiting = bg.gpi_locked || lang.force_inner_speech || circadian.is_sleeping;
        const bool can_speak = !gpi_inhibiting;

        // BROCA BA45 EXCLUSIVE EXECUTIVE MULTIPLEXING (ZERO 4-way wave interference!):
        //   Priority 1: Ventral Naming (`coherent_rec`) -> clean learned visual-to-vocal name!
        //   Priority 2: Ordered Dorsal Imitation (`wm_replaying` chronological C -> V playback!)
        //   Priority 3: Autonomous Broca BA44 / MotorSeq continuation!
        const bool use_ventral_name = coherent_rec;
        const bool use_ordered_imit = (!use_ventral_name && can_speak && enable_mirror && wm_replaying && wm_play_pos < wm_rec_len);
        const WmSeqFrame* play_fr = nullptr;
        if (use_ordered_imit) {
            play_fr = &wm_seq_buf[static_cast<size_t>(wm_play_pos++)];
            if (wm_play_pos >= wm_rec_len) wm_replaying = false;
        }

        for (int i = 0; i < kAudN; ++i) {
            int32_t rd = 0;
            if (use_ventral_name) {
                rd = (rec_tract[i] > 40 ? rec_tract[i] : 0);
            } else if (play_fr) {
                if (play_fr->tract_sp[i] > 0) rd = 165;
            } else if (can_speak) {
                rd = (seq_next[i] >> 1) + (lang.ba44_motor_plan[i] >> 2);
                if (enable_mirror && wm_tract.ca[i] >= 36 && wm_rec_len == 0) {
                    rd += std::min<int32_t>(145, static_cast<int32_t>(wm_tract.ca[i]));
                }
            }
            if (rd > 0) spt_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(spt_tract.v_pos[i], static_cast<int16_t>(std::min<int32_t>(220, rd)));
            spt_gpi_inh_t_[i] = gpi_inhibiting ? int8_t(1) : int8_t(0);
        }
        for (int p = 0; p < kPitchN; ++p) {
            int32_t rd = 0;
            if (use_ventral_name) {
                rd = (rec_src[p] > 40 ? rec_src[p] : 0);
            } else if (play_fr) {
                if (play_fr->src_sp[p] > 0) rd = 165;
            } else if (can_speak && enable_mirror && wm_source.ca[p] >= 36 && wm_rec_len == 0) {
                rd = std::min<int32_t>(155, static_cast<int32_t>(wm_source.ca[p]));
            }
            if (rd > 0) spt_source.v_pos[p] = RetinotopicLayer::sat_add_i16(spt_source.v_pos[p], static_cast<int16_t>(std::min<int32_t>(220, rd)));
            spt_gpi_inh_s_[p] = gpi_inhibiting ? int8_t(1) : int8_t(0);
        }

        // Fast Gamma Consonant Attack Premotor (`pm_cons 233 n`):
        // Driven by Left-Hemisphere Gamma `delta` onsets AND unvoiced fricative bands (`i >= kFricStart`)!
        if (can_speak) {
            int16_t* cvp = pm_cons.v_pos.data();
            if (play_fr) {
                for (int i = 0; i < kAudN; ++i) {
                    if (play_fr->delta_sp[i] > 0) {
                        cvp[i] = RetinotopicLayer::sat_add_i16(cvp[i], 135);
                    } else if (i >= CochlearHelixGeom::kFricStart && play_fr->tract_sp[i] > 0) {
                        cvp[i] = RetinotopicLayer::sat_add_i16(cvp[i], 140);
                    }
                }
            } else if (!use_ventral_name) {
                for (int i = CochlearHelixGeom::kFricStart; i < kAudN; ++i) {
                    if (hemi_L.l5.spike[i] > 0 && lang.ba44_motor_plan[i] > 45) {
                        cvp[i] = RetinotopicLayer::sat_add_i16(cvp[i], 110);
                    }
                }
            }
        }
        if (use_avx2) pm_cons.step_avx2(p_pm_cons, nullptr, spt_gpi_inh_t_.data(), nullptr);
        else          pm_cons.step_scalar(p_pm_cons, nullptr, spt_gpi_inh_t_.data(), nullptr);

        if (use_avx2) {
            spt_tract.step_avx2(p_spt, nullptr, spt_gpi_inh_t_.data(), nullptr);
            spt_source.step_avx2(p_spt, nullptr, spt_gpi_inh_s_.data(), nullptr);
        } else {
            spt_tract.step_scalar(p_spt, nullptr, spt_gpi_inh_t_.data(), nullptr);
            spt_source.step_scalar(p_spt, nullptr, spt_gpi_inh_s_.data(), nullptr);
        }

        const int8_t* seq_stream = ext_hearing_now ? cochlea.l0_tract.spike.data() : vocal.motor_tract.spike.data();
        motor_seq.step_and_learn(seq_stream, enable_seq_learning && ext_hearing_now);

        // 11. 100% NEURONAL Premotor/Cerebellar Theta Smoother (`pm_tract`, `pm_source`)
        //     + Basket/Chandelier Lateral Peak-Competition Interneurons (`pm_inh_tract`, `pm_inh_source`)!
        //     ZERO `premotor_tract_q8[]`, ZERO `smooth_pm[]`, ZERO algorithmic `loc_max`!
        int16_t mot_src[kPitchN]{};
        int16_t mot_tract[kAudN]{};
        int32_t breath_q8 = 0;
        int     tonal_idx = -1;

        if (can_speak) {
            if (enable_mirror && spt_tonal_hold_ms > 0 && spt_tonal_hold_idx >= 0) {
                --spt_tonal_hold_ms;
                tonal_idx = spt_tonal_hold_idx;
            }
            // Direct 1-to-1 synaptic projection `spt_tract -> pm_tract` (zero formant-width bias;
            // InverseCochlearVocal handles physical `s+-1` basilar diffusion smoothly!)
            for (int i = 0; i < kAudN; ++i) {
                if (spt_tract.spike[i] > 0) {
                    pm_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(pm_tract.v_pos[i], 115);
                }
            }
            for (int p = 0; p < kPitchN; ++p) {
                if (spt_source.spike[p] > 0) {
                    pm_source.v_pos[p] = RetinotopicLayer::sat_add_i16(pm_source.v_pos[p], 115);
                }
            }
        }

        // Basket/Chandelier Inhibitory Interneurons (`pm_inh_tract`):
        // Purely local lateral surround (5..10 nodes along helix) sharpens each formant ridge cleanly!
        for (int i = 0; i < kAudN; ++i) {
            uint16_t self_ca = pm_tract.ca[i];
            int lo = std::max(0, i - 10);
            int hi = std::min(kAudN - 1, i + 10);
            uint16_t nbr_max = 0;
            for (int j = lo; j <= hi; ++j) {
                if (std::abs(j - i) >= 5 && pm_tract.ca[j] > nbr_max) nbr_max = pm_tract.ca[j];
            }
            if (nbr_max > self_ca + 28) {
                int16_t idrv = static_cast<int16_t>(std::min<int32_t>(140, (nbr_max - self_ca) * 2));
                pm_inh_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(pm_inh_tract.v_pos[i], idrv);
            }
        }
        // Global Pitch WTA Inhibitory Interneurons (`pm_inh_source`): single voice F0!
        uint16_t max_p_ca = 0;
        int      max_p_id = -1;
        for (int p = 0; p < kPitchN; ++p) {
            if (pm_source.ca[p] > max_p_ca) { max_p_ca = pm_source.ca[p]; max_p_id = p; }
        }
        if (max_p_id >= 0 && max_p_ca >= 24) {
            for (int p = 0; p < kPitchN; ++p) {
                if (std::abs(p - max_p_id) >= 2) {
                    pm_inh_source.v_pos[p] = RetinotopicLayer::sat_add_i16(pm_inh_source.v_pos[p], 125);
                }
            }
        }

        if (use_avx2) {
            pm_inh_tract.step_avx2(p_pm_inh, nullptr, nullptr, nullptr);
            pm_inh_source.step_avx2(p_pm_inh, nullptr, nullptr, nullptr);
        } else {
            pm_inh_tract.step_scalar(p_pm_inh, nullptr, nullptr, nullptr);
            pm_inh_source.step_scalar(p_pm_inh, nullptr, nullptr, nullptr);
        }
        for (int i = 0; i < kAudN; ++i)   pm_lat_inh_t_[i] = (pm_inh_tract.spike[i] > 0 || !can_speak) ? int8_t(1) : int8_t(0);
        for (int p = 0; p < kPitchN; ++p) pm_lat_inh_s_[p] = (pm_inh_source.spike[p] > 0 || !can_speak) ? int8_t(1) : int8_t(0);

        if (use_avx2) {
            pm_tract.step_avx2(p_pm, nullptr, pm_lat_inh_t_.data(), nullptr);
            pm_source.step_avx2(p_pm, nullptr, pm_lat_inh_s_.data(), nullptr);
        } else {
            pm_tract.step_scalar(p_pm, nullptr, pm_lat_inh_t_.data(), nullptr);
            pm_source.step_scalar(p_pm, nullptr, pm_lat_inh_s_.data(), nullptr);
        }

        bool cortical_speaking = false;
        if (can_speak && tonal_idx < 0) {
            // 1. Check Fast Gamma Consonant Burst (`pm_cons`, especially unvoiced fricatives/aspirations)!
            int cons_fric_sp = 0;
            int cons_mid_sp  = 0;
            for (int i = 0; i < kAudN; ++i) {
                if (pm_cons.spike[i] > 0) {
                    if (i >= CochlearHelixGeom::kFricStart) ++cons_fric_sp;
                    else if (i >= 55)                       ++cons_mid_sp;
                }
            }
            const bool unvoiced_cons_phase = (play_fr && play_fr->unvoiced_breath != 0 && (cons_fric_sp >= 1 || cons_mid_sp >= 2));

            // 2. Reciprocal Voiced/Unvoiced Separation (eliminates structured noise simultaneous with vowels!):
            //    - During an unvoiced consonant attack -> crisp breath/fricative burst, glottal vowel yielded!
            //    - During a voiced vowel nucleus -> clean Theta formants, stray fricative bleed suppressed!
            int pm_act = 0;
            if (unvoiced_cons_phase) {
                breath_q8 = 195;
                for (int i = 55; i < kAudN; ++i) {
                    if (pm_cons.spike[i] > 0 || (play_fr && play_fr->tract_sp[i] > 0)) {
                        mot_tract[i] = 185;
                        ++pm_act;
                    }
                }
            } else {
                for (int i = 0; i < kAudN; ++i) {
                    if (pm_tract.spike[i] > 0) {
                        // Suppress stray fricative hiss during clean voiced vowels unless cons burst demands it
                        if (i >= CochlearHelixGeom::kFricStart && cons_fric_sp == 0) continue;
                        mot_tract[i] = 175;
                        ++pm_act;
                    } else if (pm_cons.spike[i] > 0 && i >= 60) {
                        mot_tract[i] = 155;
                        ++pm_act;
                    }
                }
                bool any_p = false;
                for (int p = 0; p < kPitchN; ++p) {
                    if (pm_source.spike[p] > 0) {
                        mot_src[p] = 175;
                        any_p = true;
                    }
                }
                if (pm_act >= 1 && !any_p) {
                    int p_use = (max_p_id >= 0 && max_p_ca >= 24) ? max_p_id : vocal.geom.nearest_pitch_node(155.0);
                    mot_src[p_use] = 165;
                }
            }
            cortical_speaking = (pm_act >= 1 || unvoiced_cons_phase);
        }

        // Primary mammalian PAG34 curiosity/looming initiator (yields cleanly whenever cortex speaks, STN stops, Inner Speech, or SLEEP!)
        pag.step_1ms(lc_ne_q8, loom_q8, bg.stn_stop_active || lang.force_inner_speech || cortical_speaking || wm_replaying || circadian.is_sleeping,
                     mot_src, mot_tract, use_avx2);

        // Articulatory Motor Ganglion (`34` Konio phase cores + `55` Parvo place satellites):
        // Orchestrates physical consonant occlusion/release/VOT/nasality during infant canonical babbling & A1 bursts!
        art_ganglion.step_1ms(pag, can_speak && !circadian.is_sleeping,
                              thalamo_a1.last_burst_sp, thalamo_a1.last_sweep_up_sp, thalamo_a1.last_sweep_dn_sp, use_avx2);
        if (art_ganglion.out_constr_q8 > 0 || art_ganglion.out_nasal_q8 > 0 || vocal.art_active_now) {
            vocal.step_articulatory_1ms(art_ganglion.out_constr_q8, art_ganglion.out_place_q8,
                                        art_ganglion.out_voice_q8, art_ganglion.out_nasal_q8, mot_tract);
        }

        vocal.step_motor_1ms(mot_src, mot_tract, breath_q8, tonal_idx, use_avx2);
        ++tick_count;
    }

    // Convenience full offline tick from grayscale frames & 48 kHz PCM
    void step_tick_offline(const uint8_t* cam_l_y,
                           const uint8_t* cam_r_y,
                           int cam_w,
                           int cam_h,
                           const int16_t* pcm48,
                           int16_t out_vocal_pcm48[48],
                           bool use_avx2 = true) noexcept {
        int16_t drv_l[kVisN]{};
        int16_t drv_r[kVisN]{};
        int16_t sc_v[kSCN]{};
        if (cam_l_y) retina.process_eye_frame(0, cam_l_y, cam_w, cam_h, cam_w, drv_l, use_avx2);
        if (cam_r_y) retina.process_eye_frame(1, cam_r_y, cam_w, cam_h, cam_w, drv_r, use_avx2);
        retina.fuse_stereo_and_sc(drv_l, drv_r, cam_r_y != nullptr, last_vis_binoc, sc_v);

        int16_t zero_pcm[48]{};
        cochlea.process_dsp_1ms(pcm48 ? pcm48 : zero_pcm, use_avx2);
        step_tick_from_inputs(last_vis_binoc, sc_v, cochlea.frame, cochlea.frame.total_rms, false, use_avx2);
        if (out_vocal_pcm48) vocal.synthesize_1ms(out_vocal_pcm48);
    }

    // Full Dual-Stream BGRA Tick (Live Stereo Hardware path: Ventral Parvo/Konio -> PyrVis, Dorsal Magno+Near -> SC!)
    void step_tick_bgra_live(const uint8_t* bgra_l,
                             const uint8_t* bgra_r,
                             int cam_w,
                             int cam_h,
                             bool update_disparity,
                             const HelicalFrame& aud_l,
                             int32_t rms_r,
                             bool has_stereo_mic,
                             bool use_avx2 = true,
                             const HelicalFrame* aud_r_opt = nullptr) noexcept {
        int16_t drv_l[kVisN]{};
        int16_t drv_r[kVisN]{};
        if (bgra_l) retina.process_eye_bgra(0, bgra_l, cam_w, cam_h, drv_l, use_avx2);
        if (bgra_r) retina.process_eye_bgra(1, bgra_r, cam_w, cam_h, drv_r, use_avx2);
        if (bgra_l && bgra_r && update_disparity) {
            retina.compute_stereo_disparity(bgra_l, bgra_r, cam_w, cam_h, use_avx2);
        }

        // Dual Visual Streams!
        //   Ventral (fused Parvo+Konio+Magno) -> VisualPyramid1597 -> WHAT
        //   Dorsal  (PURE Magno motion + Stereo Nearness, ZERO static wall edges!) -> SC(89) WHERE!
        int16_t sc_dorsal[kSCN]{};
        int32_t sc_acc[kSCN]{};
        int32_t sc_cnt[kSCN]{};
        for (int i = 0; i < kVisN; ++i) {
            int32_t v = (bgra_r) ? ((static_cast<int32_t>(drv_l[i]) + drv_r[i]) >> 1) : drv_l[i];
            last_vis_binoc[i] = static_cast<int16_t>(v);

            int32_t ml = std::abs(static_cast<int32_t>(retina.magno_drv[0][i]));
            int32_t mr = bgra_r ? std::abs(static_cast<int32_t>(retina.magno_drv[1][i])) : ml;
            int32_t mag = (ml + mr) >> 1;
            // Dorsal SC responds to REAL motion (`Magno`) and approaching looming (`looming_q8 > 40`),
            // NOT sitting calmly at a fixed distance!
            int32_t near_b = (retina.looming_q8 > 40 && retina.disp_conf[i] > 0 && retina.disp_px[i] >= 12) ? 45 : 0;
            int32_t sal = mag + near_b;
            if (sal > 24) {
                uint8_t s = retina.node_to_sc[i];
                sc_acc[s] += sal;
                ++sc_cnt[s];
            }
        }
        for (int s = 0; s < kSCN; ++s) {
            sc_dorsal[s] = (sc_cnt[s] > 0) ? static_cast<int16_t>(std::min<int32_t>(180, sc_acc[s] / sc_cnt[s])) : int16_t(0);
        }

        step_tick_from_inputs(last_vis_binoc, sc_dorsal, aud_l, rms_r, has_stereo_mic, use_avx2, aud_r_opt);
    }
};

} // namespace b4v1
