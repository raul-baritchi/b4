#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  IntrinsicEngramPlasticity:
//    Level-3 Memory — Biological Intrinsic Excitability Allocation (`theta[i]`)
//    & Sleep Homeostatic Renormalization (CREB / Tononi-Cirelli SHY)!
//    Operates directly on `RetinotopicLayer::theta[i]` (ZERO changes to `neuron.hpp`,
//    0 extra RAM bytes, 100% pure integer, bit-exact `AVX2 == Scalar`!):
//      - WAKE (`engram_gate == true`): coherently firing neurons (`spike > 0 && ca >= 48`)
//        lower their individual firing threshold `theta[i]` down to `base - 22`
//        ("primed engram": survives long after fast `v_pos` and `ca` decay to 0!).
//        Anti-runaway brake nudges chronically saturated neurons (`ca >= 224`) upward.
//      - SLEEP (`vlpo_sleeping == true`): during slow homeostatic cadence, `theta[i]`
//        gently renormalizes back toward `base_theta`, preventing excitability saturation
//        while keeping the deepest engrams relatively primed for morning recall!
// ============================================================================
struct IntrinsicEngramStats {
    uint64_t total_engram_allocs   = 0;
    uint64_t total_sleep_renorms   = 0;
    int32_t  last_primed_neurons   = 0;
    int32_t  last_mean_delta_q8    = 0; // Mean (base_theta - theta[i]) << 8 across tracked sheets
};

class IntrinsicEngramPlasticity {
public:
    static constexpr int16_t kMaxDrop = 22; // Max priming below base_theta (safe: 0 silence hallucinations!)
    static constexpr int16_t kMaxRise = 24; // Max homeostatic rise above base_theta

    static inline void step_layer_wake(RetinotopicLayer& layer,
                                       int16_t base_theta,
                                       bool engram_gate,
                                       IntrinsicEngramStats& stats) noexcept {
        const size_t n = layer.count;
        int16_t*        th = layer.theta.data();
        const int8_t*   sp = layer.spike.data();
        const uint16_t* ca = layer.ca.data();
        const int16_t   lo = static_cast<int16_t>(std::max<int>(32, static_cast<int>(base_theta) - kMaxDrop));
        const int16_t   hi = static_cast<int16_t>(static_cast<int>(base_theta) + kMaxRise);

        for (size_t i = 0; i < n; ++i) {
            // Biological Ca2+/CaMKII/CREB intrinsic excitability allocation:
            // Sustained burst calcium (`ca >= 88`) during a gated learning window primes `theta[i]` downward
            // without depending on exact tick-modulo alignment; single stray spikes stay below 88!
            if (engram_gate && (ca[i] >= 88 || (sp[i] > 0 && ca[i] >= 48))) {
                if (th[i] > lo) {
                    --th[i];
                    ++stats.total_engram_allocs;
                }
            } else if (!engram_gate && ca[i] >= 248) {
                // Chronically saturated ungated neuron -> homeostatic anti-runaway upward brake
                if (th[i] < hi) ++th[i];
            }
        }
    }

    static inline void step_layer_sleep_renorm(RetinotopicLayer& layer,
                                               int16_t base_theta,
                                               IntrinsicEngramStats& stats) noexcept {
        const size_t n = layer.count;
        int16_t* th = layer.theta.data();
        for (size_t i = 0; i < n; ++i) {
            if (th[i] < base_theta) {
                ++th[i];
                ++stats.total_sleep_renorms;
            } else if (th[i] > base_theta) {
                --th[i];
                ++stats.total_sleep_renorms;
            }
        }
    }

    static inline void measure_layer(const RetinotopicLayer& layer,
                                     int16_t base_theta,
                                     int32_t& out_primed,
                                     int32_t& out_sum_drop,
                                     int32_t& out_count) noexcept {
        const size_t n = layer.count;
        const int16_t* th = layer.theta.data();
        for (size_t i = 0; i < n; ++i) {
            int32_t drop = static_cast<int32_t>(base_theta) - static_cast<int32_t>(th[i]);
            if (drop >= 4) ++out_primed;
            out_sum_drop += drop;
        }
        out_count += static_cast<int32_t>(n);
    }
};

// ============================================================================
//  CircadianSleepV1 (`3 x F_9 = 102` uniform B4 AVX2 neurons!):
//    100% Neuronal & Sensor-Driven Mammalian Circadian / Sleep-Wake Flip-Flop
//    (Saper Switch: `SCN + Wake/Orexin <-> VLPO`) completely dissociated from disk I/O!
//
//    Subcortical pathways that BYPASS cortical TRN so the sleeping brain can wake up:
//      1. Retinohypothalamic Tract (`ipRGC ~480 nm` global blue light -> `SCN`)
//      2. Brainstem Auditory Arousal (`high-frequency cochlear bands > 1.3 kHz` -> `SCN/Orexin`)
//
//    Nuclei:
//      - `scn`         (34 n, F_9): Suprachiasmatic Nucleus — responds to global blue light & high-pitch
//                                   sounds; emits the neuronal WAKE PULSE at dawn / alert!
//      - `wake_orexin` (34 n, F_9): Lateral Hypothalamus Orexin wake-stabilizer (bistable hysteresis)
//      - `vlpo`        (34 n, F_9): Ventrolateral Preoptic Nucleus — driven by darkness + silence +
//                                   metabolic Adenosine sleep pressure; tonically engages the `TRN_vis`
//                                   & `TRN_aud` inhibitory sensory gate at nightfall, locks `GPi` motor
//                                   atonia, and opens the internal sleep homeostasis window!
// ============================================================================
class CircadianSleepV1 {
public:
    static constexpr int     kN                 = 34;    // F_9
    static constexpr int     kDarkOnsetMs       = 8000;  // 8 s of real continuous darkness+silence when fresh (faster if tired)
    static constexpr int32_t kNapEnterAdenosine = 62000; // Extreme Process-S metabolic fatigue -> daytime infant nap!
    static constexpr int32_t kNapExitAdenosine  = 16000; // Rested adenosine threshold -> natural calm wake from daytime nap!
    static constexpr int32_t kNapOverloadThr    = 150;   // Neural saturation (CA3 + theta[i] load) threshold [0..255]
    static constexpr int32_t kNapDwellMs        = 250;   // Sustained overload duration before VLPO overrides daylight SCN

    NeuronParams     p_scn;
    NeuronParams     p_wake;
    NeuronParams     p_vlpo;

    RetinotopicLayer scn;         // 34 n: Suprachiasmatic Nucleus (blue light + high-pitch wake pulse!)
    RetinotopicLayer wake_orexin; // 34 n: Orexin/Hypocretin wake-stabilizer
    RetinotopicLayer vlpo;        // 34 n: Ventrolateral Preoptic sleep nucleus (-> TRN gate!)

    // Endogenous pure-integer state (zero float!)
    bool     is_sleeping         = false;
    bool     is_daytime_nap      = false; // True when Process-S overload triggered a polyphasic daytime nap!
    int32_t  iprgc_blue_q8       = 0;     // [0..255] global melanopsin (~480 nm) blue luminance
    int32_t  hi_sound_q8         = 0;     // [0..255] high-frequency (>1.3 kHz) subcortical sound arousal
    int32_t  last_overload_q8    = 0;     // [0..255] combined CA3 + theta[i] neural saturation pressure
    int32_t  adenosine_q16       = 0;     // [0..65535] metabolic sleep pressure from waking cortical firing
    int32_t  dark_calm_ms        = 0;     // Continuous darkness + silence duration (ms)
    int32_t  overload_dwell_ms   = 0;     // Continuous Process-S overload duration (ms)
    int32_t  wake_pulse_ms       = 0;     // Active SCN wake-pulse tail (ms) -> boosts LC-NE!
    int16_t  vlpo_sleep_gate_q8  = 0;     // [0..255] tonic/spindle sleep gate drive into TRN_vis & TRN_aud!
    uint32_t spindle_tick        = 0;     // ~12 Hz (84 ms period) thalamic sleep-spindle oscillation counter
    uint32_t wake_tick_          = 0;     // Waking tick counter for realistic ~12-17 min adenosine buildup
    bool     spindle_crest       = false;

    int      last_scn_spikes     = 0;
    int      last_wake_spikes    = 0;
    int      last_vlpo_spikes    = 0;
    uint64_t total_sleep_entries = 0;
    uint64_t total_daytime_naps  = 0;
    uint64_t total_wake_pulses   = 0;
    uint64_t total_sleep_ticks   = 0;

    IntrinsicEngramStats engram_stats{};

    CircadianSleepV1()
        : scn(kN, 1, 95),
          wake_orexin(kN, 1, 90),
          vlpo(kN, 1, 95) {
        p_scn.base_theta     = 95;
        p_scn.w_prox         = 0;
        p_scn.w_dist         = 40;
        p_scn.delta_ca       = 32;
        p_scn.leak_v_shift   = 3;
        p_scn.leak_ca_shift  = 5;
        p_scn.weber_shift    = 4;
        p_scn.ca_theta_shift = 4;

        p_wake.base_theta     = 90;
        p_wake.w_prox         = 0;
        p_wake.w_dist         = 40;
        p_wake.delta_ca       = 30;
        p_wake.leak_v_shift   = 3;
        p_wake.leak_ca_shift  = 5;
        p_wake.weber_shift    = 4;
        p_wake.ca_theta_shift = 5;

        p_vlpo.base_theta     = 95;
        p_vlpo.w_prox         = 0;
        p_vlpo.w_dist         = 40;
        p_vlpo.delta_ca       = 36;
        p_vlpo.leak_v_shift   = 3;
        p_vlpo.leak_ca_shift  = 5;
        p_vlpo.weber_shift    = 4;
        p_vlpo.ca_theta_shift = 5;

        inh_from_vlpo_.resize(kN, 0);
        inh_from_wake_.resize(kN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return scn.count + wake_orexin.count + vlpo.count;
    }

    void reset() noexcept {
        scn.reset(p_scn.base_theta);
        wake_orexin.reset(p_wake.base_theta);
        vlpo.reset(p_vlpo.base_theta);
        // Start naturally AWAKE with refreshed Orexin tone
        for (int i = 0; i < kN; ++i) wake_orexin.ca[i] = 64;
        is_sleeping         = false;
        is_daytime_nap      = false;
        iprgc_blue_q8       = 0;
        hi_sound_q8         = 0;
        last_overload_q8    = 0;
        adenosine_q16       = 0;
        dark_calm_ms        = 0;
        overload_dwell_ms   = 0;
        wake_pulse_ms       = 0;
        vlpo_sleep_gate_q8  = 0;
        spindle_tick        = 0;
        wake_tick_          = 0;
        spindle_crest       = false;
        last_scn_spikes     = 0;
        last_wake_spikes    = 0;
        last_vlpo_spikes    = 0;
        total_sleep_entries = 0;
        total_daytime_naps  = 0;
        total_wake_pulses   = 0;
        total_sleep_ticks   = 0;
        engram_stats        = IntrinsicEngramStats{};
    }

    // Step 1 ms of the 100% sensor-driven Two-Process (Process C + Process S) Circadian & Sleep circuit:
    //   - `blue_mel_q8`     : global retinal melanopsin (~480 nm) blue luminance [0..255]
    //   - `hi_aud_q8`       : subcortical high-frequency (>1.3 kHz) sound energy above floor [0..255]
    //   - `cortical_act_q8` : waking cortical metabolic activity [0..255] (accumulates Adenosine!)
    //   - `overload_q8`     : combined Hippocampal CA3 + cortical/motor theta[i] saturation [0..255]
    //                         (enables biological infant polyphasic daytime naps when Process S > Process C!)
    void step(int32_t blue_mel_q8,
              int32_t hi_aud_q8,
              int32_t cortical_act_q8,
              bool    use_avx2 = true,
              int32_t overload_q8 = 0) noexcept {
        iprgc_blue_q8    = std::clamp<int32_t>(blue_mel_q8, 0, 255);
        hi_sound_q8      = std::clamp<int32_t>(hi_aud_q8,   0, 255);
        last_overload_q8 = std::clamp<int32_t>(overload_q8, 0, 255);

        const bool has_blue_light = (iprgc_blue_q8 >= 28);
        const bool has_hi_sound   = (hi_sound_q8 >= 32);
        const bool urgent_alarm   = (hi_sound_q8 >= 145);
        const bool dark_and_calm  = (!has_blue_light && !has_hi_sound);

        // 1. Metabolic Adenosine Sleep Pressure (Process S) & Nightfall/Overload Integration (pure integer!)
        if (!is_sleeping) {
            ++wake_tick_;
            // Realistic waking adenosine buildup (~11-17 min of active play from 0 -> 65535!)
            if ((wake_tick_ & 15u) == 0u) {
                int32_t add_ad = 1 + (cortical_act_q8 >> 6);
                adenosine_q16 = std::min<int32_t>(65535, adenosine_q16 + add_ad);
            }
            if (dark_and_calm) {
                dark_calm_ms = std::min<int32_t>(600000, dark_calm_ms + 1);
            } else {
                dark_calm_ms = std::max<int32_t>(0, dark_calm_ms - 8);
            }
            if (adenosine_q16 >= kNapEnterAdenosine && last_overload_q8 >= kNapOverloadThr && !urgent_alarm) {
                overload_dwell_ms = std::min<int32_t>(60000, overload_dwell_ms + 1);
            } else {
                overload_dwell_ms = std::max<int32_t>(0, overload_dwell_ms - 4);
            }
        } else {
            // During sleep, adenosine clears metabolically (~50 s full restorative nap from 65535 -> 16000!)
            adenosine_q16 = std::max<int32_t>(0, adenosine_q16 - 1);
            ++total_sleep_ticks;
            if (is_daytime_nap && (adenosine_q16 <= kNapExitAdenosine || urgent_alarm)) {
                is_daytime_nap = false;
            }
        }

        // Dynamic biological sleep-onset latency (Process C nightfall OR Process S infant overload nap!)
        const int32_t ad_eff_q8 = std::min<int32_t>(256, (adenosine_q16 * 340) >> 16);
        const int32_t onset_ms  = std::max<int32_t>(60, (kDarkOnsetMs * (256 - ad_eff_q8)) >> 8);
        const bool nightfall_ready = dark_and_calm && (dark_calm_ms >= onset_ms);
        const bool nap_ready       = (!is_sleeping && overload_dwell_ms >= kNapDwellMs && !urgent_alarm);
        const bool nap_override    = (nap_ready || (is_sleeping && is_daytime_nap && !urgent_alarm));

        // 2. Mutual shunting GABA_A flags (`vn <= vp`: zero hyperpolarization backlog!) from previous flip-flop state
        int8_t* i_vlpo = inh_from_vlpo_.data();
        int8_t* i_wake = inh_from_wake_.data();
        for (int i = 0; i < kN; ++i) {
            i_vlpo[i] = (vlpo.spike[i] > 0 || (is_sleeping && vlpo.ca[i] >= 32) || nap_override) ? int8_t(1) : int8_t(0);
            i_wake[i] = (scn.spike[i] > 0 || wake_orexin.spike[i] > 0) ? int8_t(1) : int8_t(0);
        }

        // 3. SCN (`34 n`): driven by ipRGC Blue Light (~480 nm) + High-Frequency Sound Arousal!
        //    Normal night VLPO shunt = 72 (easily woken by dawn blue light <=145 or high sound <=155).
        //    During Process-S infant daytime nap (`nap_override`), homeostatic VLPO adenosine shunt = 175
        //    shields sleep from normal room daylight until rested (while urgent alarm >=145 still wakes!).
        int32_t scn_drv = 0;
        if (has_blue_light) scn_drv += std::min<int32_t>(145, 58 + ((iprgc_blue_q8 - 28) * 2));
        if (has_hi_sound)   scn_drv += std::min<int32_t>(155, 68 + ((hi_sound_q8   - 32) * 2));
        {
            int16_t* svp = scn.v_pos.data();
            int16_t* svn = scn.v_neg.data();
            const int16_t d16 = static_cast<int16_t>(std::min<int32_t>(185, scn_drv));
            const int16_t vlpo_shunt = nap_override ? int16_t(175) : int16_t(72);
            for (int i = 0; i < kN; ++i) {
                if (d16 > 0) svp[i] = RetinotopicLayer::sat_add_i16(svp[i], d16);
                if (i_vlpo[i] > 0) {
                    svn[i] = std::min<int16_t>(svp[i], RetinotopicLayer::sat_add_i16(svn[i], vlpo_shunt));
                }
            }
        }
        if (use_avx2) scn.step_avx2(p_scn, nullptr, nullptr, nullptr);
        else          scn.step_scalar(p_scn, nullptr, nullptr, nullptr);

        // 4. Wake / Orexin Stabilizer (`34 n`): excited by SCN spikes + wake sustain, shunted by VLPO!
        int scn_sp = 0;
        int scn_act = 0;
        for (int i = 0; i < kN; ++i) {
            if (scn.spike[i] > 0) ++scn_sp;
            if (scn.spike[i] > 0 || scn.ca[i] >= 32) ++scn_act;
        }
        {
            int16_t* wvp = wake_orexin.v_pos.data();
            int16_t* wvn = wake_orexin.v_neg.data();
            int32_t wdrv = 0;
            if (!nap_override) {
                if (scn_sp >= 4)                           wdrv += 125;
                else if (has_blue_light || has_hi_sound)   wdrv += 90;
                else if (!is_sleeping && !nightfall_ready) wdrv += 52; // Bistable wake hold before nightfall!
            }
            const int16_t d16 = static_cast<int16_t>(std::min<int32_t>(165, wdrv));
            const int16_t w_shunt = nap_override ? int16_t(175) : int16_t(90);
            for (int i = 0; i < kN; ++i) {
                if (d16 > 0) wvp[i] = RetinotopicLayer::sat_add_i16(wvp[i], d16);
                if (i_vlpo[i] > 0) {
                    wvn[i] = std::min<int16_t>(wvp[i], RetinotopicLayer::sat_add_i16(wvn[i], w_shunt));
                }
            }
        }
        if (use_avx2) wake_orexin.step_avx2(p_wake, nullptr, nullptr, nullptr);
        else          wake_orexin.step_scalar(p_wake, nullptr, nullptr, nullptr);

        // 5. VLPO Sleep Nucleus (`34 n`): excited by Nightfall OR Process-S Overload, shunted by SCN & Orexin!
        {
            int16_t* vvp = vlpo.v_pos.data();
            int16_t* vvn = vlpo.v_neg.data();
            int32_t vdrv = 0;
            if (nap_override) {
                vdrv = 155; // Homeostatic Process-S drive cleanly wins over daylight SCN during infant nap!
            } else if (nightfall_ready) {
                vdrv = 82 + (adenosine_q16 >> 10); // 82..146: cleanly wins once SCN & Orexin quiet down!
            } else if (is_sleeping && dark_and_calm) {
                vdrv = 86; // Maintain calm sleep through the night until blue light or high sound arrives!
            }
            const int16_t d16 = static_cast<int16_t>(std::min<int32_t>(160, vdrv));
            for (int i = 0; i < kN; ++i) {
                if (d16 > 0) vvp[i] = RetinotopicLayer::sat_add_i16(vvp[i], d16);
                if (!nap_override && (i_wake[i] > 0 || scn_sp >= 4)) {
                    vvn[i] = vvp[i]; // Full shunting GABA_A clamp when SCN/Orexin wake circuit fires!
                }
            }
        }
        if (use_avx2) vlpo.step_avx2(p_vlpo, nullptr, nullptr, nullptr);
        else          vlpo.step_scalar(p_vlpo, nullptr, nullptr, nullptr);

        int wake_sp = 0, wake_act = 0;
        int vlpo_sp = 0, vlpo_act = 0;
        for (int i = 0; i < kN; ++i) {
            if (wake_orexin.spike[i] > 0) ++wake_sp;
            if (wake_orexin.spike[i] > 0 || wake_orexin.ca[i] >= 36) ++wake_act;
            if (vlpo.spike[i] > 0) ++vlpo_sp;
            if (vlpo.spike[i] > 0 || vlpo.ca[i] >= 40) ++vlpo_act;
        }
        last_scn_spikes  = scn_sp;
        last_wake_spikes = wake_sp;
        last_vlpo_spikes = vlpo_sp;

        // 6. Saper Flip-Flop Transition & SCN Neuronal Wake Pulse!
        if (!is_sleeping) {
            if (vlpo_act >= 14 && scn_act < 6 && wake_sp == 0 && wake_act < 10) {
                is_sleeping    = true;
                is_daytime_nap = nap_ready && !nightfall_ready;
                spindle_tick   = 0;
                overload_dwell_ms = 0;
                ++total_sleep_entries;
                if (is_daytime_nap) ++total_daytime_naps;
            }
        } else {
            if (!nap_override && (scn_act >= 8 || wake_act >= 12)) {
                is_sleeping    = false;
                is_daytime_nap = false;
                wake_pulse_ms  = 140; // Crisp 140 ms neuronal SCN Wake Pulse into LC-NE & Orexin!
                dark_calm_ms   = 0;
                ++total_wake_pulses;
            }
        }

        if (wake_pulse_ms > 0) --wake_pulse_ms;

        // 7. Thalamic Sleep Gate (`vlpo_sleep_gate_q8`) + ~12 Hz (84 ms) Sleep Spindle wave!
        if (is_sleeping) {
            ++spindle_tick;
            const uint32_t ph = spindle_tick % 84u; // ~11.9 Hz mammalian sleep spindle!
            spindle_crest = (ph < 22u);
            int32_t gate = 170 + (vlpo_act * 2) + (spindle_crest ? 45 : 0);
            vlpo_sleep_gate_q8 = static_cast<int16_t>(std::min<int32_t>(255, gate));
        } else {
            spindle_crest = false;
            vlpo_sleep_gate_q8 = 0;
        }
    }

private:
    AlignedBuffer<int8_t> inh_from_vlpo_;
    AlignedBuffer<int8_t> inh_from_wake_;
};

} // namespace b4v1
