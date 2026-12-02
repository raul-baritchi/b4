#pragma once

#include "../../src/neuron.hpp"
#include "../sensory/helical_cochlea_wasapi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace b4v1 {

using b4::NeuronParams;
using b4::RetinotopicLayer;

namespace wasapi_render_v1 {
static constexpr IID kIAudioRenderClient = {
    0xF294ACFC, 0x3146, 0x4483, {0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2}};
} // namespace wasapi_render_v1

// ============================================================================
//  InverseCochlearVocal:
//    Exact Physical Dual of `HelicalCochlea` (N = 233, F_oct = 34)!
//    100% Pure-Integer Q14 | ZERO Codec | ZERO FFT | ZERO Hardcoded Formant Table!
//    Upgraded for B4 v1.0 with ALL 3 universal acoustic excitation regimes:
//      1. Glottal Rosenberg + pure Fant lip-radiation derivative (`u'(t)`):
//         vivid speech vowels & dynamic F0 prosody (`motor_source[68]`), zero bass bias!
//      2. Turbulent airflow (`breath_level_q8` + `fric_level_q8`):
//         wide breath `'H'`, sharp `'S'/'SH'`, and aspirated plosive VOT (`'PA/BA/DA/GA'`)!
//      3. Pure-Tone / Whistle Oscillator (`tonal_level_q8`, Q16 integer sine LUT):
//         rings whistles & pure musical tones cleanly without glottal buzz!
//      4. Direct 1-to-1 corollary discharge (`tract_coupled_q8[233]`) -> feeds `TRN_aud(233)`!
//      5. Exact Zero-Click Drain (`SilenceDrain = 0`)!
// ============================================================================
class InverseCochlearVocal {
public:
    static constexpr int kN      = CochlearHelixGeom::kN;
    static constexpr int kPitchN = CochlearHelixGeom::kPitchN;
    static constexpr int kQShift = 14;
    static constexpr int32_t kQScale = 1 << kQShift;

    int sample_rate = 48000;
    CochlearHelixGeom geom;

    NeuronParams     p_source;
    NeuronParams     p_tract;
    RetinotopicLayer motor_source;
    RetinotopicLayer motor_tract;

    // Neuromuscular states (pure integer)
    int32_t source_env_q8[kPitchN]{};
    int32_t tract_env_q8[kN]{};
    int32_t tract_coupled_q8[kN]{}; // After s±1 diffusion -> also serves as 1:1 TRN_aud corollary!
    int32_t base_ohc_q_q14[kN]{};
    int32_t ohc_q_q14[kN]{};

    // Per-node Q14 Chamberlin SVF resonators
    int32_t f_q14[kN]{};
    uint8_t oversample[kN]{};
    int32_t lp[kN]{};
    int32_t bp[kN]{};

    // Dynamic excitation controls
    int32_t active_pitch_q8 = 150 << 8;
    int32_t voiced_level_q8 = 0;
    int32_t breath_level_q8 = 0;
    int32_t fric_level_q8   = 0;
    int32_t tonal_level_q8  = 0;
    int32_t tonal_hz_q8     = 1000 << 8;
    int32_t output_gain_q8  = 416; // Clean ~1.6x vocal clarity boost (adjustable live; 0*gain==0!)
    bool    closure_mute    = false;

    // Physical Articulatory Tract Mechanics (100% pure-integer Q8/Q14, zero float in synth hot path!):
    // Enables real consonants (plosive occlusion + subglottal pressure burst + VOT + labial/alveolar/velar
    // formant-locus transitions + place-shaped fricatives + 260 Hz nasal murmur)!
    int32_t art_constr_q8    = 0;   // 0 = open vowel, 130..210 = fricative, >=215 = complete plosive occlusion
    int32_t art_place_q8     = 128; // 0..80 Labial (P/B/F/M), 81..169 Alveolar (T/D/S/N), 170..255 Velar (K/G/H)
    int32_t art_voice_q8     = 255; // Glottal voicing target (0 = voiceless P/T/K/S, 255 = voiced B/D/G/M/vowels)
    int32_t art_nasal_q8     = 0;   // Velopharyngeal nasal coupling (M/N)
    int32_t subglottal_p_q8  = 0;   // Pressure accumulated behind complete occlusion
    int32_t burst_env_q8     = 0;   // Active plosive release burst / fricative turbulence envelope
    int32_t burst_place_q8   = 128; // Place of articulation for burst/fricative spectral shaping
    int32_t oral_open_q8     = 256; // 256 = open oral tract, 0 = occluded stop gap
    int32_t nasal_level_q8   = 0;   // Active 260 Hz nasal murmur level
    int     locus_sweep_ms   = 0;   // 32 ms post-release co-articulatory F2 locus transition countdown
    bool    art_active_now   = false;
    int32_t nasal_f_q14      = 0;
    int32_t nasal_lp         = 0;
    int32_t nasal_bp         = 0;
    int32_t burst_lp         = 0;
    int32_t burst_bp         = 0;

    uint32_t glottal_phase_q16 = 0;
    uint32_t tonal_phase_q16   = 0;
    uint32_t noise_rng         = 0x9E3779B9u;
    int32_t  prev_glot         = 0;
    int32_t  out_smooth        = 0;

    // 256-entry pure-integer Q12 sine table for clean whistle / pure-tone regime
    int16_t sine_lut[256]{};

    explicit InverseCochlearVocal(int fs = 48000)
        : sample_rate(fs),
          motor_source(kPitchN, 1, 105),
          motor_tract(kN, 1, 110) {
        p_source.base_theta     = 105;
        p_source.w_prox         = 85;
        p_source.w_dist         = 75;
        p_source.delta_ca       = 34;
        p_source.leak_v_shift   = 3;
        p_source.leak_ca_shift  = 5;
        p_source.weber_shift    = 4;
        p_source.ca_theta_shift = 3;

        p_tract.base_theta      = 110;
        p_tract.w_prox          = 85;
        p_tract.w_dist          = 75;
        p_tract.delta_ca        = 36;
        p_tract.leak_v_shift    = 3;
        p_tract.leak_ca_shift   = 6;
        p_tract.weber_shift     = 4;
        p_tract.ca_theta_shift  = 2;

        for (int i = 0; i < 256; ++i) {
            sine_lut[i] = static_cast<int16_t>(std::lround(std::sin(FibConsts::kTwoPi * i / 256.0) * 2400.0));
        }
        configure(fs);
    }

    void configure(int fs) {
        sample_rate = fs;
        geom.init();
        for (int i = 0; i < kN; ++i) {
            double fc = static_cast<double>(geom.freq_hz[i]);
            uint8_t os = (fc > 0.10 * static_cast<double>(sample_rate)) ? 2u : 1u;
            oversample[i] = os;
            double eff_fs = static_cast<double>(sample_rate) * static_cast<double>(os);
            double f = std::clamp(2.0 * std::sin(FibConsts::kPi * fc / eff_fs), 0.002, 0.72);
            f_q14[i] = static_cast<int32_t>(std::lround(f * kQScale));
            double Q = (i < CochlearHelixGeom::kFricStart) ? 8.5 : 5.0;
            base_ohc_q_q14[i] = static_cast<int32_t>(std::lround((1.0 / Q) * kQScale));
            ohc_q_q14[i] = base_ohc_q_q14[i];
        }
        // Pure Q14 260 Hz nasal murmur resonator
        double nf = std::clamp(2.0 * std::sin(FibConsts::kPi * 260.0 / static_cast<double>(sample_rate)), 0.002, 0.5);
        nasal_f_q14 = static_cast<int32_t>(std::lround(nf * kQScale));
        reset();
    }

    // Mirror descending SOC/MOC Auditory Fovea onto the Vocal Tract resonators (`ohc_q_q14`)!
    // Sharpens target formant peaks ('I', 'O', 'U', 'S') while damping unattended neutral mid-band bleed!
    void apply_moc_fovea(const int16_t* q_scale_q8) noexcept {
        if (!q_scale_q8) return;
        for (int i = 0; i < kN; ++i) {
            int32_t sc = std::clamp<int32_t>(q_scale_q8[i], 144, 384);
            int32_t qv = (base_ohc_q_q14[i] * sc) >> 8;
            ohc_q_q14[i] = std::clamp<int32_t>(qv, 1170, 6554);
        }
    }

    void set_ohc_q(double Q, int lo = 0, int hi = kN - 1) noexcept {
        Q = std::clamp(Q, 1.5, 12.0);
        int32_t qv = static_cast<int32_t>(std::lround((1.0 / Q) * kQScale));
        lo = std::clamp(lo, 0, kN - 1);
        hi = std::clamp(hi, 0, kN - 1);
        for (int i = lo; i <= hi; ++i) ohc_q_q14[i] = qv;
    }

    void reset() noexcept {
        std::memcpy(ohc_q_q14, base_ohc_q_q14, sizeof(ohc_q_q14));
        motor_source.reset(p_source.base_theta);
        motor_tract.reset(p_tract.base_theta);
        std::memset(source_env_q8, 0, sizeof(source_env_q8));
        std::memset(tract_env_q8, 0, sizeof(tract_env_q8));
        std::memset(tract_coupled_q8, 0, sizeof(tract_coupled_q8));
        std::memset(lp, 0, sizeof(lp));
        std::memset(bp, 0, sizeof(bp));
        active_pitch_q8 = 150 << 8;
        voiced_level_q8 = 0;
        breath_level_q8 = 0;
        fric_level_q8   = 0;
        tonal_level_q8  = 0;
        tonal_hz_q8     = 1000 << 8;
        closure_mute    = false;
        art_constr_q8   = 0;
        art_place_q8    = 128;
        art_voice_q8    = 255;
        art_nasal_q8    = 0;
        subglottal_p_q8 = 0;
        burst_env_q8    = 0;
        burst_place_q8  = 128;
        oral_open_q8    = 256;
        nasal_level_q8  = 0;
        locus_sweep_ms  = 0;
        art_active_now  = false;
        nasal_lp        = 0;
        nasal_bp        = 0;
        burst_lp        = 0;
        burst_bp        = 0;
        glottal_phase_q16 = 0;
        tonal_phase_q16   = 0;
        prev_glot       = 0;
        out_smooth      = 0;
    }

    bool is_speaking() const noexcept {
        return (voiced_level_q8 > 16 || breath_level_q8 > 16 || fric_level_q8 > 16 ||
                tonal_level_q8 > 16 || burst_env_q8 > 16 || nasal_level_q8 > 16);
    }

    // Step 1 ms of Physical Articulatory Tract Mechanics (pure integer!):
    // Call BEFORE `step_motor_1ms` when driving consonants/co-articulation so place-shaped bursts,
    // VOT voicing suppression, nasal coupling, and 32 ms F2 locus sweeps couple seamlessly!
    void step_articulatory_1ms(int32_t target_constr_q8,
                               int32_t target_place_q8,
                               int32_t target_voice_q8,
                               int32_t target_nasal_q8,
                               int16_t* inout_tract_drive = nullptr) noexcept {
        target_constr_q8 = std::clamp<int32_t>(target_constr_q8, 0, 255);
        target_place_q8  = std::clamp<int32_t>(target_place_q8,  0, 255);
        target_voice_q8  = std::clamp<int32_t>(target_voice_q8,  0, 255);
        target_nasal_q8  = std::clamp<int32_t>(target_nasal_q8,  0, 255);

        art_constr_q8 += (target_constr_q8 - art_constr_q8) >> 1;
        art_place_q8  += (target_place_q8  - art_place_q8)  >> 1;
        art_voice_q8  += (target_voice_q8  - art_voice_q8)  >> 1;
        art_nasal_q8  += (target_nasal_q8  - art_nasal_q8)  >> 1;

        art_active_now = (art_constr_q8 > 8 || art_nasal_q8 > 8 || subglottal_p_q8 > 0 ||
                          burst_env_q8 > 0 || locus_sweep_ms > 0 || art_voice_q8 < 220);
        if (!art_active_now) {
            oral_open_q8   = 256;
            nasal_level_q8 = 0;
            closure_mute   = false;
            return;
        }

        // Decay burst smoothly (~6 ms burst transient)
        burst_env_q8 -= (burst_env_q8 + 3) >> 2;

        if (art_constr_q8 >= 215) {
            // 1. COMPLETE PLOSIVE / NASAL OCCLUSION: oral tract closed, subglottal pressure builds!
            oral_open_q8   = 0;
            nasal_level_q8 = (art_nasal_q8 >= 90) ? art_nasal_q8 : 0;
            if (art_nasal_q8 < 90) {
                subglottal_p_q8 = std::min<int32_t>(255, subglottal_p_q8 + 26);
            }
            closure_mute = (art_voice_q8 < 100 && art_nasal_q8 < 90);
        } else {
            // 2. RELEASE: if pressure built up behind occlusion, fire physical plosive burst + F2 locus sweep!
            if (subglottal_p_q8 >= 80) {
                burst_env_q8    = subglottal_p_q8;
                burst_place_q8  = art_place_q8;
                subglottal_p_q8 = 0;
                locus_sweep_ms  = 34;
            }
            nasal_level_q8 = (art_nasal_q8 >= 90) ? (art_nasal_q8 >> 1) : 0;
            if (art_constr_q8 >= 130 && target_constr_q8 < 215) {
                // 3. FRICATIVE TURBULENT CONSTRICTION (`F / S / SH`, never triggered on ramp-up into a plosive stop!)
                oral_open_q8   = 185;
                burst_place_q8 = art_place_q8;
                int32_t fr_e   = std::min<int32_t>(240, (art_constr_q8 - 110) * 2);
                if (fr_e > burst_env_q8) burst_env_q8 = fr_e;
                if (inout_tract_drive) {
                    int fc_b = (art_place_q8 <= 80) ? 165 : ((art_place_q8 <= 169) ? 202 : 178);
                    for (int d = -6; d <= 6; ++d) {
                        int j = fc_b + d;
                        if (j >= 0 && j < kN) {
                            inout_tract_drive[j] = static_cast<int16_t>(std::min<int>(215, inout_tract_drive[j] + 155 - std::abs(d) * 14));
                        }
                    }
                }
            } else if (target_constr_q8 >= 215) {
                oral_open_q8 = 0; // Pinch oral tract immediately on stop closure onset!
            } else {
                oral_open_q8 = 256;
            }
            // VOT voicing control: voiceless stops (`P/T/K`) hold glottis muted until `art_voice_q8` rises!
            closure_mute = (art_voice_q8 < 90);
        }

        // 4. CO-ARTICULATORY FORMANT-LOCUS TRANSITION (34 ms post-release sweep!)
        //    Labial (`BA/PA`): rising F2 (band 80 -> 144, +45 deg!)
        //    Velar  (`GA/KA`): falling F2 (band 166 -> 112, -45 deg!)
        //    Alveolar (`DA/TA`): crisp mid-high locus (band 148 -> 124)
        if (locus_sweep_ms > 0) {
            const int u = 34 - locus_sweep_ms; // 0..33
            if (inout_tract_drive && oral_open_q8 > 0) {
                // Smoothly hand off from consonant locus to target vowel F2 so the formant truly moves!
                if (u < 22) {
                    for (int j = 78; j < 175; ++j) inout_tract_drive[j] = static_cast<int16_t>(inout_tract_drive[j] >> 2);
                }
                int locus_b = 124;
                if (burst_place_q8 <= 80)       locus_b = 80  + (u * 64) / 34; // Rising labial transition!
                else if (burst_place_q8 >= 170) locus_b = 166 - (u * 54) / 34; // Falling velar transition!
                else                            locus_b = 148 - (u * 24) / 34; // Alveolar transition!
                for (int d = -2; d <= 2; ++d) {
                    int j = std::clamp(locus_b + d, 0, kN - 1);
                    int16_t add = static_cast<int16_t>(185 - std::abs(d) * 35);
                    inout_tract_drive[j] = static_cast<int16_t>(std::min<int>(220, inout_tract_drive[j] + add));
                }
            }
            --locus_sweep_ms;
        }
    }

    void step_motor_1ms(const int16_t* src_drive,
                        const int16_t* tract_drive,
                        int32_t breath_drive_q8 = 0,
                        int tonal_peak_idx = -1,
                        bool use_avx2 = true) noexcept {
        if (src_drive) {
            for (int p = 0; p < kPitchN; ++p) {
                if (src_drive[p] > 0) motor_source.v_pos[p] = RetinotopicLayer::sat_add_i16(motor_source.v_pos[p], src_drive[p]);
            }
        }
        if (tract_drive) {
            for (int i = 0; i < kN; ++i) {
                if (tract_drive[i] > 0) motor_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(motor_tract.v_pos[i], tract_drive[i]);
            }
        }
        if (use_avx2) {
            motor_source.step_avx2(p_source, nullptr, nullptr, nullptr);
            motor_tract.step_avx2(p_tract, nullptr, nullptr, nullptr);
        } else {
            motor_source.step_scalar(p_source, nullptr, nullptr, nullptr);
            motor_tract.step_scalar(p_tract, nullptr, nullptr, nullptr);
        }

        // 1. Laryngeal F0 population
        int64_t f0_wsum = 0;
        int32_t src_sum = 0;
        for (int p = 0; p < kPitchN; ++p) {
            source_env_q8[p] -= (source_env_q8[p] + 7) >> 3;
            if (motor_source.spike[p] > 0) {
                source_env_q8[p] = std::min<int32_t>(255, source_env_q8[p] + 180);
            }
            if (source_env_q8[p] > 0) {
                int32_t hz_q8 = static_cast<int32_t>(std::lround(geom.freq_hz[p] * 256.0f));
                f0_wsum += static_cast<int64_t>(hz_q8) * source_env_q8[p];
                src_sum += source_env_q8[p];
            }
        }
        if (src_sum > 0 && !closure_mute) {
            int32_t target_f0_q8 = static_cast<int32_t>(f0_wsum / src_sum);
            active_pitch_q8 += (target_f0_q8 - active_pitch_q8) >> 2;
            voiced_level_q8 += (std::min<int32_t>(256, src_sum) - voiced_level_q8) >> 2;
        } else {
            voiced_level_q8 -= (voiced_level_q8 + 3) >> 2;
        }

        // 2. Pure-Tone / Whistle tracker (smooth frequency & amplitude glide!)
        if (!closure_mute && tonal_peak_idx >= 0 && tonal_peak_idx < kN) {
            int32_t target_t_q8 = static_cast<int32_t>(std::lround(geom.freq_hz[tonal_peak_idx] * 256.0f));
            tonal_hz_q8 += (target_t_q8 - tonal_hz_q8) >> 2;
            tonal_level_q8 += (230 - tonal_level_q8) >> 2;
        } else {
            tonal_level_q8 -= (tonal_level_q8 + 3) >> 2;
        }

        int32_t tb = closure_mute ? 0 : std::clamp<int32_t>(breath_drive_q8, 0, 256);
        breath_level_q8 += (tb - breath_level_q8) >> 2;

        // 3. Basilar tract envelopes + s±1 longitudinal co-articulation coupling
        int32_t fric_sum = 0;
        for (int i = 0; i < kN; ++i) {
            const uint8_t sh = geom.env_leak_sh[i];
            tract_env_q8[i] -= (tract_env_q8[i] + ((1 << sh) - 1)) >> sh;
            if (!closure_mute && motor_tract.spike[i] > 0) {
                tract_env_q8[i] = std::min<int32_t>(255, tract_env_q8[i] + 175);
            }
            if (i >= CochlearHelixGeom::kFricStart) fric_sum += tract_env_q8[i];
        }
        int32_t tf = closure_mute ? 0 : std::min<int32_t>(256, fric_sum >> 1);
        fric_level_q8 += (tf - fric_level_q8) >> 1;

        for (int i = 0; i < kN; ++i) {
            int32_t c = tract_env_q8[i];
            int32_t l = (i > 0) ? tract_env_q8[i - 1] : 0;
            int32_t r = (i + 1 < kN) ? tract_env_q8[i + 1] : 0;
            tract_coupled_q8[i] = (c * 2 + l + r) >> 2;
        }
    }

    // 1-to-1 Self-Hearing Mirror helper
    static void mirror_from_cochlea(const HelicalCochlea& coch,
                                    int16_t out_src[kPitchN],
                                    int16_t out_tract[kN],
                                    int32_t& out_breath_q8,
                                    int& out_tonal_idx) noexcept {
        for (int p = 0; p < kPitchN; ++p) {
            out_src[p] = (coch.l0_source.spike[p] > 0) ? int16_t(170) : int16_t(0);
        }
        int32_t active_mid = 0;
        for (int i = 0; i < kN; ++i) {
            int16_t d = (coch.l0_tract.spike[i] > 0) ? int16_t(165) : int16_t(0);
            if (coch.l0_delta.spike[i] > 0) d = static_cast<int16_t>(std::min<int>(215, d + 60));
            out_tract[i] = d;
            if (i >= 50 && i < CochlearHelixGeom::kFricStart && coch.l0_tract.spike[i] > 0) ++active_mid;
        }
        out_tonal_idx = coch.frame.tonal_peak_idx;
        out_breath_q8 = (coch.frame.best_pitch_idx < 0 && !coch.frame.is_tonal && active_mid >= 2) ? 200 : 0;
    }

    // Snapshot packet passed wait-free to the 48 kHz WASAPI render thread
    struct SynthParamsPacket {
        int32_t tract_q8[kN]{};
        int32_t ohc_q_q14[kN]{};
        int32_t pitch_q8       = 150 << 8;
        int32_t voiced_q8      = 0;
        int32_t breath_q8      = 0;
        int32_t fric_q8        = 0;
        int32_t tonal_q8       = 0;
        int32_t tonal_hz_q8    = 1000 << 8;
        int32_t gain_q8        = 416;
        int32_t oral_open_q8   = 256;
        int32_t burst_env_q8   = 0;
        int32_t burst_place_q8 = 128;
        int32_t nasal_level_q8 = 0;
    };

    void export_packet(SynthParamsPacket& pkt) const noexcept {
        std::memcpy(pkt.tract_q8, tract_coupled_q8, sizeof(pkt.tract_q8));
        std::memcpy(pkt.ohc_q_q14, ohc_q_q14, sizeof(pkt.ohc_q_q14));
        pkt.pitch_q8       = active_pitch_q8;
        pkt.voiced_q8      = voiced_level_q8;
        pkt.breath_q8      = breath_level_q8;
        pkt.fric_q8        = fric_level_q8;
        pkt.tonal_q8       = tonal_level_q8;
        pkt.tonal_hz_q8    = tonal_hz_q8;
        pkt.gain_q8        = output_gain_q8;
        pkt.oral_open_q8   = oral_open_q8;
        pkt.burst_env_q8   = burst_env_q8;
        pkt.burst_place_q8 = burst_place_q8;
        pkt.nasal_level_q8 = nasal_level_q8;
    }

    void import_packet(const SynthParamsPacket& pkt) noexcept {
        std::memcpy(tract_coupled_q8, pkt.tract_q8, sizeof(pkt.tract_q8));
        std::memcpy(ohc_q_q14, pkt.ohc_q_q14, sizeof(pkt.ohc_q_q14));
        active_pitch_q8 = pkt.pitch_q8;
        voiced_level_q8 = pkt.voiced_q8;
        breath_level_q8 = pkt.breath_q8;
        fric_level_q8   = pkt.fric_q8;
        tonal_level_q8  = pkt.tonal_q8;
        tonal_hz_q8     = pkt.tonal_hz_q8;
        output_gain_q8  = pkt.gain_q8;
        oral_open_q8    = pkt.oral_open_q8;
        burst_env_q8    = pkt.burst_env_q8;
        burst_place_q8  = pkt.burst_place_q8;
        nasal_level_q8  = pkt.nasal_level_q8;
    }

    void synthesize_1ms(int16_t out48[48]) noexcept {
        int active_ids[kN];
        int n_act = 0;
        int32_t env_sum = 0;
        for (int i = 0; i < kN; ++i) {
            if (tract_coupled_q8[i] > 0 || lp[i] != 0 || bp[i] != 0) {
                active_ids[n_act++] = i;
                env_sum += tract_coupled_q8[i];
            }
        }
        const bool has_art = (burst_env_q8 > 0 || nasal_level_q8 > 0 || burst_bp != 0 || burst_lp != 0 || nasal_bp != 0 || nasal_lp != 0);
        if (n_act == 0 && tonal_level_q8 == 0 && !has_art) {
            std::memset(out48, 0, sizeof(int16_t) * 48);
            out_smooth = 0;
            return;
        }

        const uint32_t p_clamped = static_cast<uint32_t>(std::clamp<int32_t>(active_pitch_q8, 80 << 8, 350 << 8));
        const uint32_t ph_inc    = static_cast<uint32_t>((static_cast<uint64_t>(p_clamped) << 8) /
                                                         static_cast<uint64_t>(sample_rate));
        const uint32_t t_clamped = static_cast<uint32_t>(std::clamp<int32_t>(tonal_hz_q8, 250 << 8, 6000 << 8));
        const uint32_t t_inc     = static_cast<uint32_t>((static_cast<uint64_t>(t_clamped) << 8) /
                                                         static_cast<uint64_t>(sample_rate));

        const int32_t f0_hz_int     = static_cast<int32_t>(p_clamped >> 8);
        const int32_t pitch_gain_q8 = std::clamp<int32_t>(180 + ((260 - f0_hz_int) >> 1), 170, 260);
        const int32_t norm_div      = std::max<int32_t>(4, (env_sum >> 8) + 3);

        for (int s = 0; s < 48; ++s) {
            // 1. Rosenberg glottal pulse + exact Fant lip-radiation derivative `u'(t)`
            glottal_phase_q16 += ph_inc;
            uint32_t ph = glottal_phase_q16 & 0xFFFFu;
            int32_t glot_raw = 0;
            if (ph < 16384u)      glot_raw = static_cast<int32_t>(ph >> 3);
            else if (ph < 20480u) glot_raw = static_cast<int32_t>(2048 - ((ph - 16384u) >> 1));
            int32_t glot_rad = (glot_raw - prev_glot) << 3;
            prev_glot = glot_raw;
            int32_t glot_base = std::clamp<int32_t>(glot_rad, -2600, 2600);
            int32_t glot = (((glot_base * voiced_level_q8) >> 8) * pitch_gain_q8) >> 8;

            // 2. Pure-tone / whistle sine excitation (clean non-buzzing whistle!)
            tonal_phase_q16 += t_inc;
            int32_t whistle = (tonal_level_q8 > 0)
                ? ((static_cast<int32_t>(sine_lut[(tonal_phase_q16 >> 8) & 0xFFu]) * tonal_level_q8) >> 8)
                : 0;

            // 3. Turbulent airflow noise
            noise_rng ^= noise_rng << 13;
            noise_rng ^= noise_rng >> 17;
            noise_rng ^= noise_rng << 5;
            int32_t turb_raw    = static_cast<int32_t>(static_cast<int16_t>(noise_rng & 0xFFFFu)) >> 4;
            int32_t turb_breath = (turb_raw * breath_level_q8) >> 8;
            int32_t turb_fric   = (turb_raw * std::max(fric_level_q8, breath_level_q8)) >> 8;

            int32_t mix = 0;
            for (int a = 0; a < n_act; ++a) {
                const int i = active_ids[a];
                const int32_t eg = tract_coupled_q8[i];
                int32_t src_sig = (i < CochlearHelixGeom::kFricStart)
                                      ? (glot + turb_breath + (whistle >> 2))
                                      : (turb_fric + (glot >> 3));
                const int32_t exc = (eg > 0) ? ((src_sig * eg) >> 8) : 0;

                int32_t l = lp[i];
                int32_t b = bp[i];
                const int32_t fk = f_q14[i];
                const int32_t qk = ohc_q_q14[i];

                if (oversample[i] == 1) {
                    int32_t hp = exc - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                } else {
                    int32_t hp = exc - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                    hp = exc - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                }
                if (eg == 0) {
                    if (l > 0) --l; else if (l < 0) ++l;
                    if (b > 0) --b; else if (b < 0) ++b;
                }
                lp[i] = l;
                bp[i] = b;
                mix += (b * qk) >> (kQShift - 3);
            }

            // 4. Physical Articulatory Burst/Fricative & 260 Hz Nasal Murmur Resonators (pure integer Q14!)
            int32_t art_add = 0;
            if (has_art) {
                // Place-tuned plosive burst / fricative turbulence (Labial ~800Hz, Alveolar ~4500Hz, Velar ~2100Hz)
                const int32_t bf_q14 = (burst_place_q8 <= 80) ? 1700 : ((burst_place_q8 <= 169) ? 4800 : 4200);
                const int32_t bq_q14 = (burst_place_q8 <= 80) ? 6500 : ((burst_place_q8 <= 169) ? 4200 : 5200);
                const int32_t b_exc  = (burst_env_q8 > 0) ? ((turb_raw * burst_env_q8) >> 6) : 0;
                int32_t bhp = b_exc - burst_lp - ((bq_q14 * burst_bp) >> kQShift);
                burst_bp += (bf_q14 * bhp) >> kQShift;
                burst_lp += (bf_q14 * burst_bp) >> kQShift;
                if (burst_place_q8 > 80 && burst_place_q8 <= 169) {
                    // 2x oversample for crisp alveolar sibilant/burst (~4.5 kHz)
                    bhp = b_exc - burst_lp - ((bq_q14 * burst_bp) >> kQShift);
                    burst_bp += (bf_q14 * bhp) >> kQShift;
                    burst_lp += (bf_q14 * burst_bp) >> kQShift;
                }
                if (burst_env_q8 == 0) {
                    if (burst_lp > 0) --burst_lp; else if (burst_lp < 0) ++burst_lp;
                    if (burst_bp > 0) --burst_bp; else if (burst_bp < 0) ++burst_bp;
                }
                art_add += (burst_bp * 5) >> 1;

                // 260 Hz Nasal Murmur resonator (`M / N` — sounds cleanly even during oral closure!)
                const int32_t n_exc = (nasal_level_q8 > 0) ? ((glot * nasal_level_q8) >> 7) : 0;
                int32_t nhp = n_exc - nasal_lp - ((2400 * nasal_bp) >> kQShift);
                nasal_bp += (nasal_f_q14 * nhp) >> kQShift;
                nasal_lp += (nasal_f_q14 * nasal_bp) >> kQShift;
                if (nasal_level_q8 == 0) {
                    if (nasal_lp > 0) --nasal_lp; else if (nasal_lp < 0) ++nasal_lp;
                    if (nasal_bp > 0) --nasal_bp; else if (nasal_bp < 0) ++nasal_bp;
                }
                art_add += (nasal_bp * 3) >> 1;
            }

            const int32_t oral_mix = (oral_open_q8 >= 256) ? mix : ((mix * oral_open_q8) >> 8);
            int32_t y_raw = (oral_mix * 7) / norm_div + (whistle << 2) + art_add;
            int32_t y     = (y_raw * output_gain_q8) >> 8;
            out_smooth += (y - out_smooth) >> 1;
            out48[s] = static_cast<int16_t>(std::clamp<int32_t>(out_smooth, -26000, 26000));
        }
    }
};

// ============================================================================
//  PAG34:
//    Primary Mammalian Periaqueductal Gray Vocal Initiator (F_9 = 34 uniform B4 AVX2 neurons!)
//      - 0..16  (lPAG) : Curiosity / spontaneous exploratory babbling on novel input
//      - 17..33 (dlPAG): Surprise / looming reflexive vocalization
//    Bypasses cortical GPi while strictly respecting `ext_speaking` (turn-taking) & silence!
// ============================================================================
class PAG34 {
public:
    static constexpr int kN = 34; // F_9

    NeuronParams     params;
    RetinotopicLayer layer;
    bool             enabled       = true;
    int              cooldown_ms   = 0;
    int              call_left_ms  = 0;
    int              call_mode     = 0; // 0 = curiosity babble, 1 = surprise/looming
    uint32_t         seed          = 0xB410F1B5u;
    uint64_t         total_calls   = 0;

    PAG34() : layer(kN, 1, 110) {
        params.base_theta     = 110;
        params.w_prox         = 85;
        params.w_dist         = 75;
        params.delta_ca       = 44;
        params.leak_v_shift   = 3;
        params.leak_ca_shift  = 6;
        params.weber_shift    = 3;
        params.ca_theta_shift = 2;
    }

    void reset() noexcept {
        layer.reset(params.base_theta);
        cooldown_ms  = 0;
        call_left_ms = 0;
        call_mode    = 0;
        total_calls  = 0;
    }

    // Step 1 ms of PAG: receives curiosity/novelty (`lc_ne_q8`), looming (`loom_q8`),
    // and `ext_speaking` (inhibits PAG for polite conversational turn-taking!).
    // If active, injects exploratory vocal drive into `out_src[68]` & `out_tract[233]`.
    void step_1ms(int32_t lc_ne_q8,
                  int32_t loom_q8,
                  bool ext_speaking,
                  int16_t out_src[CochlearHelixGeom::kPitchN],
                  int16_t out_tract[CochlearHelixGeom::kN],
                  bool use_avx2 = true) noexcept {
        if (cooldown_ms > 0) --cooldown_ms;
        int16_t* vp = layer.v_pos.data();
        if (enabled && !ext_speaking && cooldown_ms == 0) {
            if (lc_ne_q8 > 110) {
                int16_t d = static_cast<int16_t>(std::min<int32_t>(85, (lc_ne_q8 - 70) >> 1));
                for (int i = 0; i < 17; ++i) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], d);
            }
            if (loom_q8 > 70) {
                int16_t d = static_cast<int16_t>(std::min<int32_t>(110, loom_q8));
                for (int i = 17; i < kN; ++i) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], d);
            }
        }
        if (use_avx2) layer.step_avx2(params, nullptr, nullptr, nullptr);
        else          layer.step_scalar(params, nullptr, nullptr, nullptr);

        int l_sp = 0, dl_sp = 0;
        for (int i = 0; i < 17; ++i)  if (layer.spike[i] > 0) ++l_sp;
        for (int i = 17; i < kN; ++i) if (layer.spike[i] > 0) ++dl_sp;

        if (call_left_ms == 0 && enabled && !ext_speaking && cooldown_ms == 0 && (l_sp >= 4 || dl_sp >= 4)) {
            call_mode    = (dl_sp >= l_sp) ? 1 : 0;
            call_left_ms = (call_mode == 1) ? 140 : 190;
            cooldown_ms  = 3500; // Calm biological pacing (~3.5 s between spontaneous calls, zero chatter!)
            ++total_calls;
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        }

        if (call_left_ms > 0) {
            --call_left_ms;
            // Expressive babble contour: glides smoothly across pitch & 2 helical tract peaks!
            int base_p = (call_mode == 1) ? 38 : static_cast<int>(18 + (seed % 26));
            int p_now  = std::clamp(base_p + ((call_left_ms < 70) ? -4 : 3), 8, 56);
            out_src[p_now] = static_cast<int16_t>(std::min<int>(210, out_src[p_now] + 160));
            if (p_now + 1 < CochlearHelixGeom::kPitchN) out_src[p_now + 1] = 100;

            int f1_idx = static_cast<int>(82 + ((seed >> 4) % 30));  // ~450..850 Hz
            int f2_idx = static_cast<int>(122 + ((seed >> 10) % 42)); // ~1000..2350 Hz
            for (int d = -2; d <= 2; ++d) {
                out_tract[f1_idx + d] = static_cast<int16_t>(std::min<int>(200, out_tract[f1_idx + d] + 150 - std::abs(d) * 35));
                out_tract[f2_idx + d] = static_cast<int16_t>(std::min<int>(200, out_tract[f2_idx + d] + 145 - std::abs(d) * 35));
            }
        }
    }
};

// ============================================================================
//  ArticulatoryGanglion (`89 n = F_11` uniform B4 AVX2: 34 Konio phase cores + 55 Parvo place/manner!):
//    Mirrors the exact `Konio + Parvo` ganglion principle on the MOTOR VOCAL side:
//      - `phase_konio` (`34 n`): orchestrates dynamic CV gesture phases (closure -> burst -> VOT -> vowel!)
//      - `place_parvo` (`55 n`): encodes place (Labial / Alveolar / Velar) & manner (Plosive / Fricative / Nasal)
//    Driven by `ThalamoA1` (`a1_burst`, `a1_sweep_up/down`) during imitation OR by `PAG34` during
//    spontaneous infant canonical babbling (*ba-ba / da-da / ga-ga / ma-ma*)!
// ============================================================================
class ArticulatoryGanglion {
public:
    static constexpr int kKonioN = 34; // F_9 phase/rhythm cores
    static constexpr int kParvoN = 55; // F_10 place & manner satellites

    NeuronParams     p_konio;
    NeuronParams     p_parvo;
    RetinotopicLayer phase_konio; // 34 n: 0..11 closure, 12..22 release/VOT, 23..33 vowel sustain
    RetinotopicLayer place_parvo; // 55 n: 0..17 Labial, 18..36 Alveolar, 37..54 Velar (distal Konio-gated!)

    int32_t out_constr_q8 = 0;
    int32_t out_place_q8  = 128;
    int32_t out_voice_q8  = 255;
    int32_t out_nasal_q8  = 0;
    int     last_konio_sp = 0;
    int     last_parvo_sp = 0;

    ArticulatoryGanglion()
        : phase_konio(kKonioN, 1, 92),
          place_parvo(kParvoN, 1, 96) {
        p_konio.base_theta     = 92;
        p_konio.w_prox         = 0;
        p_konio.w_dist         = 0;
        p_konio.delta_ca       = 38;
        p_konio.leak_v_shift   = 2;
        p_konio.leak_ca_shift  = 5;
        p_konio.weber_shift    = 4;
        p_konio.ca_theta_shift = 3;

        p_parvo.base_theta     = 96;
        p_parvo.w_prox         = 0;
        p_parvo.w_dist         = 10; // Strict Bayesian sub-threshold Konio gate (10*8 = 80 < 96!)
        p_parvo.delta_ca       = 38;
        p_parvo.leak_v_shift   = 3;
        p_parvo.leak_ca_shift  = 5;
        p_parvo.weber_shift    = 4;
        p_parvo.ca_theta_shift = 3;
        parvo_pd_.resize(kParvoN, 0);
        reset();
    }

    size_t total_neurons() const noexcept { return phase_konio.count + place_parvo.count; }

    void reset() noexcept {
        phase_konio.reset(p_konio.base_theta);
        place_parvo.reset(p_parvo.base_theta);
        out_constr_q8 = 0;
        out_place_q8  = 128;
        out_voice_q8  = 255;
        out_nasal_q8  = 0;
        last_konio_sp = 0;
        last_parvo_sp = 0;
    }

    // Step 1 ms: combines `PAG34` infant canonical babbling phases + cortical `A1` burst/sweep cues!
    void step_1ms(const PAG34& pag,
                  bool can_speak,
                  int a1_burst_sp,
                  int a1_up_sp,
                  int a1_dn_sp,
                  bool use_avx2 = true) noexcept {
        int16_t* kvp = phase_konio.v_pos.data();
        int16_t* pvp = place_parvo.v_pos.data();
        int8_t*  ppd = parvo_pd_.data();

        bool babble_gesture = false;
        int  babble_phase   = 2; // 0 = closure, 1 = release/VOT, 2 = open vowel
        int  babble_place   = 0; // 0 = Labial (BA/PA/MA), 1 = Alveolar (DA/TA), 2 = Velar (GA/KA)
        bool babble_nasal   = false;
        bool babble_voiceless = false;

        if (can_speak && pag.call_left_ms > 0 && pag.call_mode == 0) {
            // Canonical infant CV babbling (`ba-ba`, `da-da`, `ga-ga`, `ma-ma`):
            // First 26 ms of a curiosity babble performs a crisp articulatory closure -> release -> vowel!
            const int elapsed = 190 - pag.call_left_ms;
            if (elapsed >= 0 && elapsed < 26)      { babble_gesture = true; babble_phase = 0; }
            else if (elapsed >= 26 && elapsed < 52){ babble_gesture = true; babble_phase = 1; }
            babble_place     = static_cast<int>((pag.seed >> 2) % 3u);
            babble_nasal     = ((pag.seed & 7u) == 0u);
            babble_voiceless = (!babble_nasal && ((pag.seed & 3u) == 1u));
        }

        if (babble_gesture) {
            int k0 = (babble_phase == 0) ? 0 : 12;
            for (int k = k0; k < k0 + 10; ++k) kvp[k] = RetinotopicLayer::sat_add_i16(kvp[k], 145);
            int p0 = babble_place * 18;
            for (int p = p0; p < p0 + 16; ++p) pvp[p] = RetinotopicLayer::sat_add_i16(pvp[p], 135);
        } else if (a1_burst_sp >= 6) {
            // Sensory-motor mirror priming from `ThalamoA1` (`90 deg Burst` + `+-45 deg Sweep` place cue!)
            for (int k = 0; k < 10; ++k) kvp[k] = RetinotopicLayer::sat_add_i16(kvp[k], 110);
            int p0 = (a1_up_sp > a1_dn_sp + 2) ? 0 : ((a1_dn_sp > a1_up_sp + 2) ? 36 : 18);
            for (int p = p0; p < p0 + 16; ++p) pvp[p] = RetinotopicLayer::sat_add_i16(pvp[p], 115);
        }

        if (use_avx2) phase_konio.step_avx2(p_konio, nullptr, nullptr, nullptr);
        else          phase_konio.step_scalar(p_konio, nullptr, nullptr, nullptr);

        int k_clos = 0, k_rel = 0;
        for (int k = 0; k < 12; ++k)  if (phase_konio.spike[k] > 0) ++k_clos;
        for (int k = 12; k < 24; ++k) if (phase_konio.spike[k] > 0) ++k_rel;
        const bool konio_on = (k_clos > 0 || k_rel > 0);
        for (int p = 0; p < kParvoN; ++p) ppd[p] = konio_on ? int8_t(1) : int8_t(0);

        if (use_avx2) place_parvo.step_avx2(p_parvo, nullptr, nullptr, ppd);
        else          place_parvo.step_scalar(p_parvo, nullptr, nullptr, ppd);

        int p_lab = 0, p_alv = 0, p_vel = 0;
        for (int p = 0;  p < 18; ++p) if (place_parvo.spike[p] > 0) ++p_lab;
        for (int p = 18; p < 36; ++p) if (place_parvo.spike[p] > 0) ++p_alv;
        for (int p = 36; p < 55; ++p) if (place_parvo.spike[p] > 0) ++p_vel;

        last_konio_sp = k_clos + k_rel;
        last_parvo_sp = p_lab + p_alv + p_vel;

        if (babble_gesture) {
            out_place_q8  = (babble_place == 0) ? 40 : ((babble_place == 1) ? 128 : 215);
            out_constr_q8 = (babble_phase == 0) ? 245 : 0;
            out_nasal_q8  = (babble_nasal && babble_phase == 0) ? 220 : 0;
            out_voice_q8  = (babble_voiceless && babble_phase == 0) ? 0 : 255;
        } else {
            out_constr_q8 = 0;
            out_nasal_q8  = 0;
            out_voice_q8  = 255;
        }
    }

private:
    b4::AlignedBuffer<int8_t> parvo_pd_;
};

// ============================================================================
//  AsyncNativeVocalWASAPI:
//    Wait-free 48 kHz WASAPI speaker render thread running `InverseCochlearVocal::synthesize_1ms`
//    with ZERO codec, ZERO FFT, and ZERO speaker click (`SilenceDrain = 0`)!
// ============================================================================
class AsyncNativeVocalWASAPI {
public:
    using Packet = InverseCochlearVocal::SynthParamsPacket;

    AsyncNativeVocalWASAPI() = default;
    ~AsyncNativeVocalWASAPI() { stop(); }

    AsyncNativeVocalWASAPI(const AsyncNativeVocalWASAPI&) = delete;
    AsyncNativeVocalWASAPI& operator=(const AsyncNativeVocalWASAPI&) = delete;

    bool start() {
        stop();
        back_idx_  = 0;
        mid_state_.store(1u, std::memory_order_relaxed);
        front_idx_ = 2;
        for (int i = 0; i < 3; ++i) pkts_[i] = Packet{};
        ready_.store(false, std::memory_order_relaxed);
        open_ok_.store(false, std::memory_order_relaxed);
        stop_req_.store(false, std::memory_order_relaxed);

        worker_ = std::thread([this]() { run_worker(); });
        while (!ready_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!open_ok_.load(std::memory_order_acquire)) { stop(); return false; }
        return true;
    }

    void stop() {
        stop_req_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        open_ok_.store(false, std::memory_order_relaxed);
    }

    bool is_open() const noexcept { return open_ok_.load(std::memory_order_acquire); }

    void publish(const InverseCochlearVocal& voc) noexcept {
        voc.export_packet(pkts_[back_idx_]);
        uint32_t prev = mid_state_.exchange(static_cast<uint32_t>(back_idx_) | 0x80000000u, std::memory_order_acq_rel);
        back_idx_ = static_cast<int>(prev & 3u);
    }

private:
    void run_worker() {
        HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        bool com_inited = SUCCEEDED(hr_com);

        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDevice* dev = nullptr;
        IAudioClient* client = nullptr;
        IAudioRenderClient* render = nullptr;
        WAVEFORMATEX* pwfx = nullptr;

        auto cleanup = [&]() {
            if (client) client->Stop();
            if (pwfx) CoTaskMemFree(pwfx);
            if (render) render->Release();
            if (client) client->Release();
            if (dev) dev->Release();
            if (enumerator) enumerator->Release();
            if (com_inited) CoUninitialize();
        };

        if (FAILED(CoCreateInstance(wasapi_v1_guid::kMMDeviceEnumerator, nullptr, CLSCTX_ALL,
                                    wasapi_v1_guid::kIMMDeviceEnumerator,
                                    reinterpret_cast<void**>(&enumerator))) || !enumerator ||
            FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &dev)) || !dev ||
            FAILED(dev->Activate(wasapi_v1_guid::kIAudioClient, CLSCTX_ALL, nullptr,
                                 reinterpret_cast<void**>(&client))) || !client ||
            FAILED(client->GetMixFormat(&pwfx)) || !pwfx) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }

        const int fs  = static_cast<int>(pwfx->nSamplesPerSec);
        const int ch  = static_cast<int>(pwfx->nChannels);
        const int bps = static_cast<int>(pwfx->wBitsPerSample);
        bool is_float = (pwfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
        if (pwfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE && pwfx->cbSize >= 22) {
            auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(pwfx);
            is_float = (std::memcmp(&ext->SubFormat, &wasapi_v1_guid::kSubFormatIEEEFloat, sizeof(GUID)) == 0);
        }

        UINT32 buf_frames = 0;
        if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 250000, 0, pwfx, nullptr)) ||
            FAILED(client->GetBufferSize(&buf_frames)) ||
            FAILED(client->GetService(wasapi_render_v1::kIAudioRenderClient, reinterpret_cast<void**>(&render))) || !render ||
            FAILED(client->Start())) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }

        InverseCochlearVocal synth(fs);
        int16_t blk48[48]{};
        int blk_rd = 48;

        open_ok_.store(true, std::memory_order_release);
        ready_.store(true, std::memory_order_release);

        while (!stop_req_.load(std::memory_order_acquire)) {
            UINT32 pad = 0;
            if (FAILED(client->GetCurrentPadding(&pad))) break;
            UINT32 avail = (buf_frames > pad) ? (buf_frames - pad) : 0;
            if (avail < 48) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            BYTE* dst = nullptr;
            if (FAILED(render->GetBuffer(avail, &dst)) || !dst) break;

            for (UINT32 f = 0; f < avail; ++f) {
                if (blk_rd >= 48) {
                    uint32_t ms = mid_state_.load(std::memory_order_acquire);
                    if (ms & 0x80000000u) {
                        uint32_t prev = mid_state_.exchange(static_cast<uint32_t>(front_idx_), std::memory_order_acq_rel);
                        front_idx_ = static_cast<int>(prev & 3u);
                    }
                    synth.import_packet(pkts_[front_idx_]);
                    synth.synthesize_1ms(blk48);
                    blk_rd = 0;
                }
                const int16_t s16 = blk48[blk_rd++];
                if (is_float && bps == 32) {
                    float vf = static_cast<float>(s16) * (1.0f / 32768.0f);
                    float* fp = reinterpret_cast<float*>(dst) + f * ch;
                    for (int c = 0; c < ch; ++c) fp[c] = vf;
                } else if (bps == 16) {
                    int16_t* ip = reinterpret_cast<int16_t*>(dst) + f * ch;
                    for (int c = 0; c < ch; ++c) ip[c] = s16;
                }
            }
            render->ReleaseBuffer(avail, 0);
        }
        cleanup();
    }

    Packet pkts_[3]{};
    int back_idx_  = 0;
    int front_idx_ = 2;
    std::atomic<uint32_t> mid_state_{1u};
    std::atomic<bool> ready_{false};
    std::atomic<bool> open_ok_{false};
    std::atomic<bool> stop_req_{false};
    std::thread worker_;
};

} // namespace b4v1
