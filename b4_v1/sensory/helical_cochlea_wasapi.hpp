#pragma once

#include "../../src/neuron.hpp"
#include "../core/fib_geometry.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <propsys.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace b4v1 {

using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  CochlearHelixGeom:
//    Canonical Prime Fibonacci Helical Cochlea Geometry (verified in Exp 8!):
//      - N     = 233 (F_13, PRIME -> full Cassini compatibility, 0 Ca2+ lock!)
//      - F_oct = 34  (F_9 -> EXACT 1-octave vertical stride along helix turns!)
//      - Span  = 6.853 octaves (~phi^4!), 85 Hz (Apex) .. 9,630 Hz (Base), 35 cents/node
//      - Shared 1-to-1 by `HelicalCochlea` (Sensory) AND `InverseCochlearVocal` (Motor)!
// ============================================================================
struct CochlearHelixGeom {
    static constexpr int kN         = 233; // F_13 PRIME
    static constexpr int kOct       = 34;  // F_9  (f[i + 34] = 2 * f[i])
    static constexpr int kPitchN    = 68;  // 2 full pitch octaves: 85 .. 333 Hz
    static constexpr int kFricStart = 180; // >= ~3,340 Hz (sibilant/burst base)
    static constexpr double kFMinHz = 85.0;

    float   freq_hz[kN]{};
    float   helix_x[kN]{};
    float   helix_y[kN]{};
    float   helix_z[kN]{};
    uint8_t env_leak_sh[kN]{}; // Natural von Bekesy dispersion: apex slow -> base fast!

    CochlearHelixGeom() { init(); }

    void init() {
        for (int i = 0; i < kN; ++i) {
            double oct = static_cast<double>(i) / static_cast<double>(kOct);
            freq_hz[i] = static_cast<float>(kFMinHz * std::pow(2.0, oct));
            double th  = FibConsts::kTwoPi * static_cast<double>(i % kOct) / static_cast<double>(kOct);
            double rad = 0.25 + 0.75 * (static_cast<double>(i) / static_cast<double>(kN - 1));
            helix_x[i] = static_cast<float>(rad * std::cos(th));
            helix_y[i] = static_cast<float>(rad * std::sin(th));
            helix_z[i] = static_cast<float>(oct);

            if (i < kPitchN)         env_leak_sh[i] = 4; // ~12-16 ms apex
            else if (i < kFricStart) env_leak_sh[i] = 3; // ~6-8 ms formant sweeps
            else                     env_leak_sh[i] = 2; // ~2-4 ms crisp bursts/fricatives
        }
    }

    int nearest_node(double hz) const noexcept {
        double oct = std::log2(std::max(1.0, hz) / kFMinHz);
        return std::clamp(static_cast<int>(std::lround(oct * static_cast<double>(kOct))), 0, kN - 1);
    }

    int nearest_pitch_node(double f0_hz) const noexcept {
        return std::clamp(nearest_node(f0_hz), 0, kPitchN - 1);
    }
};

// ============================================================================
//  HelicalFrame: 1 ms pure-integer sensory snapshot of the Helical Cochlea
// ============================================================================
struct HelicalFrame {
    static constexpr int kN      = CochlearHelixGeom::kN;
    static constexpr int kPitchN = CochlearHelixGeom::kPitchN;

    int32_t fine_env[kN]{};
    int32_t tract_env[kN]{};
    int32_t delta_env[kN]{};
    int32_t pitch_score[kPitchN]{};

    int     best_pitch_idx  = -1; // -1 = unvoiced/silence, else [0..67]
    int     best_pitch_hz   = 0;
    int     tonal_peak_idx  = -1; // >= 0 if clean whistle / pure musical tone detected!
    int32_t voiced_energy   = 0;
    int32_t unvoiced_energy = 0;
    int32_t total_rms       = 0;
    int32_t sharpness_q8    = 0;
    bool    is_tonal        = false; // True for whistles / pure tones (guides tonal motor mode!)
};

// ============================================================================
//  HelicalCochlea:
//    100% Pure-Integer 48 kHz Active Helical Cochlea + Licklider Phase-Locking Pitch
//    + Pure-Tone/Whistle Detector + Uniform B4 AVX2 Neural Output!
// ============================================================================
class HelicalCochlea {
public:
    static constexpr int kN      = CochlearHelixGeom::kN;
    static constexpr int kPitchN = CochlearHelixGeom::kPitchN;
    static constexpr int kQShift = 14;
    static constexpr int32_t kQScale = 1 << kQShift;

    int sample_rate = 48000;
    CochlearHelixGeom geom;

    int32_t f_q14[kN]{};
    int32_t base_q_q14[kN]{}; // Resting OHC SVF damping (1/Q)
    int32_t q_q14[kN]{};      // Live MOC-modulated OHC SVF damping (lower = sharper Auditory Fovea Q!)
    int16_t moc_gain_q8[kN]{};// Dynamic MOC spectral sensitivity gain [256 = neutral, >256 = foveated]
    uint8_t oversample[kN]{};
    int32_t lp[kN]{};
    int32_t bp[kN]{};
    int32_t env_acc[kN]{};
    int32_t tract_slow[kN]{};

    // Licklider-Jeffress 12 kHz Binary Auditory-Nerve Phase-Locking Ring (`-1, 0, +1`)
    // + Uniform B4 Diadic Coincidence Layer `ic_pitch` (68 n, ZERO int64 autocorrelation!)
    static constexpr int kPlBuf = 256;
    int8_t   an_ring[kPlBuf]{};
    uint32_t pl_wr = 0;
    int32_t  pl_lp = 0;
    int32_t  pl_dc = 0;
    int32_t  pl_env = 0;
    int      pitch_lag[kPitchN]{};

    NeuronParams     p_ic_pitch;
    RetinotopicLayer ic_pitch; // 68 uniform B4 AVX2 Jeffress-Licklider coincidence neurons!
    b4::AlignedBuffer<int8_t> ic_suboct_inh_;
    int8_t           prev_ic_sp_[kPitchN]{};

    NeuronParams     p_source;
    NeuronParams     p_tract;
    NeuronParams     p_delta;
    RetinotopicLayer l0_source;
    RetinotopicLayer l0_tract;
    RetinotopicLayer l0_delta;

    HelicalFrame frame{};

    explicit HelicalCochlea(int fs = 48000)
        : sample_rate(fs),
          ic_pitch(kPitchN, 1, 95),
          l0_source(kPitchN, 1, 105),
          l0_tract(kN, 1, 110),
          l0_delta(kN, 1, 95) {
        p_ic_pitch.base_theta     = 95;
        p_ic_pitch.w_prox         = 120; // Strong upper-octave (p+34) inhibitory suppression of sub-octaves!
        p_ic_pitch.w_dist         = 60;
        p_ic_pitch.delta_ca       = 24;  // Unsaturated Ca2+ -> crisp peak discrimination (no 256 ceiling ties!)
        p_ic_pitch.leak_v_shift   = 2;   // Fast ~4 ms agility for rising prosody glides ('A?')!
        p_ic_pitch.leak_ca_shift  = 3;
        p_ic_pitch.weber_shift    = 5;
        p_ic_pitch.ca_theta_shift = 4;
        ic_suboct_inh_.resize(kPitchN, 0);

        p_source.base_theta     = 105;
        p_source.w_prox         = 85;
        p_source.w_dist         = 75;
        p_source.delta_ca       = 36;
        p_source.leak_v_shift   = 3;
        p_source.leak_ca_shift  = 5;
        p_source.weber_shift    = 4;
        p_source.ca_theta_shift = 3;

        p_tract.base_theta      = 110;
        p_tract.w_prox          = 85;
        p_tract.w_dist          = 75;
        p_tract.delta_ca        = 40;
        p_tract.leak_v_shift    = 3;
        p_tract.leak_ca_shift   = 5;
        p_tract.weber_shift     = 3;
        p_tract.ca_theta_shift  = 3;

        p_delta = p_tract;
        p_delta.base_theta = 95;
        p_delta.delta_ca   = 32;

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
            double Q = (i < 110) ? 9.5 : ((i < CochlearHelixGeom::kFricStart) ? 8.0 : 5.5);
            f_q14[i] = static_cast<int32_t>(std::lround(f * kQScale));
            base_q_q14[i] = static_cast<int32_t>(std::lround((1.0 / Q) * kQScale));
            q_q14[i] = base_q_q14[i];
            moc_gain_q8[i] = 256;
        }
        const double pl_fs = static_cast<double>(sample_rate) / 4.0;
        for (int p = 0; p < kPitchN; ++p) {
            pitch_lag[p] = std::clamp(static_cast<int>(std::lround(pl_fs / static_cast<double>(geom.freq_hz[p]))), 24, 150);
        }
        reset();
    }

    // Apply descending SOC/MOC Auditory Fovea modulation to live cochlear OHC Q-factor & sensitivity!
    //   `q_scale_q8[i] < 256` -> sharper Q (foveated band); `> 256` -> broader Q (unattended background)
    void apply_moc_fovea(const int16_t* q_scale_q8) noexcept {
        if (!q_scale_q8) return;
        for (int i = 0; i < kN; ++i) {
            int32_t sc = std::clamp<int32_t>(q_scale_q8[i], 144, 384);
            int32_t qv = (base_q_q14[i] * sc) >> 8;
            // Strict SVF stability clamp (Q <= ~15 -> 1/Q >= 1092 in Q14!)
            q_q14[i] = std::clamp<int32_t>(qv, 1092, 6554);
            // Inverse gain: sharpened fovea gets gentle sensitivity boost (256..320), damped periphery ~232
            moc_gain_q8[i] = static_cast<int16_t>(std::clamp<int32_t>(512 - sc, 224, 336));
        }
    }

    void reset() noexcept {
        std::memcpy(q_q14, base_q_q14, sizeof(q_q14));
        for (int i = 0; i < kN; ++i) moc_gain_q8[i] = 256;
        std::memset(lp, 0, sizeof(lp));
        std::memset(bp, 0, sizeof(bp));
        std::memset(env_acc, 0, sizeof(env_acc));
        std::memset(tract_slow, 0, sizeof(tract_slow));
        std::memset(an_ring, 0, sizeof(an_ring));
        std::memset(prev_ic_sp_, 0, sizeof(prev_ic_sp_));
        pl_wr = 0; pl_lp = 0; pl_dc = 0; pl_env = 0;
        frame = HelicalFrame{};
        ic_pitch.reset(p_ic_pitch.base_theta);
        l0_source.reset(p_source.base_theta);
        l0_tract.reset(p_tract.base_theta);
        l0_delta.reset(p_delta.base_theta);
    }

    // DSP + Neuronal Jeffress-Licklider Pitch stage (runs on mic thread OR offline 1000 Hz!)
    void process_dsp_1ms(const int16_t pcm48[48], bool use_avx2 = true) noexcept {
        int64_t sum_sq = 0;
        int32_t band_abs[kN]{};
        int32_t dec_acc = 0;

        for (int s = 0; s < 48; ++s) {
            const int32_t x = static_cast<int32_t>(pcm48[s]) >> 2;
            sum_sq += static_cast<int64_t>(x) * static_cast<int64_t>(x);
            dec_acc += x;
            if ((s & 3) == 3) {
                int32_t x12 = dec_acc >> 2;
                dec_acc = 0;
                pl_lp += (x12 - pl_lp) >> 1;
                pl_dc += (pl_lp - pl_dc) >> 6;
                int32_t sig = pl_lp - pl_dc;
                int32_t mag = (sig >= 0 ? sig : -sig);
                pl_env += (mag - pl_env) >> 4;
                int32_t thr = std::max<int32_t>(18, pl_env >> 2);
                // Binary phase-locked auditory-nerve spike train {-1, 0, +1}
                an_ring[pl_wr & (kPlBuf - 1)] = (sig > thr) ? int8_t(1) : ((sig < -thr) ? int8_t(-1) : int8_t(0));
                ++pl_wr;
            }

            for (int i = 0; i < kN; ++i) {
                int32_t l = lp[i];
                int32_t b = bp[i];
                const int32_t fk = f_q14[i];
                const int32_t qk = q_q14[i];

                if (oversample[i] == 1) {
                    int32_t hp = x - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                } else {
                    int32_t hp = x - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                    hp = x - l - ((qk * b) >> kQShift);
                    b += (fk * hp) >> kQShift;
                    l += (fk * b) >> kQShift;
                }
                lp[i] = l;
                bp[i] = b;
                int32_t bu = (b * qk) >> kQShift;
                band_abs[i] += (bu >= 0 ? bu : -bu);
            }
        }

        frame.total_rms = static_cast<int32_t>(std::sqrt(static_cast<double>(sum_sq / 48)));

        int32_t v_sum = 0, uv_sum = 0;
        int32_t fine_peak = 0, fine_peak_idx = -1, fine_sum = 0;
        for (int i = 0; i < kN; ++i) {
            int32_t raw = band_abs[i] >> 4;
            const uint8_t sh = geom.env_leak_sh[i];
            env_acc[i] = env_acc[i] - ((env_acc[i] + ((1 << sh) - 1)) >> sh) + raw;
            int32_t fe = env_acc[i] >> sh;
            frame.fine_env[i] = fe;
            fine_sum += fe;
            if (fe > fine_peak) { fine_peak = fe; fine_peak_idx = i; }
            if (i < CochlearHelixGeom::kFricStart) v_sum += fe;
            else                                   uv_sum += fe;
        }
        frame.voiced_energy   = v_sum / CochlearHelixGeom::kFricStart;
        frame.unvoiced_energy = uv_sum / (kN - CochlearHelixGeom::kFricStart);

        // Longitudinal tract envelope (pitch-invariant) + sweep velocity
        int32_t tract_peak = 0, tract_mean = 0;
        for (int i = 0; i < kN; ++i) {
            const int rad = (i < 165) ? 5 : 3;
            int32_t acc = 0, wsum = 0;
            for (int d = -rad; d <= rad; ++d) {
                int j = i + d;
                if (j >= 0 && j < kN) {
                    int32_t w = (rad + 1) - (d >= 0 ? d : -d);
                    acc += frame.fine_env[j] * w;
                    wsum += w;
                }
            }
            int32_t tr = (wsum > 0) ? (acc / wsum) : 0;
            frame.tract_env[i] = tr;
            if (tr > tract_peak) tract_peak = tr;
            tract_mean += tr;

            frame.delta_env[i] = tr - tract_slow[i];
            tract_slow[i] += (tr - tract_slow[i]) >> 4;
        }
        tract_mean /= kN;
        frame.sharpness_q8 = (tract_mean > 0) ? std::min<int32_t>(1024, (tract_peak << 6) / tract_mean) : 0;

        // 4. 100% NEURONAL Jeffress-Licklider Pitch Detection (`ic_pitch`, 68 uniform B4 diadic neurons!):
        //    - In-phase auditory-nerve spike coincidence (`a == b`) excites `v_pos[p]`
        //    - Anti-phase spikes (`a == -b`) excite `v_neg[p]` -> noise ('H','S') self-cancels to 0!
        //    - Upper-octave neurons (`p + 34`) inhibit sub-octave (`p`) via `in_b` -> zero octave errors!
        std::memcpy(prev_ic_sp_, ic_pitch.spike.data(), kPitchN);
        int16_t* ic_vp = ic_pitch.v_pos.data();
        int16_t* ic_vn = ic_pitch.v_neg.data();
        int8_t*  ic_ib = ic_suboct_inh_.data();
        std::memset(ic_ib, 0, kPitchN);

        const bool pitch_gate = (pl_env > 14 && frame.voiced_energy > 8 &&
                                 frame.voiced_energy * 2 > frame.unvoiced_energy);
        constexpr int kCoincWin = 60; // 5 ms window @ 12 kHz (spans full glottal cycle -> eliminates formant false pitch!)
        if (pitch_gate) {
            for (int p = 0; p < kPitchN; ++p) {
                const int lag = pitch_lag[p];
                int32_t pos_c = 0, neg_c = 0;
                for (int m = 0; m < kCoincWin; ++m) {
                    int8_t a = an_ring[(pl_wr - 1u - static_cast<uint32_t>(m)) & (kPlBuf - 1)];
                    int8_t b = an_ring[(pl_wr - 1u - static_cast<uint32_t>(m + lag)) & (kPlBuf - 1)];
                    if (a != 0 && b != 0) {
                        if (a == b) ++pos_c;
                        else        ++neg_c;
                    }
                }
                // Pure diadic coincidence: true fundamental T has strong in-phase purity (`pos_c > 3*neg_c`)!
                // Half-period aliases (e.g. 330 Hz on 165 Hz 'O') have odd-harmonic anti-phase `neg_c` -> rejected!
                if (pos_c > neg_c * 3 && pos_c >= 14) {
                    ic_vp[p] = RetinotopicLayer::sat_add_i16(ic_vp[p], static_cast<int16_t>((pos_c - neg_c * 3) * 4));
                } else if (neg_c > 0) {
                    ic_vn[p] = RetinotopicLayer::sat_add_i16(ic_vn[p], static_cast<int16_t>(neg_c * 6));
                }

                // Neuronal sub-octave lateral inhibition ONLY from a STRONG upper-octave fundamental (ca >= 56)!
                if (p + 34 < kPitchN) {
                    int up = p + 34;
                    bool hi_strong = (ic_pitch.ca[up] >= 56) ||
                                     (up > 0 && ic_pitch.ca[up - 1] >= 56) ||
                                     (up + 1 < kPitchN && ic_pitch.ca[up + 1] >= 56);
                    if (hi_strong) ic_ib[p] = 1;
                }
            }
        }
        if (use_avx2) ic_pitch.step_avx2(p_ic_pitch, nullptr, ic_ib, nullptr);
        else          ic_pitch.step_scalar(p_ic_pitch, nullptr, ic_ib, nullptr);

        // Readout winning active neuron of `ic_pitch` (unsaturated Ca2+ + diadic membrane V -> zero ties!)
        int best_p = -1;
        int32_t max_sc = 0;
        for (int p = 0; p < kPitchN; ++p) {
            int32_t sc = static_cast<int32_t>(ic_pitch.ca[p]) * 4 +
                         (ic_pitch.spike[p] > 0 ? 120 : 0) +
                         static_cast<int32_t>(ic_pitch.v_pos[p]) - static_cast<int32_t>(ic_pitch.v_neg[p]);
            frame.pitch_score[p] = (sc > 0) ? sc : 0;
            if (ic_pitch.ca[p] >= 20 && sc > max_sc) { max_sc = sc; best_p = p; }
        }
        if (!pitch_gate || max_sc < 110) best_p = -1;

        // Pure-Tone / Whistle Detector:
        // A pure whistle above 400 Hz (i >= 76) has ONE ultra-sharp peak (> 8x mean)
        // with almost ZERO sub-fundamental energy below `fine_peak_idx - 20`!
        // (Must check BEFORE Licklider sub-harmonic periodicity claims e.g. 1100/4 = 275 Hz!)
        const int32_t fine_mean = fine_sum / kN;
        int32_t low_max = 0;
        if (fine_peak_idx >= 76) {
            for (int j = 0; j < fine_peak_idx - 20; ++j) {
                if (frame.fine_env[j] > low_max) low_max = frame.fine_env[j];
            }
        }
        const bool narrow_whistle = (fine_peak > 45 && fine_peak_idx >= 76 && fine_peak_idx < 210 &&
                                     fine_peak > fine_mean * 8 && low_max < (fine_peak >> 2));
        frame.is_tonal       = narrow_whistle;
        frame.tonal_peak_idx = narrow_whistle ? fine_peak_idx : -1;

        if (best_p >= 0 && !narrow_whistle) {
            frame.best_pitch_idx = best_p;
            frame.best_pitch_hz  = static_cast<int>(std::lround(geom.freq_hz[best_p]));
        } else {
            frame.best_pitch_idx = -1;
            frame.best_pitch_hz  = 0;
        }
    }

    // Neural stage (runs on the 1000 Hz brain clock from `frame` + optional TRN gating!)
    void step_neural_from_frame(const HelicalFrame& fr,
                                const int16_t* trn_inh = nullptr,
                                const int16_t* trn_fac = nullptr,
                                bool use_avx2 = true) noexcept {
        const bool is_voiced = (fr.best_pitch_idx >= 0);
        if (is_voiced) {
            for (int d = -1; d <= 1; ++d) {
                int j = fr.best_pitch_idx + d;
                if (j >= 0 && j < kPitchN) {
                    int16_t drv = (d == 0) ? int16_t(165) : int16_t(110);
                    l0_source.v_pos[j] = RetinotopicLayer::sat_add_i16(l0_source.v_pos[j], drv);
                }
            }
        }
        if (use_avx2) l0_source.step_avx2(p_source, nullptr, nullptr, nullptr);
        else          l0_source.step_scalar(p_source, nullptr, nullptr, nullptr);

        int32_t tract_peak = 36;
        for (int i = 0; i < kN; ++i) if (fr.tract_env[i] > tract_peak) tract_peak = fr.tract_env[i];

        // Separate F0 glottal zone (85..245 Hz, i<52 -> `l0_source`) from vocal-tract formant zone (`l0_tract`)!
        const int tract_lo = is_voiced ? std::min(58, fr.best_pitch_idx + 18) : 52;
        for (int i = tract_lo; i < kN; ++i) {
            int32_t t_i = fr.tract_env[i];
            int32_t t_l = fr.tract_env[std::max(0, i - 12)];
            int32_t t_r = fr.tract_env[std::min(kN - 1, i + 12)];
            int32_t contrast = t_i - ((t_l + t_r) >> 2);
            // Dynamic Auditory Fovea (MOC) modulates spectral acuity across the entire 233-node helix
            // (replacing static mid-band bias so bass 'U'/'O', wide 'I', and treble 'S'/'F' pop cleanly!)
            int32_t ear_q8 = (i >= 95 && i <= 162) ? 280 : 256;
            int32_t dyn_q8 = (ear_q8 * moc_gain_q8[i]) >> 8;
            int32_t c_boost = (contrast * dyn_q8) >> 8;
            if (c_boost > 8 && t_i > (tract_peak >> 2)) {
                int32_t drv = std::min<int32_t>(185, (c_boost * 180) / tract_peak);
                if (trn_fac) drv += trn_fac[i];
                if (trn_inh) drv -= trn_inh[i];
                if (drv > 0) {
                    l0_tract.v_pos[i] = RetinotopicLayer::sat_add_i16(l0_tract.v_pos[i], static_cast<int16_t>(std::min<int32_t>(240, drv)));
                }
            }
        }
        if (use_avx2) l0_tract.step_avx2(p_tract, nullptr, nullptr, nullptr);
        else          l0_tract.step_scalar(p_tract, nullptr, nullptr, nullptr);

        for (int i = 0; i < kN; ++i) {
            int32_t d = fr.delta_env[i];
            if (d > 10) {
                int32_t drv = std::min<int32_t>(160, (d * 140) / tract_peak + 20);
                if (trn_inh) drv -= (trn_inh[i] >> 1);
                if (drv > 0) l0_delta.v_pos[i] = RetinotopicLayer::sat_add_i16(l0_delta.v_pos[i], static_cast<int16_t>(drv));
            } else if (d < -10) {
                int32_t drv = std::min<int32_t>(160, ((-d) * 140) / tract_peak + 20);
                if (trn_inh) drv -= (trn_inh[i] >> 1);
                if (drv > 0) l0_delta.v_neg[i] = RetinotopicLayer::sat_add_i16(l0_delta.v_neg[i], static_cast<int16_t>(drv));
            }
        }
        if (use_avx2) l0_delta.step_avx2(p_delta, nullptr, nullptr, nullptr);
        else          l0_delta.step_scalar(p_delta, nullptr, nullptr, nullptr);
    }

    // Convenience single-call 1 ms step (offline tests & benchmarks)
    void process_1ms(const int16_t pcm48[48],
                     const int16_t* trn_inh = nullptr,
                     const int16_t* trn_fac = nullptr,
                     bool use_avx2 = true) noexcept {
        process_dsp_1ms(pcm48, use_avx2);
        step_neural_from_frame(frame, trn_inh, trn_fac, use_avx2);
    }
};

// ============================================================================
//  AuditoryBrainstem (`1,398` uniform B4 AVX2 neurons = `6 x F_13`!):
//    Prewired Biological Lower CNS — ZERO timestamps, 100% pure coincidence & decussation:
//      1. Superior Olivary Complex (`SOC`, per-band across ALL `233` cochlear nodes):
//           - `lso_L (233 n)` & `lso_R (233 n)`: Lateral Superior Olives with contralateral
//             `MNTB` shunting decussation (`v_neg <= v_pos`) -> frequency-resolved multi-source
//             "Cocktail Party" separation immune to USB clock drift!
//           - `mso_bino (233 n)`: Medial Superior Olive **Bayesian Binaural Confirmation**
//             (`L` proximal + `R` distal, `w_dist * 2^leak_v < base_theta` -> 0 spikes from
//              either ear alone; fires ONLY on coherent bilateral acoustic agreement!)
//      2. Decussated Inferior Colliculi (`ic_L 233 n` & `ic_R 233 n` + `DNLL` Commissure of Probst):
//           - `ic_L` (Left IC)  <- crossed `lso_R` (Right space!) + `mso_bino`, shunted by `ic_R`
//           - `ic_R` (Right IC) <- crossed `lso_L` (Left space!)  + `mso_bino`, shunted by `ic_L`
//           Matches the visual Optic Chiasm 1:1 (Left IC = Right space, Right IC = Left space!)
//           -> 6 ms latency-aligned projection into `SC (89)` + `A1` binaural `EE / EI` stripes!
//      3. Descending Corticofugal `A1/Hemi L5 + Wernicke/Broca -> SOC/MOC Efferent (233 n) -> OHC`
//         (Dynamic Auditory Fovea: focuses OHC Q-factor onto 2 movable spectral anchors!)
// ============================================================================
class AuditoryBrainstem {
public:
    static constexpr int kSCN     = 89;
    static constexpr int kHelixN  = CochlearHelixGeom::kN; // 233
    static constexpr int kDelayMs = 6; // Biologically aligned CN->SOC->IC transit

    FibDisk2D<kSCN> sc_disk;
    std::array<int16_t, kSCN> ring[kDelayMs]{};
    int wr_idx = 0;
    int last_az_q8 = 0; // [-256 left .. 0 center .. +256 right]

    // Ascending Superior Olivary Complex + Decussated Inferior Colliculi (`5 x 233 = 1,165 n` uniform B4 AVX2!)
    NeuronParams     p_lso;
    NeuronParams     p_mso;
    NeuronParams     p_ic;
    RetinotopicLayer lso_L;    // 233 n: Left  LSO (L prox - MNTB(R) shunt -> Left-space bands!)
    RetinotopicLayer lso_R;    // 233 n: Right LSO (R prox - MNTB(L) shunt -> Right-space bands!)
    RetinotopicLayer mso_bino; // 233 n: MSO Bayesian binaural coincidence (L prox x R dist -> Center!)
    RetinotopicLayer ic_L;     // 233 n: Left  IC (DECUSSATED: Right space `lso_R` + `mso_bino` - DNLL `ic_R`)
    RetinotopicLayer ic_R;     // 233 n: Right IC (DECUSSATED: Left  space `lso_L` + `mso_bino` - DNLL `ic_L`)

    // Slow pure-integer Olivocochlear L/R gain balance (compensates 2 independent USB webcam mic gains)
    bool     enable_auto_lr_cal = true;
    int32_t  ema_rms_l_q8       = 0;
    int32_t  ema_rms_r_q8       = 0;
    int32_t  lr_gain_r_q8       = 256; // Q8 gain applied to Right ear [160..384], default 1.0x

    // Live binaural telemetry
    int      last_lso_l_sp = 0;
    int      last_lso_r_sp = 0;
    int      last_mso_sp   = 0;
    int      last_ic_l_sp  = 0;
    int      last_ic_r_sp  = 0;
    bool     binaural_active = false;

    // Descending Medial Olivocochlear Efferent Nucleus (`233` uniform B4 AVX2 neurons = F_13!)
    // Receives cortical L5 & phonological coordinates BELOW TRN_aud -> retunes Cochlea & Vocal OHC Q!
    NeuronParams     p_moc;
    RetinotopicLayer moc_efferent;
    int16_t          moc_q_scale_q8[kHelixN]{}; // Live Q damping scale [168=sharp fovea, 256=neutral, 304=broad]
    int              fovea_lo_idx = -1;         // Primary low/mid spectral fovea anchor [0..232] (-1=resting)
    int              fovea_hi_idx = -1;         // Secondary high/split spectral fovea anchor [0..232] (-1=resting)
    bool             fovea_active = false;

    AuditoryBrainstem()
        : lso_L(kHelixN, 1, 90),
          lso_R(kHelixN, 1, 90),
          mso_bino(kHelixN, 1, 95),
          ic_L(kHelixN, 1, 92),
          ic_R(kHelixN, 1, 92),
          moc_efferent(kHelixN, 1, 96),
          mso_pd_(kHelixN, 0) {
        // LSO: crisp ipsilateral-vs-contralateral MNTB subtraction
        p_lso.base_theta     = 90;
        p_lso.w_prox         = 0;
        p_lso.w_dist         = 0;
        p_lso.delta_ca       = 36;
        p_lso.leak_v_shift   = 2;
        p_lso.leak_ca_shift  = 5;
        p_lso.weber_shift    = 4;
        p_lso.ca_theta_shift = 3;

        // MSO Bayesian Binaural Coincidence: leak_v_shift=2, w_dist=20 -> V_eq_dist = 80 < 95 (0 single-ear spikes!)
        p_mso.base_theta     = 95;
        p_mso.w_prox         = 0;
        p_mso.w_dist         = 20;
        p_mso.delta_ca       = 38;
        p_mso.leak_v_shift   = 2;
        p_mso.leak_ca_shift  = 5;
        p_mso.weber_shift    = 4;
        p_mso.ca_theta_shift = 3;

        // IC: decussated midbrain spatial map with DNLL mutual shunting
        p_ic.base_theta     = 92;
        p_ic.w_prox         = 0;
        p_ic.w_dist         = 0;
        p_ic.delta_ca       = 40;
        p_ic.leak_v_shift   = 3;
        p_ic.leak_ca_shift  = 5;
        p_ic.weber_shift    = 4;
        p_ic.ca_theta_shift = 3;

        p_moc.base_theta     = 96;
        p_moc.w_prox         = 80;
        p_moc.w_dist         = 60;
        p_moc.delta_ca       = 42;
        p_moc.leak_v_shift   = 4;
        p_moc.leak_ca_shift  = 6; // ~64 ms smooth foveal tracking without jitter!
        p_moc.weber_shift    = 4;
        p_moc.ca_theta_shift = 3;
        reset();
    }

    size_t total_neurons() const noexcept {
        return lso_L.count + lso_R.count + mso_bino.count + ic_L.count + ic_R.count + moc_efferent.count;
    }

    void reset() noexcept {
        for (int d = 0; d < kDelayMs; ++d) ring[d].fill(0);
        wr_idx = 0;
        last_az_q8 = 0;
        lso_L.reset(p_lso.base_theta);
        lso_R.reset(p_lso.base_theta);
        mso_bino.reset(p_mso.base_theta);
        ic_L.reset(p_ic.base_theta);
        ic_R.reset(p_ic.base_theta);
        ema_rms_l_q8    = 0;
        ema_rms_r_q8    = 0;
        lr_gain_r_q8    = 256;
        last_lso_l_sp   = 0;
        last_lso_r_sp   = 0;
        last_mso_sp     = 0;
        last_ic_l_sp    = 0;
        last_ic_r_sp    = 0;
        binaural_active = false;
        moc_efferent.reset(p_moc.base_theta);
        for (int i = 0; i < kHelixN; ++i) moc_q_scale_q8[i] = 256;
        fovea_lo_idx = -1;
        fovea_hi_idx = -1;
        fovea_active = false;
    }

    // Step 1 ms of descending Corticofugal `L5 + Wernicke/Broca -> SOC/MOC -> OHC` Auditory Fovea!
    void step_moc_fovea(const int8_t*  cortex_l5_sp,
                        const int16_t* wern_rec_233,
                        const int16_t* ba44_plan_233,
                        const int8_t*  coch_l0_sp,
                        bool           use_avx2 = true) noexcept {
        int16_t* vp = moc_efferent.v_pos.data();
        for (int i = 0; i < kHelixN; ++i) {
            int32_t d = 0;
            if (cortex_l5_sp && cortex_l5_sp[i] > 0)       d += 72;
            if (wern_rec_233 && wern_rec_233[i] > 40)      d += 65;
            if (ba44_plan_233 && ba44_plan_233[i] > 40)    d += 65;
            if (coch_l0_sp && coch_l0_sp[i] > 0)           d += 55;
            if (d > 0) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], static_cast<int16_t>(std::min<int32_t>(185, d)));
        }
        if (use_avx2) moc_efferent.step_avx2(p_moc, nullptr, nullptr, nullptr);
        else          moc_efferent.step_scalar(p_moc, nullptr, nullptr, nullptr);

        // Extract top 2 separated spectral fovea anchors (separated by >= 18 nodes ~ half-octave!)
        // directly from `moc_efferent.ca[]` (100% pure integer)!
        int p1 = -1; uint16_t v1 = 24;
        for (int i = 0; i < kHelixN; ++i) {
            if (moc_efferent.ca[i] > v1) { v1 = moc_efferent.ca[i]; p1 = i; }
        }
        int p2 = -1; uint16_t v2 = 24;
        if (p1 >= 0) {
            for (int i = 0; i < kHelixN; ++i) {
                if (std::abs(i - p1) >= 18 && moc_efferent.ca[i] > v2) {
                    v2 = moc_efferent.ca[i]; p2 = i;
                }
            }
        }
        fovea_active = (p1 >= 0);
        if (p1 >= 0 && p2 >= 0 && p2 < p1) { fovea_lo_idx = p2; fovea_hi_idx = p1; }
        else                               { fovea_lo_idx = p1; fovea_hi_idx = p2; }

        if (!fovea_active) {
            for (int i = 0; i < kHelixN; ++i) moc_q_scale_q8[i] = 256;
            return;
        }
        // Sharpen OHC Q-factor (`scale = 168`, ~1.5x sharper resonance!) inside the 2 foveal windows (±9 nodes),
        // and gently broaden/attenuate unattended background bands (`scale = 304`)!
        for (int i = 0; i < kHelixN; ++i) {
            int d1 = (fovea_lo_idx >= 0) ? std::abs(i - fovea_lo_idx) : 999;
            int d2 = (fovea_hi_idx >= 0) ? std::abs(i - fovea_hi_idx) : 999;
            int dm = std::min(d1, d2);
            if (dm <= 8 || moc_efferent.ca[i] >= 36) {
                moc_q_scale_q8[i] = 168; // Sharp Auditory Fovea spotlight!
            } else if (dm <= 14) {
                moc_q_scale_q8[i] = 224; // Smooth transition rim
            } else {
                moc_q_scale_q8[i] = 304; // Damped acoustic periphery (suppresses neutral 'A'/'E' bleed!)
            }
        }
    }

    // Push 1 ms of left/right RMS + onset energy -> returns latency-aligned `out_sc[89]`!
    void step_1ms(int32_t rms_l, int32_t rms_r, bool has_r, int16_t out_sc[kSCN]) noexcept {
        int32_t energy = has_r ? ((rms_l + rms_r) >> 1) : rms_l;
        int32_t az_q8 = 0;
        if (has_r && (rms_l + rms_r) > 20) {
            // Interaural Level Difference (SOC): [-256 left .. +256 right]
            az_q8 = ((rms_r - rms_l) << 8) / (rms_l + rms_r);
            az_q8 = std::clamp<int32_t>(az_q8, -256, 256);
        }
        last_az_q8 = az_q8;

        // Read delayed IC output first
        int rd = (wr_idx + 1) % kDelayMs;
        std::memcpy(out_sc, ring[rd].data(), sizeof(int16_t) * kSCN);

        // Write new SOC spatial bump onto SC horizontal meridian (tx = az, ty = 0)
        ring[wr_idx].fill(0);
        if (energy > 18) {
            float tx = static_cast<float>(az_q8) / 256.0f;
            int16_t drv = static_cast<int16_t>(std::min<int32_t>(180, energy));
            for (int s = 0; s < kSCN; ++s) {
                float dx = sc_disk.pos_x[s] - tx;
                float dy = sc_disk.pos_y[s];
                if (dx * dx + dy * dy <= 0.16f) {
                    ring[wr_idx][s] = drv;
                }
            }
        }
        wr_idx = rd;
    }

    // Full Per-Band Superior Olivary Complex (`LSO_L/R + MNTB + MSO Bayesian + Decussated IC_L/R`)!
    //   - ZERO timestamps: works cleanly across 2 independent USB webcam microphones (`fr_l`, `fr_r`)!
    //   - Frequency-resolved "Cocktail Party" separation: Left hum + Right voice separate simultaneously!
    //   - Bayesian `mso_bino`: fires ONLY on bilateral agreement (rejects single-mic USB clicks/pops)!
    //   - Anatomical Decussation: Left space (`lso_L`) -> `ic_R`, Right space (`lso_R`) -> `ic_L`!
    void step_binaural_1ms(const HelicalFrame&  fr_l,
                           const HelicalFrame*  fr_r,
                           int32_t              eff_rms_l,
                           int32_t              eff_rms_r,
                           bool                 has_r,
                           int16_t              out_sc[kSCN],
                           bool                 use_avx2 = true) noexcept {
        if (!has_r || !fr_r) {
            binaural_active = false;
            last_lso_l_sp = last_lso_r_sp = last_mso_sp = last_ic_l_sp = last_ic_r_sp = 0;
            step_1ms(eff_rms_l, eff_rms_r, has_r, out_sc);
            return;
        }
        binaural_active = true;

        // 1. Slow pure-integer Olivocochlear L/R gain calibration (only when both ears hear steady sound)
        if (enable_auto_lr_cal && eff_rms_l >= 24 && eff_rms_r >= 24) {
            const int32_t rl_q8 = eff_rms_l << 8;
            const int32_t rr_q8 = eff_rms_r << 8;
            if (ema_rms_l_q8 == 0) { ema_rms_l_q8 = rl_q8; ema_rms_r_q8 = rr_q8; }
            else {
                ema_rms_l_q8 += (rl_q8 - ema_rms_l_q8) >> 10;
                ema_rms_r_q8 += (rr_q8 - ema_rms_r_q8) >> 10;
            }
            if (ema_rms_l_q8 > 4096 && ema_rms_r_q8 > 4096) {
                int32_t target = (ema_rms_l_q8 * 256) / ema_rms_r_q8;
                target = std::clamp<int32_t>(target, 160, 384);
                lr_gain_r_q8 += (target - lr_gain_r_q8) >> 8;
            }
        }

        // 2. Step `LSO_L`, `LSO_R` (with contralateral MNTB shunting!) and Bayesian `MSO_bino`!
        const bool l_live = (eff_rms_l > 0);
        const bool r_live = (eff_rms_r > 0);
        int16_t* ll_vp = lso_L.v_pos.data();
        int16_t* ll_vn = lso_L.v_neg.data();
        int16_t* lr_vp = lso_R.v_pos.data();
        int16_t* lr_vn = lso_R.v_neg.data();
        int16_t* ms_vp = mso_bino.v_pos.data();
        int16_t* ms_vn = mso_bino.v_neg.data();
        int8_t*  ms_pd = mso_pd_.data();

        for (int i = 0; i < kHelixN; ++i) {
            const int32_t eL = l_live ? static_cast<int32_t>(fr_l.tract_env[i]) : 0;
            const int32_t eR = r_live ? ((static_cast<int32_t>(fr_r->tract_env[i]) * lr_gain_r_q8) >> 8) : 0;

            // LSO_L: Left ipsilateral exc (v_pos) - Right contralateral MNTB shunt (v_neg <= v_pos)
            // MNTB gain = 1.125x (`eR + (eR >> 3)`) so balanced midline sound is cleanly shunted to 0!
            if (eL >= 18) {
                int16_t exc = static_cast<int16_t>(std::min<int32_t>(185, eL * 2));
                int16_t inh = static_cast<int16_t>(std::min<int32_t>(185, (eR * 2) + (eR >> 2)));
                ll_vp[i] = RetinotopicLayer::sat_add_i16(ll_vp[i], exc);
                if (inh > 0) ll_vn[i] = std::min<int16_t>(ll_vp[i], RetinotopicLayer::sat_add_i16(ll_vn[i], inh));
            }
            // LSO_R: Right ipsilateral exc (v_pos) - Left contralateral MNTB shunt (v_neg <= v_pos)
            if (eR >= 18) {
                int16_t exc = static_cast<int16_t>(std::min<int32_t>(185, eR * 2));
                int16_t inh = static_cast<int16_t>(std::min<int32_t>(185, (eL * 2) + (eL >> 2)));
                lr_vp[i] = RetinotopicLayer::sat_add_i16(lr_vp[i], exc);
                if (inh > 0) lr_vn[i] = std::min<int16_t>(lr_vp[i], RetinotopicLayer::sat_add_i16(lr_vn[i], inh));
            }

            // MSO_bino: Strict Bayesian Binaural Coincidence (`leak_v=2, w_dist=20, theta=95`):
            //   - Left alone (`eR < 18`): `vp <= 20/tick -> V_eq <= 80 < 95`, `pd = 0` -> 0 spikes!
            //   - Right alone (`eL < 18`): `vp = 0`, `pd = 1 -> V_eq = 80 < 95` -> 0 spikes!
            //   - Asymmetric unilateral excess (`|eL-eR| > min(eL,eR)`) shunted cleanly on `v_neg`!
            //   - Coherent bilateral agreement (`eL >= 18 && eR >= 18`): `18 + 20 = 38/tick -> V_eq = 152 >> 95`!
            ms_pd[i] = (eR >= 18) ? int8_t(1) : int8_t(0);
            if (eL >= 18) {
                int16_t p_drv = static_cast<int16_t>(std::min<int32_t>(20, 12 + (eL >> 4)));
                ms_vp[i] = RetinotopicLayer::sat_add_i16(ms_vp[i], p_drv);
            }
            const int32_t mn = std::min(eL, eR);
            const int32_t ad = std::abs(eL - eR);
            if (ad > mn && ms_vp[i] > 0) {
                int16_t sh = static_cast<int16_t>(std::min<int32_t>(ms_vp[i], (ad - mn)));
                ms_vn[i] = std::min<int16_t>(ms_vp[i], RetinotopicLayer::sat_add_i16(ms_vn[i], sh));
            }
        }

        if (use_avx2) {
            lso_L.step_avx2(p_lso, nullptr, nullptr, nullptr);
            lso_R.step_avx2(p_lso, nullptr, nullptr, nullptr);
            mso_bino.step_avx2(p_mso, nullptr, nullptr, ms_pd);
        } else {
            lso_L.step_scalar(p_lso, nullptr, nullptr, nullptr);
            lso_R.step_scalar(p_lso, nullptr, nullptr, nullptr);
            mso_bino.step_scalar(p_mso, nullptr, nullptr, ms_pd);
        }

        // 3. Decussated Inferior Colliculi (`IC_L` = Right space, `IC_R` = Left space) + DNLL mutual shunting!
        int16_t* icl_vp = ic_L.v_pos.data();
        int16_t* icl_vn = ic_L.v_neg.data();
        int16_t* icr_vp = ic_R.v_pos.data();
        int16_t* icr_vn = ic_R.v_neg.data();
        int ll_cnt = 0, lr_cnt = 0, ms_cnt = 0;

        for (int i = 0; i < kHelixN; ++i) {
            const bool sl = (lso_L.spike[i] > 0);
            const bool sr = (lso_R.spike[i] > 0);
            const bool sm = (mso_bino.spike[i] > 0);
            if (sl) ++ll_cnt;
            if (sr) ++lr_cnt;
            if (sm) ++ms_cnt;

            // Crossing into Contralateral IC:
            //   - `ic_L` (Left Midbrain -> Left Hemisphere) receives CROSSED `lso_R` (Right space!) + `mso_bino`
            //   - `ic_R` (Right Midbrain -> Right Hemisphere) receives CROSSED `lso_L` (Left space!) + `mso_bino`
            int16_t dl = static_cast<int16_t>((sr ? 115 : 0) + (sm ? 125 : 0));
            int16_t dr = static_cast<int16_t>((sl ? 115 : 0) + (sm ? 125 : 0));
            if (dl > 0) icl_vp[i] = RetinotopicLayer::sat_add_i16(icl_vp[i], dl);
            if (dr > 0) icr_vp[i] = RetinotopicLayer::sat_add_i16(icr_vp[i], dr);

            // DNLL Commissure of Probst: contralateral shunting sharpens lateralization on non-center bands!
            if (sl && !sm && icl_vp[i] > 0) icl_vn[i] = std::min<int16_t>(icl_vp[i], RetinotopicLayer::sat_add_i16(icl_vn[i], 90));
            if (sr && !sm && icr_vp[i] > 0) icr_vn[i] = std::min<int16_t>(icr_vp[i], RetinotopicLayer::sat_add_i16(icr_vn[i], 90));
        }

        if (use_avx2) {
            ic_L.step_avx2(p_ic, nullptr, nullptr, nullptr);
            ic_R.step_avx2(p_ic, nullptr, nullptr, nullptr);
        } else {
            ic_L.step_scalar(p_ic, nullptr, nullptr, nullptr);
            ic_R.step_scalar(p_ic, nullptr, nullptr, nullptr);
        }

        int icl_cnt = 0, icr_cnt = 0;
        for (int i = 0; i < kHelixN; ++i) {
            if (ic_L.spike[i] > 0) ++icl_cnt;
            if (ic_R.spike[i] > 0) ++icr_cnt;
        }
        last_lso_l_sp = ll_cnt;
        last_lso_r_sp = lr_cnt;
        last_mso_sp   = ms_cnt;
        last_ic_l_sp  = icl_cnt;
        last_ic_r_sp  = icr_cnt;

        // 4. Smooth Proportional Spatial Azimuth [-256 Left .. 0 Center .. +256 Right]
        //    Combines ~32 ms neuronal Ca2+ integration across `LSO_L / LSO_R / MSO_bino` with
        //    per-band proportional ILD so real-desk voices vary smoothly with angle (no binary 0 <-> ±256 jumps)!
        int64_t sum_l_ca = 0, sum_r_ca = 0, sum_m_ca = 0;
        int64_t band_num = 0, band_den = 0;
        for (int i = 0; i < kHelixN; ++i) {
            sum_l_ca += lso_L.ca[i];
            sum_r_ca += lso_R.ca[i];
            sum_m_ca += mso_bino.ca[i];
            const int32_t eL = l_live ? static_cast<int32_t>(fr_l.tract_env[i]) : 0;
            const int32_t eR = r_live ? ((static_cast<int32_t>(fr_r->tract_env[i]) * lr_gain_r_q8) >> 8) : 0;
            if (eL >= 18 || eR >= 18) {
                band_num += (eR - eL);
                band_den += (eR + eL);
            }
        }
        const int64_t tot_ca = sum_l_ca + sum_r_ca + sum_m_ca;
        int32_t target_az = 0;
        const bool has_sig = (tot_ca > 0 || band_den > 0);
        if (tot_ca > 0 && band_den > 0) {
            int32_t soc_az = static_cast<int32_t>(((sum_r_ca - sum_l_ca) * 256) / (tot_ca + 64));
            int32_t ild_az = static_cast<int32_t>((band_num * 256) / band_den);
            target_az = (soc_az + ild_az) >> 1;
        } else if (tot_ca > 0) {
            target_az = static_cast<int32_t>(((sum_r_ca - sum_l_ca) * 256) / (tot_ca + 64));
        } else if (band_den > 0) {
            target_az = static_cast<int32_t>((band_num * 256) / band_den);
        } else if ((eff_rms_l + eff_rms_r) > 20) {
            int32_t adj_r = (eff_rms_r * lr_gain_r_q8) >> 8;
            target_az = ((adj_r - eff_rms_l) << 8) / std::max<int32_t>(1, eff_rms_l + adj_r);
        }
        target_az = std::clamp<int32_t>(target_az, -256, 256);
        if (has_sig) {
            last_az_q8 += (target_az - last_az_q8) >> 3; // ~8 ms smooth graded azimuth tracking
        } else {
            last_az_q8 -= (last_az_q8 >> 4);             // Gentle return to 0 in silence
            if (std::abs(last_az_q8) < 4) last_az_q8 = 0;
        }
        last_az_q8 = std::clamp<int32_t>(last_az_q8, -256, 256);

        int rd = (wr_idx + 1) % kDelayMs;
        std::memcpy(out_sc, ring[rd].data(), sizeof(int16_t) * kSCN);

        ring[wr_idx].fill(0);
        const int32_t energy = (eff_rms_l + eff_rms_r) >> 1;
        auto stamp_sc = [&](float tx, int16_t drv) noexcept {
            for (int s = 0; s < kSCN; ++s) {
                float dx = sc_disk.pos_x[s] - tx;
                float dy = sc_disk.pos_y[s];
                if (dx * dx + dy * dy <= 0.16f) {
                    if (drv > ring[wr_idx][s]) ring[wr_idx][s] = drv;
                }
            }
        };

        // Multi-source spatial SC stamping: simultaneous Left + Right sources stay separated on SC!
        bool stamped = false;
        if (ll_cnt >= 2) { stamp_sc(-0.58f, static_cast<int16_t>(std::min<int32_t>(180, 60 + ll_cnt * 6))); stamped = true; }
        if (lr_cnt >= 2) { stamp_sc(+0.58f, static_cast<int16_t>(std::min<int32_t>(180, 60 + lr_cnt * 6))); stamped = true; }
        if (ms_cnt >= 2) { stamp_sc( 0.00f, static_cast<int16_t>(std::min<int32_t>(180, 65 + ms_cnt * 6))); stamped = true; }
        if (!stamped && energy > 18) {
            float tx = static_cast<float>(last_az_q8) / 256.0f;
            stamp_sc(tx, static_cast<int16_t>(std::min<int32_t>(180, energy)));
        }
        wr_idx = rd;
    }

private:
    b4::AlignedBuffer<int8_t> mso_pd_;
};

// ============================================================================
//  AsyncHelicalMicWASAPI:
//    Wait-free 48 kHz WASAPI microphone capture running `HelicalCochlea::process_dsp_1ms`
//    on a dedicated thread, publishing `HelicalFrame` triple-buffered to the 1000 Hz brain!
// ============================================================================
namespace wasapi_v1_guid {
static constexpr CLSID kMMDeviceEnumerator = {
    0xBCDE0395, 0xE52F, 0x467C, {0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E}};
static constexpr IID kIMMDeviceEnumerator = {
    0xA95664D2, 0x9614, 0x4F35, {0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6}};
static constexpr IID kIAudioClient = {
    0x1CB9AD4C, 0xDBFA, 0x4C32, {0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2}};
static constexpr IID kIAudioCaptureClient = {
    0xC8ADBD64, 0xE71E, 0x48A0, {0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17}};
static constexpr GUID kSubFormatIEEEFloat = {
    0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
static constexpr GUID kSubFormatPCM = {
    0x00000001, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
static constexpr PROPERTYKEY kPKeyFriendlyName = {
    {0xA45C254E, 0xDF1C, 0x4EFD, {0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0}}, 14};
} // namespace wasapi_v1_guid

struct MicDeviceInfo {
    int index = 0;
    std::string name;
};

inline std::vector<MicDeviceInfo> enumerate_mics_v1() {
    std::vector<MicDeviceInfo> list;
    IMMDeviceEnumerator* enumerator = nullptr;
    if (FAILED(CoCreateInstance(wasapi_v1_guid::kMMDeviceEnumerator, nullptr, CLSCTX_ALL,
                                wasapi_v1_guid::kIMMDeviceEnumerator,
                                reinterpret_cast<void**>(&enumerator))) || !enumerator) return list;
    IMMDeviceCollection* col = nullptr;
    if (SUCCEEDED(enumerator->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &col)) && col) {
        UINT count = 0;
        col->GetCount(&count);
        for (UINT i = 0; i < count; ++i) {
            IMMDevice* dev = nullptr;
            if (SUCCEEDED(col->Item(i, &dev)) && dev) {
                std::string name = "Mic";
                IPropertyStore* props = nullptr;
                if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props) {
                    PROPVARIANT var;
                    PropVariantInit(&var);
                    if (SUCCEEDED(props->GetValue(wasapi_v1_guid::kPKeyFriendlyName, &var)) &&
                        var.vt == VT_LPWSTR && var.pwszVal) {
                        int n = WideCharToMultiByte(CP_UTF8, 0, var.pwszVal, -1, nullptr, 0, nullptr, nullptr);
                        if (n > 1) {
                            name.resize(static_cast<size_t>(n - 1));
                            WideCharToMultiByte(CP_UTF8, 0, var.pwszVal, -1, name.data(), n, nullptr, nullptr);
                        }
                    }
                    PropVariantClear(&var);
                    props->Release();
                }
                list.push_back(MicDeviceInfo{ static_cast<int>(i), name });
                dev->Release();
            }
        }
        col->Release();
    }
    enumerator->Release();
    return list;
}

class AsyncHelicalMicWASAPI {
public:
    AsyncHelicalMicWASAPI() = default;
    ~AsyncHelicalMicWASAPI() { stop(); }

    AsyncHelicalMicWASAPI(const AsyncHelicalMicWASAPI&) = delete;
    AsyncHelicalMicWASAPI& operator=(const AsyncHelicalMicWASAPI&) = delete;

    bool start(int mic_index) {
        stop();
        back_idx_  = 0;
        mid_state_.store(1u, std::memory_order_relaxed);
        front_idx_ = 2;
        for (int i = 0; i < 3; ++i) frames_[i] = HelicalFrame{};
        ready_.store(false, std::memory_order_relaxed);
        open_ok_.store(false, std::memory_order_relaxed);
        stop_req_.store(false, std::memory_order_relaxed);

        worker_ = std::thread([this, mic_index]() { run_worker(mic_index); });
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

    // Wait-free latest HelicalFrame fetch for the 1000 Hz neural loop
    const HelicalFrame& acquire_latest() noexcept {
        uint32_t ms = mid_state_.load(std::memory_order_acquire);
        if (ms & 0x80000000u) {
            uint32_t prev = mid_state_.exchange(static_cast<uint32_t>(front_idx_), std::memory_order_acq_rel);
            front_idx_ = static_cast<int>(prev & 3u);
        }
        return frames_[front_idx_];
    }

private:
    void publish_frame(const HelicalFrame& fr) noexcept {
        frames_[back_idx_] = fr;
        uint32_t prev = mid_state_.exchange(static_cast<uint32_t>(back_idx_) | 0x80000000u, std::memory_order_acq_rel);
        back_idx_ = static_cast<int>(prev & 3u);
    }

    void run_worker(int mic_index) {
        HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        bool com_inited = SUCCEEDED(hr_com);

        IMMDeviceEnumerator* enumerator = nullptr;
        IMMDeviceCollection* col = nullptr;
        IMMDevice* dev = nullptr;
        IAudioClient* client = nullptr;
        IAudioCaptureClient* cap = nullptr;
        WAVEFORMATEX* pwfx = nullptr;

        auto cleanup = [&]() {
            if (client) client->Stop();
            if (pwfx) CoTaskMemFree(pwfx);
            if (cap) cap->Release();
            if (client) client->Release();
            if (dev) dev->Release();
            if (col) col->Release();
            if (enumerator) enumerator->Release();
            if (com_inited) CoUninitialize();
        };

        if (FAILED(CoCreateInstance(wasapi_v1_guid::kMMDeviceEnumerator, nullptr, CLSCTX_ALL,
                                    wasapi_v1_guid::kIMMDeviceEnumerator,
                                    reinterpret_cast<void**>(&enumerator))) || !enumerator) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }
        if (FAILED(enumerator->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &col)) || !col) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }
        UINT count = 0; col->GetCount(&count);
        if (mic_index < 0 || static_cast<UINT>(mic_index) >= count ||
            FAILED(col->Item(static_cast<UINT>(mic_index), &dev)) || !dev) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }
        if (FAILED(dev->Activate(wasapi_v1_guid::kIAudioClient, CLSCTX_ALL, nullptr,
                                 reinterpret_cast<void**>(&client))) || !client) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }
        if (FAILED(client->GetMixFormat(&pwfx)) || !pwfx) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }

        const int fs = static_cast<int>(pwfx->nSamplesPerSec);
        const int ch = static_cast<int>(pwfx->nChannels);
        const int bps = static_cast<int>(pwfx->wBitsPerSample);
        bool is_float = (pwfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
        if (pwfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE && pwfx->cbSize >= 22) {
            auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(pwfx);
            is_float = (std::memcmp(&ext->SubFormat, &wasapi_v1_guid::kSubFormatIEEEFloat, sizeof(GUID)) == 0);
        }

        if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 200000, 0, pwfx, nullptr)) ||
            FAILED(client->GetService(wasapi_v1_guid::kIAudioCaptureClient, reinterpret_cast<void**>(&cap))) || !cap ||
            FAILED(client->Start())) {
            ready_.store(true, std::memory_order_release); cleanup(); return;
        }

        HelicalCochlea dsp(fs);
        int16_t blk48[48]{};
        int blk_pos = 0;

        open_ok_.store(true, std::memory_order_release);
        ready_.store(true, std::memory_order_release);

        while (!stop_req_.load(std::memory_order_acquire)) {
            UINT32 pkt = 0;
            if (FAILED(cap->GetNextPacketSize(&pkt))) break;
            if (pkt == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            while (pkt > 0 && !stop_req_.load(std::memory_order_acquire)) {
                BYTE* data = nullptr;
                UINT32 frames = 0;
                DWORD flags = 0;
                if (FAILED(cap->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) break;
                const bool silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0;
                for (UINT32 f = 0; f < frames; ++f) {
                    int16_t s16 = 0;
                    if (!silent && data) {
                        if (is_float && bps == 32) {
                            float acc = 0.0f;
                            const float* fp = reinterpret_cast<const float*>(data) + f * ch;
                            for (int c = 0; c < ch; ++c) acc += fp[c];
                            acc /= static_cast<float>(std::max(1, ch));
                            s16 = static_cast<int16_t>(std::clamp(acc * 32767.0f, -32767.0f, 32767.0f));
                        } else if (bps == 16) {
                            int32_t acc = 0;
                            const int16_t* ip = reinterpret_cast<const int16_t*>(data) + f * ch;
                            for (int c = 0; c < ch; ++c) acc += ip[c];
                            s16 = static_cast<int16_t>(acc / std::max(1, ch));
                        }
                    }
                    blk48[blk_pos++] = s16;
                    if (blk_pos == 48) {
                        dsp.process_dsp_1ms(blk48);
                        publish_frame(dsp.frame);
                        blk_pos = 0;
                    }
                }
                cap->ReleaseBuffer(frames);
                if (FAILED(cap->GetNextPacketSize(&pkt))) break;
            }
        }
        cleanup();
    }

    HelicalFrame frames_[3]{};
    int back_idx_  = 0;
    int front_idx_ = 2;
    std::atomic<uint32_t> mid_state_{1u};
    std::atomic<bool> ready_{false};
    std::atomic<bool> open_ok_{false};
    std::atomic<bool> stop_req_{false};
    std::thread worker_;
};

} // namespace b4v1
