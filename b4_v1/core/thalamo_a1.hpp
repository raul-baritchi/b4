#pragma once

#include "../../src/neuron.hpp"
#include "../sensory/helical_cochlea_wasapi.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  ThalamoA1:
//    Complete Mammalian Auditory Thalamocortical Circuit (`MGB -> A1`, 1,733 uniform B4 AVX2 n)!
//    Exact biological mirror of visual `ThalamoV1` (`LGN Magno / Konio -> Parvo -> 4x V1 + L6`),
//    mapped onto B4's Prime Fibonacci Helical Cochlea (`N = 233`, `F_oct = 34`):
//
//      1. `mgb_konio` (`34 n = F_9`, Non-Lemniscal Matrix `MGBm/d`):
//         - 1 Konio nucleus per Bark critical band (~7 Parvo satellites each) + helical octave coupling!
//         - Rejects flat broadband room hiss (requires local spectral contrast or transient salience)
//         - Directly gates & modulates its ~7 `mgb_parvo` satellites via B4's native distal port!
//      2. `mgb_parvo` (`233 n = F_13`, Lemniscal `MGBv` — fine tonotopic satellites):
//         - Local Mexican-hat contrast sharpening + `mgb_konio` distal gating + `TRN_aud` + `a1_l6_fb`!
//      3. `mgb_magno` (`233 n = F_13`, Fast Gamma bipolar onset/offset pathway):
//         - `+1` crisp consonant/plosive burst onset, `-1` abrupt stop/occlusion offset!
//      4. Primary Auditory Cortex `A1` (`4` Spectro-Temporal Receptive Fields — STRFs):
//         - `a1_sustained`  (`0 deg`,  233 n): steady horizontal bands -> vowels & pure tones
//         - `a1_burst`      (`90 deg`, 233 n): broadband vertical impulse -> plosive bursts (`P/T/K/B/D/G`)
//         - `a1_sweep_up`   (`+45 deg`,233 n): rising FM/formant slope (`BA`, rising intonation)
//         - `a1_sweep_down` (`-45 deg`,233 n): falling FM/formant slope (`GA/DA`, falling intonation)
//      5. Binaural `EE / EI` Stripes (`34 + 34 n`, auditory mirror of V1 ocular dominance stripes):
//         - `a1_binaural_ee`: centered bilateral excitation (`L ~ R`)
//         - `a1_binaural_ei`: native bipolar B4 azimuth (`+1` Left, `-1` Right, `0` Center)
//      6. `a1_l6_fb` (`233 n`): sustained 1:1 corticothalamic feedback onto `mgb_parvo` & `TRN_aud`!
//
//    100% pure integer, zero float, zero rand(), zero heap alloc/tick, bit-exact AVX2 == Scalar!
// ============================================================================
class ThalamoA1 {
public:
    static constexpr int kN      = CochlearHelixGeom::kN;   // 233 (F_13 PRIME)
    static constexpr int kKonioN = CochlearHelixGeom::kOct; //  34 (F_9 = Bark clusters + octave chroma!)
    static constexpr int kHist   = 8;                       // 8 ms spectro-temporal STRF ring buffer

    NeuronParams p_konio;
    NeuronParams p_parvo;
    NeuronParams p_magno;
    NeuronParams p_sust;
    NeuronParams p_burst;
    NeuronParams p_sweep;
    NeuronParams p_bin;
    NeuronParams p_l6;

    // Auditory Thalamus (MGB)
    RetinotopicLayer mgb_konio;      // 34  n — Non-lemniscal matrix nuclei (1 per ~7 Parvo satellites)
    RetinotopicLayer mgb_parvo;      // 233 n — Lemniscal fine tonotopic satellites (gated by Konio!)
    RetinotopicLayer mgb_magno;      // 233 n — Fast Gamma bipolar onset (+1) / offset (-1)

    // Primary Auditory Cortex (A1): 4 STRF orientations + Binaural EE/EI stripes + L6 feedback
    RetinotopicLayer a1_sustained;   // 233 n — 0 deg  (horizontal: sustained vowels / tones)
    RetinotopicLayer a1_burst;       // 233 n — 90 deg (vertical: broadband plosive bursts / attacks)
    RetinotopicLayer a1_sweep_up;    // 233 n — +45 deg (rising formant / FM transitions)
    RetinotopicLayer a1_sweep_down;  // 233 n — -45 deg (falling formant / FM transitions)
    RetinotopicLayer a1_binaural_ee; // 34  n — EE stripes (bilateral centered sound)
    RetinotopicLayer a1_binaural_ei; // 34  n — EI stripes (bipolar: +1 Left, -1 Right)
    RetinotopicLayer a1_l6_fb;       // 233 n — 1:1 sustained corticothalamic feedback

    uint8_t band_to_konio[kN]{};     // Exact Bark cluster mapping: 233 Parvo satellites -> 34 Konio cores

    // Control & Diagnostics
    bool enable_konio_parvo_gate = true;
    int  last_konio_sp           = 0;
    int  last_parvo_sp           = 0;
    int  last_magno_pos_sp       = 0;
    int  last_magno_neg_sp       = 0;
    int  last_sust_sp            = 0;
    int  last_burst_sp           = 0;
    int  last_sweep_up_sp        = 0;
    int  last_sweep_dn_sp        = 0;
    int  last_ee_sp              = 0;
    int  last_ei_pos_sp          = 0;
    int  last_ei_neg_sp          = 0;
    int  last_l6_sp              = 0;

    ThalamoA1()
        : mgb_konio(kKonioN, 1, 90),
          mgb_parvo(kN, 1, 96),
          mgb_magno(kN, 1, 88),
          a1_sustained(kN, 1, 96),
          a1_burst(kN, 1, 92),
          a1_sweep_up(kN, 1, 90),
          a1_sweep_down(kN, 1, 90),
          a1_binaural_ee(kKonioN, 1, 92),
          a1_binaural_ei(kKonioN, 1, 88),
          a1_l6_fb(kN, 1, 102) {
        auto set_p = [](NeuronParams& p, int16_t th, int16_t wd, uint16_t dca, uint8_t lv, uint8_t lca, uint8_t ct) {
            p.base_theta     = th;
            p.w_prox         = 0;
            p.w_dist         = wd;
            p.delta_ca       = dca;
            p.leak_v_shift   = lv;
            p.leak_ca_shift  = lca;
            p.weber_shift    = 4;
            p.ca_theta_shift = ct;
        };
        set_p(p_konio,  90,  0, 42, 3, 6, 3); // Slower broadband matrix context & Bark contrast
        // Strict Bayesian sub-threshold distal confirmation (`w_dist * (1 << leak_v) < base_theta`):
        // Konio distal port NEVER causes false spikes alone, ONLY boosts genuine proximal coincidences!
        set_p(p_parvo,  96, 10, 38, 3, 5, 3); // 10*8 = 80 < 96 (0 false spikes from Konio alone!)
        set_p(p_magno,  88,  0, 36, 2, 4, 3); // Fast Gamma onset/offset transients
        set_p(p_sust,  104, 10, 40, 3, 5, 3); // 10*8 = 80 < 104: 0 deg horizontal sustained vowels/tones
        set_p(p_burst, 100, 20, 36, 2, 4, 3); // 20*4 = 80 < 100: 90 deg vertical broadband bursts
        set_p(p_sweep, 100, 20, 36, 2, 4, 3); // 20*4 = 80 < 100: +-45 deg directional FM/formant sweeps
        set_p(p_bin,    90,  0, 38, 3, 5, 3); // Binaural EE/EI stripes
        set_p(p_l6,    102,  0, 46, 4, 6, 3); // Slow sustained L6 corticothalamic spotlight

        for (int i = 0; i < kN; ++i) {
            band_to_konio[i] = static_cast<uint8_t>((i * kKonioN) / kN);
        }

        parvo_pd_.resize(kN, 0);
        sust_pd_.resize(kN, 0);
        burst_pd_.resize(kN, 0);
        sweep_pd_.resize(kN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return mgb_konio.count + mgb_parvo.count + mgb_magno.count +
               a1_sustained.count + a1_burst.count + a1_sweep_up.count + a1_sweep_down.count +
               a1_binaural_ee.count + a1_binaural_ei.count + a1_l6_fb.count;
    }

    void reset() noexcept {
        mgb_konio.reset(p_konio.base_theta);
        mgb_parvo.reset(p_parvo.base_theta);
        mgb_magno.reset(p_magno.base_theta);
        a1_sustained.reset(p_sust.base_theta);
        a1_burst.reset(p_burst.base_theta);
        a1_sweep_up.reset(p_sweep.base_theta);
        a1_sweep_down.reset(p_sweep.base_theta);
        a1_binaural_ee.reset(p_bin.base_theta);
        a1_binaural_ei.reset(p_bin.base_theta);
        a1_l6_fb.reset(p_l6.base_theta);
        for (int h = 0; h < kHist; ++h) {
            std::memset(parvo_hist_[h], 0, sizeof(parvo_hist_[h]));
            std::memset(magno_hist_[h], 0, sizeof(magno_hist_[h]));
        }
        hist_pos_        = 0;
        last_konio_sp    = 0;
        last_parvo_sp    = 0;
        last_magno_pos_sp = 0;
        last_magno_neg_sp = 0;
        last_sust_sp     = 0;
        last_burst_sp    = 0;
        last_sweep_up_sp = 0;
        last_sweep_dn_sp = 0;
        last_ee_sp       = 0;
        last_ei_pos_sp   = 0;
        last_ei_neg_sp   = 0;
        last_l6_sp       = 0;
    }

    // Step 1 ms of Auditory Thalamus (`MGB`) -> Primary Auditory Cortex (`A1`)!
    //   `frame`        : 1 ms `HelicalFrame` from `HelicalCochlea` (zeros in silence / below noise floor!)
    //   `trn_inh/fac`  : optional 1:1 `TRN_aud` inhibition & facilitation `[233]`
    //   `rms_l, rms_r` : left/right effective mic RMS for Binaural `EE / EI` stripes (mono if `!has_stereo`)
    void step(const HelicalFrame& frame,
              const int16_t*      trn_inh,
              const int16_t*      trn_fac,
              int32_t             rms_l,
              int32_t             rms_r,
              bool                has_stereo,
              bool                use_avx2 = true,
              const int8_t*       soc_lso_l_sp = nullptr,
              const int8_t*       soc_lso_r_sp = nullptr,
              const int8_t*       soc_mso_sp   = nullptr) noexcept {
        // Compute global spectral mean so flat broadband room hiss has ZERO local contrast!
        int32_t global_sum = 0;
        int32_t global_max = 0;
        for (int i = 0; i < kN; ++i) {
            int32_t v = frame.tract_env[i];
            global_sum += v;
            if (v > global_max) global_max = v;
        }
        const int32_t global_mean = global_sum / kN;

        // --------------------------------------------------------------------
        //  1. MGB_KONIO (`34 n = F_9`, Bark Critical-Band Matrix Nuclei!)
        //     Integrates local spectral contrast (`peak - global_mean`) + fast broadband transients!
        //     Flat room hiss (`peak == global_mean`, `delta == 0`) -> 0 Konio drive!
        // --------------------------------------------------------------------
        int32_t cl_peak[kKonioN]{};
        int32_t cl_dpeak[kKonioN]{};
        for (int i = 0; i < kN; ++i) {
            const int k = band_to_konio[i];
            int32_t t = frame.tract_env[i];
            int32_t d = std::abs(frame.delta_env[i]);
            if (t > cl_peak[k])  cl_peak[k]  = t;
            if (d > cl_dpeak[k]) cl_dpeak[k] = d;
        }
        int16_t* kvp = mgb_konio.v_pos.data();
        for (int k = 0; k < kKonioN; ++k) {
            int32_t contrast = std::max<int32_t>(0, cl_peak[k] - global_mean - 8);
            int32_t trans    = std::max<int32_t>(0, cl_dpeak[k] - 12);
            int32_t drv = 0;
            if (contrast > 0) drv += std::min<int32_t>(165, (contrast * 3) >> 1);
            if (trans > 0)    drv += std::min<int32_t>(145, trans * 2);
            if (drv > 0) kvp[k] = RetinotopicLayer::sat_add_i16(kvp[k], static_cast<int16_t>(std::min<int32_t>(220, drv)));
        }
        if (use_avx2) mgb_konio.step_avx2(p_konio, nullptr, nullptr, nullptr);
        else          mgb_konio.step_scalar(p_konio, nullptr, nullptr, nullptr);

        int k_sp = 0;
        for (int k = 0; k < kKonioN; ++k) if (mgb_konio.spike[k] > 0) ++k_sp;
        last_konio_sp = k_sp;

        // --------------------------------------------------------------------
        //  2. MGB_MAGNO (`233 n`, Fast Gamma Bipolar Onset `+1` / Offset `-1`)
        // --------------------------------------------------------------------
        int16_t* mvp = mgb_magno.v_pos.data();
        int16_t* mvn = mgb_magno.v_neg.data();
        for (int i = 0; i < kN; ++i) {
            int32_t de = frame.delta_env[i];
            if (std::abs(de) < 12) continue;
            int32_t mag = std::min<int32_t>(210, (std::abs(de) - 10) * 3);
            if (trn_fac) mag += trn_fac[i];
            if (trn_inh) mag -= trn_inh[i];
            if (mag <= 0) continue;
            int16_t m16 = static_cast<int16_t>(std::min<int32_t>(220, mag));
            if (de > 0) mvp[i] = RetinotopicLayer::sat_add_i16(mvp[i], m16);
            else        mvn[i] = RetinotopicLayer::sat_add_i16(mvn[i], m16);
        }
        if (use_avx2) mgb_magno.step_avx2(p_magno, nullptr, nullptr, nullptr);
        else          mgb_magno.step_scalar(p_magno, nullptr, nullptr, nullptr);

        // --------------------------------------------------------------------
        //  3. MGB_PARVO (`233 n`, Fine Tonotopic Satellites — GATED BY `MGB_KONIO`!)
        //     - Mexican-hat spectral sharpening (`tract_env[i] - surround(+-4)` + global contrast)
        //     - Controlled by its Bark Konio core (`band_to_konio[i]`):
        //       Konio active -> distal port + gain boost; Konio silent -> restrained (cuts flat hiss!)
        // --------------------------------------------------------------------
        int16_t* pvp = mgb_parvo.v_pos.data();
        int8_t*  ppd = parvo_pd_.data();
        for (int i = 0; i < kN; ++i) {
            const int k = band_to_konio[i];
            const bool konio_on = (mgb_konio.spike[k] > 0 || mgb_konio.ca[k] >= 24);
            ppd[i] = (enable_konio_parvo_gate && konio_on) ? int8_t(1) : int8_t(0);

            int32_t v = frame.tract_env[i];
            if (v <= 8) continue;
            int il = std::max(0, i - 5);
            int ir = std::min(kN - 1, i + 5);
            int32_t sur = (frame.tract_env[il] + frame.tract_env[ir]) >> 1;
            int32_t loc_c = v - ((sur * 3) >> 2);
            int32_t glb_c = v - global_mean;
            if (loc_c <= 6 || glb_c <= 6) continue; // Rejects flat broadband hiss cleanly!

            int32_t mag = std::min<int32_t>(185, loc_c + (glb_c >> 1));
            if (a1_l6_fb.spike[i] > 0) mag += 18; // 1:1 A1 L6 center-excite onto MGB_Parvo!
            if (enable_konio_parvo_gate && konio_on) {
                // Active Bark Konio core facilitates & sharpens its ~7 Parvo satellites!
                mag = mag + (mag >> 1) + 20;
            } else {
                // Without active Konio core (silent band or Konio lesioned), Parvo stays restrained!
                mag = (mag >> 1);
            }
            if (trn_fac) mag += trn_fac[i];
            if (trn_inh) mag -= trn_inh[i];
            if (mag > 0) {
                pvp[i] = RetinotopicLayer::sat_add_i16(pvp[i], static_cast<int16_t>(std::min<int32_t>(220, mag)));
            }
        }
        if (use_avx2) mgb_parvo.step_avx2(p_parvo, nullptr, nullptr, ppd);
        else          mgb_parvo.step_scalar(p_parvo, nullptr, nullptr, ppd);

        // --------------------------------------------------------------------
        //  4. PRIMARY AUDITORY CORTEX `A1` — 4 Spectro-Temporal Receptive Fields (STRFs)!
        //     Uses exact 8 ms circular spike history of `mgb_parvo` & `mgb_magno`:
        //       - `0 deg`  Sustained  : same band active across `t-3..t-6 ms` AND now (vowels/tones)
        //       - `90 deg` Burst      : broadband `mgb_magno > 0` across >= 4 bands simultaneously (plosives)
        //       - `+45 deg` Sweep Up  : lower band `[i-5..i-2]` active `2..7 ms` ago -> band `i` now (BA / chirp up)
        //       - `-45 deg` Sweep Down: upper band `[i+2..i+5]` active `2..7 ms` ago -> band `i` now (GA / chirp down)
        // --------------------------------------------------------------------
        const int8_t* psp = mgb_parvo.spike.data();
        const int8_t* msp = mgb_magno.spike.data();

        // Count simultaneous broadband onset spikes per Bark neighborhood for `90 deg` Burst!
        int cl_mpos[kKonioN]{};
        int total_mpos = 0;
        for (int i = 0; i < kN; ++i) {
            if (msp[i] > 0) {
                ++cl_mpos[band_to_konio[i]];
                ++total_mpos;
            }
        }

        int16_t* svp = a1_sustained.v_pos.data();
        int16_t* bvp = a1_burst.v_pos.data();
        int16_t* uvp = a1_sweep_up.v_pos.data();
        int16_t* dvp = a1_sweep_down.v_pos.data();
        int8_t*  spd = sust_pd_.data();
        int8_t*  bpd = burst_pd_.data();
        int8_t*  wpd = sweep_pd_.data();

        for (int i = 0; i < kN; ++i) {
            const int k = band_to_konio[i];
            const bool konio_on = (mgb_konio.spike[k] > 0 || mgb_konio.ca[k] >= 24);
            spd[i] = konio_on ? int8_t(1) : int8_t(0);
            bpd[i] = konio_on ? int8_t(1) : int8_t(0);
            wpd[i] = konio_on ? int8_t(1) : int8_t(0);

            // Check temporal history (`2..7 ms` ago) in the circular STRF ring buffer
            int same_hist = 0;
            int lo_hist   = 0; // Lower frequency peak 3..7 ms ago -> rising sweep (`+45 deg`)
            int hi_hist   = 0; // Higher frequency peak 3..7 ms ago -> falling sweep (`-45 deg`)
            for (int lag = 2; lag <= 7; ++lag) {
                int h = (hist_pos_ - lag + kHist) % kHist;
                const int8_t* ph = parvo_hist_[h];
                if (ph[i] > 0) ++same_hist;
                if (lag >= 3) {
                    for (int d = 3; d <= 8; ++d) {
                        if (i - d >= 0 && ph[i - d] > 0) ++lo_hist;
                        if (i + d < kN && ph[i + d] > 0) ++hi_hist;
                    }
                }
            }

            // 4a. `0 deg` Sustained: band `i` active now, steady (not ringdown decay!), and not a fresh burst!
            if (psp[i] > 0 && same_hist >= 3 && frame.delta_env[i] >= -10 && a1_burst.ca[i] < 48) {
                int16_t sd = static_cast<int16_t>(std::min<int32_t>(190, 95 + same_hist * 20));
                svp[i] = RetinotopicLayer::sat_add_i16(svp[i], sd);
            }

            // 4b. `90 deg` Broadband Burst: vertical onset across many bands simultaneously on FRESH un-sustained bands (`parvo.ca < 24`)!
            const int nbr_m = cl_mpos[k] + (k > 0 ? cl_mpos[k - 1] : 0) + (k + 1 < kKonioN ? cl_mpos[k + 1] : 0);
            if (msp[i] > 0 && (nbr_m >= 5 || total_mpos >= 16) && same_hist == 0 && mgb_parvo.ca[i] < 24) {
                int16_t bd = static_cast<int16_t>(std::min<int32_t>(195, 110 + nbr_m * 10));
                bvp[i] = RetinotopicLayer::sat_add_i16(bvp[i], bd);
            }

            // 4c. `+45 deg` Rising Sweep & `-45 deg` Falling Sweep:
            //     Tracks the sharpened formant peak (`psp[i] > 0`) strictly on its RISING leading edge
            //     (`frame.delta_env[i] >= 4`) against asymmetric 3..7 ms peak history (`lo_hist` vs `hi_hist`)!
            if (psp[i] > 0 && frame.delta_env[i] >= 4 && same_hist == 0) {
                if (lo_hist >= 2 && lo_hist > hi_hist * 2) {
                    int16_t ud = static_cast<int16_t>(std::min<int32_t>(195, 105 + lo_hist * 16));
                    uvp[i] = RetinotopicLayer::sat_add_i16(uvp[i], ud);
                } else if (hi_hist >= 2 && hi_hist > lo_hist * 2) {
                    int16_t dd = static_cast<int16_t>(std::min<int32_t>(195, 105 + hi_hist * 16));
                    dvp[i] = RetinotopicLayer::sat_add_i16(dvp[i], dd);
                }
            }
        }

        if (use_avx2) {
            a1_sustained.step_avx2(p_sust, nullptr, nullptr, spd);
            a1_burst.step_avx2(p_burst, nullptr, nullptr, bpd);
            a1_sweep_up.step_avx2(p_sweep, nullptr, nullptr, wpd);
            a1_sweep_down.step_avx2(p_sweep, nullptr, nullptr, wpd);
        } else {
            a1_sustained.step_scalar(p_sust, nullptr, nullptr, spd);
            a1_burst.step_scalar(p_burst, nullptr, nullptr, bpd);
            a1_sweep_up.step_scalar(p_sweep, nullptr, nullptr, wpd);
            a1_sweep_down.step_scalar(p_sweep, nullptr, nullptr, wpd);
        }

        // Store current MGB spikes into 8 ms circular history ring
        std::memcpy(parvo_hist_[hist_pos_], psp, kN);
        std::memcpy(magno_hist_[hist_pos_], msp, kN);
        hist_pos_ = (hist_pos_ + 1) % kHist;

        // --------------------------------------------------------------------
        //  5. BINAURAL `EE / EI` STRIPES (`34 + 34 n`, mirror of V1 ocular dominance stripes!)
        //     - `EE`: fires when BOTH ears receive balanced sound (`min(L, R)` strong, `|L-R|` small)
        //     - `EI`: native bipolar B4 (`v_pos` from Left ear, `v_neg` from Right ear)
        //             -> `+1` Left azimuth, `-1` Right azimuth, `0` Centered!
        // --------------------------------------------------------------------
        int16_t* eevp = a1_binaural_ee.v_pos.data();
        int16_t* eivp = a1_binaural_ei.v_pos.data();
        int16_t* eivn = a1_binaural_ei.v_neg.data();
        const int32_t eff_l = std::max<int32_t>(0, rms_l);
        const int32_t eff_r = has_stereo ? std::max<int32_t>(0, rms_r) : eff_l;
        const int32_t sum_lr = eff_l + eff_r;
        if (soc_lso_l_sp && soc_lso_r_sp && soc_mso_sp) {
            // Per-Bark-cluster decussated Superior Olivary Complex drive into A1 Binaural `EE / EI` stripes!
            // Preserves multi-source "Cocktail Party" azimuth separation all the way into Primary Auditory Cortex!
            int cl_ll[kKonioN]{}, cl_lr[kKonioN]{}, cl_ms[kKonioN]{};
            for (int i = 0; i < kN; ++i) {
                const int k = band_to_konio[i];
                if (soc_lso_l_sp[i] > 0) ++cl_ll[k];
                if (soc_lso_r_sp[i] > 0) ++cl_lr[k];
                if (soc_mso_sp[i]   > 0) ++cl_ms[k];
            }
            for (int k = 0; k < kKonioN; ++k) {
                if (cl_ms[k] > 0) {
                    int16_t d = static_cast<int16_t>(std::min<int32_t>(175, 85 + cl_ms[k] * 25));
                    eevp[k] = RetinotopicLayer::sat_add_i16(eevp[k], d);
                }
                if (cl_ll[k] > cl_lr[k]) {
                    int16_t d = static_cast<int16_t>(std::min<int32_t>(175, 85 + (cl_ll[k] - cl_lr[k]) * 25));
                    eivp[k] = RetinotopicLayer::sat_add_i16(eivp[k], d);
                } else if (cl_lr[k] > cl_ll[k]) {
                    int16_t d = static_cast<int16_t>(std::min<int32_t>(175, 85 + (cl_lr[k] - cl_ll[k]) * 25));
                    eivn[k] = RetinotopicLayer::sat_add_i16(eivn[k], d);
                }
            }
        } else if (sum_lr >= 16) {
            const int32_t min_lr = std::min(eff_l, eff_r);
            const int32_t diff_lr = eff_l - eff_r;
            // Balanced bilateral energy drives `EE` stripes on active Bark clusters (or all if broadband)!
            int32_t ee_base = (min_lr * 3 > sum_lr) ? std::min<int32_t>(165, 65 + (min_lr >> 1)) : 0;
            // Lateralized ILD drives bipolar `EI` stripes (`+` Left -> v_pos, `-` Right -> v_neg)!
            int32_t ild_q8 = (diff_lr * 256) / std::max<int32_t>(1, sum_lr); // [-256..+256]
            int32_t ei_drv = (std::abs(ild_q8) >= 48) ? std::min<int32_t>(175, 55 + (std::abs(ild_q8) >> 1)) : 0;

            for (int k = 0; k < kKonioN; ++k) {
                const bool band_act = (mgb_konio.spike[k] > 0 || mgb_konio.ca[k] >= 24 || global_max == 0);
                if (!band_act) continue;
                if (ee_base > 0) eevp[k] = RetinotopicLayer::sat_add_i16(eevp[k], static_cast<int16_t>(ee_base));
                if (ei_drv > 0) {
                    if (ild_q8 > 0) eivp[k] = RetinotopicLayer::sat_add_i16(eivp[k], static_cast<int16_t>(ei_drv));
                    else            eivn[k] = RetinotopicLayer::sat_add_i16(eivn[k], static_cast<int16_t>(ei_drv));
                }
            }
        }
        if (use_avx2) {
            a1_binaural_ee.step_avx2(p_bin, nullptr, nullptr, nullptr);
            a1_binaural_ei.step_avx2(p_bin, nullptr, nullptr, nullptr);
        } else {
            a1_binaural_ee.step_scalar(p_bin, nullptr, nullptr, nullptr);
            a1_binaural_ei.step_scalar(p_bin, nullptr, nullptr, nullptr);
        }

        // --------------------------------------------------------------------
        //  6. `A1_L6` (`233 n`): Sustained 1:1 Corticothalamic Feedback back to MGB & TRN_aud!
        // --------------------------------------------------------------------
        int16_t* l6vp = a1_l6_fb.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            int32_t d = 0;
            if (a1_sustained.spike[i] > 0)  d += 85;
            if (a1_burst.spike[i] > 0)      d += 65;
            if (a1_sweep_up.spike[i] > 0)   d += 75;
            if (a1_sweep_down.spike[i] > 0) d += 75;
            if (d > 0) l6vp[i] = RetinotopicLayer::sat_add_i16(l6vp[i], static_cast<int16_t>(std::min<int32_t>(185, d)));
        }
        if (use_avx2) a1_l6_fb.step_avx2(p_l6, nullptr, nullptr, nullptr);
        else          a1_l6_fb.step_scalar(p_l6, nullptr, nullptr, nullptr);

        // Update diagnostic counters
        int p_sp = 0, mp_sp = 0, mn_sp = 0, su_sp = 0, bu_sp = 0, up_sp = 0, dn_sp = 0, l6_sp = 0;
        for (int i = 0; i < kN; ++i) {
            if (psp[i] > 0)                    ++p_sp;
            if (msp[i] > 0)                    ++mp_sp;
            else if (msp[i] < 0)               ++mn_sp;
            if (a1_sustained.spike[i] > 0)     ++su_sp;
            if (a1_burst.spike[i] > 0)         ++bu_sp;
            if (a1_sweep_up.spike[i] > 0)      ++up_sp;
            if (a1_sweep_down.spike[i] > 0)    ++dn_sp;
            if (a1_l6_fb.spike[i] > 0)         ++l6_sp;
        }
        int ee_sp = 0, eip_sp = 0, ein_sp = 0;
        for (int k = 0; k < kKonioN; ++k) {
            if (a1_binaural_ee.spike[k] > 0)   ++ee_sp;
            if (a1_binaural_ei.spike[k] > 0)   ++eip_sp;
            else if (a1_binaural_ei.spike[k] < 0) ++ein_sp;
        }
        last_parvo_sp     = p_sp;
        last_magno_pos_sp = mp_sp;
        last_magno_neg_sp = mn_sp;
        last_sust_sp      = su_sp;
        last_burst_sp     = bu_sp;
        last_sweep_up_sp  = up_sp;
        last_sweep_dn_sp  = dn_sp;
        last_ee_sp        = ee_sp;
        last_ei_pos_sp    = eip_sp;
        last_ei_neg_sp    = ein_sp;
        last_l6_sp        = l6_sp;
    }

private:
    AlignedBuffer<int8_t> parvo_pd_;
    AlignedBuffer<int8_t> sust_pd_;
    AlignedBuffer<int8_t> burst_pd_;
    AlignedBuffer<int8_t> sweep_pd_;
    int8_t parvo_hist_[kHist][kN]{};
    int8_t magno_hist_[kHist][kN]{};
    int    hist_pos_ = 0;
};

} // namespace b4v1
