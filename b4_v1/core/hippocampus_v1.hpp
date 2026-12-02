#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"
#include "circadian_sleep.hpp"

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
//  HippocampusV1 (`1,686` uniform B4 AVX2 neurons + sparse O(N) Cassini tracts!):
//    Complete Mammalian Trisynaptic + Monosynaptic Episodic Memory Circuit
//    with Emergent Sharp-Wave Ripple (SWR) Sleep Consolidation (ZERO external episode array!):
//
//      1. `ec`      (F_13 = 233 n): Entorhinal Cortex multimodal gateway (Vis + Aud + WHAT)
//      2. `dg`      (F_15 = 610 n): Dentate Gyrus 2.6x sparse orthogonal Pattern Separator
//                                   (fixed Cassini Perforant Path K=13 + sharp basket k-WTA!)
//      3. `ca3`     (F_14 = 377 n): Fast One-Shot Recurrent Autoassociative Attractor
//                                   - Mossy-fiber detonators from DG (instant exposure #1 code!)
//                                   - `ec_to_ca3` (233->377, K=21): partial-cue entry
//                                   - `ca3_rec`   (377->377, K=21): fast Hebbian pattern completion
//                                   - Level-3 `theta[i]` intrinsic engrams: during VLPO sleep spindles,
//                                     a mild unpatterned ripple wave selectively ignites primed CA3
//                                     engrams -> spontaneous SWR replay; Ca2+ adaptation rotates
//                                     across distinct episodes without any software queue!
//      4. `ca1_vis` (F_13 = 233 n): Proximal CA1 visual reconstruction (`ca3_to_ca1v`)
//      5. `ca1_aud` (F_13 = 233 n): Distal CA1 auditory reconstruction (`ca3_to_ca1a`)
//
//    100% pure integer, uniform B4 AVX2 neurons (`AVX2 == Scalar` bit-exact!), zero hallucinations!
// ============================================================================
class HippocampusV1 {
public:
    static constexpr int kECN   = 233; // F_13 PRIME
    static constexpr int kDGN   = 610; // F_15
    static constexpr int kCA3N  = 377; // F_14
    static constexpr int kCA1N  = 233; // F_13 PRIME
    static constexpr int kPerfK = 13;  // F_7 fixed Perforant Path EC -> DG expansion fan-in

    NeuronParams p_ec;
    NeuronParams p_dg;
    NeuronParams p_ca3;
    NeuronParams p_ca1;

    // 100% uniform B4 AVX2 populations (1,686 neurons total)
    RetinotopicLayer ec;      // 233 n: Entorhinal Cortex
    RetinotopicLayer dg;      // 610 n: Dentate Gyrus (Pattern Separator)
    RetinotopicLayer ca3;     // 377 n: CA3 Recurrent Attractor & SWR Initiator
    RetinotopicLayer ca1_vis; // 233 n: Proximal CA1 (Visual episode reconstruction)
    RetinotopicLayer ca1_aud; // 233 n: Distal CA1 (Auditory episode reconstruction)

    // Directional sparse O(N) Cassini plastic tracts (forward-only updates -> ultra-fast!)
    CassiniBridge<kECN,  kCA3N, 34> ec_to_ca3;   // Perforant cue path (EC -> CA3, F_9 fan-in)
    CassiniBridge<kCA3N, kCA3N, 21> ca3_rec;     // Recurrent collaterals (CA3 -> CA3)
    CassiniBridge<kCA3N, kCA1N, 34> ca3_to_ca1v; // Schaffer collaterals -> Visual CA1 (F_9 fan-in)
    CassiniBridge<kCA3N, kCA1N, 34> ca3_to_ca1a; // Schaffer collaterals -> Auditory CA1 (F_9 fan-in)

    // Runtime & telemetry state
    bool     enabled            = true; // Set false for Patient H.M. / Systems Consolidation lesion tests!
    bool     swr_active         = false;
    int      last_dg_spikes     = 0;
    int      last_ca3_spikes    = 0;
    int      last_ca1v_spikes   = 0;
    int      last_ca1a_spikes   = 0;
    int32_t  ca3_primed_count   = 0;
    uint64_t total_encode_ticks = 0;
    uint64_t total_swr_ticks    = 0;
    uint64_t total_swr_events   = 0;
    uint64_t total_ca3_ltp      = 0;

    IntrinsicEngramStats ca3_engram_stats{};

    HippocampusV1()
        : ec(kECN, 1, 100),
          dg(kDGN, 1, 125),
          ca3(kCA3N, 1, 110),
          ca1_vis(kCA1N, 1, 100),
          ca1_aud(kCA1N, 1, 100) {
        p_ec.base_theta     = 100;
        p_ec.w_prox         = 0;
        p_ec.w_dist         = 40;
        p_ec.delta_ca       = 44;
        p_ec.leak_v_shift   = 3;
        p_ec.leak_ca_shift  = 5;
        p_ec.weber_shift    = 4;
        p_ec.ca_theta_shift = 4;

        // Dentate Gyrus: high threshold + sharp basket competition -> ultra-sparse orthogonal code (~5-8%)!
        p_dg.base_theta     = 125;
        p_dg.w_prox         = 0;
        p_dg.w_dist         = 40;
        p_dg.delta_ca       = 48;
        p_dg.leak_v_shift   = 2;
        p_dg.leak_ca_shift  = 5;
        p_dg.weber_shift    = 4;
        p_dg.ca_theta_shift = 3;

        // CA3: fast recurrent attractor + slower Ca2+ adaptation (~64 ms) to rotate SWR episodes cleanly during sleep!
        p_ca3.base_theta     = 110;
        p_ca3.w_prox         = 0;
        p_ca3.w_dist         = 45;
        p_ca3.delta_ca       = 52;
        p_ca3.leak_v_shift   = 3;
        p_ca3.leak_ca_shift  = 6;
        p_ca3.weber_shift    = 4;
        p_ca3.ca_theta_shift = 3;

        // CA1: crisp comparator & reconstruction readout
        p_ca1.base_theta     = 100;
        p_ca1.w_prox         = 0;
        p_ca1.w_dist         = 40;
        p_ca1.delta_ca       = 44;
        p_ca1.leak_v_shift   = 3;
        p_ca1.leak_ca_shift  = 5;
        p_ca1.weber_shift    = 4;
        p_ca1.ca_theta_shift = 4;

        build_static_tracts_();
        reset();
    }

    size_t total_neurons() const noexcept {
        return ec.count + dg.count + ca3.count + ca1_vis.count + ca1_aud.count;
    }

    // Count only active directional forward synapses (`ab_src`) used by HippocampusV1
    size_t total_synapses() const noexcept {
        return ec_to_ca3.ab_src.size() + ca3_rec.ab_src.size() +
               ca3_to_ca1v.ab_src.size() + ca3_to_ca1a.ab_src.size();
    }

    void reset() noexcept {
        ec.reset(p_ec.base_theta);
        dg.reset(p_dg.base_theta);
        ca3.reset(p_ca3.base_theta);
        ca1_vis.reset(p_ca1.base_theta);
        ca1_aud.reset(p_ca1.base_theta);
        ec_to_ca3.init();
        ca3_rec.init();
        ca3_to_ca1v.init();
        ca3_to_ca1a.init();
        // Zero self-loops on `ca3_rec` so recurrent completion recruits OTHER co-active cells cleanly!
        for (int j = 0; j < kCA3N; ++j) {
            const size_t off = static_cast<size_t>(j) * 21;
            for (int k = 0; k < 21; ++k) {
                if (ca3_rec.ab_src[off + k] == j) ca3_rec.ab_w[off + k] = 0;
            }
        }
        swr_active         = false;
        was_swr_           = false;
        active_tail_ms_    = 0;
        last_dg_spikes     = 0;
        last_ca3_spikes    = 0;
        last_ca1v_spikes   = 0;
        last_ca1a_spikes   = 0;
        ca3_primed_count   = 0;
        total_encode_ticks = 0;
        total_swr_ticks    = 0;
        total_swr_events   = 0;
        total_ca3_ltp      = 0;
        ca3_engram_stats   = IntrinsicEngramStats{};
    }

    // Step 1 ms of the Hippocampus:
    //   - `vis_sp_233`    : Visual Ventral / Apex spikes (233)
    //   - `aud_sp_233`    : Auditory Tract spikes (233)
    //   - `what_sp_233`   : Ventral Associative WHAT spikes (233)
    //   - `encode_gate`   : Gated wake episodic encoding (e.g. SC x BG D1-Go!)
    //   - `is_sleeping`   : VLPO circadian sleep active (TRN closed!)
    //   - `spindle_crest` : ~12 Hz thalamic sleep-spindle ripple trigger
    //   - `spindle_tick`  : Monotonic sleep-tick counter for slow CA3 theta renormalization
    void step(const int8_t*   vis_sp_233,
              const int8_t*   aud_sp_233,
              const int8_t*   what_sp_233,
              bool            encode_gate,
              bool            is_sleeping,
              bool            spindle_crest,
              uint32_t        spindle_tick,
              bool            use_avx2 = true,
              const uint16_t* vis_ca_233 = nullptr,
              const uint16_t* aud_ca_233 = nullptr) noexcept {
        if (!enabled) {
            swr_active = false;
            last_dg_spikes = last_ca3_spikes = last_ca1v_spikes = last_ca1a_spikes = 0;
            std::memset(ca1_vis.spike.data(), 0, kCA1N);
            std::memset(ca1_aud.spike.data(), 0, kCA1N);
            return;
        }

        // 1. Entorhinal Cortex (`ec 233 n`): converges Visual + Auditory + WHAT during WAKE
        //    (During VLPO sleep, external TRN is closed so EC stays quiet while CA3 initiates SWR!)
        bool any_ec_in = false;
        if (!is_sleeping) {
            int16_t* evp = ec.v_pos.data();
            for (int i = 0; i < kECN; ++i) {
                int32_t d = 0;
                const bool v_on = (vis_sp_233 && vis_sp_233[i] != 0) || (vis_ca_233 && vis_ca_233[i] >= 32);
                const bool a_on = (aud_sp_233 && aud_sp_233[i] >  0) || (aud_ca_233 && aud_ca_233[i] >= 32);
                if (v_on) d += 120;
                if (a_on) d += 120;
                if (what_sp_233 && what_sp_233[i] > 0) d += 75;
                if (d > 0) {
                    evp[i] = RetinotopicLayer::sat_add_i16(evp[i], static_cast<int16_t>(std::min<int32_t>(185, d)));
                    any_ec_in = true;
                }
            }
        }
        // Event-driven fast path when awake, silent, and all hippocampal traces have drained (zero CPU waste!)
        if (!is_sleeping && !any_ec_in && active_tail_ms_ == 0) {
            swr_active = false;
            last_dg_spikes = last_ca3_spikes = last_ca1v_spikes = last_ca1a_spikes = 0;
            return;
        }
        if (any_ec_in || is_sleeping) active_tail_ms_ = 96;
        else if (active_tail_ms_ > 0) --active_tail_ms_;

        if (use_avx2) ec.step_avx2(p_ec, nullptr, nullptr, nullptr);
        else          ec.step_scalar(p_ec, nullptr, nullptr, nullptr);

        // 2. Dentate Gyrus (`dg 610 n`): 2.6x Cassini Expansion + Marr/Treves-Rolls ~3% Basket k-WTA Pattern Separation!
        int dg_sp = 0;
        if (!is_sleeping) {
            int16_t dg_hits[kDGN]{};
            int16_t peak_hits = 0;
            const int8_t* esp = ec.spike.data();
            for (int i = 0; i < kECN; ++i) {
                if (esp[i] <= 0) continue;
                const int32_t b0 = perf_csr_off_[i];
                const int32_t b1 = perf_csr_off_[i + 1];
                for (int32_t p = b0; p < b1; ++p) {
                    int16_t h = ++dg_hits[perf_csr_dst_[p]];
                    if (h > peak_hits) peak_hits = h;
                }
            }
            if (peak_hits >= 1) {
                // Exact ~3% mammalian Dentate Gyrus sparsity (`top 18` of 610 granule cells via integer histogram!)
                // Guarantees near-orthogonal codes (`< 1` shared CA3 neuron across distinct episodes)!
                int32_t hist[16]{};
                for (int g = 0; g < kDGN; ++g) {
                    int h = std::min<int>(15, dg_hits[g]);
                    if (h > 0) ++hist[h];
                }
                int16_t thr = peak_hits;
                int32_t acc = 0;
                for (int h = std::min<int>(15, peak_hits); h >= 1; --h) {
                    acc += hist[h];
                    thr = static_cast<int16_t>(h);
                    if (acc >= 18) break;
                }
                int32_t budget = 18;
                int16_t* dvp = dg.v_pos.data();
                int16_t* dvn = dg.v_neg.data();
                for (int g = 0; g < kDGN; ++g) {
                    if (dg_hits[g] > thr || (dg_hits[g] == thr && budget > 0)) {
                        if (dg_hits[g] == thr) --budget;
                        int16_t drv = static_cast<int16_t>(std::min<int32_t>(200, 145 + (dg_hits[g] - thr) * 35));
                        dvp[g] = RetinotopicLayer::sat_add_i16(dvp[g], drv);
                    } else if (dvp[g] > 0) {
                        dvn[g] = dvp[g]; // Basket GABA_A shunting on non-winning granule cells!
                    }
                }
            }
        }
        if (use_avx2) dg.step_avx2(p_dg, nullptr, nullptr, nullptr);
        else          dg.step_scalar(p_dg, nullptr, nullptr, nullptr);
        for (int g = 0; g < kDGN; ++g) if (dg.spike[g] > 0) ++dg_sp;
        last_dg_spikes = dg_sp;

        // 3. CA3 (`377 n`): Hasselmo (2006) Cholinergic Encoding vs Retrieval Switch!
        //    - WAKE ENCODE (`encode_gate == true`): High ACh -> DG Mossy-Fiber Detonators stamp pure orthogonal
        //      ~4.5% sparse code onto CA3 (recurrent transmission suppressed so old memories don't contaminate new ones!)
        //    - WAKE RECALL (`!encode_gate`): Low ACh -> Perforant cue (`ec_to_ca3`) + Recurrent collaterals (`ca3_rec`)
        //      complete the exact episodic attractor!
        //    - VLPO SLEEP (`is_sleeping`): Spindle ripple wave selectively ignites primed CA3 theta[i] engrams -> SWR!
        int16_t ca3_from_ec[kCA3N]{};
        int16_t ca3_from_rec[kCA3N]{};
        if (!is_sleeping && !encode_gate && any_ec_in) {
            ec_to_ca3.project_a_to_b(ec.spike.data(), ca3_from_ec, true, true);
        }
        if (is_sleeping || !encode_gate) {
            ca3_rec.project_a_to_b(ca3.spike.data(), ca3_from_rec, true, true);
        }

        int16_t* c3vp = ca3.v_pos.data();
        if (!is_sleeping) {
            if (encode_gate) {
                // Pure orthogonal Mossy-Fiber detonation (1 primary detonator per winning DG granule cell -> ~4.5% CA3!)
                if (dg_sp > 0) {
                    const int8_t* dsp = dg.spike.data();
                    for (int g = 0; g < kDGN; ++g) {
                        if (dsp[g] <= 0) continue;
                        int c0 = mossy_dst0_[g];
                        c3vp[c0] = RetinotopicLayer::sat_add_i16(c3vp[c0], 150);
                    }
                }
            } else {
                for (int c = 0; c < kCA3N; ++c) {
                    int32_t d = static_cast<int32_t>(ca3_from_ec[c]) + ((static_cast<int32_t>(ca3_from_rec[c]) * 3) >> 2);
                    if (d > 0) c3vp[c] = RetinotopicLayer::sat_add_i16(c3vp[c], static_cast<int16_t>(std::min<int32_t>(200, d)));
                }
            }
        } else {
            // VLPO SLEEP: Mild unpatterned cholinergic-release / spindle ripple wave across CA3!
            //   - Equilibrium for +16/tick w/ leak_v_shift=3 is V_eq ~= 112 (Weber +7 -> th_eff_naive = 117 > 112: 0 naive spikes!)
            //   - Primed engram neurons (`theta[i] <= 98`, th_eff <= 105) ignite spontaneously -> `ca3_rec` completes the full SWR!
            //   - After firing, local Ca2+ (`ca >> 3`) temporarily adapts that episode so the NEXT spindle replays another episode!
            const int16_t ripple_wave = spindle_crest ? int16_t(16) : int16_t(0);
            for (int c = 0; c < kCA3N; ++c) {
                int32_t d = ripple_wave + (static_cast<int32_t>(ca3_from_rec[c]) >> 1);
                if (d > 0) c3vp[c] = RetinotopicLayer::sat_add_i16(c3vp[c], static_cast<int16_t>(std::min<int32_t>(185, d)));
            }
        }

        if (use_avx2) ca3.step_avx2(p_ca3, nullptr, nullptr, nullptr);
        else          ca3.step_scalar(p_ca3, nullptr, nullptr, nullptr);

        int ca3_sp = 0;
        for (int c = 0; c < kCA3N; ++c) if (ca3.spike[c] > 0) ++ca3_sp;
        last_ca3_spikes = ca3_sp;

        // Track Sharp-Wave Ripple events cleanly during sleep
        swr_active = is_sleeping && (ca3_sp >= 4);
        if (swr_active) {
            ++total_swr_ticks;
            if (!was_swr_) ++total_swr_events;
        }
        was_swr_ = swr_active;

        // 4. CA1 Proximal (Visual 233) & Distal (Auditory 233) via Schaffer Collaterals (`CA3 -> CA1`)!
        //    During WAKE retrieval: homeostatic contrast keeps multi-episode selection razor-sharp (`T31`).
        //    During VLPO SLEEP SWR: wide-floor (20%) CSR `learned_only` projection reconstructs BOTH the full
        //    visual shape (`ca1_vis`) AND full auditory formants (`ca1_aud`) for Neocortical consolidation!
        int16_t sch_vis[kCA1N]{};
        int16_t sch_aud[kCA1N]{};
        if (ca3_sp > 0) {
            if (!is_sleeping) {
                ca3_to_ca1v.project_a_to_b(ca3.spike.data(), sch_vis, true, true);
                ca3_to_ca1a.project_a_to_b(ca3.spike.data(), sch_aud, true, true);
            } else {
                auto swr_proj = [](const auto& br, const int8_t* sp_a, int16_t out_b[kCA1N]) noexcept {
                    int32_t raw[kCA1N]{};
                    for (int c = 0; c < kCA3N; ++c) {
                        if (sp_a[c] <= 0) continue;
                        const int32_t b0 = br.ab_csr_off[c];
                        const int32_t b1 = br.ab_csr_off[c + 1];
                        for (int32_t p = b0; p < b1; ++p) {
                            const uint8_t w = br.ab_w[br.ab_csr_wi[p]];
                            if (w > 40) raw[br.ab_csr_dst[p]] += w;
                        }
                    }
                    int32_t peak = 0;
                    for (int i = 0; i < kCA1N; ++i) if (raw[i] > peak) peak = raw[i];
                    if (peak < 45) return;
                    const int32_t thr  = peak / 5; // 20% contrast floor: preserves full shape & dual formants!
                    const int32_t span = std::max<int32_t>(1, peak - thr);
                    for (int i = 0; i < kCA1N; ++i) {
                        int32_t v = raw[i] - thr;
                        out_b[i] = (v > 0) ? static_cast<int16_t>(std::min<int32_t>(190, 95 + (v * 95) / span)) : int16_t(0);
                    }
                };
                swr_proj(ca3_to_ca1v, ca3.spike.data(), sch_vis);
                swr_proj(ca3_to_ca1a, ca3.spike.data(), sch_aud);
            }
        }

        int16_t* v1vp = ca1_vis.v_pos.data();
        int16_t* a1vp = ca1_aud.v_pos.data();
        for (int i = 0; i < kCA1N; ++i) {
            int32_t dv = sch_vis[i];
            int32_t da = sch_aud[i];
            // Temporoammonic direct teaching input during gated WAKE encoding (bridges 40 Hz visual Gamma via Ca2+!)
            if (!is_sleeping && encode_gate) {
                const bool v_on = (vis_sp_233 && vis_sp_233[i] != 0) || (vis_ca_233 && vis_ca_233[i] >= 32);
                const bool a_on = (aud_sp_233 && aud_sp_233[i] >  0) || (aud_ca_233 && aud_ca_233[i] >= 32);
                if (v_on) dv = std::max<int32_t>(dv, 145);
                if (a_on) da = std::max<int32_t>(da, 145);
            }
            if (dv > 0) v1vp[i] = RetinotopicLayer::sat_add_i16(v1vp[i], static_cast<int16_t>(std::min<int32_t>(195, dv)));
            if (da > 0) a1vp[i] = RetinotopicLayer::sat_add_i16(a1vp[i], static_cast<int16_t>(std::min<int32_t>(195, da)));
        }

        if (use_avx2) {
            ca1_vis.step_avx2(p_ca1, nullptr, nullptr, nullptr);
            ca1_aud.step_avx2(p_ca1, nullptr, nullptr, nullptr);
        } else {
            ca1_vis.step_scalar(p_ca1, nullptr, nullptr, nullptr);
            ca1_aud.step_scalar(p_ca1, nullptr, nullptr, nullptr);
        }

        int c1v_sp = 0, c1a_sp = 0;
        for (int i = 0; i < kCA1N; ++i) {
            if (ca1_vis.spike[i] > 0) ++c1v_sp;
            if (ca1_aud.spike[i] > 0) ++c1a_sp;
        }
        last_ca1v_spikes = c1v_sp;
        last_ca1a_spikes = c1a_sp;

        // 5. Fast One-Shot Hippocampal Plasticity (WAKE encode) & Slow CA3 theta Renormalization (SLEEP)!
        //    Uses strict spike-gated presynaptic/postsynaptic coincidence on `CA3` (`sp > 0`, ZERO ghost Ca2+
        //    bleed from previous episodes!) + visits ONLY the ~4.5% firing CA3 neurons!
        if (!is_sleeping && encode_gate && ca3_sp > 0) {
            ++total_encode_ticks;
            auto fast_hebb = [&](auto& bridge, const int8_t* sp_a, const uint16_t* ca_a,
                                 const int8_t* sp_b, bool strict_pre_sp) noexcept {
                constexpr int kNB  = std::remove_reference_t<decltype(bridge)>::kNB;
                constexpr int kFan = std::remove_reference_t<decltype(bridge)>::kFan;
                for (int j = 0; j < kNB; ++j) {
                    if (sp_b[j] <= 0) continue;
                    const size_t off = static_cast<size_t>(j) * kFan;
                    for (int k = 0; k < kFan; ++k) {
                        int src = bridge.ab_src[off + k];
                        uint8_t& w = bridge.ab_w[off + k];
                        bool pre_on = strict_pre_sp ? (sp_a[src] > 0) : (sp_a[src] > 0 || (ca_a && ca_a[src] >= 48));
                        if (pre_on) {
                            if (w < 245) { w = static_cast<uint8_t>(std::min<int>(255, w + 24)); ++bridge.ltp_events; ++total_ca3_ltp; }
                        } else if (w > 2) {
                            w = static_cast<uint8_t>(std::max<int>(2, w - 5));
                        }
                    }
                }
            };
            fast_hebb(ec_to_ca3,   ec.spike.data(),  ec.ca.data(),  ca3.spike.data(),     false);
            fast_hebb(ca3_rec,     ca3.spike.data(), nullptr,       ca3.spike.data(),     true);
            for (int c = 0; c < kCA3N; ++c) {
                if (self_rec_wi_[c] >= 0) ca3_rec.ab_w[static_cast<size_t>(self_rec_wi_[c])] = 0;
            }
            fast_hebb(ca3_to_ca1v, ca3.spike.data(), nullptr,       ca1_vis.spike.data(), true);
            fast_hebb(ca3_to_ca1a, ca3.spike.data(), nullptr,       ca1_aud.spike.data(), true);

            // Fast one-shot Level-3 intrinsic engram allocation on active CA3 neurons (`theta[i]` drops rapidly -> SWR seed!)
            IntrinsicEngramPlasticity::step_layer_wake(ca3, p_ca3.base_theta, true, ca3_engram_stats);
            IntrinsicEngramPlasticity::step_layer_wake(ca3, p_ca3.base_theta, true, ca3_engram_stats);
        } else if (is_sleeping && spindle_tick > 0 && (spindle_tick & 255u) == 0u) {
            // Very slow overnight CA3 theta renormalization so consolidated memories eventually yield room for tomorrow!
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(ca3, p_ca3.base_theta, ca3_engram_stats);
        }

        // Fast count of primed CA3 SWR engram neurons + waking homeostatic capacity cap (`<= 33%` of CA3)
        // Prevents multi-hour awake saturation (e.g., 350/377) by gently relaxing inactive oldest engrams!
        int32_t primed = 0;
        int16_t* c3th = ca3.theta.data();
        for (int c = 0; c < kCA3N; ++c) {
            if (p_ca3.base_theta - c3th[c] >= 8) ++primed;
        }
        if (!is_sleeping && primed > (kCA3N / 3)) {
            const int8_t*   c3sp = ca3.spike.data();
            const uint16_t* c3ca = ca3.ca.data();
            for (int c = 0; c < kCA3N; ++c) {
                if (c3sp[c] == 0 && c3ca[c] < 24 && c3th[c] < p_ca3.base_theta) {
                    ++c3th[c];
                }
            }
            primed = 0;
            for (int c = 0; c < kCA3N; ++c) {
                if (p_ca3.base_theta - c3th[c] >= 8) ++primed;
            }
        }
        ca3_primed_count = primed;
    }

private:
    // Fixed deterministic Cassini Perforant Path (`EC 233 -> DG 610`, CSR scatter) & Mossy Fibers (`DG -> CA3`)
    std::vector<int32_t> perf_csr_off_;
    std::vector<int16_t> perf_csr_dst_;
    std::array<int16_t, kDGN>  mossy_dst0_{};
    std::array<int16_t, kDGN>  mossy_dst1_{};
    std::array<int32_t, kCA3N> self_rec_wi_{};
    bool was_swr_ = false;
    int  active_tail_ms_ = 0;

    void build_static_tracts_() {
        // 1. Build fixed Perforant Path EC(233) -> DG(610) with Cassini stride (zero rand!)
        std::vector<int16_t> dg_src(static_cast<size_t>(kDGN) * kPerfK);
        const int stride = FibConsts::cassini_stride(kECN);    // 144
        const int conj   = FibConsts::cassini_conjugate(kECN); // 89
        for (int g = 0; g < kDGN; ++g) {
            int base = (g * stride) % kECN;
            for (int k = 0; k < kPerfK; ++k) {
                int s = (base + k * conj + ((k * (k + 1)) >> 1)) % kECN;
                dg_src[static_cast<size_t>(g) * kPerfK + k] = static_cast<int16_t>(s);
            }
        }
        perf_csr_off_.assign(kECN + 1, 0);
        for (size_t e = 0; e < dg_src.size(); ++e) ++perf_csr_off_[dg_src[e] + 1];
        for (int i = 0; i < kECN; ++i) perf_csr_off_[i + 1] += perf_csr_off_[i];
        perf_csr_dst_.resize(dg_src.size());
        std::vector<int32_t> cur(perf_csr_off_.begin(), perf_csr_off_.end());
        for (int g = 0; g < kDGN; ++g) {
            const size_t off = static_cast<size_t>(g) * kPerfK;
            for (int k = 0; k < kPerfK; ++k) {
                int s = dg_src[off + k];
                perf_csr_dst_[cur[s]++] = static_cast<int16_t>(g);
            }
        }

        // 2. Build deterministic sparse Mossy-Fiber Detonator map (`DG 610 -> 2x CA3 377`)
        const int m_stride = FibConsts::cassini_stride(kCA3N);    // 233
        const int m_conj   = FibConsts::cassini_conjugate(kCA3N); // 144
        for (int g = 0; g < kDGN; ++g) {
            int c0 = (g * m_stride) % kCA3N;
            int c1 = (c0 + m_conj) % kCA3N;
            mossy_dst0_[g] = static_cast<int16_t>(c0);
            mossy_dst1_[g] = static_cast<int16_t>(c1);
        }

        // 3. Cache any self-loop synapse index in `ca3_rec` for O(N) zeroing
        self_rec_wi_.fill(-1);
        for (int c = 0; c < kCA3N; ++c) {
            const size_t off = static_cast<size_t>(c) * 21;
            for (int k = 0; k < 21; ++k) {
                if (ca3_rec.ab_src[off + k] == c) {
                    self_rec_wi_[c] = static_cast<int32_t>(off + k);
                    break;
                }
            }
        }
    }
};

} // namespace b4v1
