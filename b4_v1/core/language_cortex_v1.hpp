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
//  LanguageCortexV1 (`1,076` uniform B4 AVX2 neurons + `71,967` plastic Cassini synapses!):
//    Biological Dual-Stream Speech Network (Hickok & Poeppel) natively coupled to
//    B4 v1.0's `F_13 = 233` Helical Cochlea & Inverse Cochlear Vocalizer:
//      1. Wernicke pSTG (`wernicke`, `F_15 = 610` uniform AVX2 neurons):
//           - Integrates helical cochlear spikes (`233`) over a ~48 ms syllabic window
//           - `aud_to_wern` (`CassiniBridge<233, 610, 21>`): bidirectional phonological attractors
//           - `wern_seq`    (`CassiniBridge<610, 610, 21>` + `55 ms` delay ring): phonological transitions
//      2. Broca BA44 (`ba44`, `F_14 = 377` uniform AVX2 neurons):
//           - Sequential articulatory motor planner (`68 ms` C -> V motor delay ring!)
//           - `cue_to_ba44` (`CassiniBridge<233, 377, 21>`): cue -> BA44 -> planned motor tract (`233`)
//           - `ba44_seq`    (`CassiniBridge<377, 377, 21>`): chains C -> V syllables autonomously!
//      3. Broca BA45 (`ba45_name` `55 n` + `ba45_imit` `34 n` = `F_11 = 89` PRIME):
//           - Competitive executive selector: Ventral Naming (visual WHAT/IT) vs Dorsal Imitation (Spt)
//           - Silent Inner Speech: when `BG GPi/SNr` holds the vocal brake locked (`gpi_locked`),
//             `BA44 -> Wernicke` rehearses the phonological attractor silently (`0` vocal output)!
// ============================================================================
class LanguageCortexV1 {
public:
    static constexpr int kHelixN     = 233; // F_13 PRIME
    static constexpr int kWernN      = 610; // F_15
    static constexpr int kBa44N      = 377; // F_14
    static constexpr int kBa45NameN  = 55;  // F_10
    static constexpr int kBa45ImitN  = 34;  // F_9  (55 + 34 = 89 = F_11 PRIME!)
    static constexpr int kWernDelay  = 55;  // 55 ms phonological sequence chaining delay
    static constexpr int kMotorDelay = 68;  // 68 ms C -> V syllabic motor transition delay

    enum class SpeechMode : uint8_t { Idle = 0, VentralNaming = 1, DorsalImitation = 2, InnerSpeech = 3 };

    NeuronParams p_wern;
    NeuronParams p_ba44;
    NeuronParams p_ba45;

    // 100% uniform B4 AVX2 neural populations (1,076 neurons total)
    RetinotopicLayer wernicke;  // 610 n (pSTG phonological sheet)
    RetinotopicLayer ba44;      // 377 n (Broca sequential motor planner)
    RetinotopicLayer ba45_name; //  55 n (Ventral Naming executive selector)
    RetinotopicLayer ba45_imit; //  34 n (Dorsal Imitation executive selector)

    // Sparse O(N) Cassini plastic bridges (71,967 synapses total)
    CassiniBridge<kHelixN, kWernN, 21> aud_to_wern;
    CassiniBridge<kWernN,  kWernN, 21> wern_seq;
    CassiniBridge<kHelixN, kBa44N, 21> cue_to_ba44;
    CassiniBridge<kBa44N,  kBa44N, 21> ba44_seq;

    // Axonal sequence delay rings (spike history)
    std::vector<std::array<int8_t, kWernN>> wern_ring;
    std::vector<std::array<int8_t, kBa44N>> ba44_ring;
    int wern_wr_ = 0;
    int ba44_wr_ = 0;

    // Outputs
    int16_t ba44_motor_plan[kHelixN]{}; // Planned helical motor drive (233 bands)
    int16_t wern_recalled[kHelixN]{};   // Wernicke phonological reconstruction (233 bands)

    SpeechMode last_mode              = SpeechMode::Idle;
    bool       force_inner_speech     = false; // Live toggle: rehearse silently inside BA44<->Wernicke!
    int        last_wern_spikes       = 0;
    int        last_ba44_spikes       = 0;
    int        last_ba45_name_spikes  = 0;
    int        last_ba45_imit_spikes  = 0;
    int        last_inner_rehearsal   = 0;

    uint64_t   total_wern_spikes      = 0;
    uint64_t   total_ba44_spikes      = 0;
    uint64_t   total_naming_ticks     = 0;
    uint64_t   total_imitation_ticks  = 0;
    uint64_t   total_inner_ticks      = 0;

    LanguageCortexV1()
        : wernicke(kWernN, 1, 108),
          ba44(kBa44N, 1, 108),
          ba45_name(kBa45NameN, 1, 88),
          ba45_imit(kBa45ImitN, 1, 88),
          wern_ring(kWernDelay),
          ba44_ring(kMotorDelay) {
        auto set_p = [](NeuronParams& p, int16_t th, int16_t wp, int16_t wd, uint8_t dca, uint8_t lv, uint8_t lca, uint8_t ct) {
            p.base_theta     = th;
            p.w_prox         = wp;
            p.w_dist         = wd;
            p.delta_ca       = dca;
            p.leak_v_shift   = lv;
            p.leak_ca_shift  = lca;
            p.weber_shift    = 4;
            p.ca_theta_shift = ct;
        };
        set_p(p_wern, 108, 85, 65, 48, 4, 5, 3); // ~16-48 ms syllabic integration + clean Ca2+ turnover
        set_p(p_ba44, 108, 85, 65, 52, 4, 6, 3); // Adapts cleanly to advance C -> V chain!
        set_p(p_ba45,  88, 95,  0, 32, 3, 5, 3); // Sharp mutual competition between Naming & Imitation

        wern_pb_.resize(kWernN, 0);
        ba44_pb_.resize(kBa44N, 0);
        ba45_n_pb_.resize(kBa45NameN, 0);
        ba45_i_pb_.resize(kBa45ImitN, 0);
        prev_wern_.assign(kWernN, 0);
        prev_ba44_.assign(kBa44N, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return wernicke.count + ba44.count + ba45_name.count + ba45_imit.count;
    }

    size_t total_synapses() const noexcept {
        return aud_to_wern.total_synapses() + wern_seq.total_synapses() +
               cue_to_ba44.total_synapses() + ba44_seq.total_synapses();
    }

    void reset() noexcept {
        wernicke.reset(p_wern.base_theta);
        ba44.reset(p_ba44.base_theta);
        ba45_name.reset(p_ba45.base_theta);
        ba45_imit.reset(p_ba45.base_theta);
        for (auto& r : wern_ring) r.fill(0);
        for (auto& r : ba44_ring) r.fill(0);
        wern_wr_ = 0;
        ba44_wr_ = 0;
        lang_tick_ = 0;
        std::fill(prev_wern_.begin(), prev_wern_.end(), 0);
        std::fill(prev_ba44_.begin(), prev_ba44_.end(), 0);
        std::memset(ba44_motor_plan, 0, sizeof(ba44_motor_plan));
        std::memset(wern_recalled, 0, sizeof(wern_recalled));
        last_mode             = SpeechMode::Idle;
        last_wern_spikes      = 0;
        last_ba44_spikes      = 0;
        last_ba45_name_spikes = 0;
        last_ba45_imit_spikes = 0;
        last_inner_rehearsal  = 0;
        total_wern_spikes     = 0;
        total_ba44_spikes     = 0;
        total_naming_ticks    = 0;
        total_imitation_ticks = 0;
        total_inner_ticks     = 0;
    }

    const char* mode_name() const noexcept {
        switch (last_mode) {
            case SpeechMode::VentralNaming:   return "NAME";
            case SpeechMode::DorsalImitation: return "IMIT";
            case SpeechMode::InnerSpeech:     return "INNER";
            default:                          return "idle";
        }
    }

    // Step 1 ms of complete Wernicke + Broca BA44 + Broca BA45 + Silent Inner Speech loop!
    //   - `aud_l0_sp[233]` / `aud_l0_ca[233]` : Cochlear auditory tract spikes & Ca2+
    //   - `naming_cue[233]`                   : Ventral visual-to-vocal recalled formant drive (`rec_tract`)
    //   - `imitation_cue_sp[233]`             : Dorsal working-memory / Spt imitation cue
    //   - `gpi_locked`                        : Basal Ganglia GPi/SNr vocal brake state
    //   - `learn_lang`                        : Plasticity gate (active on clean heard speech or SC bind)
    void step(const int8_t*   aud_l0_sp,
              const uint16_t* aud_l0_ca,
              const int16_t*  naming_cue,
              const int8_t*   imitation_cue_sp,
              bool            gpi_locked,
              bool            learn_lang,
              bool            use_avx2 = true) noexcept {
        std::memcpy(prev_wern_.data(), wernicke.spike.data(), kWernN);
        std::memcpy(prev_ba44_.data(), ba44.spike.data(), kBa44N);

        // 1. Evaluate Naming vs Imitation cue strengths -> Broca BA45 Executive Selector (89 n)!
        int name_cnt = 0;
        int imit_cnt = 0;
        int8_t cue_sp[kHelixN]{};
        uint16_t cue_ca[kHelixN]{};
        for (int i = 0; i < kHelixN; ++i) {
            if (naming_cue && naming_cue[i] > 40) ++name_cnt;
            if (imitation_cue_sp && imitation_cue_sp[i] > 0) ++imit_cnt;
        }
        const bool naming_strong = (name_cnt >= 2);
        const bool imit_strong   = (imit_cnt >= 2);

        int16_t* nvp = ba45_name.v_pos.data();
        int16_t* ivp = ba45_imit.v_pos.data();
        int8_t*  npb = ba45_n_pb_.data();
        int8_t*  ipb = ba45_i_pb_.data();
        const int16_t ndrv = naming_strong ? static_cast<int16_t>(std::min<int>(135, 70 + name_cnt * 4)) : int16_t(0);
        const int16_t idrv = imit_strong   ? static_cast<int16_t>(std::min<int>(120, 62 + imit_cnt * 4)) : int16_t(0);

        // Ventral Naming holds priority over passive echolalia when both are present!
        const int8_t inh_imit = (last_ba45_name_spikes >= 8 || naming_strong) ? int8_t(1) : int8_t(0);
        const int8_t inh_name = (!naming_strong && last_ba45_imit_spikes >= 8) ? int8_t(1) : int8_t(0);
        for (int i = 0; i < kBa45NameN; ++i) {
            if (ndrv > 0) nvp[i] = RetinotopicLayer::sat_add_i16(nvp[i], ndrv);
            npb[i] = inh_name;
        }
        for (int i = 0; i < kBa45ImitN; ++i) {
            if (idrv > 0) ivp[i] = RetinotopicLayer::sat_add_i16(ivp[i], idrv);
            ipb[i] = inh_imit;
        }
        if (use_avx2) {
            ba45_name.step_avx2(p_ba45, nullptr, npb, nullptr);
            ba45_imit.step_avx2(p_ba45, nullptr, ipb, nullptr);
        } else {
            ba45_name.step_scalar(p_ba45, nullptr, npb, nullptr);
            ba45_imit.step_scalar(p_ba45, nullptr, ipb, nullptr);
        }

        int n_sp = 0, i_sp = 0;
        for (int i = 0; i < kBa45NameN; ++i) if (ba45_name.spike[i] > 0) ++n_sp;
        for (int i = 0; i < kBa45ImitN; ++i) if (ba45_imit.spike[i] > 0) ++i_sp;
        last_ba45_name_spikes = n_sp;
        last_ba45_imit_spikes = i_sp;

        // Build selected cue vector for Broca BA44
        const bool use_naming = (n_sp > 0 || naming_strong);
        for (int i = 0; i < kHelixN; ++i) {
            bool on = use_naming
                          ? (naming_cue && naming_cue[i] > 40)
                          : ((imitation_cue_sp && imitation_cue_sp[i] > 0) || (aud_l0_sp && aud_l0_sp[i] > 0));
            cue_sp[i] = on ? int8_t(1) : int8_t(0);
            cue_ca[i] = on ? uint16_t(85) : uint16_t(0);
        }

        // 2. Broca BA44 (`377 n`) + 68 ms C -> V Motor Sequence Delay Ring!
        const int ba44_rd = (ba44_wr_ + 1) % kMotorDelay;
        int16_t from_cue[kBa44N]{};
        int16_t from_bseq[kBa44N]{};
        cue_to_ba44.project_a_to_b(cue_sp, from_cue, true, false);
        ba44_seq.project_a_to_b(ba44_ring[ba44_rd].data(), from_bseq, true, true);

        int16_t* bvp = ba44.v_pos.data();
        int8_t*  bpb = ba44_pb_.data();
        // Prewired Arcuate/Ventral topographic Cassini projection (`cue -> BA44`) ensures day-1 Inner Speech & learning!
        for (int i = 0; i < kHelixN; ++i) {
            if (cue_sp[i] > 0) {
                int bidx = (i * 233) % kBa44N;
                bvp[bidx] = RetinotopicLayer::sat_add_i16(bvp[bidx], 95);
            }
        }
        for (int i = 0; i < kBa44N; ++i) {
            int32_t d = static_cast<int32_t>(from_cue[i]) + static_cast<int32_t>(from_bseq[i]);
            if (d > 0) bvp[i] = RetinotopicLayer::sat_add_i16(bvp[i], static_cast<int16_t>(std::min<int32_t>(210, d)));
            int l1 = (i == 0) ? (kBa44N - 1) : (i - 1);
            int r1 = (i + 1 == kBa44N) ? 0 : (i + 1);
            bpb[i] = (prev_ba44_[l1] > 0 || prev_ba44_[r1] > 0) ? int8_t(1) : int8_t(0);
        }
        if (use_avx2) ba44.step_avx2(p_ba44, nullptr, bpb, nullptr);
        else          ba44.step_scalar(p_ba44, nullptr, bpb, nullptr);

        int b44_sp = 0;
        for (int i = 0; i < kBa44N; ++i) {
            ba44_ring[ba44_wr_][i] = ba44.spike[i];
            if (ba44.spike[i] > 0) ++b44_sp;
        }
        ba44_wr_ = ba44_rd;
        last_ba44_spikes = b44_sp;
        total_ba44_spikes += static_cast<uint64_t>(b44_sp);

        // Decode BA44 planned motor command onto the 233-node vocal helix (`learned_only = true` -> 0 babble!)
        cue_to_ba44.project_b_to_a(ba44.spike.data(), ba44_motor_plan, true, true);

        // 3. Silent Inner Speech Check:
        //    When GPi/SNr locks overt vocalization (or user toggled `force_inner_speech`) AND BA44 has a plan,
        //    BA44 projects covertly into Wernicke (`inner_cue`) -> phonological rehearsal with ZERO voice!
        const bool silent_gate = gpi_locked || force_inner_speech;
        int8_t inner_cue[kHelixN]{};
        int inner_bands = 0;
        if (silent_gate && b44_sp > 0) {
            for (int i = 0; i < kHelixN; ++i) {
                if (ba44_motor_plan[i] > 45 || cue_sp[i] > 0) {
                    inner_cue[i] = 1;
                    ++inner_bands;
                }
            }
        }
        const bool inner_active = (inner_bands >= 2);

        // 4. Wernicke pSTG (`610 n`) + 55 ms Phonological Sequence Delay Ring!
        const int wern_rd = (wern_wr_ + 1) % kWernDelay;
        int16_t from_aud[kWernN]{};
        int16_t from_inner[kWernN]{};
        int16_t from_wseq[kWernN]{};
        if (aud_l0_sp) aud_to_wern.project_a_to_b(aud_l0_sp, from_aud, true, false);
        if (inner_active) aud_to_wern.project_a_to_b(inner_cue, from_inner, true, false);
        wern_seq.project_a_to_b(wern_ring[wern_rd].data(), from_wseq, true, true);

        int16_t* wvp = wernicke.v_pos.data();
        int8_t*  wpb = wern_pb_.data();
        if (inner_active) {
            // Direct efference-copy projection from Broca BA44 motor plan -> Wernicke phonological map!
            for (int i = 0; i < kHelixN; ++i) {
                if (inner_cue[i] > 0) {
                    int widx = (i * 377) % kWernN; // Exact Cassini golden stride onto F_15 = 610!
                    wvp[widx] = RetinotopicLayer::sat_add_i16(wvp[widx], 95);
                }
            }
        }
        for (int i = 0; i < kWernN; ++i) {
            int32_t d = static_cast<int32_t>(from_aud[i]) + static_cast<int32_t>(from_inner[i]) + static_cast<int32_t>(from_wseq[i]);
            if (d > 0) wvp[i] = RetinotopicLayer::sat_add_i16(wvp[i], static_cast<int16_t>(std::min<int32_t>(210, d)));
            int l1 = (i == 0) ? (kWernN - 1) : (i - 1);
            int r1 = (i + 1 == kWernN) ? 0 : (i + 1);
            wpb[i] = (prev_wern_[l1] > 0 || prev_wern_[r1] > 0) ? int8_t(1) : int8_t(0);
        }
        if (use_avx2) wernicke.step_avx2(p_wern, nullptr, wpb, nullptr);
        else          wernicke.step_scalar(p_wern, nullptr, wpb, nullptr);

        int w_sp = 0;
        for (int i = 0; i < kWernN; ++i) {
            wern_ring[wern_wr_][i] = wernicke.spike[i];
            if (wernicke.spike[i] > 0) ++w_sp;
        }
        wern_wr_ = wern_rd;
        last_wern_spikes = w_sp;
        total_wern_spikes += static_cast<uint64_t>(w_sp);
        last_inner_rehearsal = inner_active ? w_sp : 0;

        aud_to_wern.project_b_to_a(wernicke.spike.data(), wern_recalled, true, true);

        // 5. Determine live Executive Speech Mode
        if (inner_active && w_sp > 0) {
            last_mode = SpeechMode::InnerSpeech;
            ++total_inner_ticks;
        } else if (!silent_gate && n_sp > 0) {
            last_mode = SpeechMode::VentralNaming;
            ++total_naming_ticks;
        } else if (!silent_gate && i_sp > 0) {
            last_mode = SpeechMode::DorsalImitation;
            ++total_imitation_ticks;
        } else {
            last_mode = SpeechMode::Idle;
        }

        // 6. Local Ca2+ Gated Plasticity on Wernicke & Broca BA44 bridges + sequence chains
        //    (4 ms Gamma consolidation cadence + event-driven early-exits -> 4x faster, bit-exact!)
        ++lang_tick_;
        if (learn_lang && ((lang_tick_ & 3u) == 0u)) {
            if (w_sp > 0 && aud_l0_sp && aud_l0_ca) {
                aud_to_wern.learn_gated(aud_l0_ca, aud_l0_sp, wernicke.ca.data(), wernicke.spike.data(), true);
                bool any_dw = false;
                uint16_t d_wca[kWernN]{};
                for (int i = 0; i < kWernN; ++i) {
                    if (wern_ring[wern_wr_][i] > 0) { d_wca[i] = 80; any_dw = true; }
                }
                if (any_dw) {
                    wern_seq.learn_gated(d_wca, wern_ring[wern_wr_].data(), wernicke.ca.data(), wernicke.spike.data(), true, false);
                }
            }
            if (b44_sp > 0) {
                cue_to_ba44.learn_gated(cue_ca, cue_sp, ba44.ca.data(), ba44.spike.data(), true);
                bool any_db = false;
                uint16_t d_bca[kBa44N]{};
                for (int i = 0; i < kBa44N; ++i) {
                    if (ba44_ring[ba44_wr_][i] > 0) { d_bca[i] = 80; any_db = true; }
                }
                if (any_db) {
                    ba44_seq.learn_gated(d_bca, ba44_ring[ba44_wr_].data(), ba44.ca.data(), ba44.spike.data(), true, false);
                }
            }
        }
    }

private:
    uint32_t              lang_tick_ = 0;
    AlignedBuffer<int8_t> wern_pb_;
    AlignedBuffer<int8_t> ba44_pb_;
    AlignedBuffer<int8_t> ba45_n_pb_;
    AlignedBuffer<int8_t> ba45_i_pb_;
    std::vector<int8_t>   prev_wern_;
    std::vector<int8_t>   prev_ba44_;
};

} // namespace b4v1
