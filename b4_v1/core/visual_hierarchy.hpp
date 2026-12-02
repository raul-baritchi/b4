#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  VisualHierarchyV1 (`3,207` uniform B4 AVX2 neurons + `15,844` plastic Cassini synapses!):
//    Full Primate Higher Visual Streams on Fibonacci-Prime Geometry:
//      1. V2 Cytochrome-Oxidase Stripes (`F_13 = 233` × 8 = `1,864` uniform AVX2 neurons):
//           - `v2_thin`     (233 n): Surface color constancy (Parvo R-G + Konio B-Y filling-in,
//                                    halted cleanly at Pale contour borders!)
//           - `v2_pale[4]`  (932 n): 4-orientation (0°, 45°, 90°, 135°) co-linear contour field
//                                    + Kanizsa 1-node illusory contour bridging!
//           - `v2_junction` (233 n): Corner / L / T / X junction cells (>= 2 distinct orientations)
//           - `v2_bown`     (233 n): Border-Ownership (+1 Figure vs -1 Background segmentation!)
//           - `v2_thick`    (233 n): 3D Binocular stereo depth plane grouping (NEAR vs FAR)
//      2. Dorsal MT Optic-Flow Stream (`233 + 34 = 267` uniform AVX2 neurons):
//           - `mt_flow`     (233 n): Local optic-flow / motion energy (Magno + V2 Thick)
//           - `mt_global`   ( 34 n): Wide-field motion surge detector -> drives `BG STN` Hyperdirect Freeze
//                                    so standing up / wide camera motion NEVER leaks into speech!
//      3. Ventral WHAT Stream (`233 + 233 = 466` uniform AVX2 neurons + `15,844` plastic synapses):
//           - `v4_form`     (233 n): Figure-only form/color/junction integration (ignores Background!)
//           - `it_vwfa`     (233 n): Object/Letter-invariant IT/VWFA sheet + Cassini `v4_it_bridge`
//      4. Parietal LIP (`F_15 = 610` uniform AVX2 neurons):
//           - "Proiectorul in Intuneric" — Craniotopic head-centered scene memory with slow Ca2+
//             persistence outside gaze + predictive foveal erase when an object moves away!
// ============================================================================
class VisualHierarchyV1 {
public:
    static constexpr int kRetN = 1597; // F_17 PRIME
    static constexpr int kN    = 233;  // F_13 PRIME (V2 / MT / V4 / IT disk)
    static constexpr int kMTG  = 34;   // F_9 (Global wide-field motion surge detector)
    static constexpr int kLIPN = 610;  // F_15 (Craniotopic head-centered scene memory)

    FibDisk2D<kN>    disk_v2;
    FibDisk2D<kLIPN> disk_lip;

    // Precomputed static topology maps (zero runtime trig!)
    uint8_t  ret_to_v2[kRetN]{};      // Maps each 1597 retinal node -> nearest 233 V2 node
    uint8_t  grad_pos[4][kN]{};       // Opponent gradient neighbor + per orientation
    uint8_t  grad_neg[4][kN]{};       // Opponent gradient neighbor - per orientation
    uint8_t  colin_a[4][kN]{};        // Co-linear contour tangent neighbor A
    uint8_t  colin_b[4][kN]{};        // Co-linear contour tangent neighbor B
    uint8_t  thin_nbr[kN][4]{};       // 4 nearest spatial neighbors on 233-disk for surface filling-in
    std::vector<int> it_sw_offsets;   // Fibonacci Small-World offsets on 233-disk

    // NeuronParams
    NeuronParams p_thin;
    NeuronParams p_pale;
    NeuronParams p_junc;
    NeuronParams p_bown;
    NeuronParams p_thick;
    NeuronParams p_mt;
    NeuronParams p_mtg;
    NeuronParams p_v4;
    NeuronParams p_it;
    NeuronParams p_lip;

    // 1. V2 Stripes (1,864 n)
    RetinotopicLayer v2_thin;
    RetinotopicLayer v2_pale[4];
    RetinotopicLayer v2_junction;
    RetinotopicLayer v2_bown;
    RetinotopicLayer v2_thick;

    // 2. Dorsal MT (267 n)
    RetinotopicLayer mt_flow;
    RetinotopicLayer mt_global;

    // 3. Ventral V4 + IT/VWFA (466 n + 15,844 plastic synapses)
    RetinotopicLayer      v4_form;
    RetinotopicLayer      it_vwfa;
    CassiniBridge<kN, kN> v4_it_bridge;

    // 4. Parietal LIP Craniotopic World Memory (610 n)
    RetinotopicLayer lip_scene;
    uint8_t          lip_empty_ticks[kLIPN]{};

    // Live telemetry & anti-synesthesia outputs
    bool     mt_surge_active  = false;
    int      last_fig_spikes  = 0;
    int      last_bg_spikes   = 0;
    int      last_junc_spikes = 0;
    int      last_mt_spikes   = 0;
    int      last_it_spikes   = 0;
    int      last_lip_lit     = 0;
    int32_t  mt_flow_ema_q8   = 0;

    uint64_t total_kanizsa_bridges = 0;
    uint64_t total_mt_surges       = 0;
    uint64_t total_lip_updates     = 0;
    uint64_t total_v4_lgn_rescues  = 0;

    VisualHierarchyV1()
        : v2_thin(kN, 1, 82),
          v2_pale{ RetinotopicLayer(kN, 1, 86), RetinotopicLayer(kN, 1, 86),
                   RetinotopicLayer(kN, 1, 86), RetinotopicLayer(kN, 1, 86) },
          v2_junction(kN, 1, 90),
          v2_bown(kN, 1, 82),
          v2_thick(kN, 1, 84),
          mt_flow(kN, 1, 86),
          mt_global(kMTG, 1, 88),
          v4_form(kN, 1, 92),
          it_vwfa(kN, 1, 95),
          lip_scene(kLIPN, 1, 88) {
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
        set_p(p_thin,  82, 72, 22, 36, 2, 5, 3);
        set_p(p_pale,  86, 75, 24, 38, 2, 5, 3);
        set_p(p_junc,  90, 80,  0, 40, 2, 5, 3);
        set_p(p_bown,  82, 75, 20, 34, 2, 5, 3);
        set_p(p_thick, 84, 75, 20, 36, 2, 5, 3);
        set_p(p_mt,    86, 78,  0, 36, 2, 5, 3);
        set_p(p_mtg,   88, 80,  0, 48, 3, 6, 3); // ~64 ms smooth wide-field motion freeze hold!
        // V4 Form & Color: leak_v_shift=2, w_dist=20 -> LGN->V4 bypass alone V_eq=80 < 92 (0 hallucinations!),
        // but coinciding with sub-threshold V2 contour -> Bayesian Confirmation rescue!
        set_p(p_v4,    92, 80, 20, 40, 2, 5, 3);
        set_p(p_it,    95, 82, 65, 44, 3, 6, 3);
        set_p(p_lip,   88, 80,  0, 72, 4, 8, 4); // ~256 ms+ slow craniotopic Ca2+ scene persistence!

        it_sw_offsets = build_zeckendorf_fractal_offsets(kN);
        pa_233_.resize(kN, 0);
        pb_233_.resize(kN, 0);
        pd_233_.resize(kN, 0);
        pa_lip_.resize(kLIPN, 0);
        prev_it_.assign(kN, 0);
        prev_thin_.assign(kN, 0);
        for (int o = 0; o < 4; ++o) prev_pale_[o].assign(kN, 0);

        build_static_geometry();
        reset();
    }

    size_t total_neurons() const noexcept {
        return v2_thin.count + v2_pale[0].count + v2_pale[1].count + v2_pale[2].count + v2_pale[3].count +
               v2_junction.count + v2_bown.count + v2_thick.count +
               mt_flow.count + mt_global.count +
               v4_form.count + it_vwfa.count + lip_scene.count;
    }

    size_t total_synapses() const noexcept {
        return v4_it_bridge.total_synapses();
    }

    void reset() noexcept {
        v2_thin.reset(p_thin.base_theta);
        for (int o = 0; o < 4; ++o) {
            v2_pale[o].reset(p_pale.base_theta);
            std::fill(prev_pale_[o].begin(), prev_pale_[o].end(), 0);
        }
        v2_junction.reset(p_junc.base_theta);
        v2_bown.reset(p_bown.base_theta);
        v2_thick.reset(p_thick.base_theta);
        mt_flow.reset(p_mt.base_theta);
        mt_global.reset(p_mtg.base_theta);
        v4_form.reset(p_v4.base_theta);
        it_vwfa.reset(p_it.base_theta);
        lip_scene.reset(p_lip.base_theta);
        std::memset(lip_empty_ticks, 0, sizeof(lip_empty_ticks));
        std::fill(prev_it_.begin(), prev_it_.end(), 0);
        std::fill(prev_thin_.begin(), prev_thin_.end(), 0);
        mt_surge_active       = false;
        last_fig_spikes       = 0;
        last_bg_spikes        = 0;
        last_junc_spikes      = 0;
        last_mt_spikes        = 0;
        last_it_spikes        = 0;
        last_lip_lit          = 0;
        mt_flow_ema_q8        = 0;
        total_kanizsa_bridges = 0;
        total_mt_surges       = 0;
        total_lip_updates     = 0;
        total_v4_lgn_rescues  = 0;
    }

    // Step 1 ms of V2 CO Stripes + Dorsal MT + Ventral V4/IT + Parietal LIP!
    //   `vis_apex_sp[233]`    : VisualPyramid L4 output spikes (for contour + IT synergy)
    //   `parvo_1597[1597]`    : Fused Parvo R-G spike/drive from Retina
    //   `konio_1597[1597]`    : Fused Konio B-Y spike/drive from Retina
    //   `magno_1597[1597]`    : Fused Magno motion amplitude from Retina
    //   `depth_sp_1597[1597]` : V1 binocular depth spikes (+1 NEAR, -1 FAR)
    //   `gaze_nx, gaze_ny`    : Normalized gaze offset in [-1..+1] (for craniotopic LIP mapping!)
    //   `in_saccade`          : Suppresses LIP erase during eye jump
    //   `learn_it_gate`       : Opens plastic Cassini `v4_it_bridge` learning
    //   `lgn_v4_bypass_pd[233]`: Optional direct monosynaptic LGN(Konio/Parvo)->V4 distal Bayesian confirmation!
    void step(const int8_t*  vis_apex_sp,
              const int8_t*  parvo_sp_1597,
              const int8_t*  konio_sp_1597,
              const int16_t* magno_abs_1597,
              const int8_t*  depth_sp_1597,
              float          gaze_nx,
              float          gaze_ny,
              bool           in_saccade,
              bool           learn_it_gate,
              bool           use_avx2 = true,
              const int8_t*  lgn_v4_bypass_pd = nullptr) noexcept {
        // 1. Pool 1597 retinal channels onto the 233-node V2/MT Fibonacci disk (O(1597), fast integer!)
        int16_t lum_v2[kN]{};
        int16_t col_v2[kN]{};
        int16_t mag_v2[kN]{};
        int16_t dep_v2[kN]{};
        for (int r = 0; r < kRetN; ++r) {
            const uint8_t j = ret_to_v2[r];
            if (parvo_sp_1597 && parvo_sp_1597[r] != 0) {
                col_v2[j] = static_cast<int16_t>(col_v2[j] + parvo_sp_1597[r] * 18);
                lum_v2[j] = static_cast<int16_t>(lum_v2[j] + parvo_sp_1597[r] * 14);
            }
            if (konio_sp_1597 && konio_sp_1597[r] != 0) {
                col_v2[j] = static_cast<int16_t>(col_v2[j] + konio_sp_1597[r] * 20);
            }
            if (magno_abs_1597 && magno_abs_1597[r] > 0) {
                mag_v2[j] = static_cast<int16_t>(std::min<int32_t>(300, mag_v2[j] + (magno_abs_1597[r] >> 1)));
            }
            if (depth_sp_1597 && depth_sp_1597[r] != 0) {
                dep_v2[j] = static_cast<int16_t>(dep_v2[j] + depth_sp_1597[r] * 28);
            }
        }
        if (vis_apex_sp) {
            for (int i = 0; i < kN; ++i) {
                if (vis_apex_sp[i] != 0) lum_v2[i] = static_cast<int16_t>(lum_v2[i] + vis_apex_sp[i] * 70);
            }
        }

        // Snapshot previous V2 spikes for co-linear association, Kanizsa completion & surface filling-in
        std::memcpy(prev_thin_.data(), v2_thin.spike.data(), kN);
        for (int o = 0; o < 4; ++o) std::memcpy(prev_pale_[o].data(), v2_pale[o].spike.data(), kN);
        std::memcpy(prev_it_.data(), it_vwfa.spike.data(), kN);

        // 2. V2 Pale / Interstripes (4 orientations + Co-linear Association + Kanizsa 1-gap Completion!)
        int8_t* pb = pb_233_.data();
        int8_t* pd = pd_233_.data();
        uint8_t ori_mask[kN]{};
        int active_contour_nodes = 0;

        for (int o = 0; o < 4; ++o) {
            int16_t* vp = v2_pale[o].v_pos.data();
            const int8_t* prev = prev_pale_[o].data();
            for (int i = 0; i < kN; ++i) {
                int32_t g = static_cast<int32_t>(lum_v2[grad_pos[o][i]]) - static_cast<int32_t>(lum_v2[grad_neg[o][i]]);
                int32_t ag = (g >= 0) ? g : -g;
                int8_t sa = prev[colin_a[o][i]];
                int8_t sb = prev[colin_b[o][i]];
                bool kanizsa = (ag < 28 && sa > 0 && sb > 0);
                if (kanizsa) {
                    vp[i] = RetinotopicLayer::sat_add_i16(vp[i], 96);
                    ++total_kanizsa_bridges;
                } else if (ag >= 28) {
                    vp[i] = RetinotopicLayer::sat_add_i16(vp[i], static_cast<int16_t>(std::min<int32_t>(160, ag)));
                }
                pd[i] = (sa > 0 || sb > 0) ? int8_t(1) : int8_t(0);
            }
            if (use_avx2) v2_pale[o].step_avx2(p_pale, nullptr, nullptr, pd);
            else          v2_pale[o].step_scalar(p_pale, nullptr, nullptr, pd);

            for (int i = 0; i < kN; ++i) {
                if (v2_pale[o].spike[i] > 0) ori_mask[i] |= static_cast<uint8_t>(1u << o);
            }
        }
        for (int i = 0; i < kN; ++i) if (ori_mask[i] != 0) ++active_contour_nodes;

        // 3. V2 Junction / Corner Cells (coincidence of >= 2 distinct orientations at same node!)
        int16_t* jvp = v2_junction.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            uint8_t m = ori_mask[i];
            int pop = ((m & 1u) != 0) + ((m & 2u) != 0) + ((m & 4u) != 0) + ((m & 8u) != 0);
            if (pop >= 2) jvp[i] = RetinotopicLayer::sat_add_i16(jvp[i], static_cast<int16_t>(70 + pop * 25));
        }
        if (use_avx2) v2_junction.step_avx2(p_junc, nullptr, nullptr, nullptr);
        else          v2_junction.step_scalar(p_junc, nullptr, nullptr, nullptr);

        int junc_cnt = 0;
        for (int i = 0; i < kN; ++i) if (v2_junction.spike[i] > 0) ++junc_cnt;
        last_junc_spikes = junc_cnt;

        // 4. V2 Thin Stripes (Parvo/Konio surface color constancy + filling-in halted at Pale borders!)
        int16_t* tvp = v2_thin.v_pos.data();
        int16_t* tvn = v2_thin.v_neg.data();
        for (int i = 0; i < kN; ++i) {
            if (col_v2[i] > 18)       tvp[i] = RetinotopicLayer::sat_add_i16(tvp[i], static_cast<int16_t>(std::min<int32_t>(150, col_v2[i])));
            else if (col_v2[i] < -18) tvn[i] = RetinotopicLayer::sat_add_i16(tvn[i], static_cast<int16_t>(std::min<int32_t>(150, -col_v2[i])));
            // Lateral surface filling-in ONLY across non-border cells!
            int8_t fill = 0;
            if (ori_mask[i] == 0) {
                int ssum = 0;
                for (int k = 0; k < 4; ++k) ssum += prev_thin_[thin_nbr[i][k]];
                if (ssum >= 2) fill = 1;
                else if (ssum <= -2) fill = -1;
            }
            pd[i] = fill;
        }
        if (use_avx2) v2_thin.step_avx2(p_thin, nullptr, nullptr, pd);
        else          v2_thin.step_scalar(p_thin, nullptr, nullptr, pd);

        // 5. V2 Thick Stripes (3D Binocular Stereo Depth planes: +1 NEAR, -1 FAR)
        int16_t* kvp = v2_thick.v_pos.data();
        int16_t* kvn = v2_thick.v_neg.data();
        for (int i = 0; i < kN; ++i) {
            if (dep_v2[i] > 20)       kvp[i] = RetinotopicLayer::sat_add_i16(kvp[i], static_cast<int16_t>(std::min<int32_t>(150, dep_v2[i])));
            else if (dep_v2[i] < -20) kvn[i] = RetinotopicLayer::sat_add_i16(kvn[i], static_cast<int16_t>(std::min<int32_t>(150, -dep_v2[i])));
        }
        if (use_avx2) v2_thick.step_avx2(p_thick, nullptr, nullptr, nullptr);
        else          v2_thick.step_scalar(p_thick, nullptr, nullptr, nullptr);

        // 6. Dorsal MT Optic Flow (`mt_flow 233 n`) + Wide-Field Surge Detector (`mt_global 34 n`)!
        int16_t* mvp = mt_flow.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            int32_t md = mag_v2[i] + ((v2_thick.spike[i] > 0 && mag_v2[i] > 18) ? 35 : 0);
            if (md >= 24) mvp[i] = RetinotopicLayer::sat_add_i16(mvp[i], static_cast<int16_t>(std::min<int32_t>(165, md)));
        }
        if (use_avx2) mt_flow.step_avx2(p_mt, nullptr, nullptr, nullptr);
        else          mt_flow.step_scalar(p_mt, nullptr, nullptr, nullptr);

        int mt_sp = 0;
        int mt_periph = 0;
        for (int i = 0; i < kN; ++i) {
            if (mt_flow.spike[i] > 0) {
                ++mt_sp;
                if (disk_v2.pos_r[i] > 0.62f) ++mt_periph;
            }
        }
        last_mt_spikes = mt_sp;
        mt_flow_ema_q8 += ((mt_sp << 8) - mt_flow_ema_q8) >> 5;
        const int32_t mt_surge_delta = mt_sp - (mt_flow_ema_q8 >> 8);
        // Wide-field motion surge: large peripheral + global flow jump (e.g., standing up from chair!)
        const bool wide_motion_burst = (mt_sp >= 38 && mt_periph >= 16) || (mt_sp >= 48 && mt_surge_delta >= 18);
        if (wide_motion_burst) {
            int16_t* gvp = mt_global.v_pos.data();
            const int16_t gd = static_cast<int16_t>(std::min<int32_t>(140, 65 + mt_sp));
            for (int g = 0; g < kMTG; ++g) gvp[g] = RetinotopicLayer::sat_add_i16(gvp[g], gd);
        }
        if (use_avx2) mt_global.step_avx2(p_mtg, nullptr, nullptr, nullptr);
        else          mt_global.step_scalar(p_mtg, nullptr, nullptr, nullptr);

        int mtg_act = 0;
        for (int g = 0; g < kMTG; ++g) {
            if (mt_global.spike[g] > 0 || mt_global.ca[g] >= 28) ++mtg_act;
        }
        mt_surge_active = (mtg_act >= 8);
        if (mt_surge_active) ++total_mt_surges;

        // 7. V2 Border-Ownership (`v2_bown 233 n`): +1 = Figure, -1 = Background!
        //    Compact foveal/near-depth/corner contours -> Figure (+1);
        //    Diffuse peripheral edges or wide-field clutter/motion -> Background (-1)!
        const bool wide_clutter = (active_contour_nodes > 105) || mt_surge_active;
        int16_t* bvp = v2_bown.v_pos.data();
        int16_t* bvn = v2_bown.v_neg.data();
        for (int i = 0; i < kN; ++i) {
            if (ori_mask[i] == 0 && v2_junction.spike[i] <= 0) continue;
            const float r = disk_v2.pos_r[i];
            const bool is_near = (v2_thick.spike[i] > 0);
            const bool is_far  = (v2_thick.spike[i] < 0);
            const bool is_junc = (v2_junction.spike[i] > 0);
            if (!wide_clutter && !is_far && (r < 0.72f || is_near || is_junc)) {
                int16_t fdrv = static_cast<int16_t>(85 + (is_junc ? 35 : 0) + (is_near ? 30 : 0));
                bvp[i] = RetinotopicLayer::sat_add_i16(bvp[i], fdrv);
            } else {
                int16_t bgdrv = static_cast<int16_t>(90 + (wide_clutter ? 40 : 0) + (is_far ? 25 : 0));
                bvn[i] = RetinotopicLayer::sat_add_i16(bvn[i], bgdrv);
            }
        }
        if (use_avx2) v2_bown.step_avx2(p_bown, nullptr, nullptr, nullptr);
        else          v2_bown.step_scalar(p_bown, nullptr, nullptr, nullptr);

        int fig_cnt = 0, bg_cnt = 0;
        for (int i = 0; i < kN; ++i) {
            if (v2_bown.spike[i] > 0)      ++fig_cnt;
            else if (v2_bown.spike[i] < 0) ++bg_cnt;
        }
        last_fig_spikes = fig_cnt;
        last_bg_spikes  = bg_cnt;

        // 8. Ventral V4 Form & Color (`v4_form 233 n`): strictly Figure-gated (rejects Background edges!)
        //    Direct monosynaptic `LGN (Konio/Parvo) -> V4` distal port (`pd`) provides sub-threshold Bayesian
        //    confirmation (0 hallucinations alone: V_eq=80 < 92; rescues weak V2 contours cleanly!).
        int16_t* v4vp = v4_form.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            const bool is_bg = (v2_bown.spike[i] < 0) || (v2_bown.v_neg[i] > v2_bown.v_pos[i] + 45);
            pd[i] = (!is_bg && lgn_v4_bypass_pd && lgn_v4_bypass_pd[i] != 0) ? int8_t(1) : int8_t(0);
            if (is_bg) continue;
            int32_t d = 0;
            if (v2_bown.spike[i] > 0)      d += 65;
            if (v2_junction.spike[i] > 0)  d += 70;
            if (ori_mask[i] != 0)          d += 45;
            if (v2_thin.spike[i] != 0)     d += 35;
            if (d > 0) v4vp[i] = RetinotopicLayer::sat_add_i16(v4vp[i], static_cast<int16_t>(std::min<int32_t>(180, d)));
        }
        if (use_avx2) v4_form.step_avx2(p_v4, nullptr, nullptr, pd);
        else          v4_form.step_scalar(p_v4, nullptr, nullptr, pd);
        for (int i = 0; i < kN; ++i) {
            if (v4_form.spike[i] > 0 && pd[i] > 0) ++total_v4_lgn_rescues;
        }

        // 9. Ventral IT / VWFA (`it_vwfa 233 n`): Figure-invariant object/letter sheet via Cassini bridge + SW!
        int16_t v4_to_it[kN]{};
        v4_it_bridge.project_a_to_b(v4_form.spike.data(), v4_to_it, true, false);
        int16_t* itvp = it_vwfa.v_pos.data();
        uint8_t sw_hits[kN]{};
        int it_prev_cnt = 0;
        for (int j = 0; j < kN; ++j) it_prev_cnt += (prev_it_[j] > 0);
        if (it_prev_cnt >= 3) {
            for (int j = 0; j < kN; ++j) {
                if (prev_it_[j] <= 0) continue;
                for (int off : it_sw_offsets) {
                    int idx = j - off;
                    if (idx < 0) idx += kN;
                    ++sw_hits[idx];
                }
            }
        }
        for (int i = 0; i < kN; ++i) {
            int32_t d = (v4_form.spike[i] > 0 ? 75 : 0) + (v4_to_it[i] >> 1);
            if (d > 0) itvp[i] = RetinotopicLayer::sat_add_i16(itvp[i], static_cast<int16_t>(std::min<int32_t>(190, d)));
            int l1 = (i == 0) ? (kN - 1) : (i - 1);
            int r1 = (i + 1 == kN) ? 0 : (i + 1);
            pb[i] = (prev_it_[l1] > 0 || prev_it_[r1] > 0) ? int8_t(1) : int8_t(0);
            pd[i] = (sw_hits[i] >= 3) ? int8_t(1) : int8_t(0);
        }
        if (use_avx2) it_vwfa.step_avx2(p_it, nullptr, pb, pd);
        else          it_vwfa.step_scalar(p_it, nullptr, pb, pd);

        int it_cnt = 0;
        for (int i = 0; i < kN; ++i) if (it_vwfa.spike[i] > 0) ++it_cnt;
        last_it_spikes = it_cnt;

        if (learn_it_gate && !mt_surge_active) {
            v4_it_bridge.learn_gated(v4_form.ca.data(), v4_form.spike.data(),
                                     it_vwfa.ca.data(), it_vwfa.spike.data(), true, false);
        }

        // 10. Parietal LIP ("Proiectorul in Intuneric" — Craniotopic 610-node Scene Memory!)
        int8_t* lpa = pa_lip_.data();
        std::memset(lpa, 0, kLIPN);
        int16_t* lvp = lip_scene.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            if (v2_bown.spike[i] > 0 || v2_junction.spike[i] > 0) {
                // Transform retinotopic (x, y) -> head-centered craniotopic coordinates!
                float hx = std::clamp(gaze_nx * 0.55f + disk_v2.pos_x[i] * 0.50f, -0.95f, 0.95f);
                float hy = std::clamp(gaze_ny * 0.55f + disk_v2.pos_y[i] * 0.50f, -0.95f, 0.95f);
                int lid = craniotopic_lookup(hx, hy);
                lpa[lid] = 1;
                lvp[lid] = RetinotopicLayer::sat_add_i16(lvp[lid], 95);
            }
        }
        if (use_avx2) lip_scene.step_avx2(p_lip, lpa, nullptr, nullptr);
        else          lip_scene.step_scalar(p_lip, lpa, nullptr, nullptr);

        // Predictive foveal erase: inside gaze core with NO edge for >= 12 ticks -> erase stale ghosts cleanly!
        int lip_lit = 0;
        for (int c = 0; c < kLIPN; ++c) {
            if (lip_scene.spike[c] > 0) {
                if (lip_scene.ca[c] <= 80) ++total_lip_updates;
                lip_empty_ticks[c] = 0;
            } else if (!in_saccade && lpa[c] == 0) {
                float dx = disk_lip.pos_x[c] - gaze_nx * 0.55f;
                float dy = disk_lip.pos_y[c] - gaze_ny * 0.55f;
                if (dx * dx + dy * dy < 0.045f) {
                    if (lip_empty_ticks[c] < 255) ++lip_empty_ticks[c];
                    if (lip_empty_ticks[c] >= 12 && lip_scene.ca[c] > 0) {
                        lip_scene.ca[c] = static_cast<uint16_t>(lip_scene.ca[c] - ((lip_scene.ca[c] + 3) >> 2));
                    }
                } else {
                    lip_empty_ticks[c] = 0;
                }
            }
            if (lip_scene.ca[c] >= 24) ++lip_lit;
        }
        last_lip_lit = lip_lit;
    }

private:
    static constexpr int kGrid = 32;
    uint16_t lip_grid_[kGrid * kGrid]{}; // Fast O(1) craniotopic (hx, hy) -> 610 LIP node lookup!

    AlignedBuffer<int8_t> pa_233_;
    AlignedBuffer<int8_t> pb_233_;
    AlignedBuffer<int8_t> pd_233_;
    AlignedBuffer<int8_t> pa_lip_;
    std::vector<int8_t>   prev_it_;
    std::vector<int8_t>   prev_thin_;
    std::vector<int8_t>   prev_pale_[4];

    int craniotopic_lookup(float hx, float hy) const noexcept {
        int gx = std::clamp(static_cast<int>((hx + 1.0f) * 0.5f * kGrid), 0, kGrid - 1);
        int gy = std::clamp(static_cast<int>((hy + 1.0f) * 0.5f * kGrid), 0, kGrid - 1);
        return static_cast<int>(lip_grid_[gy * kGrid + gx]);
    }

    void build_static_geometry() {
        // 1. Retinal 1597 -> V2 233 nearest-node mapping
        FibDisk2D<kRetN> ret_disk;
        for (int r = 0; r < kRetN; ++r) {
            float rx = ret_disk.pos_x[r], ry = ret_disk.pos_y[r];
            int best = 0;
            float bd = 1e9f;
            for (int j = 0; j < kN; ++j) {
                float dx = disk_v2.pos_x[j] - rx;
                float dy = disk_v2.pos_y[j] - ry;
                float d2 = dx * dx + dy * dy;
                if (d2 < bd) { bd = d2; best = j; }
            }
            ret_to_v2[r] = static_cast<uint8_t>(best);
        }

        // 2. Oriented gradient (+/-) & co-linear tangent (a/b) + 4 nearest neighbors on 233-disk
        static constexpr float kGX[4] = {  0.0f,       -0.70710678f, -1.0f,  0.70710678f };
        static constexpr float kGY[4] = { -1.0f,       -0.70710678f,  0.0f, -0.70710678f };
        static constexpr float kTX[4] = {  1.0f,        0.70710678f,  0.0f,  0.70710678f };
        static constexpr float kTY[4] = {  0.0f,       -0.70710678f,  1.0f,  0.70710678f };

        for (int i = 0; i < kN; ++i) {
            float xi = disk_v2.pos_x[i], yi = disk_v2.pos_y[i];
            float best_gp[4], best_gn[4], best_ca[4], best_cb[4];
            for (int o = 0; o < 4; ++o) {
                best_gp[o] = best_gn[o] = best_ca[o] = best_cb[o] = -1e9f;
                grad_pos[o][i] = grad_neg[o][i] = colin_a[o][i] = colin_b[o][i] = static_cast<uint8_t>(i);
            }
            float nn_d[4] = { 1e9f, 1e9f, 1e9f, 1e9f };
            uint8_t nn_i[4] = { 0, 0, 0, 0 };

            for (int j = 0; j < kN; ++j) {
                if (j == i) continue;
                float dx = disk_v2.pos_x[j] - xi;
                float dy = disk_v2.pos_y[j] - yi;
                float d2 = dx * dx + dy * dy;
                if (d2 < 1e-6f) continue;

                // Track 4 closest spatial neighbors for Thin-Stripe surface filling-in
                for (int k = 0; k < 4; ++k) {
                    if (d2 < nn_d[k]) {
                        for (int s = 3; s > k; --s) { nn_d[s] = nn_d[s - 1]; nn_i[s] = nn_i[s - 1]; }
                        nn_d[k] = d2; nn_i[k] = static_cast<uint8_t>(j);
                        break;
                    }
                }
                if (d2 > 0.14f) continue;
                float d = std::sqrt(d2);
                float ux = dx / d, uy = dy / d;
                for (int o = 0; o < 4; ++o) {
                    float gp = ux * kGX[o] + uy * kGY[o];
                    float gs = gp - 1.5f * d;
                    float gns = -gp - 1.5f * d;
                    if (gp > 0.55f && gs > best_gp[o]) { best_gp[o] = gs; grad_pos[o][i] = static_cast<uint8_t>(j); }
                    if (-gp > 0.55f && gns > best_gn[o]) { best_gn[o] = gns; grad_neg[o][i] = static_cast<uint8_t>(j); }

                    float tp = ux * kTX[o] + uy * kTY[o];
                    float ts = tp - 1.5f * d;
                    float tns = -tp - 1.5f * d;
                    if (tp > 0.55f && ts > best_ca[o]) { best_ca[o] = ts; colin_a[o][i] = static_cast<uint8_t>(j); }
                    if (-tp > 0.55f && tns > best_cb[o]) { best_cb[o] = tns; colin_b[o][i] = static_cast<uint8_t>(j); }
                }
            }
            for (int k = 0; k < 4; ++k) thin_nbr[i][k] = nn_i[k];
        }

        // 3. O(1) Craniotopic 32x32 -> 610 LIP disk lookup table
        for (int gy = 0; gy < kGrid; ++gy) {
            float hy = ((static_cast<float>(gy) + 0.5f) / kGrid) * 2.0f - 1.0f;
            for (int gx = 0; gx < kGrid; ++gx) {
                float hx = ((static_cast<float>(gx) + 0.5f) / kGrid) * 2.0f - 1.0f;
                int best = 0;
                float bd = 1e9f;
                for (int c = 0; c < kLIPN; ++c) {
                    float dx = disk_lip.pos_x[c] - hx;
                    float dy = disk_lip.pos_y[c] - hy;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bd) { bd = d2; best = c; }
                }
                lip_grid_[gy * kGrid + gx] = static_cast<uint16_t>(best);
            }
        }
    }
};

} // namespace b4v1
