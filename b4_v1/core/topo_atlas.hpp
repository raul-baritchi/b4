#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  FibTopoAtlas:
//    Single Unified Fibonacci Topographic Coordinate System across EVERY visual,
//    thalamic, subcortical, and neocortical layer in B4 v1.0!
//    Eliminates ALL arbitrary modulo (`i % 233`, `i & 255`, `i % 34`, `(i*5)&7`)
//    so every closed cortico-thalamic and inter-areal feedback loop closes back
//    onto the EXACT SAME spatial `(pos_x, pos_y)` coordinate!
//
//    Fibonacci Hierarchy:
//      - Retina / LGN / TRN_vis : `F_17 = 1597` PRIME (inner `0..376` = exact circular Fovea `F_14 = 377`!)
//      - KonioKernel            : `F_12 = 144`  sparse whole-field B-Y macro-lattice
//      - V2 / MT / V4 / Hemi    : `F_13 = 233`  PRIME cortical disk
//      - Superior Colliculus    : `F_11 = 89`   PRIME WHERE map
//      - Mediodorsal Thalamus   : `F_9  = 34`   System II macro-sectors
//      - Neocortex 6L Macros    : `16 × 16 = 256` (Left Hemi `mu=0..7` = Right Field `x>=0`;
//                                                   Right Hemi `mu=8..15` = Left Field `x<0`)
// ============================================================================
struct FibTopoAtlas {
    static constexpr int kRetN     = 1597; // F_17 PRIME
    static constexpr int kFoveaN   = 377;  // F_14 exact central foveal nodes (`i = 0..376`!)
    static constexpr int kFoveolaN = 34;   // F_9  exact tritanopic pure-Parvo foveola (`i = 0..33`, zero Konio!)
    static constexpr int kKonioN   = 144;  // F_12 sparse whole-field Konio B-Y lattice (rhombus cores!)
    static constexpr int kV2N      = 233;  // F_13 PRIME cortical disk (PyrVis L4, V2, Hemi L/R, FEF)
    static constexpr int kSCN      = 89;   // F_11 PRIME Superior Colliculus
    static constexpr int kMDN      = 34;   // F_9  Mediodorsal Thalamus / ACC sectors
    static constexpr int kMacroN   = 256;  // 16 x 16 ScalableNeocortex6L macro-columns

    FibDisk2D<kRetN>   disk_ret;
    FibDisk2D<kKonioN> disk_konio;
    FibDisk2D<kV2N>    disk_v2;
    FibDisk2D<kSCN>    disk_sc;
    FibDisk2D<kMDN>    disk_md;

    // Exact inverse-consistent spatial index maps (precomputed ONCE, zero runtime trig!)
    std::array<uint8_t,  kRetN>   ret_to_v2{};         // 1597 -> nearest 233 node
    std::array<uint8_t,  kRetN>   ret_to_sc{};         // 1597 -> nearest 89 SC node
    std::array<uint8_t,  kRetN>   ret_to_md{};         // 1597 -> nearest 34 MD hub
    std::array<uint8_t,  kRetN>   ret_to_konio{};      // 1597 -> nearest 144 Konio anchor
    std::array<uint8_t,  kRetN>   ret_to_macro{};      // 1597 -> exact 16x16 macro-column (chiasm-aligned!)
    std::array<uint8_t,  kRetN>   is_konio_anchor{};   // 1 on the 144 retinal nodes closest to Konio lattice
    std::array<uint16_t, kKonioN> konio_to_ret{};      // 144  -> exact retinal center node in [0..1596]
    std::array<uint8_t,  kKonioN> konio_to_v2{};       // 144  -> exact V2/V4/L5 node in [0..232] (LGN->V4 bypass!)
    std::array<uint8_t,  kKonioN> konio_to_macro{};    // 144  -> exact 6L L1 Umbrella macro-column in [0..255]!
    std::array<uint8_t,  kV2N>    v2_to_md{};          // 233  -> nearest 34 MD hub
    std::array<uint8_t,  kV2N>    v2_to_sc{};          // 233  -> nearest 89 SC node (Corticotectal V2/V4 -> SC!)
    std::array<uint8_t,  kV2N>    v2_to_macro_L{};     // 233  -> Left Hemi macro-column (`mu=0..7`)
    std::array<uint8_t,  kV2N>    v2_to_macro_R{};     // 233  -> Right Hemi macro-column (`mu=8..15`)
    std::array<uint16_t, kV2N>    v2_to_ret_center{};  // 233  -> exact retinal center node

    // 4-orientation Fibonacci parastichy opponent pairs for the `377` foveal V1 L4 simple cells
    // (0 = 0 deg H, 1 = 45 deg /, 2 = 90 deg V, 3 = 135 deg \)
    std::array<uint16_t, kFoveaN> fov_orient_pos[4]{};
    std::array<uint16_t, kFoveaN> fov_orient_neg[4]{};

    // Retinal local surround neighbors for canonical L6 center-excite / surround-inhibit TRN loop
    std::array<uint16_t, kRetN>   ret_surr_a{};
    std::array<uint16_t, kRetN>   ret_surr_b{};

    // Extrafoveolar Visual Rhombus CSR: each extrafoveolar Konio nucleus `k` owns a local crown
    // of surrounding Parvo satellites (`i in [kFoveolaN..kFoveaN-1]`), while the central Foveola
    // (`i < kFoveolaN = 34`) remains pure high-acuity Parvo (human tritanopic foveola)!
    std::array<uint8_t,  kFoveaN>     is_foveola{};        // 1 for i < 34 (pure Parvo), 0 for extrafoveolar rhombus satellites
    std::array<uint16_t, kKonioN + 1> rhomb_sat_off{};     // CSR offsets into `rhomb_sat_idx`
    std::array<uint16_t, kFoveaN>     rhomb_sat_idx{};     // Owned extrafoveolar Parvo satellite indices
    int                               rhomb_active_cores = 0; // Count of extrafoveolar Konio cores owning >= 1 satellite

    static const FibTopoAtlas& instance() {
        static const FibTopoAtlas atlas;
        return atlas;
    }

    static inline uint8_t xy_to_chiasm_macro(float x, float y, int force_hemi = -1) noexcept {
        // Optic Chiasm exact mapping onto ScalableNeocortex6L `16 x 16` macro-columns:
        //   - Left  Hemisphere (`mu = 0..7`)  <- Right Visual Hemifield (`x >= 0`), fovea near midline `mu = 7`!
        //   - Right Hemisphere (`mu = 8..15`) <- Left  Visual Hemifield (`x <  0`), fovea near midline `mu = 8`!
        int hemi = (force_hemi >= 0) ? force_hemi : ((x >= 0.0f) ? 0 : 1);
        int mv = std::clamp(static_cast<int>(std::lround((y + 1.0f) * 7.5f)), 0, 15);
        int mu = 0;
        if (hemi == 0) {
            // Left Hemisphere: x in [0..1] -> mu in [7..0] (fovea x=0 at midline mu=7, periphery at mu=0!)
            float ax = std::clamp(x, 0.0f, 1.0f);
            mu = std::clamp(7 - static_cast<int>(std::lround(ax * 7.0f)), 0, 7);
        } else {
            // Right Hemisphere: x in [-1..0] -> mu in [15..8] (fovea x=0 at midline mu=8, periphery at mu=15!)
            float ax = std::clamp(-x, 0.0f, 1.0f);
            mu = std::clamp(8 + static_cast<int>(std::lround(ax * 7.0f)), 8, 15);
        }
        return static_cast<uint8_t>(mv * 16 + mu);
    }

private:
    FibTopoAtlas() {
        for (int i = 0; i < kRetN; ++i) {
            float x = disk_ret.pos_x[i];
            float y = disk_ret.pos_y[i];
            ret_to_v2[i]    = static_cast<uint8_t>(disk_v2.nearest(x, y));
            ret_to_sc[i]    = static_cast<uint8_t>(disk_sc.nearest(x, y));
            ret_to_md[i]    = static_cast<uint8_t>(disk_md.nearest(x, y));
            ret_to_konio[i] = static_cast<uint8_t>(disk_konio.nearest(x, y));
            ret_to_macro[i] = xy_to_chiasm_macro(x, y);
            ret_surr_a[i]   = disk_ret.lat_nbr0[i];
            ret_surr_b[i]   = disk_ret.lat_nbr1[i];
        }
        is_konio_anchor.fill(0);
        for (int k = 0; k < kKonioN; ++k) {
            float kx = disk_konio.pos_x[k];
            float ky = disk_konio.pos_y[k];
            int rn = disk_ret.nearest(kx, ky);
            konio_to_ret[k]   = static_cast<uint16_t>(rn);
            konio_to_v2[k]    = static_cast<uint8_t>(disk_v2.nearest(kx, ky));
            konio_to_macro[k] = xy_to_chiasm_macro(kx, ky);
            is_konio_anchor[rn] = 1;
        }
        for (int j = 0; j < kV2N; ++j) {
            float x = disk_v2.pos_x[j];
            float y = disk_v2.pos_y[j];
            v2_to_md[j]         = static_cast<uint8_t>(disk_md.nearest(x, y));
            v2_to_sc[j]         = static_cast<uint8_t>(disk_sc.nearest(x, y));
            v2_to_macro_L[j]    = xy_to_chiasm_macro(x, y, 0);
            v2_to_macro_R[j]    = xy_to_chiasm_macro(x, y, 1);
            v2_to_ret_center[j] = static_cast<uint16_t>(disk_ret.nearest(x, y));
        }

        // Exact 4-orientation Fibonacci parastichy opponent neighbors for foveal `0..376` nodes!
        static constexpr float kGX[4] = {  0.0f,       -0.70710678f, -1.0f,  0.70710678f };
        static constexpr float kGY[4] = { -1.0f,       -0.70710678f,  0.0f, -0.70710678f };
        for (int i = 0; i < kFoveaN; ++i) {
            float xi = disk_ret.pos_x[i];
            float yi = disk_ret.pos_y[i];
            float bp[4] = { -1e9f, -1e9f, -1e9f, -1e9f };
            float bn[4] = { -1e9f, -1e9f, -1e9f, -1e9f };
            for (int o = 0; o < 4; ++o) {
                fov_orient_pos[o][i] = static_cast<uint16_t>(i);
                fov_orient_neg[o][i] = static_cast<uint16_t>(i);
            }
            // Search local ring (first 520 nodes cleanly surround all 377 foveal nodes!)
            for (int j = 0; j < 520; ++j) {
                if (j == i) continue;
                float dx = disk_ret.pos_x[j] - xi;
                float dy = disk_ret.pos_y[j] - yi;
                float d2 = dx * dx + dy * dy;
                if (d2 < 1e-6f || d2 > 0.025f) continue;
                float d = std::sqrt(d2);
                float ux = dx / d, uy = dy / d;
                for (int o = 0; o < 4; ++o) {
                    float par  = ux * kGX[o] + uy * kGY[o];
                    float perp = std::abs(-ux * kGY[o] + uy * kGX[o]);
                    float sp   = par - 2.5f * perp - 1.5f * d;
                    float sn   = -par - 2.5f * perp - 1.5f * d;
                    if (par > 0.65f && sp > bp[o])  { bp[o] = sp; fov_orient_pos[o][i] = static_cast<uint16_t>(j); }
                    if (-par > 0.65f && sn > bn[o]) { bn[o] = sn; fov_orient_neg[o][i] = static_cast<uint16_t>(j); }
                }
            }
        }

        // Build Extrafoveolar Visual Rhombus CSR (`1 Konio core + crown of Parvo satellites`, excluding foveola `0..33`!)
        is_foveola.fill(0);
        rhomb_sat_off.fill(0);
        rhomb_sat_idx.fill(0);
        for (int i = 0; i < kFoveaN; ++i) {
            if (i < kFoveolaN) {
                is_foveola[i] = 1;
            } else {
                // Reassign any extrafoveolar Parvo cell whose nearest Konio was inside the foveola to nearest extrafoveolar Konio!
                int best_k = ret_to_konio[i];
                if (disk_konio.pos_r[best_k] < 0.14f) {
                    float xi = disk_ret.pos_x[i], yi = disk_ret.pos_y[i];
                    float best_d2 = 1e9f;
                    for (int k = 0; k < kKonioN; ++k) {
                        if (disk_konio.pos_r[k] < 0.14f) continue;
                        float dx = disk_konio.pos_x[k] - xi;
                        float dy = disk_konio.pos_y[k] - yi;
                        float d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; best_k = k; }
                    }
                    ret_to_konio[i] = static_cast<uint8_t>(best_k);
                }
                ++rhomb_sat_off[static_cast<size_t>(best_k) + 1];
            }
        }
        rhomb_active_cores = 0;
        for (int k = 0; k < kKonioN; ++k) {
            if (rhomb_sat_off[static_cast<size_t>(k) + 1] > 0) ++rhomb_active_cores;
            rhomb_sat_off[static_cast<size_t>(k) + 1] =
                static_cast<uint16_t>(rhomb_sat_off[static_cast<size_t>(k) + 1] + rhomb_sat_off[static_cast<size_t>(k)]);
        }
        std::array<uint16_t, kKonioN> cur_off{};
        for (int k = 0; k < kKonioN; ++k) cur_off[k] = rhomb_sat_off[k];
        for (int i = kFoveolaN; i < kFoveaN; ++i) {
            uint8_t k = ret_to_konio[i];
            rhomb_sat_idx[cur_off[k]++] = static_cast<uint16_t>(i);
        }
    }
};

// ============================================================================
//  VisualThalamoV1 (`8,417` uniform B4 AVX2 neurons!):
//    True Biological Lateral Geniculate Nucleus (`LGN`) + Konio->Parvo Control
//    + `4x` Foveal Cortical Magnification (`V1 L4` orientation columns)
//    + Retinotopic `V1 L6` Center-Excite / Surround-Inhibit Cortico-Thalamic Feedback!
//      1. `lgn_magno_L / R` (`2 × 1597 = 3,194 n`): Ocular-segregated LGN Magno relays
//      2. `konio_kernel`    (`144 n = F_12`)      : Sparse whole-field B-Y Konio macro-lattice
//                                                   that GATES & MODULATES `lgn_parvo_rg`!
//      3. `lgn_parvo_rg`    (`377 n = F_14`)      : Strictly FOVEAL Parvo R-G relay (0 peripheral cones!),
//                                                   controlled by `konio_kernel` + `TRN_vis` spotlight!
//      4. `v1_bino_l4`      (`1597 n`)            : Binocular V1 L4C relay (1:1 index-aligned!)
//      5. `v1_fov_orient[4]`(`4 × 377 = 1,508 n`) : 4x Foveal Cortical Magnification (0/45/90/135 deg)
//      6. `v1_l6_fb`        (`1597 n`)            : Retinotopic V1 L6 CT feedback (exact 1:1 to LGN/TRN!)
// ============================================================================
class VisualThalamoV1 {
public:
    static constexpr int kRetN     = FibTopoAtlas::kRetN;     // 1597
    static constexpr int kFoveaN   = FibTopoAtlas::kFoveaN;   //  377
    static constexpr int kFoveolaN = FibTopoAtlas::kFoveolaN; //   34 (tritanopic pure-Parvo center!)
    static constexpr int kKonioN   = FibTopoAtlas::kKonioN;   //  144

    NeuronParams p_lgn;
    NeuronParams p_konio;
    NeuronParams p_parvo;
    NeuronParams p_v1;
    NeuronParams p_orient;
    NeuronParams p_rhomb;
    NeuronParams p_l6;

    RetinotopicLayer lgn_magno_L;       // 1597 n
    RetinotopicLayer lgn_magno_R;       // 1597 n
    RetinotopicLayer konio_kernel;      //  144 n (sparse B-Y Konio rhombus cores -> gates extrafoveolar Parvo!)
    RetinotopicLayer lgn_parvo_rg;      //  377 n (0..33 pure-Parvo foveola, 34..376 Konio-gated rhombus satellites!)
    RetinotopicLayer v1_bino_l4;        // 1597 n (binocular V1 L4C)
    RetinotopicLayer v1_fov_orient[4];  // 1508 n (4x Foveal Cortical Magnification: 0, 45, 90, 135 deg!)
    RetinotopicLayer v1_rhomb_blob;     //  144 n (V1 CO Rhombus Blobs: 1 Konio core + crown of Parvo satellites!)
    RetinotopicLayer v1_l6_fb;          // 1597 n (retinotopic V1 L6 CT feedback!)

    bool     enable_konio_parvo_gate = true; // Biological Konio -> extrafoveolar LGN Parvo facilitation/gating!
    int      last_konio_spikes       = 0;
    int      last_lgn_parvo_spikes   = 0;
    int      last_fov_orient_spikes[4]{};
    int      last_rhomb_blob_spikes  = 0;
    int      last_v1_l6_spikes       = 0;

    VisualThalamoV1()
        : lgn_magno_L(kRetN, 1, 95),
          lgn_magno_R(kRetN, 1, 95),
          konio_kernel(kKonioN, 1, 88),
          lgn_parvo_rg(kFoveaN, 1, 96),
          v1_bino_l4(kRetN, 1, 96),
          v1_fov_orient{ RetinotopicLayer(kFoveaN, 1, 88), RetinotopicLayer(kFoveaN, 1, 88),
                         RetinotopicLayer(kFoveaN, 1, 88), RetinotopicLayer(kFoveaN, 1, 88) },
          v1_rhomb_blob(kKonioN, 1, 96),
          v1_l6_fb(kRetN, 1, 102) {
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
        set_p(p_lgn,     95, 80, 45, 36, 3, 5, 3);
        set_p(p_konio,   88, 80,  0, 42, 3, 6, 3); // Slower chromatic/arousal rhombus core
        set_p(p_parvo,   96, 80, 52, 36, 3, 5, 3); // Distal port receives rhombus Konio gating (`w_dist = 52`)!
        set_p(p_v1,      96, 82, 48, 38, 3, 5, 3);
        set_p(p_orient,  88, 78,  0, 38, 2, 5, 3);
        set_p(p_rhomb,   96,  0, 10, 40, 3, 5, 3); // 10*8 = 80 < 96: Bayesian sub-threshold Konio confirmation!
        set_p(p_l6,     102, 80,  0, 46, 4, 6, 3); // Sustained retinotopic L6 CT feedback!

        parvo_pd_.resize(kFoveaN, 0);
        rhomb_pd_.resize(kKonioN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return lgn_magno_L.count + lgn_magno_R.count + konio_kernel.count +
               lgn_parvo_rg.count + v1_bino_l4.count +
               v1_fov_orient[0].count + v1_fov_orient[1].count +
               v1_fov_orient[2].count + v1_fov_orient[3].count +
               v1_rhomb_blob.count + v1_l6_fb.count;
    }

    void reset() noexcept {
        lgn_magno_L.reset(p_lgn.base_theta);
        lgn_magno_R.reset(p_lgn.base_theta);
        konio_kernel.reset(p_konio.base_theta);
        lgn_parvo_rg.reset(p_parvo.base_theta);
        v1_bino_l4.reset(p_v1.base_theta);
        for (int o = 0; o < 4; ++o) {
            v1_fov_orient[o].reset(p_orient.base_theta);
            last_fov_orient_spikes[o] = 0;
        }
        v1_rhomb_blob.reset(p_rhomb.base_theta);
        v1_l6_fb.reset(p_l6.base_theta);
        last_konio_spikes      = 0;
        last_lgn_parvo_spikes  = 0;
        last_rhomb_blob_spikes = 0;
        last_v1_l6_spikes      = 0;
    }

    // Step 1 ms of LGN (Magno L/R + Konio->Parvo) -> Binocular V1 + 4x Foveal Orientations + V1 L6 Feedback!
    //   `ret_mag_l/r[1597]` : Retinal Magno drives (left/right eye)
    //   `ret_parvo_f[377]`  : Strictly FOVEAL Parvo R-G / high-acuity drive (`0..376` ONLY!)
    //   `ret_konio_l[1597]` : Retinal Konio B-Y drive (sampled at the 144 Konio anchors!)
    //   `trn_inh / trn_fac` : 1:1 aligned TRN_vis inhibition & facilitation `[1597]`
    void step(const int16_t* ret_mag_l,
              const int16_t* ret_mag_r,
              const int16_t* ret_parvo_f,
              const int16_t* ret_konio_l,
              const int16_t* trn_inh,
              const int16_t* trn_fac,
              bool           use_avx2 = true) noexcept {
        const auto& atlas = FibTopoAtlas::instance();

        // 1. Sparse Whole-Field KonioKernel (`144` nodes)
        int16_t* kvp = konio_kernel.v_pos.data();
        int16_t* kvn = konio_kernel.v_neg.data();
        if (ret_konio_l) {
            for (int k = 0; k < kKonioN; ++k) {
                int16_t d = ret_konio_l[atlas.konio_to_ret[k]];
                if (d > 0)      kvp[k] = RetinotopicLayer::sat_add_i16(kvp[k], d);
                else if (d < 0) kvn[k] = RetinotopicLayer::sat_add_i16(kvn[k], static_cast<int16_t>(-d));
            }
        }
        if (use_avx2) konio_kernel.step_avx2(p_konio, nullptr, nullptr, nullptr);
        else          konio_kernel.step_scalar(p_konio, nullptr, nullptr, nullptr);

        int k_sp = 0;
        for (int k = 0; k < kKonioN; ++k) if (konio_kernel.spike[k] != 0) ++k_sp;
        last_konio_spikes = k_sp;

        // 2. Ocular-Segregated LGN Magno L & R (`1597` each) w/ 1:1 TRN_vis & V1 L6 Center-Excite!
        int16_t* ml_vp = lgn_magno_L.v_pos.data();
        int16_t* ml_vn = lgn_magno_L.v_neg.data();
        int16_t* mr_vp = lgn_magno_R.v_pos.data();
        int16_t* mr_vn = lgn_magno_R.v_neg.data();
        for (int i = 0; i < kRetN; ++i) {
            int32_t l6_boost = (v1_l6_fb.spike[i] > 0) ? 24 : 0; // Canonical V1 L6 center-excite onto LGN!
            int32_t fac      = trn_fac ? trn_fac[i] : 0;
            int32_t inh      = trn_inh ? trn_inh[i] : 0;
            auto apply_eye = [&](int16_t raw, int16_t* vp, int16_t* vn) {
                if (raw == 0) return;
                int32_t mag = (raw > 0 ? raw : -raw) + l6_boost + fac - inh;
                if (mag <= 0) return;
                int16_t m16 = static_cast<int16_t>(std::min<int32_t>(220, mag));
                if (raw > 0) vp[i] = RetinotopicLayer::sat_add_i16(vp[i], m16);
                else         vn[i] = RetinotopicLayer::sat_add_i16(vn[i], m16);
            };
            if (ret_mag_l) apply_eye(ret_mag_l[i], ml_vp, ml_vn);
            if (ret_mag_r) apply_eye(ret_mag_r[i], mr_vp, mr_vn);
        }
        if (use_avx2) {
            lgn_magno_L.step_avx2(p_lgn, nullptr, nullptr, nullptr);
            lgn_magno_R.step_avx2(p_lgn, nullptr, nullptr, nullptr);
        } else {
            lgn_magno_L.step_scalar(p_lgn, nullptr, nullptr, nullptr);
            lgn_magno_R.step_scalar(p_lgn, nullptr, nullptr, nullptr);
        }

        // 3. Strictly FOVEAL LGN Parvo R-G (`377 n`):
        //    - Central Tritanopic Foveola (`i < 34`, `is_foveola[i] == 1`): pure high-acuity Parvo (zero Konio restraint!)
        //    - Extrafoveolar Visual Rhombuses (`i = 34..376`): each satellite crown is DIRECTLY GATED by its
        //      rhombus's central `konio_kernel[km]` nucleus (`distal port + gain boost` when active, restrained when silent!)
        int16_t* pvp = lgn_parvo_rg.v_pos.data();
        int16_t* pvn = lgn_parvo_rg.v_neg.data();
        int8_t*  ppd = parvo_pd_.data();
        for (int i = 0; i < kFoveaN; ++i) {
            const bool foveola  = (atlas.is_foveola[i] != 0);
            const uint8_t km    = atlas.ret_to_konio[i];
            const bool konio_on = (!foveola && (konio_kernel.spike[km] != 0 || konio_kernel.ca[km] >= 24));
            int16_t raw = ret_parvo_f ? ret_parvo_f[i] : int16_t(0);
            ppd[i] = (enable_konio_parvo_gate && konio_on) ? (raw < 0 ? int8_t(-1) : int8_t(1)) : int8_t(0);
            if (raw != 0) {
                int32_t mag = (raw > 0 ? raw : -raw);
                if (enable_konio_parvo_gate && !foveola) {
                    // Extrafoveolar rhombus Konio spotlight gates its Parvo satellites!
                    mag = konio_on ? (mag + (mag >> 1) + 22) : ((mag * 3) >> 2);
                }
                if (trn_fac) mag += trn_fac[i];
                if (trn_inh) mag -= trn_inh[i];
                if (mag > 0) {
                    int16_t m16 = static_cast<int16_t>(std::min<int32_t>(220, mag));
                    if (raw > 0) pvp[i] = RetinotopicLayer::sat_add_i16(pvp[i], m16);
                    else         pvn[i] = RetinotopicLayer::sat_add_i16(pvn[i], m16);
                }
            }
        }
        if (use_avx2) lgn_parvo_rg.step_avx2(p_parvo, nullptr, nullptr, ppd);
        else          lgn_parvo_rg.step_scalar(p_parvo, nullptr, nullptr, ppd);

        int p_sp = 0;
        for (int i = 0; i < kFoveaN; ++i) if (lgn_parvo_rg.spike[i] != 0) ++p_sp;
        last_lgn_parvo_spikes = p_sp;

        // 4. Binocular V1 L4C (`1597 n`) fusing LGN Magno L+R + Foveal LGN Parvo!
        int16_t* v1p = v1_bino_l4.v_pos.data();
        int16_t* v1n = v1_bino_l4.v_neg.data();
        for (int i = 0; i < kRetN; ++i) {
            int32_t s = static_cast<int32_t>(lgn_magno_L.spike[i]) * 75 +
                        static_cast<int32_t>(lgn_magno_R.spike[i]) * 75;
            if (i < kFoveaN) s += static_cast<int32_t>(lgn_parvo_rg.spike[i]) * 95;
            if (s > 0)      v1p[i] = RetinotopicLayer::sat_add_i16(v1p[i], static_cast<int16_t>(std::min<int32_t>(220, s)));
            else if (s < 0) v1n[i] = RetinotopicLayer::sat_add_i16(v1n[i], static_cast<int16_t>(std::min<int32_t>(220, -s)));
        }
        if (use_avx2) v1_bino_l4.step_avx2(p_v1, nullptr, nullptr, nullptr);
        else          v1_bino_l4.step_scalar(p_v1, nullptr, nullptr, nullptr);

        // 5. `4x` Foveal Cortical Magnification: V1 L4 Orientation Columns (`4 × 377 = 1,508 n`)!
        //    Computes exact Fibonacci parastichy opponent gradients across fused foveal LGN signals!
        int16_t fov_sig[520]{};
        for (int i = 0; i < 520; ++i) {
            int32_t s = (ret_mag_l ? ret_mag_l[i] : 0) + (ret_mag_r ? ret_mag_r[i] : 0);
            if (i < kFoveaN && ret_parvo_f) s += ret_parvo_f[i] * 2;
            fov_sig[i] = static_cast<int16_t>(std::clamp<int32_t>(s >> 1, -240, 240));
        }
        for (int o = 0; o < 4; ++o) {
            int16_t* ovp = v1_fov_orient[o].v_pos.data();
            int16_t* ovn = v1_fov_orient[o].v_neg.data();
            for (int i = 0; i < kFoveaN; ++i) {
                int32_t g = static_cast<int32_t>(fov_sig[atlas.fov_orient_pos[o][i]]) -
                            static_cast<int32_t>(fov_sig[atlas.fov_orient_neg[o][i]]);
                if (g >= 36)       ovp[i] = RetinotopicLayer::sat_add_i16(ovp[i], static_cast<int16_t>(std::min<int32_t>(185, g)));
                else if (g <= -36) ovn[i] = RetinotopicLayer::sat_add_i16(ovn[i], static_cast<int16_t>(std::min<int32_t>(185, -g)));
            }
            if (use_avx2) v1_fov_orient[o].step_avx2(p_orient, nullptr, nullptr, nullptr);
            else          v1_fov_orient[o].step_scalar(p_orient, nullptr, nullptr, nullptr);

            int oc = 0;
            for (int i = 0; i < kFoveaN; ++i) if (v1_fov_orient[o].spike[i] != 0) ++oc;
            last_fov_orient_spikes[o] = oc;
        }

        // 5b. V1 Extrafoveolar CO Rhombus Blobs (`144 n`):
        //     Higher-order local microcircuit fusing each extrafoveolar Konio core (`rhomb_pd_`, Bayesian sub-threshold!)
        //     with its owned crown of surrounding Parvo + Orientation satellites (`atlas.rhomb_sat_off/idx`)!
        int16_t* rvp = v1_rhomb_blob.v_pos.data();
        int8_t*  rpd = rhomb_pd_.data();
        for (int k = 0; k < kKonioN; ++k) {
            const uint16_t s0 = atlas.rhomb_sat_off[k];
            const uint16_t s1 = atlas.rhomb_sat_off[k + 1];
            const bool k_on = (konio_kernel.spike[k] != 0 || konio_kernel.ca[k] >= 24);
            rpd[k] = (s1 > s0 && k_on) ? int8_t(1) : int8_t(0);
            if (s1 <= s0) continue;
            int32_t sat_hits = 0;
            for (uint16_t p = s0; p < s1; ++p) {
                int si = atlas.rhomb_sat_idx[p];
                if (lgn_parvo_rg.spike[si] != 0) sat_hits += 2;
                if (v1_fov_orient[0].spike[si] != 0 || v1_fov_orient[1].spike[si] != 0 ||
                    v1_fov_orient[2].spike[si] != 0 || v1_fov_orient[3].spike[si] != 0) ++sat_hits;
            }
            if (sat_hits > 0) {
                int32_t rdrv = std::min<int32_t>(185, sat_hits * (k_on ? 26 : 9));
                rvp[k] = RetinotopicLayer::sat_add_i16(rvp[k], static_cast<int16_t>(rdrv));
            }
        }
        if (use_avx2) v1_rhomb_blob.step_avx2(p_rhomb, nullptr, nullptr, rpd);
        else          v1_rhomb_blob.step_scalar(p_rhomb, nullptr, nullptr, rpd);
        int rbc = 0;
        for (int k = 0; k < kKonioN; ++k) if (v1_rhomb_blob.spike[k] > 0) ++rbc;
        last_rhomb_blob_spikes = rbc;

        // 6. Retinotopic V1 L6 Cortico-Thalamic Feedback (`1597 n`, 1:1 aligned to LGN & TRN_vis!)
        int16_t* l6p = v1_l6_fb.v_pos.data();
        for (int i = 0; i < kRetN; ++i) {
            int32_t d = (v1_bino_l4.spike[i] != 0) ? 95 : 0;
            if (i < kFoveaN) {
                if (v1_fov_orient[0].spike[i] != 0 || v1_fov_orient[1].spike[i] != 0 ||
                    v1_fov_orient[2].spike[i] != 0 || v1_fov_orient[3].spike[i] != 0) {
                    d += 65;
                }
            }
            if (d > 0) l6p[i] = RetinotopicLayer::sat_add_i16(l6p[i], static_cast<int16_t>(std::min<int32_t>(170, d)));
        }
        if (use_avx2) v1_l6_fb.step_avx2(p_l6, nullptr, nullptr, nullptr);
        else          v1_l6_fb.step_scalar(p_l6, nullptr, nullptr, nullptr);

        int l6c = 0;
        for (int i = 0; i < kRetN; ++i) if (v1_l6_fb.spike[i] > 0) ++l6c;
        last_v1_l6_spikes = l6c;
    }

private:
    AlignedBuffer<int8_t> parvo_pd_;
    AlignedBuffer<int8_t> rhomb_pd_;
};

// ============================================================================
//  VisualHelix34 (`34` uniform B4 AVX2 neurons = `F_9`, 100% pure integer!):
//    Auditory-to-Visual Helical Hologram Transfer (isomorphic 1:1 to `HelicalCochlea`'s
//    `F_oct = 34` octave-invariant chroma basis!):
//      - Separates **Scale / Zoom Carrier** (visual analog of `F0` pitch) from
//        **Scale-Invariant Shape & Topology** (visual analog of vowel formants `tract`!):
//          [0.. 7]: 4x Opponent Relative V1 Orientation Contrast (`Ori[o] - mean(Ori)` ON/OFF!)
//          [8..13]: Topology (Filled vs. Hollow Center `Ring 0`, Compact vs. Wide/Moire Texture)
//          [14..21]: Scale-Centered Radial Envelope aligned to `peak_ring` (`peak + {-2,-1,0,+1}`!)
//          [22..25]: V2 Junction / Corner Density (High/Med/Low) & Diagonal-vs-Cardinal Anisotropy
//          [26..29]: Foveal Opponent Chromaticity (`+R`, `-G`, `+B`, `-Y`)
//          [30..33]: Spatial-Frequency Carrier ("Visual F0": Fine vs. Coarse) & Dynamic Fovea Q-Factor!
//    - Zero hallucinations in silence or uniform blank wall (strictly 0 drive when active contours < 4).
//    - Feeds directly into `DualNautilus.naut_vis` chamber 0 (`34 n`) so Visual Form (`34`) and
//      Auditory Chroma (`34`) meet in the EXACT SAME scale/pitch-invariant `F_9 = 34` space!
// ============================================================================
class VisualHelix34 {
public:
    static constexpr int kN      = 34;   // F_9 — exact 1:1 match with HelicalCochlea F_oct=34 & Nautilus ch0!
    static constexpr int kRings  = 6;    // Log-polar radial rings (0 = Foveola .. 5 = Periphery)
    static constexpr int kRetN   = FibTopoAtlas::kRetN;   // 1597
    static constexpr int kFoveaN = FibTopoAtlas::kFoveaN; // 377

    NeuronParams     p_helix;
    RetinotopicLayer helix_34; // 34 n uniform B4 AVX2!

    // Precomputed pure-integer log-polar ring index [0..5] per retinal node (0 float in hot path!)
    uint8_t ret_ring[kRetN]{};

    // Live pure-integer diagnostics & Dynamic Visual Fovea Q-factor (homolog of auditory MOC!)
    int32_t last_ring_c[kRings]{};
    int32_t last_ori_c[4]{};
    int32_t peak_ring        = 0;
    int32_t foveal_q_boost   = 0; // [0..48]: sharpens static fine foveal contours into PyrVis!
    int     last_spikes      = 0;
    uint64_t total_spikes    = 0;

    VisualHelix34() : helix_34(kN, 1, 92) {
        p_helix.base_theta     = 92;
        p_helix.w_prox         = 0;
        p_helix.w_dist         = 0;
        p_helix.delta_ca       = 38;
        p_helix.leak_v_shift   = 3;
        p_helix.leak_ca_shift  = 5;
        p_helix.weber_shift    = 4;
        p_helix.ca_theta_shift = 3;

        const auto& atlas = FibTopoAtlas::instance();
        for (int r = 0; r < kRetN; ++r) {
            float rad = atlas.disk_ret.pos_r[r];
            uint8_t rg = 5;
            if (rad < 0.14f)      rg = 0;
            else if (rad < 0.24f) rg = 1;
            else if (rad < 0.36f) rg = 2;
            else if (rad < 0.52f) rg = 3;
            else if (rad < 0.72f) rg = 4;
            ret_ring[r] = rg;
        }
        reset();
    }

    size_t total_neurons() const noexcept { return helix_34.count; }

    void reset() noexcept {
        helix_34.reset(p_helix.base_theta);
        std::memset(last_ring_c, 0, sizeof(last_ring_c));
        std::memset(last_ori_c,  0, sizeof(last_ori_c));
        peak_ring      = 0;
        foveal_q_boost = 0;
        last_spikes    = 0;
        total_spikes   = 0;
    }

    // Step 1 ms of pure-integer Log-Polar Scale-Invariant Visual Hologram!
    void step(const VisualThalamoV1& tv1,
              const int8_t*          rgc_parvo_sp,
              const uint16_t*        rgc_parvo_ca,
              const int8_t*          rgc_konio_sp,
              const uint16_t*        rgc_konio_ca,
              const int16_t*         cur_rg,
              const int16_t*         cur_by,
              const int8_t*          v2_junc_sp,
              const uint16_t*        v2_junc_ca,
              int                    v2_n,
              bool                   use_avx2 = true) noexcept {
        int32_t ring_c[kRings]{};
        int32_t tot_ring = 0;
        for (int r = 0; r < kRetN; ++r) {
            bool act = false;
            if (rgc_parvo_sp && rgc_parvo_sp[r] != 0) act = true;
            else if (rgc_parvo_ca && rgc_parvo_ca[r] >= 28) act = true;
            else if (rgc_konio_sp && rgc_konio_sp[r] != 0) act = true;
            else if (rgc_konio_ca && rgc_konio_ca[r] >= 28) act = true;
            if (act) {
                ++ring_c[ret_ring[r]];
                ++tot_ring;
            }
        }

        int32_t ori_c[4]{};
        int32_t tot_ori = 0;
        for (int o = 0; o < 4; ++o) {
            const int8_t*   osp = tv1.v1_fov_orient[o].spike.data();
            const uint16_t* oca = tv1.v1_fov_orient[o].ca.data();
            int32_t cnt = 0;
            for (int f = 0; f < kFoveaN; ++f) {
                if (osp[f] != 0 || oca[f] >= 28) ++cnt;
            }
            ori_c[o] = cnt;
            tot_ori += cnt;
        }

        int32_t junc_c = 0;
        if (v2_junc_sp && v2_junc_ca) {
            for (int i = 0; i < v2_n; ++i) {
                if (v2_junc_sp[i] > 0 || v2_junc_ca[i] >= 24) ++junc_c;
            }
        }

        for (int rg = 0; rg < kRings; ++rg) last_ring_c[rg] = ring_c[rg];
        for (int o = 0; o < 4; ++o)         last_ori_c[o]   = ori_c[o];

        int16_t drv[kN]{};
        if (tot_ring >= 6 || tot_ori >= 12) {
            // 1. [0..7]: Scale-Invariant Opponent Relative Orientation Contrast (`Ori[o] - mean(Ori)` ON/OFF!)
            //    Direct visual analog of `HelicalCochlea`'s `tract_env[i] - global_mean`!
            if (tot_ori >= 12) {
                const int32_t omean = std::max<int32_t>(1, tot_ori >> 2);
                for (int o = 0; o < 4; ++o) {
                    int32_t rel_q8 = ((ori_c[o] - omean) * 256) / omean;
                    if (rel_q8 >= 10) {
                        drv[o * 2] = static_cast<int16_t>(std::min<int32_t>(185, 65 + rel_q8 * 2));
                    } else if (rel_q8 <= -10) {
                        drv[o * 2 + 1] = static_cast<int16_t>(std::min<int32_t>(185, 65 + (-rel_q8) * 2));
                    }
                }
            }

            // 2. [8..13]: Topology — Filled vs. Hollow Center (`Ring 0`) & Compact vs. Wide/Moire Texture!
            const int32_t tr = std::max<int32_t>(1, tot_ring);
            const int32_t r0_q8   = (ring_c[0] * 256) / tr;
            const int32_t r01_q8  = ((ring_c[0] + ring_c[1]) * 256) / tr;
            const int32_t r23_q8  = ((ring_c[2] + ring_c[3]) * 256) / tr;
            const int32_t r45_q8  = ((ring_c[4] + ring_c[5]) * 256) / tr;

            if (r0_q8 >= 18)                         drv[8]  = static_cast<int16_t>(std::min<int32_t>(185, 85 + r0_q8 * 2));  // Filled Center (E, A, Moire)
            else if (r0_q8 <= 6 && tot_ring >= 12)   drv[9]  = 165;                                                             // Hollow Center (O!)
            if (r01_q8 >= 80)                        drv[10] = static_cast<int16_t>(std::min<int32_t>(185, 70 + r01_q8));       // Inner Core (A / tight strokes)
            if (r23_q8 >= 165 && r0_q8 <= 14)        drv[11] = 165;                                                             // Mid-Ring Loop (O!)
            if (r45_q8 >= 24)                        drv[12] = static_cast<int16_t>(std::min<int32_t>(185, 90 + r45_q8 * 2));   // Wide/Moire Texture!
            else if (r45_q8 <= 12 && tot_ring >= 12) drv[13] = 145;                                                             // Compact Isolated Letter!

            // 3. [14..21]: Scale-Centered Relative Radial Envelope (aligned to own `peak_ring`, zoom-invariant!)
            int pk = 0;
            for (int rg = 1; rg < kRings; ++rg) {
                if (ring_c[rg] > ring_c[pk]) pk = rg;
            }
            peak_ring = pk;
            const int32_t pk_val = std::max<int32_t>(1, ring_c[pk]);
            const int32_t pk_sharp_q8 = (pk_val * 256) / tr; // High = single sharp ring (O), Low = multi-bar (E / Moire)
            auto rel_ring_q8 = [&](int off) noexcept -> int32_t {
                int idx = pk + off;
                if (idx < 0 || idx >= kRings) return 0;
                return (ring_c[idx] * 256) / pk_val;
            };
            const int32_t rm2   = rel_ring_q8(-2);
            const int32_t rm1   = rel_ring_q8(-1);
            const int32_t rp1   = rel_ring_q8(+1);
            const int32_t radj  = std::max(rm1, rp1);  // Symmetric adjacent-ring spread (immune to discrete ring boundary!)
            const int32_t rboth = std::min(rm1, rp1);  // Both-sides spread (high for multi-bar E / Moire, 0 for thin ring O!)
            if (rm2 >= 42)   drv[14] = static_cast<int16_t>(std::min<int32_t>(175, 70 + (rm2 >> 1)));
            else             drv[15] = 135;
            if (radj >= 28)  drv[16] = static_cast<int16_t>(std::min<int32_t>(175, 70 + (radj >> 1)));
            else             drv[17] = 135;
            if (rboth >= 36) drv[18] = static_cast<int16_t>(std::min<int32_t>(175, 75 + (rboth >> 1)));
            else             drv[19] = 145;
            if (pk_sharp_q8 >= 152) drv[20] = 165; // Sharp single-ring concentration (O)
            else                    drv[21] = 155; // Distributed multi-ring bars (E, A, Moire)

            // 4. [22..25]: V2 Junction Density & Diagonal-vs-Cardinal Anisotropy
            const int32_t j_q8 = (junc_c * 256) / std::max<int32_t>(1, tot_ori >> 2);
            if (j_q8 >= 48)       drv[22] = 165; // High junctions (E: T/L intersections!)
            else if (j_q8 >= 16)  drv[23] = 150; // Medium junctions (O / Moire)
            else                  drv[24] = 150; // Low junctions (A / smooth contours)
            const int32_t card = ori_c[0] + ori_c[2];
            const int32_t diag = ori_c[1] + ori_c[3];
            if (diag > card + (card >> 4)) drv[25] = 165; // Diagonal-rich (E/X/A corners)

            // 5. [26..29]: Foveal Opponent Chromaticity (`+R`, `-G`, `+B`, `-Y`)
            if (cur_rg && cur_by) {
                int32_t r_cnt = 0, g_cnt = 0, b_cnt = 0, y_cnt = 0;
                for (int f = 0; f < kFoveaN; ++f) {
                    if (cur_rg[f] >= 36)       ++r_cnt;
                    else if (cur_rg[f] <= -36) ++g_cnt;
                    if (cur_by[f] >= 36)       ++b_cnt;
                    else if (cur_by[f] <= -36) ++y_cnt;
                }
                if (r_cnt >= 6) drv[26] = static_cast<int16_t>(std::min<int32_t>(180, 90 + r_cnt * 2));
                if (g_cnt >= 6) drv[27] = static_cast<int16_t>(std::min<int32_t>(180, 90 + g_cnt * 2));
                if (b_cnt >= 6) drv[28] = static_cast<int16_t>(std::min<int32_t>(180, 90 + b_cnt * 2));
                if (y_cnt >= 6) drv[29] = static_cast<int16_t>(std::min<int32_t>(180, 90 + y_cnt * 2));
            }

            // 6. [30..33]: Spatial-Frequency Carrier ("Visual F0": Fine vs. Coarse) & Dynamic Visual Fovea Q!
            if (pk <= 2) drv[30] = 150; // Fine / small scale carrier
            else         drv[31] = 150; // Coarse / large scale carrier
            const bool fine_detail = (r45_q8 <= 20 && (tot_ori >= 24 || junc_c >= 2));
            if (fine_detail) {
                drv[32] = 160; // Sharp Foveal Q mode (reading letters / fine contours)
                foveal_q_boost = 44;
            } else {
                drv[33] = 150; // Broad panoramic scan mode (Moire / wide-field)
                foveal_q_boost = 20;
            }
        } else {
            foveal_q_boost = 0;
        }

        int16_t* hvp = helix_34.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            if (drv[i] > 0) hvp[i] = RetinotopicLayer::sat_add_i16(hvp[i], drv[i]);
        }
        if (use_avx2) helix_34.step_avx2(p_helix, nullptr, nullptr, nullptr);
        else          helix_34.step_scalar(p_helix, nullptr, nullptr, nullptr);

        int sp = 0;
        for (int i = 0; i < kN; ++i) if (helix_34.spike[i] > 0) ++sp;
        last_spikes   = sp;
        total_spikes += static_cast<uint64_t>(sp);
    }
};

} // namespace b4v1
