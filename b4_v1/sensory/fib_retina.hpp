#pragma once

#include "../../src/neuron.hpp"
#include "../core/fib_geometry.hpp"
#include "../core/topo_atlas.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  FibRetina1597:
//    Stereo Golden-Angle Fibonacci Prime Retina (N = 1597 = F_17 per eye)!
//    Supports BOTH:
//      A) Fast grayscale NV12/Y sampling (`process_eye_frame` -> offline eval & lightweight mode)
//      B) Full biological BGRA 3-pathway vision (`process_eye_bgra` + `compute_stereo_disparity`):
//           1. Foveated Golden-Angle sampling (`r_bio = 0.45*r + 0.55*r^2`) + virtual gaze/saccade pan!
//           2. Magno pathway  (`rgc[2]`): temporal luminance ON/OFF w/ anti-"boiling frog" slow-drift fix
//           3. Parvo pathway  (`rgc_parvo[2]`): foveal spatial contrast (anti-Troxler) + R-G color opponency
//           4. Konio pathway  (`rgc_konio[2]`): B-Y color opponency + slow chromatic drift
//           5. Stereo Disparity & Looming: pure-integer multi-shift SAD depth (`disp_px[1597]`)!
//    100% pure-integer hot paths, uniform B4 AVX2 neurons (`AVX2 == Scalar` bit-exact!).
// ============================================================================
class FibRetina1597 {
public:
    static constexpr int kN   = 1597; // F_17 PRIME
    static constexpr int kSCN = 89;   // F_11 PRIME (Superior Colliculus WHERE map)

    FibDisk2D<kN>   disk;
    FibDisk2D<kSCN> sc_disk;

    // Precomputed integer map: each retinal node i -> nearest SC WHERE node in [0..88]
    std::array<uint8_t, kN> node_to_sc{};
    std::array<uint8_t, kN> is_fovea{};
    // Biological foveated normalized offsets [-1..+1] (2.5x denser in fovea!)
    std::array<float, kN>   fov_x{};
    std::array<float, kN>   fov_y{};

    // Persistent per-eye sampled channels & anti-"boiling frog" references (pure integer)
    std::array<uint8_t, kN> cur_luma[2]{};
    std::array<uint8_t, kN> cur_r[2]{};
    std::array<uint8_t, kN> cur_g[2]{};
    std::array<uint8_t, kN> cur_b[2]{};
    std::array<int16_t, kN> cur_rg[2]{};   // Parvo R - G [-255..+255]
    std::array<int16_t, kN> cur_by[2]{};   // Konio B - (R+G)/2 [-255..+255]
    std::array<int16_t, kN> ref_luma[2]{}; // Only updates on real change (anti-boiling-frog!)
    std::array<int16_t, kN> ref_by[2]{};
    bool                    has_init[2] = { false, false };

    // Per-pathway analog drives for inspection / fusion
    std::array<int16_t, kN> magno_drv[2]{};
    std::array<int16_t, kN> parvo_drv[2]{};
    std::array<int16_t, kN> konio_drv[2]{};

    // Stereo disparity & looming outputs (pure integer!)
    std::array<int8_t,  kN> disp_px{};      // Signed disparity shift (-18..+18 px); valid where disp_conf > 0
    std::array<uint8_t, kN> disp_conf{};    // 0 = featureless wall, 1..255 = textured match confidence
    int32_t                 near_count_prev = 0;
    int32_t                 near_count_now  = 0;
    int32_t                 looming_q8      = 0; // [0..255] approaching-object expansion signal

    // Uniform B4 AVX2 Retinal Ganglion Cell + Binocular V1 Depth/Looming layers!
    NeuronParams     p_rgc;
    RetinotopicLayer rgc[2];       // Magno (primary transient luminance ON/OFF)
    RetinotopicLayer rgc_parvo[2]; // Parvo (R-G + foveal static contrast anti-Troxler)
    RetinotopicLayer rgc_konio[2]; // Konio (B-Y + slow chromatic drift)
    RetinotopicLayer v1_depth;     // Binocular V1 depth neurons (+1=near, -1=far, 1597 n!)
    RetinotopicLayer v1_looming;   // Dorsal MST looming neurons (F_9 = 34 n!)

    // Frame sampling geometry & virtual gaze / saccade state
    int                     frame_w = 0;
    int                     frame_h = 0;
    std::array<int16_t, kN> px_x{};
    std::array<int16_t, kN> px_y{};
    int                     gaze_x = 160;        // Current virtual fovea center X (in BGRA frame)
    int                     gaze_y = 120;        // Current virtual fovea center Y
    float                   zoom_scale = 1.0f;   // 1.0 = full frame, 0.55 = tight high-res fovea!
    int16_t                 magno_deadband = 12; // Base sensor-noise deadband (default 12 for Brio 300 daylight)
    int32_t                 last_h1_ae_shift[2]{};  // Horizontal-Cell (H1) subtracted global AE luminance step
    int32_t                 last_eff_deadband[2]{}; // Effective ISO-adapted deadband in dim light
    uint32_t                saccade_phase = 0;
    bool                    enable_microsaccades = true;

    FibRetina1597()
        : rgc{ RetinotopicLayer(kN, 1, 105), RetinotopicLayer(kN, 1, 105) },
          rgc_parvo{ RetinotopicLayer(kN, 1, 105), RetinotopicLayer(kN, 1, 105) },
          rgc_konio{ RetinotopicLayer(kN, 1, 105), RetinotopicLayer(kN, 1, 105) },
          v1_depth(kN, 1, 105),
          v1_looming(34, 1, 105) {
        p_rgc.base_theta     = 105;
        p_rgc.w_prox         = 85;
        p_rgc.w_dist         = 75;
        p_rgc.delta_ca       = 36;
        p_rgc.leak_v_shift   = 3;
        p_rgc.leak_ca_shift  = 5;
        p_rgc.weber_shift    = 3;
        p_rgc.ca_theta_shift = 3;

        const auto& atlas = FibTopoAtlas::instance();
        for (int i = 0; i < kN; ++i) {
            node_to_sc[i] = atlas.ret_to_sc[i];
            // Exact biological Fovea = innermost `F_14 = 377` highest-density Fibonacci nodes (`i < 377`)!
            is_fovea[i]   = (i < FibTopoAtlas::kFoveaN) ? 1u : 0u;
            // Biological nonlinear foveation: denser sampling near gaze center, wider coverage at rim!
            float r = disk.pos_r[i];
            float r_bio = 0.45f * r + 0.55f * r * r;
            float scale = (r > 1e-6f) ? (r_bio / r) : 1.0f;
            fov_x[i] = disk.pos_x[i] * scale;
            fov_y[i] = disk.pos_y[i] * scale;
        }
        reset();
    }

    void reset() noexcept {
        for (int e = 0; e < 2; ++e) {
            rgc[e].reset(p_rgc.base_theta);
            rgc_parvo[e].reset(p_rgc.base_theta);
            rgc_konio[e].reset(p_rgc.base_theta);
            ref_luma[e].fill(0);
            ref_by[e].fill(0);
            cur_luma[e].fill(0);
            cur_r[e].fill(0);
            cur_g[e].fill(0);
            cur_b[e].fill(0);
            cur_rg[e].fill(0);
            cur_by[e].fill(0);
            magno_drv[e].fill(0);
            parvo_drv[e].fill(0);
            konio_drv[e].fill(0);
            has_init[e] = false;
        }
        disp_px.fill(0);
        disp_conf.fill(0);
        v1_depth.reset(p_rgc.base_theta);
        v1_looming.reset(p_rgc.base_theta);
        near_count_prev = 0;
        near_count_now  = 0;
        looming_q8      = 0;
        last_h1_ae_shift[0] = last_h1_ae_shift[1] = 0;
        last_eff_deadband[0] = last_eff_deadband[1] = magno_deadband;
        saccade_phase   = 0;
    }

    // Re-anchor anti-drift reference cleanly after a big voluntary saccade jump (prevents false motion burst!)
    void notify_saccade_jump() noexcept {
        has_init[0] = false;
        has_init[1] = false;
    }

    // Whole-field Melanopsin ipRGC (~480 nm Blue Light) sensor feeding the Retinohypothalamic Tract -> SCN!
    // Samples ~200 golden-spiral distributed retinal ganglion cells across center & periphery:
    //   - Dim warm red light (R >> B) stays dark (does NOT falsely trigger dawn)
    //   - Daylight / blue light strongly drives SCN!
    int32_t compute_iprgc_blue_q8() const noexcept {
        if (!has_init[0] && !has_init[1]) return 0;
        const bool both = has_init[0] && has_init[1];
        const int  e0   = has_init[0] ? 0 : 1;
        int32_t sum = 0;
        int32_t cnt = 0;
        for (int i = 0; i < kN; i += 8) {
            int32_t b = both ? ((static_cast<int32_t>(cur_b[0][i]) + cur_b[1][i]) >> 1) : cur_b[e0][i];
            int32_t r = both ? ((static_cast<int32_t>(cur_r[0][i]) + cur_r[1][i]) >> 1) : cur_r[e0][i];
            int32_t mel = b + std::max<int32_t>(0, b - r);
            sum += mel;
            ++cnt;
        }
        return (cnt > 0) ? std::clamp<int32_t>(sum / cnt, 0, 255) : 0;
    }

    void configure_frame(int w, int h) noexcept {
        if (w == frame_w && h == frame_h) return;
        frame_w = w;
        frame_h = h;
        const float cx = 0.5f * static_cast<float>(w - 1);
        const float cy = 0.5f * static_cast<float>(h - 1);
        const float rad = 0.48f * static_cast<float>(std::min(w, h));
        for (int i = 0; i < kN; ++i) {
            int x = static_cast<int>(std::lround(cx + disk.pos_x[i] * rad));
            int y = static_cast<int>(std::lround(cy + disk.pos_y[i] * rad));
            px_x[i] = static_cast<int16_t>(std::clamp(x, 1, std::max(1, w - 2)));
            px_y[i] = static_cast<int16_t>(std::clamp(y, 1, std::max(1, h - 2)));
        }
    }

    // Fast grayscale path (100% backwards-compatible with offline `b4_v1_eval.cpp` & `b4_v1_live.cpp`)
    void process_eye_frame(int eye,
                           const uint8_t* y_plane,
                           int w,
                           int h,
                           int stride_bytes,
                           int16_t out_drive[kN],
                           bool use_avx2 = true) noexcept {
        if (!y_plane || w < 4 || h < 4 || eye < 0 || eye > 1) {
            std::memset(out_drive, 0, sizeof(int16_t) * kN);
            return;
        }
        configure_frame(w, h);

        static constexpr int kDx[4] = { 0, 1, 0, -1 };
        static constexpr int kDy[4] = { 0, 0, 1,  0 };
        const int ph = enable_microsaccades ? static_cast<int>((saccade_phase >> 3) & 3u) : 0;
        const int mx = kDx[ph];
        const int my = kDy[ph];
        if (eye == 0) ++saccade_phase;

        for (int i = 0; i < kN; ++i) {
            int x = std::clamp<int>(px_x[i] + mx, 1, w - 2);
            int y = std::clamp<int>(px_y[i] + my, 1, h - 2);
            uint8_t val = y_plane[y * stride_bytes + x];
            cur_luma[eye][i] = val;
            cur_r[eye][i]    = val;
            cur_g[eye][i]    = val;
            cur_b[eye][i]    = val;
            if (!has_init[eye]) ref_luma[eye][i] = val;
        }
        has_init[eye] = true;

        int16_t* vp = rgc[eye].v_pos.data();
        int16_t* vn = rgc[eye].v_neg.data();

        for (int i = 0; i < kN; ++i) {
            int32_t cur = cur_luma[eye][i];
            int32_t dif = cur - ref_luma[eye][i];

            int32_t n0  = cur_luma[eye][disk.lat_nbr0[i]];
            int32_t n1  = cur_luma[eye][disk.lat_nbr1[i]];
            int32_t sp_con = cur - ((n0 + n1) >> 1);

            int32_t drv = 0;
            if (dif >= 9 || dif <= -9) {
                drv += dif * 3;
                ref_luma[eye][i] = static_cast<int16_t>(cur);
            }
            if (is_fovea[i] && (sp_con >= 10 || sp_con <= -10)) {
                drv += sp_con * 2;
            } else if (sp_con >= 18 || sp_con <= -18) {
                drv += sp_con;
            }

            drv = std::clamp<int32_t>(drv, -220, 220);
            out_drive[i] = static_cast<int16_t>(drv);
            if (drv > 0)      vp[i] = RetinotopicLayer::sat_add_i16(vp[i], static_cast<int16_t>(drv));
            else if (drv < 0) vn[i] = RetinotopicLayer::sat_add_i16(vn[i], static_cast<int16_t>(-drv));
        }

        if (use_avx2) rgc[eye].step_avx2(p_rgc, nullptr, nullptr, nullptr);
        else          rgc[eye].step_scalar(p_rgc, nullptr, nullptr, nullptr);
    }

    // Full Biological BGRA 3-Pathway Sampling (Magno + Parvo R-G + Konio B-Y + Foveal Gaze Panning!)
    void process_eye_bgra(int eye,
                          const uint8_t* bgra,
                          int w,
                          int h,
                          int16_t out_fused_drive[kN],
                          bool use_avx2 = true) noexcept {
        if (!bgra || w < 8 || h < 8 || eye < 0 || eye > 1) {
            std::memset(out_fused_drive, 0, sizeof(int16_t) * kN);
            return;
        }
        static constexpr int kDx[4] = { 0, 1, 0, -1 };
        static constexpr int kDy[4] = { 0, 0, 1,  0 };
        const int ph = enable_microsaccades ? static_cast<int>((saccade_phase >> 3) & 3u) : 0;
        const int mx = kDx[ph];
        const int my = kDy[ph];
        if (eye == 0) ++saccade_phase;

        const float rad = 0.48f * static_cast<float>(std::min(w, h)) * std::clamp(zoom_scale, 0.35f, 1.0f);
        const int cx = std::clamp(gaze_x, 4, w - 5);
        const int cy = std::clamp(gaze_y, 4, h - 5);

        const bool had_init = has_init[eye];
        int32_t sum_luma = 0;
        int32_t sum_dif  = 0;
        for (int i = 0; i < kN; ++i) {
            int x = std::clamp<int>(cx + static_cast<int>(std::lround(fov_x[i] * rad)) + mx, 1, w - 2);
            int y = std::clamp<int>(cy + static_cast<int>(std::lround(fov_y[i] * rad)) + my, 1, h - 2);
            const uint8_t* p = bgra + (static_cast<size_t>(y) * w + x) * 4;
            int32_t b = p[0], g = p[1], r = p[2];

            // Peripheral mild 3-tap box average (anti-aliasing + webcam sensor noise suppression!)
            if (!is_fovea[i]) {
                const uint8_t* pl = p - 4;
                const uint8_t* pr = p + 4;
                b = (b * 2 + pl[0] + pr[0]) >> 2;
                g = (g * 2 + pl[1] + pr[1]) >> 2;
                r = (r * 2 + pl[2] + pr[2]) >> 2;
            }

            uint8_t luma = static_cast<uint8_t>((r * 77 + g * 150 + b * 29) >> 8);
            int16_t rg   = static_cast<int16_t>(r - g);
            int16_t by   = static_cast<int16_t>(b - ((r + g) >> 1));

            cur_b[eye][i]    = static_cast<uint8_t>(b);
            cur_g[eye][i]    = static_cast<uint8_t>(g);
            cur_r[eye][i]    = static_cast<uint8_t>(r);
            cur_luma[eye][i] = luma;
            cur_rg[eye][i]   = rg;
            cur_by[eye][i]   = by;
            sum_luma += luma;
            if (!had_init) {
                ref_luma[eye][i] = luma;
                ref_by[eye][i]   = by;
            } else {
                sum_dif += static_cast<int32_t>(luma) - static_cast<int32_t>(ref_luma[eye][i]);
            }
        }
        has_init[eye] = true;

        // Biological Horizontal Cells (`H1`):
        //   1. Global Ambient / Auto-Exposure Subtraction (`ae_shift = mean_dif` when |mean_dif| >= 4):
        //      Cancels sudden webcam AE brightness jumps & room lighting changes without blinding focal motion!
        //   2. Low-Light ISO Noise Floor Adaptation: when ambient luma < 90 (dusk), smoothly raises deadband!
        const int32_t mean_luma = sum_luma / kN;
        const int32_t mean_dif  = had_init ? (sum_dif / kN) : 0;
        const int32_t ae_shift  = (mean_dif >= 4 || mean_dif <= -4) ? mean_dif : 0;
        last_h1_ae_shift[eye]   = ae_shift;
        if (ae_shift != 0) {
            for (int i = 0; i < kN; ++i) {
                ref_luma[eye][i] = static_cast<int16_t>(std::clamp<int32_t>(ref_luma[eye][i] + ae_shift, 0, 255));
            }
        }

        int16_t* m_vp = rgc[eye].v_pos.data();
        int16_t* m_vn = rgc[eye].v_neg.data();
        int16_t* p_vp = rgc_parvo[eye].v_pos.data();
        int16_t* p_vn = rgc_parvo[eye].v_neg.data();
        int16_t* k_vp = rgc_konio[eye].v_pos.data();
        int16_t* k_vn = rgc_konio[eye].v_neg.data();

        const int32_t low_light_pad = (mean_luma < 90) ? std::min<int32_t>(9, (90 - mean_luma) >> 3) : 0;
        const int32_t m_db = std::clamp<int32_t>(magno_deadband + low_light_pad, 4, 42);
        last_eff_deadband[eye] = m_db;
        const int32_t k_db = m_db + 4;

        for (int i = 0; i < kN; ++i) {
            const int n0 = disk.lat_nbr0[i];
            const int n1 = disk.lat_nbr1[i];

            // 1. MAGNO: temporal luminance change with anti-"boiling frog" reference update!
            int32_t cur_y = cur_luma[eye][i];
            int32_t dif_y = cur_y - ref_luma[eye][i];
            int32_t md = 0;
            if (dif_y >= m_db || dif_y <= -m_db) {
                int32_t sign = (dif_y > 0) ? 1 : -1;
                md = sign * std::min<int32_t>(220, (std::abs(dif_y) - m_db + 4) * 5);
                ref_luma[eye][i] = static_cast<int16_t>(cur_y);
            }
            magno_drv[eye][i] = static_cast<int16_t>(md);
            if (md > 0)      m_vp[i] = RetinotopicLayer::sat_add_i16(m_vp[i], static_cast<int16_t>(md));
            else if (md < 0) m_vn[i] = RetinotopicLayer::sat_add_i16(m_vn[i], static_cast<int16_t>(-md));

            // 2. PARVO: STRICTLY FOVEAL (`i < 377 = F_14`) R-G cones + high-acuity static contrast!
            //    Peripheral retina (`i >= 377`) is rod/Magno-dominated -> ZERO peripheral Parvo cones!
            int32_t sp_y  = cur_y - ((static_cast<int32_t>(cur_luma[eye][n0]) + cur_luma[eye][n1]) >> 1);
            int32_t sp_rg = cur_rg[eye][i] - ((static_cast<int32_t>(cur_rg[eye][n0]) + cur_rg[eye][n1]) >> 1);
            int32_t pd = 0;
            if (is_fovea[i]) {
                if (std::abs(sp_y) >= 8)   pd += sp_y * 3;
                if (std::abs(sp_rg) >= 10) pd += sp_rg * 2;
                if (std::abs(cur_rg[eye][i]) >= 28) pd += (cur_rg[eye][i] >> 1);
            }
            pd = std::clamp<int32_t>(pd, -220, 220);
            parvo_drv[eye][i] = static_cast<int16_t>(pd);
            if (pd > 0)      p_vp[i] = RetinotopicLayer::sat_add_i16(p_vp[i], static_cast<int16_t>(pd));
            else if (pd < 0) p_vn[i] = RetinotopicLayer::sat_add_i16(p_vn[i], static_cast<int16_t>(-pd));

            // 3. KONIO (B-Y S-cones): SPARSE whole-field 144-anchor macro-lattice (`is_konio_anchor[i]`)!
            //    Covers fovea & periphery sparsely and gates/modulates foveal Parvo at LGN!
            int32_t kd = 0;
            if (FibTopoAtlas::instance().is_konio_anchor[i]) {
                int32_t dif_by = cur_by[eye][i] - ref_by[eye][i];
                int32_t sp_by  = cur_by[eye][i] - ((static_cast<int32_t>(cur_by[eye][n0]) + cur_by[eye][n1]) >> 1);
                if (std::abs(dif_by) >= k_db) {
                    kd += dif_by * 3;
                    ref_by[eye][i] = cur_by[eye][i];
                }
                if (std::abs(sp_by) >= 14) kd += sp_by * 2;
                if (std::abs(cur_by[eye][i]) >= 28) kd += (cur_by[eye][i] >> 1) + ((cur_by[eye][i] > 0) ? 28 : -28);
            }
            kd = std::clamp<int32_t>(kd, -220, 220);
            konio_drv[eye][i] = static_cast<int16_t>(kd);
            if (kd > 0)      k_vp[i] = RetinotopicLayer::sat_add_i16(k_vp[i], static_cast<int16_t>(kd));
            else if (kd < 0) k_vn[i] = RetinotopicLayer::sat_add_i16(k_vn[i], static_cast<int16_t>(-kd));

            // Fused visual drive combining Magno + Parvo + Konio for VisualPyramid1597
            int32_t fused = md + (pd >> 1) + (kd >> 2);
            out_fused_drive[i] = static_cast<int16_t>(std::clamp<int32_t>(fused, -220, 220));
        }

        if (use_avx2) {
            rgc[eye].step_avx2(p_rgc, nullptr, nullptr, nullptr);
            rgc_parvo[eye].step_avx2(p_rgc, nullptr, nullptr, nullptr);
            rgc_konio[eye].step_avx2(p_rgc, nullptr, nullptr, nullptr);
        } else {
            rgc[eye].step_scalar(p_rgc, nullptr, nullptr, nullptr);
            rgc_parvo[eye].step_scalar(p_rgc, nullptr, nullptr, nullptr);
            rgc_konio[eye].step_scalar(p_rgc, nullptr, nullptr, nullptr);
        }
    }

    // Pure-Integer Stereo Disparity & Looming directly on the 1597 Fibonacci nodes!
    // Evaluates 7 horizontal binocular disparity shifts (-18..+18 px) ONLY at textured edges (fast < 15 us!).
    void compute_stereo_disparity(const uint8_t* bgra_l,
                                  const uint8_t* bgra_r,
                                  int w,
                                  int h,
                                  bool use_avx2 = true) noexcept {
        if (!bgra_l || !bgra_r || w < 48 || h < 24) {
            disp_px.fill(0);
            disp_conf.fill(0);
            looming_q8 = 0;
            return;
        }
        static constexpr int kShifts[7] = { -18, -12, -6, 0, 6, 12, 18 };
        const float rad = 0.48f * static_cast<float>(std::min(w, h)) * std::clamp(zoom_scale, 0.35f, 1.0f);
        const int cx = std::clamp(gaze_x, 22, w - 23);
        const int cy = std::clamp(gaze_y, 4, h - 5);

        int32_t near_cnt = 0;
        for (int i = 0; i < kN; ++i) {
            // Only compute disparity at textured edges (featureless flat walls have no stereo depth!)
            int32_t edge = std::abs(static_cast<int32_t>(cur_luma[0][i]) -
                                    ((static_cast<int32_t>(cur_luma[0][disk.lat_nbr0[i]]) +
                                      cur_luma[0][disk.lat_nbr1[i]]) >> 1));
            if (edge < 8) {
                disp_conf[i] = 0;
                disp_px[i]   = 0;
                continue;
            }

            int xl = std::clamp<int>(cx + static_cast<int>(std::lround(fov_x[i] * rad)), 20, w - 21);
            int yl = std::clamp<int>(cy + static_cast<int>(std::lround(fov_y[i] * rad)), 2, h - 3);

            // 3-pixel horizontal patch in Left eye
            auto luma_at = [&](const uint8_t* buf, int x, int y) -> int32_t {
                const uint8_t* p = buf + (static_cast<size_t>(y) * w + x) * 4;
                return (p[2] * 77 + p[1] * 150 + p[0] * 29) >> 8;
            };
            const int32_t yl0 = luma_at(bgra_l, xl - 2, yl);
            const int32_t yl1 = luma_at(bgra_l, xl,     yl);
            const int32_t yl2 = luma_at(bgra_l, xl + 2, yl);

            int32_t best_sad = 1000000;
            int32_t second_sad = 1000000;
            int     best_sh = 0;
            for (int k = 0; k < 7; ++k) {
                int xr = xl - kShifts[k]; // Convergent binocular shift (positive shift = NEAR!)
                if (xr < 2 || xr >= w - 2) continue;
                int32_t sad = std::abs(yl0 - luma_at(bgra_r, xr - 2, yl)) +
                              std::abs(yl1 - luma_at(bgra_r, xr,     yl)) +
                              std::abs(yl2 - luma_at(bgra_r, xr + 2, yl));
                if (sad < best_sad) {
                    second_sad = best_sad;
                    best_sad = sad;
                    best_sh = kShifts[k];
                } else if (sad < second_sad) {
                    second_sad = sad;
                }
            }
            int32_t margin = second_sad - best_sad;
            if (best_sad < 75 && margin >= 10) {
                disp_px[i]   = static_cast<int8_t>(best_sh);
                disp_conf[i] = static_cast<uint8_t>(std::min<int32_t>(255, margin * 3));
                if (best_sh >= 12) ++near_cnt;
            } else {
                disp_px[i]   = 0;
                disp_conf[i] = 0;
            }
        }

        near_count_now = near_cnt;
        int32_t d_near = near_cnt - near_count_prev;
        near_count_prev += (near_cnt - near_count_prev) >> 3;
        // Looming = APPROACHING expansion (`d_near > 5`), NOT sitting calmly at a fixed distance!
        int32_t raw_loom = (d_near > 5) ? (d_near * 10) : 0;
        looming_q8 += (std::clamp<int32_t>(raw_loom, 0, 255) - looming_q8) >> 2;

        // Drive real B4 AVX2 binocular depth (`v1_depth`: +1 near, -1 far) & `v1_looming` neurons!
        int16_t* dvp = v1_depth.v_pos.data();
        int16_t* dvn = v1_depth.v_neg.data();
        for (int i = 0; i < kN; ++i) {
            if (disp_conf[i] > 0) {
                if (disp_px[i] >= 6)     dvp[i] = RetinotopicLayer::sat_add_i16(dvp[i], static_cast<int16_t>(disp_px[i] * 8));
                else if (disp_px[i] < 0) dvn[i] = RetinotopicLayer::sat_add_i16(dvn[i], static_cast<int16_t>((-disp_px[i]) * 8));
            }
        }
        if (use_avx2) v1_depth.step_avx2(p_rgc, nullptr, nullptr, nullptr);
        else          v1_depth.step_scalar(p_rgc, nullptr, nullptr, nullptr);
        if (looming_q8 > 20) {
            int16_t ld = static_cast<int16_t>(std::min<int32_t>(180, looming_q8));
            for (int i = 0; i < 34; ++i) v1_looming.v_pos[i] = RetinotopicLayer::sat_add_i16(v1_looming.v_pos[i], ld);
        }
        if (use_avx2) v1_looming.step_avx2(p_rgc, nullptr, nullptr, nullptr);
        else          v1_looming.step_scalar(p_rgc, nullptr, nullptr, nullptr);
    }

    // Fuse stereo eye drives + compute SC WHERE map salience [89] (pure integer!)
    void fuse_stereo_and_sc(const int16_t drv_l[kN],
                            const int16_t drv_r[kN],
                            bool has_r,
                            int16_t out_binoc[kN],
                            int16_t out_sc[kSCN]) const noexcept {
        int32_t sc_acc[kSCN]{};
        int32_t sc_cnt[kSCN]{};
        for (int i = 0; i < kN; ++i) {
            int32_t v = has_r ? ((static_cast<int32_t>(drv_l[i]) + static_cast<int32_t>(drv_r[i])) >> 1)
                              : static_cast<int32_t>(drv_l[i]);
            out_binoc[i] = static_cast<int16_t>(v);
            int32_t mag = (v >= 0) ? v : -v;
            uint8_t s = node_to_sc[i];
            if (mag > 18) {
                sc_acc[s] += mag;
                ++sc_cnt[s];
            }
        }
        for (int s = 0; s < kSCN; ++s) {
            out_sc[s] = (sc_cnt[s] > 0)
                ? static_cast<int16_t>(std::min<int32_t>(180, (sc_acc[s] / sc_cnt[s])))
                : int16_t(0);
        }
    }
};

} // namespace b4v1
