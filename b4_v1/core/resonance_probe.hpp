#pragma once

#include "../brain/b4_v1_brain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace b4v1 {

// ============================================================================
//  ResonanceProbe:
//    Zero-FFT, pure-integer Spectral & Holographic Resonance Analyzer for B4 v1.0!
//      1. Temporal Tuning (`LagSpectrum`):
//           Measures exact standing-wave oscillation periods (4..83 Hz = lags 12..250 ms)
//           via zero-mean integer lag-autocorrelation + cross-modal phase lag (`V1 <-> A1`,
//           `Naut_Vis <-> Naut_Aud`) across Theta (4-8 Hz), Alpha (9-14 Hz),
//           Beta (15-30 Hz), and Gamma (31-80 Hz)!
//      2. Retinal Spatial-Frequency Hologram (`VisualHologram`):
//           Measures energy across 6 log-polar radial rings (Foveola ultra-fine -> Periphery)
//           x 4 V1 orientations (`0, 45, 90, 135 deg`) + Parvo/Konio/Magno ratio, AND computes
//           the **Auditory-to-Visual Helical Transfer Signature** (scale- & shift-invariant
//           relative-interval spectrum `(delta_log_r, delta_ori)`, directly isomorphic to
//           `HelicalCochlea`'s pitch-invariant `(delta_octave, delta_chroma)`!).
// ============================================================================

struct BandTuningResult {
    std::string name;
    int64_t total_spikes     = 0;
    double  mean_rate_per_ms = 0.0;
    int     peak_lag_ms      = 0;    // Dominant autocorrelation lag [12..250 ms]
    double  peak_hz          = 0.0;  // 1000.0 / peak_lag_ms
    double  peak_coh         = 0.0;  // Normalized autocorrelation [-1..+1] at peak_lag_ms
    double  theta_coh        = 0.0;  // Max positive coherence in  4..8  Hz (lags 125..250 ms)
    double  alpha_coh        = 0.0;  // Max positive coherence in  9..14 Hz (lags  71..111 ms)
    double  beta_coh         = 0.0;  // Max positive coherence in 15..30 Hz (lags  33..66  ms)
    double  gamma_coh        = 0.0;  // Max positive coherence in 31..80 Hz (lags  12..32  ms)
};

struct CrossSyncResult {
    std::string pair_name;
    int    best_lag_ms = 0;   // Lag in [-40..+40 ms] (positive = B follows A)
    double peak_corr   = 0.0; // Normalized zero-mean cross-correlation [-1..+1]
    double zero_corr   = 0.0; // Instantaneous zero-lag correlation
};

struct VisualHologram {
    static constexpr int kRings = 6;   // Log-polar spatial frequency rings (0 = Foveola .. 5 = Periphery)
    static constexpr int kOris  = 4;   // V1 orientations (0, 45, 90, 135 deg)
    static constexpr int kRelN  = 34;  // F_9 = 34-bin Helical Relative-Interval Hologram (isomorphic to F_oct=34!)

    std::array<int64_t, kRings> ring_energy{};        // Raw radial ring energy (log r)
    std::array<int64_t, kOris>  ori_energy{};         // Global V1 orientation spectrum
    std::array<int64_t, kRings * kOris> ring_ori{};   // Full 2D (log_r x ori) retinal matrix
    int64_t parvo_sp = 0;
    int64_t konio_sp = 0;
    int64_t magno_sp = 0;
    int64_t junc_sp  = 0;
    std::array<double, 233> raw_pyr4{};               // Current pyr_vis.lvl[4] profile
    std::array<double, 233> raw_it{};                 // Current vis_hier.it_vwfa profile
    std::array<double, 34>  raw_vhelix{};             // Live B4 `VisualHelix34` (34 uniform B4 AVX2 neurons!)
    std::array<double, 26>  raw_vhelix_shape{};       // Pure scale-invariant shape/topology nodes [0..25] of VisualHelix34
    std::array<double, kRelN> helical_rel{};          // Offline diagnostic relative-interval hologram!
};

class ResonanceProbe {
public:
    // Pure-integer zero-mean lag autocorrelation over [min_lag..max_lag] ms (ZERO FFT!)
    static BandTuningResult analyze_series(const std::string& name,
                                           const std::vector<int32_t>& x,
                                           int min_lag = 12,
                                           int max_lag = 250) {
        BandTuningResult r{};
        r.name = name;
        const int N = static_cast<int>(x.size());
        if (N <= min_lag + 4) return r;

        int64_t sum = 0;
        for (int i = 0; i < N; ++i) sum += x[static_cast<size_t>(i)];
        r.total_spikes     = sum;
        r.mean_rate_per_ms = static_cast<double>(sum) / static_cast<double>(N);

        // Zero-mean scaled integer signal: y[i] = x[i] * N - sum (exact integer, zero rounding!)
        // To keep int64 squares safe for N<=4000 and x<=500, use Q8 centered signal instead:
        const int32_t mean_q8 = static_cast<int32_t>((sum << 8) / N);
        std::vector<int32_t> y(static_cast<size_t>(N), 0);
        int64_t var_num = 0;
        for (int i = 0; i < N; ++i) {
            int32_t v = (x[static_cast<size_t>(i)] << 8) - mean_q8;
            y[static_cast<size_t>(i)] = v;
            var_num += static_cast<int64_t>(v) * static_cast<int64_t>(v);
        }
        if (var_num <= 0) return r;

        const int hi_lag = std::min(max_lag, N / 2);
        double best_c = -2.0;
        int    best_l = 0;
        for (int lag = min_lag; lag <= hi_lag; ++lag) {
            const int cnt = N - lag;
            int64_t dot = 0, e0 = 0, e1 = 0;
            for (int i = 0; i < cnt; ++i) {
                int64_t a = y[static_cast<size_t>(i)];
                int64_t b = y[static_cast<size_t>(i + lag)];
                dot += a * b;
                e0  += a * a;
                e1  += b * b;
            }
            double c = (e0 > 0 && e1 > 0) ? (static_cast<double>(dot) / std::sqrt(static_cast<double>(e0) * static_cast<double>(e1))) : 0.0;
            if (c > best_c) { best_c = c; best_l = lag; }

            if (lag >= 125 && lag <= 250 && c > r.theta_coh) r.theta_coh = c;
            if (lag >=  71 && lag <= 111 && c > r.alpha_coh) r.alpha_coh = c;
            if (lag >=  33 && lag <=  66 && c > r.beta_coh)  r.beta_coh  = c;
            if (lag >=  12 && lag <=  32 && c > r.gamma_coh) r.gamma_coh = c;
        }
        r.peak_lag_ms = best_l;
        r.peak_hz     = (best_l > 0) ? (1000.0 / static_cast<double>(best_l)) : 0.0;
        r.peak_coh    = (best_c > -1.5) ? best_c : 0.0;
        return r;
    }

    // Pure-integer normalized cross-correlation between two spike streams over lags [-max_lag..+max_lag] ms
    static CrossSyncResult analyze_cross(const std::string& pair_name,
                                         const std::vector<int32_t>& a,
                                         const std::vector<int32_t>& b,
                                         int max_lag = 40) {
        CrossSyncResult r{};
        r.pair_name = pair_name;
        const int N = static_cast<int>(std::min(a.size(), b.size()));
        if (N <= max_lag * 2 + 4) return r;

        int64_t sa = 0, sb = 0;
        for (int i = 0; i < N; ++i) { sa += a[static_cast<size_t>(i)]; sb += b[static_cast<size_t>(i)]; }
        const int32_t ma = static_cast<int32_t>((sa << 8) / N);
        const int32_t mb = static_cast<int32_t>((sb << 8) / N);
        std::vector<int32_t> ya(static_cast<size_t>(N)), yb(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            ya[static_cast<size_t>(i)] = (a[static_cast<size_t>(i)] << 8) - ma;
            yb[static_cast<size_t>(i)] = (b[static_cast<size_t>(i)] << 8) - mb;
        }

        double best_c = -2.0;
        int    best_l = 0;
        for (int lag = -max_lag; lag <= max_lag; ++lag) {
            int i0 = std::max(0, -lag);
            int i1 = std::min(N, N - lag);
            int64_t dot = 0, ea = 0, eb = 0;
            for (int i = i0; i < i1; ++i) {
                int64_t va = ya[static_cast<size_t>(i)];
                int64_t vb = yb[static_cast<size_t>(i + lag)];
                dot += va * vb;
                ea  += va * va;
                eb  += vb * vb;
            }
            double c = (ea > 0 && eb > 0) ? (static_cast<double>(dot) / std::sqrt(static_cast<double>(ea) * static_cast<double>(eb))) : 0.0;
            if (lag == 0) r.zero_corr = c;
            if (c > best_c) { best_c = c; best_l = lag; }
        }
        r.best_lag_ms = best_l;
        r.peak_corr   = (best_c > -1.5) ? best_c : 0.0;
        return r;
    }

    template <size_t K>
    static double cosine_sim(const std::array<double, K>& u, const std::array<double, K>& v) noexcept {
        double dot = 0.0, nu = 0.0, nv = 0.0;
        for (size_t i = 0; i < K; ++i) {
            dot += u[i] * v[i];
            nu  += u[i] * u[i];
            nv  += v[i] * v[i];
        }
        return (nu > 1e-9 && nv > 1e-9) ? (dot / std::sqrt(nu * nv)) : 0.0;
    }

    // Draw crisp synthetic colored-outline letter ('E', 'O', 'A') or square Moire pattern into BGRA buffer!
    //   `scale` in [0.5 .. 1.6], `color_id`: 0 = Red outline, 1 = Blue outline, 2 = Black-on-White
    static void draw_stimulus_bgra(std::vector<uint8_t>& bgra,
                                   int W,
                                   int H,
                                   char kind,
                                   double scale = 1.0,
                                   int color_id = 0,
                                   int shift_x = 0,
                                   int shift_y = 0) {
        bgra.assign(static_cast<size_t>(W * H * 4), 0);
        // Clean light neutral room background (B=195, G=195, R=195)
        for (int i = 0; i < W * H; ++i) {
            bgra[static_cast<size_t>(i * 4 + 0)] = 195;
            bgra[static_cast<size_t>(i * 4 + 1)] = 195;
            bgra[static_cast<size_t>(i * 4 + 2)] = 195;
            bgra[static_cast<size_t>(i * 4 + 3)] = 255;
        }
        auto set_fg = [&](int x, int y, uint8_t b, uint8_t g, uint8_t r) {
            if (x < 0 || x >= W || y < 0 || y >= H) return;
            size_t p = static_cast<size_t>((y * W + x) * 4);
            bgra[p + 0] = b; bgra[p + 1] = g; bgra[p + 2] = r; bgra[p + 3] = 255;
        };

        const uint8_t fg_b = (color_id == 1) ? 235 : 25;
        const uint8_t fg_g = 25;
        const uint8_t fg_r = (color_id == 0) ? 235 : 25;
        const int cx = W / 2 + shift_x;
        const int cy = H / 2 + shift_y;

        if (kind == 'M') {
            // Square Moire interference grid (two slightly rotated/pitched square lattices!)
            const int p1 = std::max(4, static_cast<int>(std::lround(7.0 * scale)));
            const int p2 = p1 + 1;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int dx = x - cx, dy = y - cy;
                    if (dx * dx + dy * dy > (W * W) / 5) continue;
                    int rx = (dx * 15 - dy * 2) >> 4;
                    int ry = (dx * 2  + dy * 15) >> 4;
                    bool g1 = ((std::abs(dx) % p1) <= 1) || ((std::abs(dy) % p1) <= 1);
                    bool g2 = ((std::abs(rx) % p2) <= 1) || ((std::abs(ry) % p2) <= 1);
                    if (g1 && g2)      set_fg(x, y, 25, 25, 25);
                    else if (g1 || g2) set_fg(x, y, fg_b, fg_g, fg_r);
                }
            }
            return;
        }

        const int half_h = std::max(8, static_cast<int>(std::lround(18.0 * scale)));
        const int half_w = std::max(6, static_cast<int>(std::lround(13.0 * scale)));
        const int stroke = std::max(2, static_cast<int>(std::lround(3.0  * scale)));

        auto draw_rect = [&](int x0, int y0, int x1, int y1) {
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x)
                    set_fg(x, y, fg_b, fg_g, fg_r);
        };

        if (kind == 'E') {
            draw_rect(cx - half_w, cy - half_h, cx - half_w + stroke, cy + half_h); // Left stem
            draw_rect(cx - half_w, cy - half_h, cx + half_w, cy - half_h + stroke); // Top bar
            draw_rect(cx - half_w, cy - stroke / 2, cx + (half_w * 3) / 4, cy + stroke / 2); // Mid bar
            draw_rect(cx - half_w, cy + half_h - stroke, cx + half_w, cy + half_h); // Bottom bar
        } else if (kind == 'O') {
            for (int y = cy - half_h - 2; y <= cy + half_h + 2; ++y) {
                for (int x = cx - half_w - 2; x <= cx + half_w + 2; ++x) {
                    double nx = static_cast<double>(x - cx) / static_cast<double>(half_w);
                    double ny = static_cast<double>(y - cy) / static_cast<double>(half_h);
                    double d  = std::sqrt(nx * nx + ny * ny);
                    if (d >= 0.68 && d <= 1.05) set_fg(x, y, fg_b, fg_g, fg_r);
                }
            }
        } else if (kind == 'A') {
            for (int y = cy - half_h; y <= cy + half_h; ++y) {
                double u = static_cast<double>(y - (cy - half_h)) / static_cast<double>(std::max(1, 2 * half_h));
                int xl = cx - static_cast<int>(std::lround(u * half_w));
                int xr = cx + static_cast<int>(std::lround(u * half_w));
                draw_rect(xl - stroke / 2, y, xl + stroke / 2, y);
                draw_rect(xr - stroke / 2, y, xr + stroke / 2, y);
            }
            int ybar = cy + half_h / 6;
            draw_rect(cx - (half_w * 6) / 10, ybar - stroke / 2, cx + (half_w * 6) / 10, ybar + stroke / 2);
        }
    }

    // Measure the complete Visual Hologram + Scale-Invariant Helical Transfer Signature over `dur_ms`!
    static VisualHologram capture_visual_hologram(B4v1Brain& brain,
                                                  const std::vector<uint8_t>& bgra,
                                                  int W,
                                                  int H,
                                                  int dur_ms = 120,
                                                  bool use_avx2 = true) {
        VisualHologram h{};
        brain.reset();
        brain.pag.enabled = false;
        brain.enable_learning = false;
        brain.retina.gaze_x = W / 2;
        brain.retina.gaze_y = H / 2;
        HelicalFrame sil{};

        // Map each foveal node r in [0..376] to its log-polar spatial-frequency ring [0..5]
        auto ring_of_r = [](float rad) noexcept -> int {
            if (rad < 0.14f) return 0; // Foveola ultra-fine
            if (rad < 0.24f) return 1;
            if (rad < 0.36f) return 2;
            if (rad < 0.52f) return 3;
            if (rad < 0.72f) return 4;
            return 5;                  // Outer periphery coarse
        };

        for (int t = 0; t < dur_ms; ++t) {
            brain.step_tick_bgra_live(bgra.data(), bgra.data(), W, H, false, sil, 0, false, use_avx2, nullptr);
            if (t < 20) continue; // Skip initial transient

            for (int r = 0; r < B4v1Brain::kVisN; ++r) {
                int rg = ring_of_r(brain.retina.disk.pos_r[r]);
                if (brain.retina.rgc_parvo[0].spike[r] != 0) { ++h.parvo_sp; ++h.ring_energy[static_cast<size_t>(rg)]; }
                if (brain.retina.rgc_konio[0].spike[r] != 0) { ++h.konio_sp; ++h.ring_energy[static_cast<size_t>(rg)]; }
                if (brain.retina.rgc[0].spike[r] != 0)       { ++h.magno_sp; }
            }
            for (int f = 0; f < VisualThalamoV1::kFoveaN; ++f) {
                int rg = ring_of_r(brain.retina.disk.pos_r[f]);
                for (int o = 0; o < VisualHologram::kOris; ++o) {
                    if (brain.thalamo_v1.v1_fov_orient[o].spike[f] != 0) {
                        ++h.ori_energy[static_cast<size_t>(o)];
                        ++h.ring_ori[static_cast<size_t>(rg * VisualHologram::kOris + o)];
                    }
                }
            }
            for (int i = 0; i < B4v1Brain::kWhatN; ++i) {
                if (brain.pyr_vis.lvl[4].spike[i] != 0) h.raw_pyr4[static_cast<size_t>(i)] += 1.0;
                if (brain.vis_hier.it_vwfa.spike[i] > 0) h.raw_it[static_cast<size_t>(i)] += 1.0;
                if (brain.vis_hier.v2_junction.spike[i] > 0) ++h.junc_sp;
            }
            for (int i = 0; i < VisualHelix34::kN; ++i) {
                if (brain.visual_helix.helix_34.spike[i] > 0) {
                    h.raw_vhelix[static_cast<size_t>(i)] += 1.0;
                    if (i < 26) h.raw_vhelix_shape[static_cast<size_t>(i)] += 1.0;
                }
            }
        }

        // Compute the **Auditory-to-Visual Helical Scale-Invariant Hologram (`34` bins = F_9)**:
        //   Directly transfers `HelicalCochlea`'s octave-invariant relative-interval principle to vision!
        //   Instead of absolute ring index `r` (which shifts under zoom `r -> r + dr`), we compute:
        //     - Bins  0.. 3: Normalized global V1 orientation profile (`0, 45, 90, 135 deg`)
        //     - Bins  4..19: Scale-invariant pairwise orientation-difference matrix across relative radial lags
        //                    `dr in {0, +1}`: `sum_r norm(ring_ori[r, o1]) * norm(ring_ori[r + dr, o2])`
        //                    (zoom shifts `r -> r+1`, leaving `(dr, o1, o2)` 100% INVARIANT!)
        //     - Bins 20..25: Normalized radial gradient differences (`ring[r+1] - ring[r]`) sorted by relative peak
        //     - Bins 26..33: Relative orientation ratios + junction/chromatic density (`Parvo / Konio / Junction`)!
        double ro_norm[VisualHologram::kRings][VisualHologram::kOris]{};
        double ro_sum = 1e-9;
        for (int rg = 0; rg < VisualHologram::kRings; ++rg) {
            for (int o = 0; o < VisualHologram::kOris; ++o) {
                ro_norm[rg][o] = static_cast<double>(h.ring_ori[static_cast<size_t>(rg * VisualHologram::kOris + o)]);
                ro_sum += ro_norm[rg][o];
            }
        }
        for (int rg = 0; rg < VisualHologram::kRings; ++rg)
            for (int o = 0; o < VisualHologram::kOris; ++o)
                ro_norm[rg][o] /= ro_sum;

        // Bins 0..3: Global orientation profile (completely scale-invariant!)
        double ori_tot = 1e-9;
        for (int o = 0; o < 4; ++o) ori_tot += static_cast<double>(h.ori_energy[static_cast<size_t>(o)]);
        for (int o = 0; o < 4; ++o) {
            h.helical_rel[static_cast<size_t>(o)] = 2.0 * static_cast<double>(h.ori_energy[static_cast<size_t>(o)]) / ori_tot;
        }
        // Bins 4..19: Exact zoom-invariant relative-lag `(dr=0, dr=1)` orientation co-occurrence hologram!
        //   Bin `4 + o1*4 + o2` sums `ro_norm[r][o1] * (ro_norm[r][o2] + ro_norm[r+1][o2])` over ALL rings `r`!
        for (int o1 = 0; o1 < 4; ++o1) {
            for (int o2 = 0; o2 < 4; ++o2) {
                double acc = 0.0;
                for (int rg = 0; rg < VisualHologram::kRings; ++rg) {
                    acc += ro_norm[rg][o1] * ro_norm[rg][o2];
                    if (rg + 1 < VisualHologram::kRings) acc += ro_norm[rg][o1] * ro_norm[rg + 1][o2];
                }
                h.helical_rel[static_cast<size_t>(4 + o1 * 4 + o2)] = std::sqrt(std::max(0.0, acc));
            }
        }
        // Bins 20..25: Scale-centered radial envelope (aligned to the stimulus's own peak log-r ring!)
        int peak_rg = 0;
        int64_t peak_re = -1;
        double re_tot = 1e-9;
        for (int rg = 0; rg < VisualHologram::kRings; ++rg) {
            re_tot += static_cast<double>(h.ring_energy[static_cast<size_t>(rg)]);
            if (h.ring_energy[static_cast<size_t>(rg)] > peak_re) {
                peak_re = h.ring_energy[static_cast<size_t>(rg)];
                peak_rg = rg;
            }
        }
        for (int dr = -2; dr <= 3; ++dr) {
            int ridx = peak_rg + dr;
            double v = (ridx >= 0 && ridx < VisualHologram::kRings)
                           ? (static_cast<double>(h.ring_energy[static_cast<size_t>(ridx)]) / re_tot)
                           : 0.0;
            h.helical_rel[static_cast<size_t>(20 + (dr + 2))] = v;
        }
        // Bins 26..33: Structural shape ratios (H-vs-V anisotropy, Diagonal-vs-Cardinal, Junction density, Chromatic balance)
        const double o0 = static_cast<double>(h.ori_energy[0]) / ori_tot;
        const double o1 = static_cast<double>(h.ori_energy[1]) / ori_tot;
        const double o2 = static_cast<double>(h.ori_energy[2]) / ori_tot;
        const double o3 = static_cast<double>(h.ori_energy[3]) / ori_tot;
        const double card = o0 + o2;
        const double diag = o1 + o3;
        const double pk_tot = static_cast<double>(h.parvo_sp + h.konio_sp) + 1e-9;
        h.helical_rel[26] = card;
        h.helical_rel[27] = diag;
        h.helical_rel[28] = std::abs(o0 - o2);
        h.helical_rel[29] = std::abs(o1 - o3);
        h.helical_rel[30] = std::min(1.0, static_cast<double>(h.junc_sp) / (ori_tot * 0.5 + 1.0));
        h.helical_rel[31] = static_cast<double>(h.parvo_sp) / pk_tot;
        h.helical_rel[32] = static_cast<double>(h.konio_sp) / pk_tot;
        h.helical_rel[33] = (card > 1e-6) ? std::min(1.5, diag / card) : 0.0;
        return h;
    }
};

} // namespace b4v1
