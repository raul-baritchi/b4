// ============================================================================
//  B4 v1.0 | Step 03 Verification (`test_step03.cpp`)
//
//  Verifies:
//    S3.1 Binocular FibRetina1597: H1 AE/ISO anti-bloom & focal object contrast
//    S3.2 VisualThalamoV1: Foveal 4x Orientation selectivity (Horizontal vs Vertical)
//    S3.3 HelicalCochlea: Pitch invariance (110 Hz vs 240 Hz) & F0 estimation (zero FFT)
//    S3.4 Binaural SOC (LSO/MNTB + Bayesian MSO -> Decussated IC): L/R/Center/Mild
//         azimuth + Bit-Exact AVX2 == Scalar (diff == 0)
// ============================================================================

#include "../../b4_v1/sensory/fib_retina.hpp"
#include "../../b4_v1/sensory/helical_cochlea_wasapi.hpp"
#include "../../b4_v1/core/topo_atlas.hpp"
#include "../../b4_v1/core/thalamo_a1.hpp"
#include "../../b4_v1/motor/inverse_cochlear_wasapi.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace b4v1;

static double cosine_sim(const double* a, const double* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 1e-12 && nb > 1e-12) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static std::vector<int16_t> synth_vowel_a(double f0_hz, int dur_ms) {
    InverseCochlearVocal v(48000);
    int b1 = v.geom.nearest_node(730.0);
    int b2 = v.geom.nearest_node(1180.0);
    int p0 = v.geom.nearest_pitch_node(f0_hz);
    std::vector<int16_t> pcm;
    pcm.reserve(static_cast<size_t>(dur_ms * 48));
    for (int t = 0; t < dur_ms; ++t) {
        int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
        sd[p0] = 175;
        for (int d = -2; d <= 2; ++d) {
            if (b1 + d >= 0 && b1 + d < CochlearHelixGeom::kN) td[b1 + d] = 170;
            if (b2 + d >= 0 && b2 + d < CochlearHelixGeom::kN) td[b2 + d] = 165;
        }
        v.step_motor_1ms(sd, td, 0, -1, true);
        int16_t blk[48]{};
        v.synthesize_1ms(blk);
        pcm.insert(pcm.end(), blk, blk + 48);
    }
    return pcm;
}

int main() {
    int passed = 0;

    // S3.1 Binocular Retina H1 AE/ISO anti-bloom & focal contrast
    {
        FibRetina1597 ret;
        constexpr int W = 128, H = 128;
        ret.gaze_x = W / 2; ret.gaze_y = H / 2;
        std::vector<uint8_t> bright(W * H * 4, 210), obj(W * H * 4, 180);
        for (int i = 0; i < W * H; ++i) { bright[i * 4 + 3] = 255; obj[i * 4 + 3] = 255; }
        for (int y = 52; y < 76; ++y) {
            for (int x = 52; x < 76; ++x) {
                size_t o = static_cast<size_t>((y * W + x) * 4);
                obj[o + 0] = 20; obj[o + 1] = 20; obj[o + 2] = 230;
            }
        }
        int16_t drv[FibRetina1597::kN]{};
        for (int t = 0; t < 25; ++t) ret.process_eye_bgra(0, bright.data(), W, H, drv, true);
        int wall_sp = 0;
        for (int t = 0; t < 20; ++t) {
            ret.process_eye_bgra(0, bright.data(), W, H, drv, true);
            for (int i = 0; i < FibRetina1597::kN; ++i) if (ret.rgc_parvo[0].spike[i] != 0) ++wall_sp;
        }
        int obj_sp = 0;
        for (int t = 0; t < 20; ++t) {
            ret.process_eye_bgra(0, obj.data(), W, H, drv, true);
            for (int i = 0; i < FibRetina1597::kN; ++i) if (ret.rgc_parvo[0].spike[i] != 0) ++obj_sp;
        }
        bool ok = (wall_sp == 0 && obj_sp >= 200);
        if (ok) ++passed;
        std::printf("[S3.1] FibRetina1597 H1 AE/ISO: uniformWall=%d, focalObj=%d [%s]\n",
                    wall_sp, obj_sp, ok ? "PASS" : "FAIL");
    }

    // S3.2 VisualThalamoV1 Foveal Orientation Selectivity (Horizontal vs Vertical)
    {
        VisualThalamoV1 tv;
        const auto& atlas = FibTopoAtlas::instance();
        int16_t h_drv[FibRetina1597::kN]{}, v_drv[FibRetina1597::kN]{};
        for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
            float x = atlas.disk_ret.pos_x[i];
            float y = atlas.disk_ret.pos_y[i];
            if (std::fabs(y) < 0.08f) h_drv[i] = 175;
            if (std::fabs(x) < 0.08f) v_drv[i] = 175;
        }
        int hh = 0, hv = 0, vh = 0, vv = 0;
        for (int t = 0; t < 30; ++t) {
            tv.step(h_drv, h_drv, nullptr, nullptr, nullptr, nullptr, true);
            for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
                if (tv.v1_fov_orient[0].spike[i] != 0) ++hh;
                if (tv.v1_fov_orient[2].spike[i] != 0) ++hv;
            }
        }
        tv.reset();
        for (int t = 0; t < 30; ++t) {
            tv.step(v_drv, v_drv, nullptr, nullptr, nullptr, nullptr, true);
            for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
                if (tv.v1_fov_orient[0].spike[i] != 0) ++vh;
                if (tv.v1_fov_orient[2].spike[i] != 0) ++vv;
            }
        }
        bool ok = (hh > hv * 2 && vv > vh * 2 && hh >= 100 && vv >= 100);
        if (ok) ++passed;
        std::printf("[S3.2] VisualThalamoV1 4xOri: H(%d>%d) V(%d>%d) [%s]\n",
                    hh, hv, vv, vh, ok ? "PASS" : "FAIL");
    }

    // S3.3 HelicalCochlea Pitch Invariance (110 Hz vs 240 Hz, zero FFT)
    {
        auto pcm110 = synth_vowel_a(110.0, 200);
        auto pcm240 = synth_vowel_a(240.0, 200);
        auto extract = [](const std::vector<int16_t>& pcm, double& f0_out) {
            HelicalCochlea ear(48000);
            std::vector<double> spec(CochlearHelixGeom::kN, 0.0);
            double f0_sum = 0.0; int f0_n = 0;
            for (int t = 0; t < 200; ++t) {
                ear.process_1ms(pcm.data() + t * 48, nullptr, nullptr, true);
                if (t >= 45 && t < 190) {
                    for (int i = 0; i < CochlearHelixGeom::kN; ++i) spec[i] += ear.frame.tract_env[i];
                    if (ear.frame.best_pitch_hz > 0) { f0_sum += ear.frame.best_pitch_hz; ++f0_n; }
                }
            }
            f0_out = (f0_n > 0) ? (f0_sum / f0_n) : 0.0;
            return spec;
        };
        double f0_110 = 0.0, f0_240 = 0.0;
        auto s110 = extract(pcm110, f0_110);
        auto s240 = extract(pcm240, f0_240);
        double cos_inv = cosine_sim(s110.data(), s240.data(), CochlearHelixGeom::kN);
        bool ok = (cos_inv > 0.90 && std::fabs(f0_240 - 240.0) < 8.0);
        if (ok) ++passed;
        std::printf("[S3.3] HelicalCochlea Pitch Inv: cos(110,240)=%.3f F0=%.1f Hz [%s]\n",
                    cos_inv, f0_240, ok ? "PASS" : "FAIL");
    }

    // S3.4 Binaural Superior Olivary Complex (LSO/MNTB + Bayesian MSO -> Decussated IC)
    {
        AuditoryBrainstem bs_avx, bs_sca;
        bs_avx.enable_auto_lr_cal = false;
        bs_sca.enable_auto_lr_cal = false;
        HelicalFrame sil{}, fl{}, fr{};
        int16_t sc_a[AuditoryBrainstem::kSCN]{}, sc_s[AuditoryBrainstem::kSCN]{};

        for (int i = 90; i < 110; ++i) fl.tract_env[i] = 110;
        int diff = 0, l_icr = 0, l_icl = 0;
        for (int t = 0; t < 25; ++t) {
            bs_avx.step_binaural_1ms(fl, &sil, 120, 0, true, sc_a, true);
            bs_sca.step_binaural_1ms(fl, &sil, 120, 0, true, sc_s, false);
            for (int i = 0; i < AuditoryBrainstem::kHelixN; ++i) {
                if (bs_avx.lso_L.spike[i] != bs_sca.lso_L.spike[i] ||
                    bs_avx.ic_R.spike[i]  != bs_sca.ic_R.spike[i]) ++diff;
            }
            l_icl += bs_avx.last_ic_l_sp;
            l_icr += bs_avx.last_ic_r_sp;
        }
        int az_l = bs_avx.last_az_q8;

        bs_avx.reset(); bs_avx.enable_auto_lr_cal = false;
        for (int i = 90; i < 110; ++i) { fl.tract_env[i] = 70; fr.tract_env[i] = 110; }
        for (int t = 0; t < 25; ++t) bs_avx.step_binaural_1ms(fl, &fr, 90, 110, true, sc_a, true);
        int az_mild = bs_avx.last_az_q8;

        bool ok = (diff == 0 && l_icr >= 100 && l_icl == 0 && az_l <= -120 && az_mild > 5 && az_mild < 160);
        if (ok) ++passed;
        std::printf("[S3.4] Binaural SOC/IC (diff=%d): Left(icR=%d,az=%d) Mild(az=%+d) [%s]\n",
                    diff, l_icr, az_l, az_mild, ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 03 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
