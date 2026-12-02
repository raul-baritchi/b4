// ============================================================================
//  B4 v1.0 | Step 01 Verification (`test_step01.cpp`)
//
//  Verifies the 4 foundational invariants of the uniform B4 dyadic neuron:
//    1. Silence & Zero Hallucinations (0 spikes across 200 ms)
//    2. Bayesian Distal Inequality (distal-only = 0 spikes, proximal sub-threshold = 0,
//       coincident proximal + distal > 0)
//    3. Bit-Exact AVX2 == Scalar across 1597 neurons x 200 ms (diff == 0)
//    4. Single-layer AVX2 throughput benchmark (1597 neurons)
// ============================================================================

#include "../../src/neuron.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>

int main() {
    constexpr int kN = 1597; // F_17 Fibonacci prime
    int passed = 0;

    b4::NeuronParams p;
    p.base_theta     = 110;
    p.w_prox         = 85;
    p.w_dist         = 12; // 12 * (1 << 3) = 96 < 110 (Bayesian Distal Inequality!)
    p.delta_ca       = 40;
    p.leak_v_shift   = 3;
    p.leak_ca_shift  = 5;
    p.weber_shift    = 3;
    p.ca_theta_shift = 3;

    // 1. Silence
    {
        b4::RetinotopicLayer layer(kN, 1, p.base_theta);
        uint64_t sp = 0;
        for (int t = 0; t < 200; ++t) {
            layer.step_avx2(p, nullptr, nullptr, nullptr);
            for (int i = 0; i < kN; ++i) if (layer.spike[i] != 0) ++sp;
        }
        bool ok = (sp == 0);
        if (ok) ++passed;
        std::printf("[S1.1] Silence & Zero Hallucinations: spikes=%llu [%s]\n",
                    static_cast<unsigned long long>(sp), ok ? "PASS" : "FAIL");
    }

    // 2. Bayesian Distal Inequality (distal-only = 0, sub-threshold proximal = 0, both > 0)
    {
        b4::RetinotopicLayer l_dist(64, 1, p.base_theta);
        b4::RetinotopicLayer l_prox(64, 1, p.base_theta);
        b4::RetinotopicLayer l_both(64, 1, p.base_theta);
        b4::AlignedBuffer<int8_t> d_on(64, 1);

        uint64_t sp_dist = 0, sp_prox = 0, sp_both = 0;
        for (int t = 0; t < 80; ++t) {
            for (int i = 0; i < 64; ++i) {
                l_prox.v_pos[i] = b4::RetinotopicLayer::sat_add_i16(l_prox.v_pos[i], 14); // V_eq ~ 105 < 110
                l_both.v_pos[i] = b4::RetinotopicLayer::sat_add_i16(l_both.v_pos[i], 14);
            }
            l_dist.step_avx2(p, nullptr, nullptr, d_on.data());
            l_prox.step_avx2(p, nullptr, nullptr, nullptr);
            l_both.step_avx2(p, nullptr, nullptr, d_on.data());
            for (int i = 0; i < 64; ++i) {
                if (l_dist.spike[i] != 0) ++sp_dist;
                if (l_prox.spike[i] != 0) ++sp_prox;
                if (l_both.spike[i] != 0) ++sp_both;
            }
        }
        bool ok = (sp_dist == 0 && sp_prox == 0 && sp_both >= 64);
        if (ok) ++passed;
        std::printf("[S1.2] Bayesian Distal Confirmation: dist=%llu prox=%llu both=%llu [%s]\n",
                    static_cast<unsigned long long>(sp_dist),
                    static_cast<unsigned long long>(sp_prox),
                    static_cast<unsigned long long>(sp_both),
                    ok ? "PASS" : "FAIL");
    }

    // 3. Bit-Exact AVX2 == Scalar across 1597 neurons x 200 ms
    {
        b4::RetinotopicLayer lavx(kN, 1, p.base_theta);
        b4::RetinotopicLayer lscl(kN, 1, p.base_theta);
        b4::AlignedBuffer<int8_t> pa(kN, 0), pb(kN, 0), pd(kN, 0);

        int diff = 0;
        uint64_t total_sp = 0;
        for (int t = 0; t < 200; ++t) {
            for (int i = 0; i < kN; ++i) {
                uint32_t h = static_cast<uint32_t>((i * 233 + t * 89) & 31);
                pa[i] = (h == 0) ? int8_t(1) : ((h == 1) ? int8_t(-1) : int8_t(0));
                pb[i] = (h == 5) ? int8_t(1) : int8_t(0);
                pd[i] = ((h & 3u) == 2u) ? int8_t(1) : int8_t(0);
            }
            lavx.step_avx2(p, pa.data(), pb.data(), pd.data());
            lscl.step_scalar(p, pa.data(), pb.data(), pd.data());
            for (int i = 0; i < kN; ++i) {
                if (lavx.v_pos[i] != lscl.v_pos[i] ||
                    lavx.v_neg[i] != lscl.v_neg[i] ||
                    lavx.theta[i] != lscl.theta[i] ||
                    lavx.ca[i]    != lscl.ca[i]    ||
                    lavx.spike[i] != lscl.spike[i]) {
                    ++diff;
                }
                if (lavx.spike[i] != 0) ++total_sp;
            }
        }
        bool ok = (diff == 0 && total_sp > 100);
        if (ok) ++passed;
        std::printf("[S1.3] Bit-Exact AVX2 == Scalar (%d n, 200 ms): diff=%d spikes=%llu [%s]\n",
                    kN, diff, static_cast<unsigned long long>(total_sp), ok ? "PASS" : "FAIL");
    }

    // 4. AVX2 Throughput Benchmark (1597 neurons x 2000 ticks)
    {
        b4::RetinotopicLayer layer(kN, 1, p.base_theta);
        b4::AlignedBuffer<int8_t> pa(kN, 0), pd(kN, 1);
        for (int i = 0; i < kN; i += 7) pa[i] = 1;
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 2000; ++t) {
            layer.step_avx2(p, pa.data(), nullptr, pd.data());
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;
        bool ok = (us < 50.0);
        if (ok) ++passed;
        std::printf("[S1.4] AVX2 Speed (%d n): %.2f us/tick [%s]\n", kN, us, ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 01 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
