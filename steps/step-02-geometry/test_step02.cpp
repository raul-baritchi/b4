// ============================================================================
//  B4 v1.0 | Step 02 Verification (`test_step02.cpp`)
//
//  Verifies:
//    S2.1 VisualPyramid1597 (1597 -> 987 -> 610 -> 377 -> 233) silence & wave
//    S2.2 ClosedLoopTRN<233>: covert distractor suppression, weak rescue, 1:1 corollary
//    S2.3 CassiniBridge<233, 233, 34>: O(N) associative recall (10/10 A->B & 10/10 B->A)
//    S2.4 Zeckendorf/Lucas fractal chords (29, 47, 76, 97) & CassiniCarpet binding
// ============================================================================

#include "../../b4_v1/core/fib_geometry.hpp"
#include "../../b4_v1/core/fib_pyramid.hpp"
#include "../../b4_v1/core/fib_trn.hpp"
#include "../../b4_v1/core/cassini_carpet.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

using namespace b4v1;

int main() {
    int passed = 0;

    // S2.1 VisualPyramid1597 (5 Fibonacci levels: 1597 -> 233)
    {
        VisualPyramid1597 pyr;
        int16_t zero[1597]{};
        uint64_t sil_sp = 0;
        for (int t = 0; t < 40; ++t) {
            pyr.step(zero, nullptr, nullptr, true);
            for (int i = 0; i < 233; ++i) if (pyr.lvl[4].spike[i] != 0) ++sil_sp;
        }
        int16_t drv[1597]{};
        for (int i = 0; i < 377; ++i) drv[i] = 175;
        uint64_t apex_sp = 0;
        for (int t = 0; t < 40; ++t) {
            pyr.step(drv, nullptr, nullptr, true);
            for (int i = 0; i < 233; ++i) if (pyr.lvl[4].spike[i] != 0) ++apex_sp;
        }
        bool ok = (sil_sp == 0 && apex_sp >= 100);
        if (ok) ++passed;
        std::printf("[S2.1] VisualPyramid1597 (%zu n): sil=%llu, apex233=%llu [%s]\n",
                    pyr.total_neurons(),
                    static_cast<unsigned long long>(sil_sp),
                    static_cast<unsigned long long>(apex_sp),
                    ok ? "PASS" : "FAIL");
    }

    // S2.2 ClosedLoopTRN<233>: covert suppression, weak rescue & 1:1 corollary
    {
        ClosedLoopTRN<233> trn;
        uint8_t spot[233]{};
        spot[80] = 1;
        int8_t l0_sp[233]{};
        int16_t inh[233]{}, fac[233]{};
        b4::RetinotopicLayer relay(233, 1, 110);
        b4::NeuronParams p{};

        int sp_att = 0, sp_dis = 0;
        for (int t = 0; t < 80; ++t) {
            trn.step(relay.spike.data(), spot, true, nullptr, inh, fac, true);
            int16_t drv[233]{};
            drv[80]  = 40;  // Weak attended target -> rescued by TRN facilitation
            drv[140] = 120; // Loud unattended distractor -> shunted by TRN GABA_A
            ClosedLoopTRN<233>::gate_drive(drv, inh, fac);
            for (int i = 0; i < 233; ++i) {
                if (drv[i] > 0) relay.v_pos[i] = b4::RetinotopicLayer::sat_add_i16(relay.v_pos[i], drv[i]);
            }
            relay.step_avx2(p, nullptr, nullptr, nullptr);
            if (relay.spike[80] > 0) ++sp_att;
            if (relay.spike[140] > 0) ++sp_dis;
        }

        trn.reset();
        int32_t cor[233]{};
        cor[100] = 220;
        int16_t inh_c[233]{}, fac_c[233]{};
        trn.step(l0_sp, nullptr, false, cor, inh_c, fac_c, true);
        trn.step(l0_sp, nullptr, false, cor, inh_c, fac_c, true);

        bool ok = (sp_att >= 15 && sp_dis <= 2 && inh_c[100] >= 150 && inh_c[160] == 0);
        if (ok) ++passed;
        std::printf("[S2.2] ClosedLoopTRN<233>: rescue=%d, distractor=%d, cor(100)=%d vs (160)=%d [%s]\n",
                    sp_att, sp_dis, inh_c[100], inh_c[160], ok ? "PASS" : "FAIL");
    }

    // S2.3 CassiniBridge<233, 233, 34>: O(N) associative memory (10/10 A->B & 10/10 B->A)
    {
        CassiniBridge<233, 233, 34> br;
        std::array<std::array<int8_t, 233>, 10>   patA{}, patB{};
        std::array<std::array<uint16_t, 233>, 10> caA{}, caB{};
        for (int p = 0; p < 10; ++p) {
            for (int k = 0; k < 14; ++k) {
                int ia = (p * 23 + k * 5) % 233;
                int ib = (p * 19 + k * 7 + 11) % 233;
                patA[p][ia] = 1; caA[p][ia] = 80;
                patB[p][ib] = 1; caB[p][ib] = 80;
            }
            for (int rep = 0; rep < 12; ++rep) {
                br.learn_gated(caA[p].data(), patA[p].data(), caB[p].data(), patB[p].data(), true);
            }
        }
        int ok_ab = 0, ok_ba = 0;
        for (int p = 0; p < 10; ++p) {
            int16_t outB[233]{}, outA[233]{};
            br.project_a_to_b(patA[p].data(), outB, true);
            br.project_b_to_a(patB[p].data(), outA, true);
            int bestB = -1, bestA = -1;
            int32_t maxB = -1, maxA = -1;
            for (int q = 0; q < 10; ++q) {
                int32_t sb = 0, sa = 0;
                for (int i = 0; i < 233; ++i) {
                    if (patB[q][i] > 0) sb += outB[i];
                    if (patA[q][i] > 0) sa += outA[i];
                }
                if (sb > maxB) { maxB = sb; bestB = q; }
                if (sa > maxA) { maxA = sa; bestA = q; }
            }
            if (bestB == p) ++ok_ab;
            if (bestA == p) ++ok_ba;
        }
        bool ok = (ok_ab == 10 && ok_ba == 10);
        if (ok) ++passed;
        std::printf("[S2.3] CassiniBridge<233,233> (%zu syn): A->B=%d/10, B->A=%d/10 [%s]\n",
                    br.total_synapses(), ok_ab, ok_ba, ok ? "PASS" : "FAIL");
    }

    // S2.4 Zeckendorf / Lucas fractal offsets & CassiniCarpet binding
    {
        auto z = build_zeckendorf_fractal_offsets(233);
        auto has = [&](int d) { return std::find(z.begin(), z.end(), d) != z.end(); };
        bool chords = has(21) && has(34) && has(55) && has(29) && has(47) && has(76) && has(97);

        CassiniCarpet<233> carp;
        int16_t drv[233]{};
        drv[50] = 175; drv[50 + 29] = 175; drv[50 + 97] = 175;
        uint64_t bind_sp = 0;
        for (int t = 0; t < 25; ++t) {
            carp.step(drv, true, true);
            for (int i = 0; i < 233; ++i) if (carp.layer.spike[i] > 0) ++bind_sp;
        }
        bool ok = (chords && z.size() >= 40 && z.size() <= 60 && bind_sp > 20);
        if (ok) ++passed;
        std::printf("[S2.4] Zeckendorf/Lucas Chords (N=233): count=%zu, bind=%llu [%s]\n",
                    z.size(), static_cast<unsigned long long>(bind_sp), ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 02 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
