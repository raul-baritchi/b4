// ============================================================================
//  B4 v1.0 | Step 05 Verification (`test_step05.cpp`)
//
//  Verifies:
//    S5.1 Dual-Hemisphere Gamma/Theta Decussation (Left fast Gamma vs Right slow Theta)
//    S5.2 Sperry Split-Brain Corpus Callosum (6 ms intact transmission vs severed = 0)
//    S5.3 ScalableNeocortex6L (164,352 n): Bit-exact 1-Thread == Multi-Thread (diff = 0)
//    S5.4 LanguageCortexV1 (1,076 n): Wernicke + Broca BA44 sequence learning & Inner Speech
// ============================================================================

#include "../../b4_v1/core/laminar_neocortex.hpp"
#include "../../b4_v1/core/scalable_neocortex.hpp"
#include "../../b4_v1/core/language_cortex_v1.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>

using namespace b4v1;

int main() {
    int passed = 0;

    // S5.1 Hemispheric Temporal Decussation (Left Gamma vs Right Theta)
    {
        LaminarSheet<233> hL, hR;
        hL.configure_gamma_fast();
        hR.configure_theta_slow();
        int16_t pulse[233]{}, zero[233]{};
        for (int i = 40; i < 70; i += 3) pulse[i] = 160;
        for (int t = 0; t < 20; ++t) {
            hL.step(pulse, nullptr, nullptr, false, true);
            hR.step(pulse, nullptr, nullptr, false, true);
        }
        for (int t = 0; t < 35; ++t) {
            hL.step(zero, nullptr, nullptr, false, true);
            hR.step(zero, nullptr, nullptr, false, true);
        }
        uint64_t caL = 0, caR = 0;
        for (int i = 0; i < 233; ++i) { caL += hL.l23.ca[i]; caR += hR.l23.ca[i]; }
        bool ok = (caR > caL * 4 && caR >= 500);
        if (ok) ++passed;
        std::printf("[S5.1] AST Gamma/Theta Decussation: Ca(R_theta=%llu > L_gamma=%llu) [%s]\n",
                    static_cast<unsigned long long>(caR), static_cast<unsigned long long>(caL),
                    ok ? "PASS" : "FAIL");
    }

    // S5.2 Sperry Corpus Callosum (Intact vs Severed)
    {
        auto run_cc = [](bool intact, uint64_t& out_r, uint64_t& out_l) {
            LaminarSheet<233> hL, hR;
            CorpusCallosum<233> cc;
            cc.enabled = intact;
            int16_t zero[233]{}, drvR[233]{};
            for (int i = 20; i < 60; i += 2) drvR[i] = 175;
            out_r = out_l = 0;
            for (int t = 0; t < 45; ++t) {
                hL.step(zero, cc.out_to_l_drv, cc.out_to_l_sp, false, true);
                hR.step(drvR, cc.out_to_r_drv, cc.out_to_r_sp, false, true);
                cc.step(hL.l23.spike.data(), hL.l23.ca.data(),
                        hR.l23.spike.data(), hR.l23.ca.data(), false, true);
                for (int i = 0; i < 233; ++i) {
                    if (hR.l23.spike[i] > 0) ++out_r;
                    if (hL.l23.spike[i] > 0) ++out_l;
                }
            }
        };
        uint64_t ri = 0, li = 0, rs = 0, ls = 0;
        run_cc(true, ri, li);
        run_cc(false, rs, ls);
        bool ok = (ri >= 100 && li >= 100 && rs >= 100 && ls == 0);
        if (ok) ++passed;
        std::printf("[S5.2] Sperry Callosum (6 ms): Intact(R=%llu->L=%llu) vs Severed(R=%llu,L=%llu) [%s]\n",
                    static_cast<unsigned long long>(ri), static_cast<unsigned long long>(li),
                    static_cast<unsigned long long>(rs), static_cast<unsigned long long>(ls),
                    ok ? "PASS" : "FAIL");
    }

    // S5.3 ScalableNeocortex6L (164,352 n): Bit-Exact 1T == MT (diff = 0)
    {
        auto nc1 = std::make_unique<ScalableNeocortex6L>();
        auto ncm = std::make_unique<ScalableNeocortex6L>();
        nc1->use_multicore = false;
        ncm->use_multicore = true;

        int8_t hl[233]{}, hr[233]{};
        for (int i = 0; i < 233; i += 6) { hl[i] = 1; if (i + 3 < 233) hr[i + 3] = 1; }
        for (int t = 0; t < 40; ++t) {
            nc1->step(hl, hr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, true, true);
            ncm->step(hl, hr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, true, true);
        }
        int diff = 0;
        for (size_t i = 0; i < nc1->pyr_l235.count; ++i) {
            if (nc1->pyr_l235.spike[i] != ncm->pyr_l235.spike[i] ||
                nc1->pyr_l235.v_pos[i] != ncm->pyr_l235.v_pos[i] ||
                nc1->pyr_l235.ca[i]    != ncm->pyr_l235.ca[i]) ++diff;
        }
        bool ok = (diff == 0 && ncm->total_pyr_somas > 100);
        if (ok) ++passed;
        std::printf("[S5.3] ScalableNeocortex6L (%zu n, %dT): 1T==MT diff=%d somas=%llu [%s]\n",
                    ncm->total_neurons(), b4::B4ThreadPool::global().thread_count(),
                    diff, static_cast<unsigned long long>(ncm->total_pyr_somas), ok ? "PASS" : "FAIL");
    }

    // S5.4 LanguageCortexV1 (Wernicke + Broca BA44/45 68ms C->V Chain & Inner Speech)
    {
        LanguageCortexV1 lang;
        int8_t sp_s[233]{}, sp_a[233]{}, z[233]{};
        uint16_t ca_s[233]{}, ca_a[233]{}, zca[233]{};
        int16_t cue_s[233]{}, cue_a[233]{}, z16[233]{};
        for (int i = 165; i < 190; i += 2) { sp_s[i] = 1; ca_s[i] = 90; cue_s[i] = 150; }
        for (int i =  95; i < 120; i += 2) { sp_a[i] = 1; ca_a[i] = 90; cue_a[i] = 150; }
        for (int rep = 0; rep < 6; ++rep) {
            for (int t = 0; t < 68; ++t) lang.step(sp_s, ca_s, cue_s, nullptr, false, true, true);
            for (int t = 0; t < 68; ++t) lang.step(sp_a, ca_a, cue_a, nullptr, false, true, true);
            for (int t = 0; t < 40; ++t) lang.step(z, zca, z16, nullptr, true, false, true);
        }
        for (int t = 0; t < 68; ++t) lang.step(sp_s, ca_s, cue_s, nullptr, false, false, true);
        int32_t plan_a = 0, plan_o = 0;
        for (int t = 0; t < 68; ++t) {
            lang.step(z, zca, z16, nullptr, false, false, true);
            for (int i = 95; i < 120; i += 2) plan_a += lang.ba44_motor_plan[i];
            for (int i = 45; i <  70; i += 2) plan_o += lang.ba44_motor_plan[i];
        }
        lang.force_inner_speech = true;
        int inner_hits = 0;
        for (int t = 0; t < 30; ++t) {
            lang.step(sp_s, ca_s, cue_s, nullptr, false, false, true);
            if (lang.last_mode == LanguageCortexV1::SpeechMode::InnerSpeech) ++inner_hits;
        }
        bool ok = (lang.total_wern_spikes > 100 && lang.total_ba44_spikes > 100 &&
                   lang.ba44_seq.ltp_events > 20 && plan_a > plan_o * 2 && plan_a > 200 && inner_hits >= 10);
        if (ok) ++passed;
        std::printf("[S5.4] LanguageCortexV1 (%zu n): Wern=%llu BA44=%llu seqLTP=%llu S->A:%d/%d inner=%d [%s]\n",
                    lang.total_neurons(),
                    static_cast<unsigned long long>(lang.total_wern_spikes),
                    static_cast<unsigned long long>(lang.total_ba44_spikes),
                    static_cast<unsigned long long>(lang.ba44_seq.ltp_events),
                    plan_a, plan_o, inner_hits, ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 05 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
