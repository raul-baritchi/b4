// ============================================================================
//  B4 v1.0 | Step 06 Verification (`test_step06.cpp`)
//
//  Verifies:
//    S6.1 BasalGangliaV1 (89 n): GPi rest lock, D1-Go disinhibition, STN Hyperdirect Stop
//    S6.2 Predictive Coding Nautilus (5ch 34..233): E+ surprise suppression + E- omission LTD
//    S6.3 DualNautilusCoupler (Vis <-> Aud): bidirectional cross-siphuncle recall
//    S6.4 BG -> TRN_Pulv -> Pulvinar13 Resonant Tuner: lateral WTA vs ablation + STN quench
// ============================================================================

#include "../../b4_v1/brain/b4_v1_brain.hpp"

#include <cstdint>
#include <cstdio>

using namespace b4v1;

int main() {
    int passed = 0;

    // S6.1 BasalGangliaV1 (rest GPi lock, D1-Go, STN Stop)
    {
        BasalGangliaV1 bg;
        for (int t = 0; t < 20; ++t) bg.step(false, 0, 0, false, false, false, false, true);
        bool rest_lock = bg.gpi_locked;
        for (int t = 0; t < 25; ++t) bg.step(true, 180, 0, false, false, false, true, true);
        bool d1_open = (!bg.gpi_locked && bg.plasticity_gate);
        for (int t = 0; t < 15; ++t) bg.step(true, 180, 0, false, false, true, true, true);
        bool stn_stop = (bg.stn_stop_active && bg.gpi_locked);
        bool ok = (rest_lock && d1_open && stn_stop);
        if (ok) ++passed;
        std::printf("[S6.1] BasalGangliaV1 (%zu n): rest=%d D1_open=%d STN_stop=%d [%s]\n",
                    bg.total_neurons(), rest_lock ? 1 : 0, d1_open ? 1 : 0, stn_stop ? 1 : 0,
                    ok ? "PASS" : "FAIL");
    }

    // S6.2 Predictive Coding Nautilus (E+ suppression & E- omission LTD)
    {
        NautilusSpiralV1 pc;
        pc.init_chambers({ 34, 55, 89, 144, 233 });
        pc.enable_predictive_coding = true;
        int16_t patA[34]{}, topA[233]{};
        for (int i = 2; i < 14; ++i) patA[i] = 175;

        int naive_ep = 0;
        for (int t = 0; t < 40; ++t) {
            pc.step(patA, nullptr, true, false, false);
            if (t >= 10) for (size_t k = 0; k < 4; ++k) naive_ep += pc.chambers[k]->last_err_pos_sp;
        }
        pc.reset_activity_keep_weights();
        for (int t = 0; t < 180; ++t) {
            pc.step(patA, nullptr, true, true, false);
            if (t >= 120) {
                for (int i = 0; i < 233; ++i) {
                    if (pc.chambers[4]->out_l5.spike[i] > 0 || pc.chambers[4]->ventral.ca[i] >= 48) topA[i] = 155;
                }
            }
        }
        pc.reset_activity_keep_weights();
        int learned_ep = 0;
        for (int t = 0; t < 40; ++t) {
            pc.step(patA, nullptr, true, false, false);
            if (t >= 10) for (size_t k = 0; k < 4; ++k) learned_ep += pc.chambers[k]->last_err_pos_sp;
        }
        pc.reset_activity_keep_weights();
        int omiss_en = 0, omiss_l4 = 0;
        for (int t = 0; t < 45; ++t) {
            pc.step(nullptr, topA, true, false, false);
            for (int i = 0; i < 34; ++i) if (pc.chambers[0]->in_l4.spike[i] != 0) ++omiss_l4;
            for (size_t k = 0; k < 4; ++k) omiss_en += pc.chambers[k]->last_err_neg_sp;
        }
        bool ok = (naive_ep >= 100 && learned_ep * 3 <= naive_ep && omiss_l4 == 0 && omiss_en >= 5);
        if (ok) ++passed;
        std::printf("[S6.2] Predictive Coding Nautilus: E+(%d->%d) Omiss(L4=%d E-=%d) [%s]\n",
                    naive_ep, learned_ep, omiss_l4, omiss_en, ok ? "PASS" : "FAIL");
    }

    // S6.3 DualNautilusCoupler Bidirectional Cross-Siphuncle
    {
        DualNautilusCoupler dual;
        int16_t vA[34]{}, aA[34]{}, vB[34]{}, aB[34]{};
        for (int i = 2;  i < 10; ++i) { vA[i] = 175; aA[i + 2] = 175; }
        for (int i = 18; i < 26; ++i) { vB[i] = 175; aB[i + 2] = 175; }
        for (int rep = 0; rep < 3; ++rep) {
            for (int t = 0; t < 40; ++t) dual.step(vA, aA, true, false, true, true);
            for (int t = 0; t < 25; ++t) dual.step(nullptr, nullptr, false, false, true, true);
            for (int t = 0; t < 40; ++t) dual.step(vB, aB, true, false, true, true);
            for (int t = 0; t < 25; ++t) dual.step(nullptr, nullptr, false, false, true, true);
        }
        int64_t a_hit = 0, a_mis = 0;
        for (int t = 0; t < 30; ++t) {
            dual.step(vA, nullptr, false, false, true, true);
            for (int i = 8;   i < 65;  ++i) a_hit += dual.recalled_aud_233[i];
            for (int i = 115; i < 178; ++i) a_mis += dual.recalled_aud_233[i];
        }
        bool ok = (dual.total_cross_ltp > 500 && a_hit >= 800 && a_hit > a_mis * 3);
        if (ok) ++passed;
        std::printf("[S6.3] DualNautilus Siphuncle: crossLTP=%llu vA->aA:%lld/%lld [%s]\n",
                    static_cast<unsigned long long>(dual.total_cross_ltp),
                    static_cast<long long>(a_hit), static_cast<long long>(a_mis), ok ? "PASS" : "FAIL");
    }

    // S6.4 BG -> TRN_Pulv -> Pulvinar13 Lateral WTA Fretboard + STN Quench
    {
        Pulvinar13 p_on, p_off;
        p_off.bg_trn_tuning_enabled = false;
        int8_t v_mix[233]{}, a_mix[89]{}, a13[13]{}, z89[89]{}, vh[34]{};
        for (int k = 0; k < 4; ++k) for (int h = 0; h <= 2; ++h) v_mix[h + k * 13] = 1;
        for (int k = 0; k < 3; ++k) for (int h = 0; h <= 2; ++h) a_mix[h + k * 13] = 1;
        a13[0] = 1; a13[1] = 1; vh[0] = 1; vh[1] = 1;
        for (int k = 0; k < 2; ++k) for (int h = 7; h <= 9; ++h) v_mix[h + k * 13] = 1;

        int win_on = 0, dist_on = 0, dist_off = 0;
        for (int t = 0; t < 80; ++t) {
            p_on.step(v_mix, a_mix, a13, z89, true, vh, false, true, false);
            p_off.step(v_mix, a_mix, a13, z89, true, vh, false, true, false);
            for (int h = 0; h <= 2; ++h) if (p_on.layer.spike[h] > 0) ++win_on;
            for (int h = 7; h <= 9; ++h) {
                if (p_on.layer.spike[h] > 0) ++dist_on;
                if (p_off.layer.spike[h] > 0) ++dist_off;
            }
        }
        uint64_t pre = p_on.total_spikes;
        for (int t = 0; t < 30; ++t) p_on.step(v_mix, a_mix, a13, z89, true, vh, true, false, false);
        uint64_t stn_sp = p_on.total_spikes - pre;
        bool ok = (win_on >= 20 && dist_on == 0 && dist_off >= 10 && stn_sp == 0);
        if (ok) ++passed;
        std::printf("[S6.4] Pulvinar13 Fretboard (%zu n): WTA(win=%d dist=%d vs abl=%d) stn=%llu [%s]\n",
                    p_on.total_neurons(), win_on, dist_on, dist_off,
                    static_cast<unsigned long long>(stn_sp), ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 06 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
