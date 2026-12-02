// ============================================================================
//  B4 v1.0 | Step 07 Verification (`test_step07.cpp`)
//
//  Verifies:
//    S7.1 HippocampusV1: DG pattern separation + 1-shot CA3 cross-modal completion
//    S7.2 CircadianSleepV1: Day -> Nightfall TRN close -> Dawn blue-light wake
//    S7.3 IntrinsicEngramPlasticity: Level-3 theta[i] priming & weak-cue recall
//    S7.4 BrainSnapshot (B4SNAP01): Save -> Load bit-exact round-trip (diff = 0)
// ============================================================================

#include "../../b4_v1/brain/b4_v1_brain.hpp"
#include "../../b4_v1/core/brain_snapshot.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>

using namespace b4v1;

static double cosine_sim(const double* a, const double* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 1e-12 && nb > 1e-12) ? (dot / std::sqrt(na * nb)) : 0.0;
}

int main() {
    int passed = 0;

    // S7.1 HippocampusV1 (DG pattern separation + CA3 completion)
    {
        HippocampusV1 hp;
        int8_t zero[233]{}, p1[233]{}, p2[233]{};
        for (int i = 20; i < 40; ++i) p1[i] = 1;
        for (int i = 28; i < 48; ++i) p2[i] = 1;
        double e1[233]{}, e2[233]{}, dg1[610]{}, dg2[610]{};
        for (int i = 0; i < 233; ++i) { e1[i] = p1[i]; e2[i] = p2[i]; }
        double cos_ec = cosine_sim(e1, e2, 233);
        for (int t = 0; t < 20; ++t) {
            hp.step(p1, zero, zero, false, false, false, 0, true);
            for (int g = 0; g < 610; ++g) if (hp.dg.spike[g] > 0) dg1[g] += 1.0;
        }
        hp.reset();
        for (int t = 0; t < 20; ++t) {
            hp.step(p2, zero, zero, false, false, false, 0, true);
            for (int g = 0; g < 610; ++g) if (hp.dg.spike[g] > 0) dg2[g] += 1.0;
        }
        double cos_dg = cosine_sim(dg1, dg2, 610);

        hp.reset();
        int8_t v1[233]{}, a1[233]{}, v2[233]{}, a2[233]{};
        for (int i = 10;  i < 30;  ++i) v1[i] = 1;
        for (int i = 80;  i < 100; ++i) a1[i] = 1;
        for (int i = 130; i < 150; ++i) v2[i] = 1;
        for (int i = 190; i < 210; ++i) a2[i] = 1;
        for (int t = 0; t < 35;  ++t) hp.step(v1, a1, zero, true,  false, false, 0, true);
        for (int t = 0; t < 40;  ++t) hp.step(zero, zero, zero, false, false, false, 0, true);
        for (int t = 0; t < 35;  ++t) hp.step(v2, a2, zero, true,  false, false, 0, true);
        for (int t = 0; t < 120; ++t) hp.step(zero, zero, zero, false, false, false, 0, true);

        int r1a1 = 0, r1a2 = 0;
        for (int t = 0; t < 30; ++t) {
            hp.step(v1, zero, zero, false, false, false, 0, true);
            for (int i = 80;  i < 100; ++i) if (hp.ca1_aud.spike[i] > 0) ++r1a1;
            for (int i = 190; i < 210; ++i) if (hp.ca1_aud.spike[i] > 0) ++r1a2;
        }
        bool ok = (cos_ec >= 0.55 && cos_dg < cos_ec * 0.65 && r1a1 >= 20 && r1a1 > r1a2 * 3);
        if (ok) ++passed;
        std::printf("[S7.1] HippocampusV1: DG sep(%.2f->%.2f) CA3 V1->A1:%d/%d [%s]\n",
                    cos_ec, cos_dg, r1a1, r1a2, ok ? "PASS" : "FAIL");
    }

    // S7.2 Circadian SCN <-> VLPO -> TRN Sleep & Dawn Wake
    {
        CircadianSleepV1 cs;
        for (int t = 0; t < 40; ++t) cs.step(180, 0, 100, true, 0);
        bool day_awake = !cs.is_sleeping;
        cs.adenosine_q16 = 56000;
        for (int t = 0; t < 120; ++t) cs.step(0, 0, 20, true, 0);
        bool night_asleep = (cs.is_sleeping && cs.vlpo_sleep_gate_q8 >= 140);
        for (int t = 0; t < 40; ++t) cs.step(200, 0, 20, true, 0);
        bool dawn_awake = !cs.is_sleeping;
        bool ok = (day_awake && night_asleep && dawn_awake);
        if (ok) ++passed;
        std::printf("[S7.2] Circadian SCN<->VLPO: day=%d night=%d dawn=%d [%s]\n",
                    day_awake ? 1 : 0, night_asleep ? 1 : 0, dawn_awake ? 1 : 0, ok ? "PASS" : "FAIL");
    }

    // S7.3 IntrinsicEngramPlasticity (Level-3 theta[i] priming)
    {
        b4::RetinotopicLayer primed(64, 1, 110), naive(64, 1, 110);
        b4::NeuronParams p{};
        IntrinsicEngramStats st{};
        for (int t = 0; t < 60; ++t) {
            for (int i = 0; i < 16; ++i) primed.v_pos[i] = b4::RetinotopicLayer::sat_add_i16(primed.v_pos[i], 140);
            primed.step_avx2(p, nullptr, nullptr, nullptr);
            IntrinsicEngramPlasticity::step_layer_wake(primed, p.base_theta, true, st);
        }
        // Drain Ca2+ completely
        for (int t = 0; t < 180; ++t) primed.step_avx2(p, nullptr, nullptr, nullptr);
        int sp_p = 0, sp_n = 0;
        for (int t = 0; t < 30; ++t) {
            for (int i = 0; i < 16; ++i) {
                primed.v_pos[i] = b4::RetinotopicLayer::sat_add_i16(primed.v_pos[i], 16);
                naive.v_pos[i]  = b4::RetinotopicLayer::sat_add_i16(naive.v_pos[i],  16);
            }
            primed.step_avx2(p, nullptr, nullptr, nullptr);
            naive.step_avx2(p, nullptr, nullptr, nullptr);
            for (int i = 0; i < 16; ++i) {
                if (primed.spike[i] > 0) ++sp_p;
                if (naive.spike[i]  > 0) ++sp_n;
            }
        }
        bool ok = (sp_p >= 15 && sp_n == 0);
        if (ok) ++passed;
        std::printf("[S7.3] Level-3 theta[i] Engrams: weakCue(primed=%d vs naive=%d) [%s]\n",
                    sp_p, sp_n, ok ? "PASS" : "FAIL");
    }

    // S7.4 BrainSnapshot (B4SNAP01) Bit-Exact Save -> Load Round-Trip
    {
        auto b1 = std::make_unique<B4v1Brain>(48000);
        auto b2 = std::make_unique<B4v1Brain>(48000);
        b1->tick_count = 12345;
        b1->vis_what_bridge.ab_w[17] = 188;
        b1->what_carpet.layer.theta[9] = 92;
        bool saved  = BrainSnapshot::save_snapshot(*b1, "build\\step07_rt");
        bool loaded = saved && BrainSnapshot::load_snapshot(*b2, "build\\step07_rt.b4snap");
        int diff = 0;
        if (b1->tick_count != b2->tick_count) ++diff;
        if (b1->vis_what_bridge.ab_w[17] != b2->vis_what_bridge.ab_w[17]) ++diff;
        if (b1->what_carpet.layer.theta[9] != b2->what_carpet.layer.theta[9]) ++diff;
        bool ok = (saved && loaded && diff == 0);
        if (ok) ++passed;
        std::printf("[S7.4] BrainSnapshot (B4SNAP01): saved=%d loaded=%d diff=%d [%s]\n",
                    saved ? 1 : 0, loaded ? 1 : 0, diff, ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 07 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
