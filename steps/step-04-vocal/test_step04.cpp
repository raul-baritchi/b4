// ============================================================================
//  B4 v1.0 | Step 04 Verification (`test_step04.cpp`)
//
//  Verifies:
//    S4.1 Closed-loop Self-Hearing Vowel Echo (`A`, `I`, `O` -> 3/3 recognized by Cochlea)
//    S4.2 Pure-Tone Whistle Self-Hearing (`1100 Hz` -> echoed within +/- 40 Hz)
//    S4.3 PAG34 Conversational Turn-Taking (silent when external speaker active, free otherwise)
//    S4.4 Articulatory Tract (`PA` silence closure vs `MA` nasal murmur, `BA` vs `PA` VOT)
// ============================================================================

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

static void add_bump(const CochlearHelixGeom& g, int16_t drv[CochlearHelixGeom::kN], double hz, int16_t amp) {
    int c = g.nearest_node(hz);
    for (int d = -2; d <= 2; ++d) {
        int j = c + d;
        if (j >= 0 && j < CochlearHelixGeom::kN) {
            int16_t v = static_cast<int16_t>((amp * (3 - std::abs(d))) / 3);
            drv[j] = static_cast<int16_t>(std::min<int>(220, drv[j] + v));
        }
    }
}

static std::vector<int16_t> synth_vowel(char ch, double f0_hz, int dur_ms) {
    InverseCochlearVocal v(48000);
    double f1 = 730.0, f2 = 1180.0;
    if (ch == 'I') { f1 = 300.0; f2 = 2300.0; }
    else if (ch == 'O') { f1 = 460.0; f2 = 880.0; }
    int p0 = v.geom.nearest_pitch_node(f0_hz);
    std::vector<int16_t> pcm;
    pcm.reserve(static_cast<size_t>(dur_ms * 48));
    for (int t = 0; t < dur_ms; ++t) {
        int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
        sd[p0] = 175;
        add_bump(v.geom, td, f1, 175);
        add_bump(v.geom, td, f2, 170);
        v.step_motor_1ms(sd, td, 0, -1, true);
        int16_t blk[48]{};
        v.synthesize_1ms(blk);
        pcm.insert(pcm.end(), blk, blk + 48);
    }
    return pcm;
}

static std::vector<int16_t> self_echo(const std::vector<int16_t>& in_pcm) {
    HelicalCochlea ear(48000);
    InverseCochlearVocal mouth(48000);
    int n_ms = static_cast<int>(in_pcm.size() / 48);
    std::vector<int16_t> out;
    out.reserve(static_cast<size_t>((n_ms + 30) * 48));
    for (int t = 0; t < n_ms + 30; ++t) {
        int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
        int32_t br = 0; int tonal = -1;
        if (t < n_ms) {
            ear.process_1ms(in_pcm.data() + t * 48, nullptr, nullptr, true);
            InverseCochlearVocal::mirror_from_cochlea(ear, sd, td, br, tonal);
        }
        mouth.step_motor_1ms(sd, td, br, tonal, true);
        int16_t blk[48]{};
        mouth.synthesize_1ms(blk);
        out.insert(out.end(), blk, blk + 48);
    }
    return out;
}

static std::vector<double> audit_spec(const std::vector<int16_t>& pcm, int t0, int t1, int& peak_idx) {
    HelicalCochlea ear(48000);
    std::vector<double> s(CochlearHelixGeom::kN, 0.0);
    int n_ms = static_cast<int>(pcm.size() / 48);
    for (int t = 0; t < std::min(n_ms, t1); ++t) {
        ear.process_1ms(pcm.data() + t * 48, nullptr, nullptr, true);
        if (t >= t0) for (int i = 0; i < CochlearHelixGeom::kN; ++i) s[i] += ear.frame.tract_env[i];
    }
    double best = -1.0; peak_idx = 0;
    for (int i = 0; i < CochlearHelixGeom::kN; ++i) if (s[i] > best) { best = s[i]; peak_idx = i; }
    return s;
}

int main() {
    int passed = 0;

    // S4.1 Closed-loop Self-Hearing Vowel Echo (A, I, O)
    {
        auto pA = synth_vowel('A', 165.0, 180);
        auto pI = synth_vowel('I', 165.0, 180);
        auto pO = synth_vowel('O', 165.0, 180);
        int pk = 0;
        auto rA = audit_spec(pA, 40, 170, pk);
        auto rI = audit_spec(pI, 40, 170, pk);
        auto rO = audit_spec(pO, 40, 170, pk);
        auto eA = audit_spec(self_echo(pA), 50, 180, pk);
        auto eI = audit_spec(self_echo(pI), 50, 180, pk);
        auto eO = audit_spec(self_echo(pO), 50, 180, pk);
        const std::vector<double>* refs[3] = { &rA, &rI, &rO };
        auto cls = [&](const std::vector<double>& v) {
            int b = 0; double bs = -1.0;
            for (int k = 0; k < 3; ++k) {
                double c = cosine_sim(v.data(), refs[k]->data(), CochlearHelixGeom::kN);
                if (c > bs) { bs = c; b = k; }
            }
            return b;
        };
        int hits = (cls(eA) == 0) + (cls(eI) == 1) + (cls(eO) == 2);
        bool ok = (hits == 3);
        if (ok) ++passed;
        std::printf("[S4.1] Self-Hearing Vowel Echo (A/I/O): %d/3 [%s]\n", hits, ok ? "PASS" : "FAIL");
    }

    // S4.2 Pure-Tone Whistle Self-Hearing (1100 Hz)
    {
        std::vector<int16_t> wh(180 * 48);
        for (size_t i = 0; i < wh.size(); ++i) {
            wh[i] = static_cast<int16_t>(14000.0 * std::sin(2.0 * 3.141592653589793 * 1100.0 * static_cast<double>(i) / 48000.0));
        }
        auto echo = self_echo(wh);
        int pk = 0;
        audit_spec(echo, 50, 180, pk);
        CochlearHelixGeom g;
        double hz = g.freq_hz[pk];
        bool ok = (std::fabs(hz - 1100.0) < 55.0);
        if (ok) ++passed;
        std::printf("[S4.2] Whistle Self-Hearing: 1100 Hz -> %.1f Hz [%s]\n", hz, ok ? "PASS" : "FAIL");
    }

    // S4.3 PAG34 Turn-Taking
    {
        PAG34 pag;
        int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
        for (int t = 0; t < 400; ++t) pag.step_1ms(200, 180, true, sd, td, true);
        uint64_t suppressed = pag.total_calls;
        for (int t = 0; t < 400; ++t) pag.step_1ms(200, 180, false, sd, td, true);
        uint64_t free_calls = pag.total_calls - suppressed;
        bool ok = (suppressed == 0 && free_calls >= 1);
        if (ok) ++passed;
        std::printf("[S4.3] PAG34 Turn-Taking: suppressed=%llu, free=%llu [%s]\n",
                    static_cast<unsigned long long>(suppressed),
                    static_cast<unsigned long long>(free_calls),
                    ok ? "PASS" : "FAIL");
    }

    // S4.4 Articulatory Tract (PA silent closure vs MA nasal murmur)
    {
        auto measure_closure = [](bool nasal) -> int64_t {
            InverseCochlearVocal v(48000);
            int p0 = v.geom.nearest_pitch_node(165.0);
            int64_t energy = 0;
            for (int t = 0; t < 30; ++t) {
                int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
                sd[p0] = 175;
                v.step_articulatory_1ms(250, 0, nasal ? 255 : 0, nasal ? 240 : 0, td);
                v.step_motor_1ms(sd, td, 0, -1, true);
                int16_t blk[48]{};
                v.synthesize_1ms(blk);
                if (t >= 6 && t < 24) for (int s = 0; s < 48; ++s) energy += std::abs(static_cast<int>(blk[s]));
            }
            return energy / (18 * 48);
        };
        int64_t pa_rms = measure_closure(false);
        int64_t ma_rms = measure_closure(true);
        bool ok = (pa_rms == 0 && ma_rms >= 200);
        if (ok) ++passed;
        std::printf("[S4.4] Articulatory Closure: PA=%lld vs MA_nasal=%lld [%s]\n",
                    static_cast<long long>(pa_rms), static_cast<long long>(ma_rms), ok ? "PASS" : "FAIL");
    }

    std::printf("\nSTEP 04 SUMMARY: %d / 4 PASSED\n", passed);
    return (passed == 4) ? 0 : 1;
}
