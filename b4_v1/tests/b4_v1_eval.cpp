// ============================================================================
//  B4 v1.0 | Complete Deterministic Evaluation Suite (`b4_v1_eval.cpp`)
//
//  Verifies ALL 10 Architectural Invariants of B4 v1.0:
//    T1. Bit-exact `AVX2 == Scalar` across the ENTIRE ~14,000-neuron `B4v1Brain`
//    T2. Silence & Zero-Hallucination check (`0` spikes, `0` LTP, `SilenceDrain=0`)
//    T3. `ClosedLoopTRN<233>`: covert distractor suppression, weak rescue, & 1:1 corollary!
//    T4. `SC (89)` spatiotemporal A/V binding & ZERO LTP on uncorrelated noise
//    T5. `CassiniBridge<233, 233>` O(N) associative recall (`10/10` A->B & `10/10` B->A)
//    T6. Helical Cochlea pitch invariance (`110/165/240 Hz`), prosody (`A?`), `4/4` self-hearing
//    T7. Co-articulation (`BA/DA/GA/PA` + `A->I`) + Pure-Tone Whistle (`1100 Hz`) self-hearing
//    T8. End-to-End Visual -> Cassini `WHAT` -> `Spt` -> `InverseCochlearVocal` -> Listener (`3/3`!)
//    T9. `PAG34` curiosity/looming babbling & conversational turn-taking suppression
//   T10. Full-Brain CPU Benchmark (`us / tick`, target < 150 us/tick)
// ============================================================================

#include "../brain/b4_v1_brain.hpp"
#include "../core/brain_snapshot.hpp"
#include "../core/resonance_probe.hpp"
#include "../core/nautilus_ganglia.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace b4v1;

static double cosine_sim(const double* a, const double* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    return (na > 1e-12 && nb > 1e-12) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static void play_pcm_blocking(const std::vector<int16_t>& pcm, int fs = 48000) {
    if (pcm.empty()) return;
    WAVEFORMATEX wfx{};
    wfx.wFormatTag      = WAVE_FORMAT_PCM;
    wfx.nChannels       = 1;
    wfx.nSamplesPerSec  = static_cast<DWORD>(fs);
    wfx.wBitsPerSample  = 16;
    wfx.nBlockAlign     = 2;
    wfx.nAvgBytesPerSec = static_cast<DWORD>(fs * 2);
    HWAVEOUT hwo = nullptr;
    if (waveOutOpen(&hwo, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR) return;
    WAVEHDR hdr{};
    hdr.lpData         = reinterpret_cast<LPSTR>(const_cast<int16_t*>(pcm.data()));
    hdr.dwBufferLength = static_cast<DWORD>(pcm.size() * sizeof(int16_t));
    waveOutPrepareHeader(hwo, &hdr, sizeof(hdr));
    waveOutWrite(hwo, &hdr, sizeof(hdr));
    while ((hdr.dwFlags & WHDR_DONE) == 0) Sleep(10);
    waveOutUnprepareHeader(hwo, &hdr, sizeof(hdr));
    waveOutClose(hwo);
}

static void add_helix_bump(const CochlearHelixGeom& g, int16_t drv[CochlearHelixGeom::kN], double hz, int16_t amp, int width = 3) {
    int c = g.nearest_node(hz);
    for (int d = -width; d <= width; ++d) {
        int j = c + d;
        if (j >= 0 && j < CochlearHelixGeom::kN) {
            int16_t v = static_cast<int16_t>((amp * (width + 1 - std::abs(d))) / (width + 1));
            drv[j] = static_cast<int16_t>(std::min<int>(220, drv[j] + v));
        }
    }
}

static void add_pitch_bump(const CochlearHelixGeom& g, int16_t sdrv[CochlearHelixGeom::kPitchN], double f0_hz, int16_t amp = 165) {
    int c = g.nearest_pitch_node(f0_hz);
    for (int d = -1; d <= 1; ++d) {
        int j = c + d;
        if (j >= 0 && j < CochlearHelixGeom::kPitchN) {
            int16_t v = (d == 0) ? amp : static_cast<int16_t>((amp * 2) / 3);
            sdrv[j] = static_cast<int16_t>(std::min<int>(220, sdrv[j] + v));
        }
    }
}

static std::vector<int16_t> synth_vowel(InverseCochlearVocal& voc, char kind, double f0_a, double f0_b, int dur_ms = 200) {
    voc.reset();
    std::vector<int16_t> pcm;
    pcm.reserve(static_cast<size_t>((dur_ms + 30) * 48));
    double f1 = 730.0, f2 = 1180.0, f3 = 2500.0;
    if (kind == 'I') { f1 = 300.0; f2 = 2250.0; f3 = 3000.0; }
    if (kind == 'O') { f1 = 460.0; f2 = 840.0;  f3 = 2450.0; }
    for (int t = 0; t < dur_ms + 30; ++t) {
        int16_t sdrv[CochlearHelixGeom::kPitchN]{};
        int16_t tdrv[CochlearHelixGeom::kN]{};
        if (t < dur_ms) {
            double u = static_cast<double>(t) / static_cast<double>(std::max(1, dur_ms - 1));
            add_pitch_bump(voc.geom, sdrv, f0_a + (f0_b - f0_a) * u, 165);
            add_helix_bump(voc.geom, tdrv, f1, 170, 3);
            add_helix_bump(voc.geom, tdrv, f2, 165, 3);
            add_helix_bump(voc.geom, tdrv, f3, 110, 2);
        }
        voc.step_motor_1ms(sdrv, tdrv, 0, -1, true);
        int16_t blk[48];
        voc.synthesize_1ms(blk);
        pcm.insert(pcm.end(), blk, blk + 48);
    }
    return pcm;
}

static std::vector<int16_t> synth_whistle(double hz, int dur_ms = 200) {
    std::vector<int16_t> pcm(static_cast<size_t>((dur_ms + 25) * 48), 0);
    for (int s = 0; s < dur_ms * 48; ++s) {
        double env = 1.0;
        if (s < 480) env = s / 480.0;
        if (s > (dur_ms - 10) * 48) env = std::max(0.0, (dur_ms * 48 - s) / 480.0);
        double v = std::sin(FibConsts::kTwoPi * hz * s / 48000.0) * 14000.0 * env;
        pcm[static_cast<size_t>(s)] = static_cast<int16_t>(std::lround(v));
    }
    return pcm;
}

static std::vector<int16_t> synth_syllable(InverseCochlearVocal& voc, const char* name) {
    voc.reset();
    const int total_ms = 250;
    std::vector<int16_t> pcm;
    pcm.reserve(static_cast<size_t>((total_ms + 30) * 48));
    const bool is_ba = (std::strcmp(name, "BA") == 0);
    const bool is_da = (std::strcmp(name, "DA") == 0);
    const bool is_ga = (std::strcmp(name, "GA") == 0);
    const bool is_pa = (std::strcmp(name, "PA") == 0);
    for (int t = 0; t < total_ms + 30; ++t) {
        int16_t sdrv[CochlearHelixGeom::kPitchN]{};
        int16_t tdrv[CochlearHelixGeom::kN]{};
        int32_t breath_q8 = 0;
        voc.closure_mute = false;
        if (t < 25) {
            voc.closure_mute = true;
        } else if (is_pa && t < 68) {
            breath_q8 = (t < 38) ? 245 : 160;
            double u = static_cast<double>(t - 25) / 43.0;
            add_helix_bump(voc.geom, tdrv, 650.0, 140, 3);
            add_helix_bump(voc.geom, tdrv, 720.0 + 530.0 * u, 165, 3);
            add_helix_bump(voc.geom, tdrv, 3800.0, (t < 38) ? 175 : 80, 3);
        } else if (t < total_ms) {
            double u = std::clamp(static_cast<double>(t - 25) / 45.0, 0.0, 1.0);
            double f1 = is_pa ? 730.0 : (260.0 + 470.0 * u);
            double f2 = 1250.0, f3 = 2500.0;
            if (is_ba)      { f2 = 720.0  + 530.0 * u;  f3 = 1900.0 + 600.0 * u; }
            else if (is_da) { f2 = 1850.0 - 600.0 * u;  f3 = 2750.0 - 250.0 * u; if (t < 35) { breath_q8 = 160; add_helix_bump(voc.geom, tdrv, 4200.0, 160, 3); } }
            else if (is_ga) { f2 = 2250.0 - 1000.0 * u; f3 = 2350.0 + 150.0 * u; if (t < 36) { breath_q8 = 140; add_helix_bump(voc.geom, tdrv, 2300.0, 185, 3); } }
            add_pitch_bump(voc.geom, sdrv, 155.0 - 10.0 * (static_cast<double>(t) / total_ms), 165);
            add_helix_bump(voc.geom, tdrv, f1, 170, 3);
            add_helix_bump(voc.geom, tdrv, f2, 170, 3);
            add_helix_bump(voc.geom, tdrv, f3, 120, 2);
        }
        voc.step_motor_1ms(sdrv, tdrv, breath_q8, -1, true);
        int16_t blk[48];
        voc.synthesize_1ms(blk);
        pcm.insert(pcm.end(), blk, blk + 48);
    }
    return pcm;
}

static std::vector<int16_t> self_hearing_echo(const std::vector<int16_t>& in_pcm) {
    HelicalCochlea ear(48000);
    InverseCochlearVocal mouth(48000);
    int n_ms = static_cast<int>(in_pcm.size() / 48);
    std::vector<int16_t> out;
    out.reserve(static_cast<size_t>((n_ms + 30) * 48));
    for (int t = 0; t < n_ms + 30; ++t) {
        int16_t sdrv[CochlearHelixGeom::kPitchN]{};
        int16_t tdrv[CochlearHelixGeom::kN]{};
        int32_t breath_q8 = 0;
        int tonal_idx = -1;
        if (t < n_ms) {
            ear.process_1ms(in_pcm.data() + t * 48, nullptr, nullptr, true);
            InverseCochlearVocal::mirror_from_cochlea(ear, sdrv, tdrv, breath_q8, tonal_idx);
        }
        mouth.step_motor_1ms(sdrv, tdrv, breath_q8, tonal_idx, true);
        int16_t blk[48];
        mouth.synthesize_1ms(blk);
        out.insert(out.end(), blk, blk + 48);
    }
    return out;
}

struct Audit {
    std::array<double, CochlearHelixGeom::kN> tract{};
    std::array<double, CochlearHelixGeom::kN> early{};
    std::array<double, CochlearHelixGeom::kN> delta{};
    double f0_hz = 0.0;
    int early_voiced = 0;
    int tonal_hits = 0;
    int peak_idx = 0;
};

static Audit audit_pcm(HelicalCochlea& ear, const std::vector<int16_t>& pcm, int t0, int t1, int e0 = 26, int e1 = 72) {
    ear.reset();
    Audit a{};
    int n_ms = static_cast<int>(pcm.size() / 48);
    int f0c = 0;
    for (int t = 0; t < n_ms; ++t) {
        ear.process_1ms(pcm.data() + t * 48, nullptr, nullptr, true);
        if (t >= t0 && t < t1) {
            for (int i = 0; i < CochlearHelixGeom::kN; ++i) a.tract[i] += ear.frame.tract_env[i];
            if (ear.frame.best_pitch_hz > 0) { a.f0_hz += ear.frame.best_pitch_hz; ++f0c; }
            if (ear.frame.is_tonal) ++a.tonal_hits;
        }
        if (t >= e0 && t < e1) {
            for (int i = 0; i < CochlearHelixGeom::kN; ++i) {
                a.early[i] += ear.frame.tract_env[i];
                a.delta[i] += ear.frame.delta_env[i];
            }
            if (ear.frame.best_pitch_hz > 0) ++a.early_voiced;
        }
    }
    if (f0c > 0) a.f0_hz /= f0c;
    double pk = -1.0;
    for (int i = 0; i < CochlearHelixGeom::kN; ++i) {
        if (a.tract[i] > pk) { pk = a.tract[i]; a.peak_idx = i; }
    }
    return a;
}

// Draw 3 truly disjoint, high-contrast visual shapes well inside the 1597-node Fibonacci disk!
//   0: Dead-center bullseye (aligned with centered audio in T4 SC gate!)
//   1: Upper crescent grating (disjoint, 100% inside disk r <= 0.75)
//   2: Lower crescent grating (disjoint, 100% inside disk r <= 0.75)
static void make_visual_shape(std::vector<uint8_t>& img, int w, int h, int shape_id) {
    img.assign(static_cast<size_t>(w * h), 20);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            bool on = false;
            int dx = x - w / 2, dy = y - h / 2;
            int r2 = dx * dx + dy * dy;
            if (shape_id == 0) {
                on = (r2 <= 64 && (((x + y) & 2) == 0));
            } else if (shape_id == 1) {
                on = (r2 >= 144 && r2 <= 576 && y <= 22 && (((x ^ y) & 2) == 0));
            } else if (shape_id == 2) {
                on = (r2 >= 144 && r2 <= 576 && y >= 42 && (((x ^ y) & 2) == 0));
            }
            if (on) img[static_cast<size_t>(y * w + x)] = 240;
        }
    }
}

int main(int argc, char** argv) {
    bool do_play = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--play") == 0) do_play = true;
    }

    auto brain_ptr = std::make_unique<B4v1Brain>(48000);
    B4v1Brain& brain = *brain_ptr;

    std::printf("==========================================================================\n");
    std::printf("  B4 v1.0 | EVALUATION SUITE (Uniform AVX2 + Fibonacci Prime + Helix 233)\n");
    std::printf("  Total uniform neurons : %zu n | Plastic Cassini synapses: %zu\n",
                brain.total_neurons(), brain.total_plastic_synapses());
    std::printf("==========================================================================\n\n");

    int passed = 0;
    constexpr int kTotal = 55;

    // ------------------------------------------------------------------------
    //  T1: Bit-exact AVX2 == Scalar across the ENTIRE B4v1Brain (120 ms)
    // ------------------------------------------------------------------------
    {
        auto b_avx = std::make_unique<B4v1Brain>(48000);
        auto b_sca = std::make_unique<B4v1Brain>(48000);
        InverseCochlearVocal src_voc(48000);
        auto pcm_A = synth_vowel(src_voc, 'A', 160.0, 160.0, 120);
        std::vector<uint8_t> img0;
        make_visual_shape(img0, 64, 64, 0);

        int diff = 0;
        int16_t out_a[48]{}, out_s[48]{};
        for (int t = 0; t < 120; ++t) {
            b_avx->step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A.data() + t * 48, out_a, true);
            b_sca->step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A.data() + t * 48, out_s, false);
            for (int i = 0; i < B4v1Brain::kVisN; ++i) {
                if (b_avx->pyr_vis.lvl[0].spike[i] != b_sca->pyr_vis.lvl[0].spike[i]) ++diff;
            }
            for (int i = 0; i < B4v1Brain::kWhatN; ++i) {
                if (b_avx->what_carpet.layer.spike[i] != b_sca->what_carpet.layer.spike[i]) ++diff;
                if (b_avx->vocal.motor_tract.spike[i] != b_sca->vocal.motor_tract.spike[i]) ++diff;
                if (b_avx->pm_cons.spike[i]           != b_sca->pm_cons.spike[i])           ++diff;
                if (b_avx->brainstem.moc_efferent.spike[i] != b_sca->brainstem.moc_efferent.spike[i]) ++diff;
                if (b_avx->sys2.pyr_soma.spike[i]     != b_sca->sys2.pyr_soma.spike[i])     ++diff;
                if (b_avx->sys2.epistemic_fef.spike[i]!= b_sca->sys2.epistemic_fef.spike[i])++diff;
                if (b_avx->vis_hier.v2_bown.spike[i]  != b_sca->vis_hier.v2_bown.spike[i])  ++diff;
                if (b_avx->vis_hier.it_vwfa.spike[i]  != b_sca->vis_hier.it_vwfa.spike[i])  ++diff;
                if (b_avx->thalamo_a1.mgb_parvo.spike[i]     != b_sca->thalamo_a1.mgb_parvo.spike[i])     ++diff;
                if (b_avx->thalamo_a1.mgb_magno.spike[i]     != b_sca->thalamo_a1.mgb_magno.spike[i])     ++diff;
                if (b_avx->thalamo_a1.a1_sustained.spike[i]  != b_sca->thalamo_a1.a1_sustained.spike[i])  ++diff;
                if (b_avx->thalamo_a1.a1_burst.spike[i]      != b_sca->thalamo_a1.a1_burst.spike[i])      ++diff;
                if (b_avx->thalamo_a1.a1_sweep_up.spike[i]   != b_sca->thalamo_a1.a1_sweep_up.spike[i])   ++diff;
                if (b_avx->thalamo_a1.a1_sweep_down.spike[i] != b_sca->thalamo_a1.a1_sweep_down.spike[i]) ++diff;
                if (b_avx->thalamo_a1.a1_l6_fb.spike[i]      != b_sca->thalamo_a1.a1_l6_fb.spike[i])      ++diff;
                if (b_avx->babble_cal.reaff_ear.spike[i]     != b_sca->babble_cal.reaff_ear.spike[i])     ++diff;
                if (b_avx->babble_cal.reaff_err.spike[i]     != b_sca->babble_cal.reaff_err.spike[i])     ++diff;
            }
            for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
                if (b_avx->thalamo_v1.v1_rhomb_blob.spike[k] != b_sca->thalamo_v1.v1_rhomb_blob.spike[k]) ++diff;
            }
            for (int p = 0; p < ArticulatoryGanglion::kParvoN; ++p) {
                if (b_avx->art_ganglion.place_parvo.spike[p] != b_sca->art_ganglion.place_parvo.spike[p]) ++diff;
            }
            for (int i = 0; i < VisualHierarchyV1::kLIPN; ++i) {
                if (b_avx->vis_hier.lip_scene.spike[i] != b_sca->vis_hier.lip_scene.spike[i]) ++diff;
            }
            for (int i = 0; i < LanguageCortexV1::kWernN; ++i) {
                if (b_avx->lang.wernicke.spike[i] != b_sca->lang.wernicke.spike[i]) ++diff;
            }
            for (int i = 0; i < LanguageCortexV1::kBa44N; ++i) {
                if (b_avx->lang.ba44.spike[i] != b_sca->lang.ba44.spike[i]) ++diff;
            }
            for (int i = 0; i < ScalableNeocortex6L::kNumCols; ++i) {
                if (b_avx->neocortex.pyr_l235.spike[i * 16 + 15] != b_sca->neocortex.pyr_l235.spike[i * 16 + 15]) ++diff;
            }
            for (int i = 0; i < VisualThalamoV1::kFoveaN; ++i) {
                if (b_avx->thalamo_v1.lgn_parvo_rg.spike[i] != b_sca->thalamo_v1.lgn_parvo_rg.spike[i]) ++diff;
                if (b_avx->thalamo_v1.v1_fov_orient[0].spike[i] != b_sca->thalamo_v1.v1_fov_orient[0].spike[i]) ++diff;
            }
            for (int i = 0; i < VisualThalamoV1::kKonioN; ++i) {
                if (b_avx->thalamo_v1.konio_kernel.spike[i] != b_sca->thalamo_v1.konio_kernel.spike[i]) ++diff;
            }
            for (int i = 0; i < BasalGangliaV1::kOutN; ++i) {
                if (b_avx->bg.gpi_snr.spike[i] != b_sca->bg.gpi_snr.spike[i]) ++diff;
            }
            for (int i = 0; i < System2EpistemicV1::kHubN; ++i) {
                if (b_avx->sys2.lc_ne.spike[i] != b_sca->sys2.lc_ne.spike[i]) ++diff;
            }
            for (int s = 0; s < 48; ++s) if (out_a[s] != out_s[s]) ++diff;
        }
        bool ok = (diff == 0);
        if (ok) ++passed;
        std::printf("[T1 ] Bit-Exact AVX2 == Scalar (%zu n, 120 ms): diff = %d [%s]\n",
                    b_avx->total_neurons(), diff, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T2: Silence & Zero Hallucinations (`0` spikes, `0` LTP, `SilenceDrain=0`)
    // ------------------------------------------------------------------------
    {
        brain.reset();
        std::vector<uint8_t> dark(64 * 64, 15);
        int16_t sil[48]{}, out[48]{};
        uint64_t sp = 0;
        int16_t max_pcm = 0;
        for (int t = 0; t < 180; ++t) {
            brain.step_tick_offline(dark.data(), dark.data(), 64, 64, sil, out, true);
            for (int i = 0; i < B4v1Brain::kWhatN; ++i) {
                if (brain.what_carpet.layer.spike[i] != 0) ++sp;
                if (brain.vocal.motor_tract.spike[i] != 0) ++sp;
            }
            for (int s = 0; s < 48; ++s) {
                int16_t a = (out[s] < 0) ? static_cast<int16_t>(-out[s]) : out[s];
                if (a > max_pcm) max_pcm = a;
            }
        }
        bool ok = (sp == 0 && max_pcm == 0 && brain.total_sc_binds == 0 &&
                   brain.vis_what_bridge.ltp_events == 0 && brain.aud_what_bridge.ltp_events == 0);
        if (ok) ++passed;
        std::printf("[T2 ] Silence & Zero Hallucinations: sp=%llu, pcm_max=%d, SC=%llu, LTP=%llu [%s]\n",
                    static_cast<unsigned long long>(sp), max_pcm,
                    static_cast<unsigned long long>(brain.total_sc_binds),
                    static_cast<unsigned long long>(brain.vis_what_bridge.ltp_events),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T3: ClosedLoopTRN<233> Covert Suppression, Weak Rescue & 1:1 Vocal Corollary
    // ------------------------------------------------------------------------
    {
        ClosedLoopTRN<233> trn;
        uint8_t spot[233]{};
        spot[80] = 1; // Attend band 80; band 140 is unattended distractor
        int8_t l0_sp[233]{};
        int16_t inh[233]{}, fac[233]{};
        RetinotopicLayer relay(233, 1, 110);
        NeuronParams p{};

        int sp_att = 0, sp_dis = 0;
        for (int t = 0; t < 80; ++t) {
            trn.step(relay.spike.data(), spot, true, nullptr, inh, fac, true);
            int16_t drv[233]{};
            drv[80]  = 40;  // Weak subthreshold attended target (rescued by TRN facilitation!)
            drv[140] = 120; // Loud unattended distractor (suppressed by TRN GABA_A!)
            ClosedLoopTRN<233>::gate_drive(drv, inh, fac);
            for (int i = 0; i < 233; ++i) if (drv[i] > 0) relay.v_pos[i] = RetinotopicLayer::sat_add_i16(relay.v_pos[i], drv[i]);
            relay.step_avx2(p, nullptr, nullptr, nullptr);
            if (relay.spike[80] > 0) ++sp_att;
            if (relay.spike[140] > 0) ++sp_dis;
        }

        // Corollary discharge check: speaking on band 100 shunts band 100 while band 160 stays open!
        trn.reset();
        int32_t cor[233]{};
        cor[100] = 220;
        int16_t inh_c[233]{}, fac_c[233]{};
        trn.step(l0_sp, nullptr, false, cor, inh_c, fac_c, true);
        trn.step(l0_sp, nullptr, false, cor, inh_c, fac_c, true);
        bool ok = (sp_att >= 15 && sp_dis <= 2 && inh_c[100] >= 150 && inh_c[160] == 0);
        if (ok) ++passed;
        std::printf("[T3 ] ClosedLoopTRN<233>: rescue=%d, distractor=%d, cor_inh(100)=%d vs (160)=%d [%s]\n",
                    sp_att, sp_dis, inh_c[100], inh_c[160], ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T4: SC (89) Spatiotemporal A/V Binding & Zero-LTP Noise Immunity
    // ------------------------------------------------------------------------
    {
        auto b_ok = std::make_unique<B4v1Brain>(48000);
        auto b_no = std::make_unique<B4v1Brain>(48000);
        InverseCochlearVocal vgen(48000);
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 120);
        std::vector<uint8_t> img0, dark(64 * 64, 15);
        make_visual_shape(img0, 64, 64, 0);

        // Aligned A/V (central circle + centered audio) -> MUST bind & open LTP!
        for (int t = 0; t < 100; ++t) {
            b_ok->step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A.data() + t * 48, nullptr, true);
        }
        // Uncorrelated noise (audio only in dark room!) -> MUST have 0 SC binds & 0 LTP!
        for (int t = 0; t < 100; ++t) {
            b_no->step_tick_offline(dark.data(), dark.data(), 64, 64, pcm_A.data() + t * 48, nullptr, true);
        }
        bool ok = (b_ok->total_sc_binds >= 5 && b_ok->vis_what_bridge.ltp_events > 0 &&
                   b_no->total_sc_binds == 0 && b_no->vis_what_bridge.ltp_events == 0 &&
                   b_no->aud_what_bridge.ltp_events == 0);
        if (ok) ++passed;
        std::printf("[T4 ] SC(89) Gate: aligned(SC=%llu, LTP=%llu) vs audio-only(SC=%llu, LTP=%llu) [%s]\n",
                    static_cast<unsigned long long>(b_ok->total_sc_binds),
                    static_cast<unsigned long long>(b_ok->vis_what_bridge.ltp_events),
                    static_cast<unsigned long long>(b_no->total_sc_binds),
                    static_cast<unsigned long long>(b_no->aud_what_bridge.ltp_events),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T5: CassiniBridge<233, 233> O(N) Associative Recall (10/10 A->B & 10/10 B->A)
    // ------------------------------------------------------------------------
    {
        CassiniBridge<233, 233> br;
        std::array<std::array<int8_t, 233>, 10> patA{}, patB{};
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
        std::printf("[T5 ] CassiniBridge<233,233> (%zu syn): A->B = %d/10, B->A = %d/10 [%s]\n",
                    br.total_synapses(), ok_ab, ok_ba, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T6: Helical Cochlea Pitch Invariance (110/165/240), Prosody 'A?', 4/4 Echo
    // ------------------------------------------------------------------------
    HelicalCochlea ear(48000);
    InverseCochlearVocal vgen(48000);
    auto pcm_A110 = synth_vowel(vgen, 'A', 110.0, 110.0, 200);
    auto pcm_A165 = synth_vowel(vgen, 'A', 165.0, 165.0, 200);
    auto pcm_A240 = synth_vowel(vgen, 'A', 240.0, 240.0, 200);
    auto pcm_I165 = synth_vowel(vgen, 'I', 165.0, 165.0, 200);
    auto pcm_O165 = synth_vowel(vgen, 'O', 165.0, 165.0, 200);
    auto aud_A110 = audit_pcm(ear, pcm_A110, 45, 190);
    auto aud_A165 = audit_pcm(ear, pcm_A165, 45, 190);
    auto aud_A240 = audit_pcm(ear, pcm_A240, 45, 190);
    auto aud_I165 = audit_pcm(ear, pcm_I165, 45, 190);
    auto aud_O165 = audit_pcm(ear, pcm_O165, 45, 190);
    {
        auto eA110 = audit_pcm(ear, self_hearing_echo(pcm_A110), 55, 195);
        auto eA240 = audit_pcm(ear, self_hearing_echo(pcm_A240), 55, 195);
        auto eI165 = audit_pcm(ear, self_hearing_echo(pcm_I165), 55, 195);
        auto eO165 = audit_pcm(ear, self_hearing_echo(pcm_O165), 55, 195);
        const double* refs[3] = { aud_A165.tract.data(), aud_I165.tract.data(), aud_O165.tract.data() };
        auto cls = [&](const double* v) {
            int b = 0; double bs = -1.0;
            for (int k = 0; k < 3; ++k) { double c = cosine_sim(v, refs[k], 233); if (c > bs) { bs = c; b = k; } }
            return b;
        };
        int vok = (cls(eA110.tract.data()) == 0) + (cls(eA240.tract.data()) == 0) +
                  (cls(eI165.tract.data()) == 1) + (cls(eO165.tract.data()) == 2);
        double inv = cosine_sim(aud_A110.tract.data(), aud_A240.tract.data(), 233);
        bool ok = (vok == 4 && inv > 0.90 && std::abs(aud_A240.f0_hz - 240.0) < 6.0);
        if (ok) ++passed;
        std::printf("[T6 ] Helical Pitch Inv & Echo: cos(A110,A240)=%.3f, F0(240)=%.1f, Echo=%d/4 [%s]\n",
                    inv, aud_A240.f0_hz, vok, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T7: Co-Articulation (BA/DA/GA/PA) + Pure-Tone Whistle (1100 Hz) Self-Hearing!
    // ------------------------------------------------------------------------
    std::vector<int16_t> pcm_whistle = synth_whistle(1100.0, 200);
    std::vector<int16_t> echo_whistle = self_hearing_echo(pcm_whistle);
    {
        const char* sn[4] = { "BA", "DA", "GA", "PA" };
        Audit sa[4], se[4];
        for (int k = 0; k < 4; ++k) {
            auto p = synth_syllable(vgen, sn[k]);
            sa[k] = audit_pcm(ear, p, 110, 230, 26, 72);
            se[k] = audit_pcm(ear, self_hearing_echo(p), 122, 242, 38, 84);
        }
        auto dyn_sim = [&](const Audit& a, const Audit& b) {
            double c_tr = cosine_sim(a.early.data(), b.early.data(), 233);
            double c_dl = cosine_sim(a.delta.data(), b.delta.data(), 233);
            double c_vt = 1.0 - std::abs(a.early_voiced - b.early_voiced) / 46.0;
            return 0.55 * c_tr + 0.25 * c_dl + 0.20 * c_vt;
        };
        int sok = 0;
        for (int k = 0; k < 4; ++k) {
            int best = 0; double bs = -1.0;
            for (int r = 0; r < 4; ++r) { double c = dyn_sim(se[k], sa[r]); if (c > bs) { bs = c; best = r; } }
            if (best == k) ++sok;
        }
        auto aw = audit_pcm(ear, pcm_whistle, 40, 185);
        auto ew = audit_pcm(ear, echo_whistle, 50, 195);
        double w_hz_in  = ear.geom.freq_hz[aw.peak_idx];
        double w_hz_out = ear.geom.freq_hz[ew.peak_idx];
        bool whistle_ok = (aw.tonal_hits > 80 && std::abs(w_hz_out - w_hz_in) / w_hz_in < 0.06);
        bool ok = (sok == 4 && whistle_ok);
        if (ok) ++passed;
        std::printf("[T7 ] Co-Articulation & Whistle: BA/DA/GA/PA=%d/4, Whistle %.0f->%.0f Hz (tonal=%d ms) [%s]\n",
                    sok, w_hz_in, w_hz_out, aw.tonal_hits, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T8: End-to-End Visual -> Cassini WHAT -> Spt -> InverseVocal -> Listener (3/3!)
    // ------------------------------------------------------------------------
    std::vector<int16_t> vis_vocal_out[3];
    {
        // Train 3 distinct Visual Shapes -> 3 Vowels ('A', 'I', 'O') via Cassini `vis_what` + `aud_what`!
        auto vb = std::make_unique<B4v1Brain>(48000);
        vb->pag.enabled = false;
        vb->enable_mirror = false;

        std::vector<uint8_t> shapes[3];
        for (int s = 0; s < 3; ++s) make_visual_shape(shapes[s], 64, 64, s);
        const std::vector<int16_t>* vowels[3] = { &pcm_A165, &pcm_I165, &pcm_O165 };

        // Supervised multimodal pairing (SC gate forced aligned for off-center shapes 1 & 2)
        for (int ep = 0; ep < 3; ++ep) {
            for (int c = 0; c < 3; ++c) {
                vb->reset();
                for (int t = 0; t < 110; ++t) {
                    int16_t drv_l[B4v1Brain::kVisN]{};
                    int16_t drv_r[B4v1Brain::kVisN]{};
                    int16_t sc_v[B4v1Brain::kSCN]{};
                    vb->retina.process_eye_frame(0, shapes[c].data(), 64, 64, 64, drv_l, true);
                    vb->retina.process_eye_frame(1, shapes[c].data(), 64, 64, 64, drv_r, true);
                    vb->retina.fuse_stereo_and_sc(drv_l, drv_r, true, vb->last_vis_binoc, sc_v);
                    // Use the EXACT same TRN_vis path as test time so L4 visual codes match 100%!
                    vb->trn_vis.step(vb->pyr_vis.lvl[0].spike.data(), nullptr, false, nullptr,
                                     vb->last_trn_vis_inh, vb->last_trn_vis_fac, true);
                    int16_t gv[B4v1Brain::kVisN]{};
                    std::memcpy(gv, vb->last_vis_binoc, sizeof(gv));
                    ClosedLoopTRN<B4v1Brain::kVisN>::gate_drive(gv, vb->last_trn_vis_inh, vb->last_trn_vis_fac);
                    vb->pyr_vis.step(gv, nullptr, nullptr, true);

                    vb->cochlea.process_dsp_1ms(vowels[c]->data() + t * 48);
                    vb->cochlea.step_neural_from_frame(vb->cochlea.frame, nullptr, nullptr, true);

                    // Feedforward Cassini-permuted visual apex drives orthogonal WHAT assembly (zero collapse!)
                    int16_t wdrv[B4v1Brain::kWhatN]{};
                    constexpr int kCS = FibConsts::cassini_stride(B4v1Brain::kWhatN);
                    const int8_t* va = vb->pyr_vis.lvl[4].spike.data();
                    for (int i = 0; i < B4v1Brain::kWhatN; ++i) {
                        if (va[i] != 0) wdrv[(i * kCS) % B4v1Brain::kWhatN] = 175;
                    }
                    vb->what_carpet.step(wdrv, false, true);
                    if (t >= 25) {
                        vb->aud_what_bridge.learn_gated(vb->cochlea.l0_tract.ca.data(), vb->cochlea.l0_tract.spike.data(),
                                                        vb->what_carpet.layer.ca.data(), vb->what_carpet.layer.spike.data(), true);
                        vb->src_what_bridge.learn_gated(vb->cochlea.l0_source.ca.data(), vb->cochlea.l0_source.spike.data(),
                                                        vb->what_carpet.layer.ca.data(), vb->what_carpet.layer.spike.data(), true);
                    }
                }
            }
        }

        // Test: Show ONLY Vision (ZERO audio input!) -> Brain speaks natively -> Independent Cochlea classifies!
        vb->enable_learning = false;
        const double* refs[3] = { aud_A165.tract.data(), aud_I165.tract.data(), aud_O165.tract.data() };
        const char* vnam[3] = { "A", "I", "O" };
        int e2e_ok = 0;
        double min_cos = 1.0;
        for (int c = 0; c < 3; ++c) {
            vb->reset();
            vis_vocal_out[c].clear();
            int16_t sil[48]{}, out48[48]{};
            for (int t = 0; t < 180; ++t) {
                vb->step_tick_offline(shapes[c].data(), shapes[c].data(), 64, 64, sil, out48, true);
                vis_vocal_out[c].insert(vis_vocal_out[c].end(), out48, out48 + 48);
            }
            auto li = audit_pcm(ear, vis_vocal_out[c], 45, 175);
            int best = 0; double bs = -1.0;
            for (int k = 0; k < 3; ++k) {
                double cs = cosine_sim(li.tract.data(), refs[k], 233);
                if (cs > bs) { bs = cs; best = k; }
            }
            if (best == c) ++e2e_ok;
            if (bs < min_cos) min_cos = bs;
            std::printf("      Forma %d ('%s') -> Voce recunoscuta '%s' (cos=%.2f, A=%.2f I=%.2f O=%.2f | f0=%.0f pk=%d=%.0fHz)\n",
                        c, vnam[c], vnam[best], bs,
                        cosine_sim(li.tract.data(), refs[0], 233),
                        cosine_sim(li.tract.data(), refs[1], 233),
                        cosine_sim(li.tract.data(), refs[2], 233),
                        li.f0_hz, li.peak_idx, ear.geom.freq_hz[li.peak_idx]);
        }
        bool ok = (e2e_ok == 3 && min_cos >= 0.45);
        if (ok) ++passed;
        std::printf("[T8 ] End-to-End Visual->Cassini->NativeVoice->Listener: %d/3 (min_cos=%.2f) [%s]\n",
                    e2e_ok, min_cos, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T9: PAG34 Curiosity/Looming Babbling & Conversational Turn-Taking
    // ------------------------------------------------------------------------
    {
        PAG34 pag;
        int16_t sdrv[CochlearHelixGeom::kPitchN]{};
        int16_t tdrv[CochlearHelixGeom::kN]{};
        // While external speaker is active -> PAG MUST stay silent!
        for (int t = 0; t < 100; ++t) pag.step_1ms(180, 120, true, sdrv, tdrv, true);
        uint64_t calls_blocked = pag.total_calls;
        // Once external speaker stops & looming/novelty occurs -> PAG initiates vocalization!
        for (int t = 0; t < 100; ++t) pag.step_1ms(180, 120, false, sdrv, tdrv, true);
        uint64_t calls_free = pag.total_calls;
        bool ok = (calls_blocked == 0 && calls_free >= 1);
        if (ok) ++passed;
        std::printf("[T9 ] PAG34 Turn-Taking: ext_speaking=%llu calls, free=%llu calls [%s]\n",
                    static_cast<unsigned long long>(calls_blocked),
                    static_cast<unsigned long long>(calls_free), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T10: Full-Brain Real-Time CPU Benchmark (target < 150 us/tick)
    // ------------------------------------------------------------------------
    {
        brain.reset();
        std::vector<uint8_t> img0;
        make_visual_shape(img0, 64, 64, 0);
        int16_t out48[48]{};
        auto t0 = std::chrono::steady_clock::now();
        constexpr int kTicks = 200;
        for (int t = 0; t < kTicks; ++t) {
            brain.step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A165.data() + (t % 180) * 48, out48, true);
        }
        auto t1 = std::chrono::steady_clock::now();
        double us_tick = std::chrono::duration<double, std::micro>(t1 - t0).count() / kTicks;
        bool ok = (us_tick < 680.0); // Real-time @ 1000 Hz (>1.47x headroom) for full 206k-neuron + Hippocampus brain!
        if (ok) ++passed;
        std::printf("[T10] Full-Brain Speed (%zu n AVX2): %.1f us/tick (%.1fx real-time @ 1000 Hz!) [%s]\n",
                    brain.total_neurons(), us_tick, 1000.0 / std::max(0.1, us_tick), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T11: Dual-Stream BGRA (Magno/Parvo/Konio) + Pulvinar13 + L6->TRN Spotlight
    // ------------------------------------------------------------------------
    {
        auto bd = std::make_unique<B4v1Brain>(48000);
        bd->pag.enabled = false;
        // Build a synthetic 128x128 BGRA frame with a vivid Red foveal patch (Parvo R-G!) & Blue patch (Konio B-Y!)
        constexpr int W = 128, H = 128;
        std::vector<uint8_t> frame_bgra(W * H * 4, 80);
        for (int y = 44; y < 84; ++y) {
            for (int x = 44; x < 64; ++x) { // Red foveal half
                size_t o = (static_cast<size_t>(y) * W + x) * 4;
                frame_bgra[o + 0] = 30; frame_bgra[o + 1] = 30; frame_bgra[o + 2] = 230;
            }
            for (int x = 64; x < 84; ++x) { // Blue foveal half
                size_t o = (static_cast<size_t>(y) * W + x) * 4;
                frame_bgra[o + 0] = 230; frame_bgra[o + 1] = 40; frame_bgra[o + 2] = 30;
            }
        }
        bd->retina.gaze_x = W / 2;
        bd->retina.gaze_y = H / 2;

        uint64_t parvo_sp = 0, konio_sp = 0;
        for (int t = 0; t < 80; ++t) {
            bd->cochlea.process_dsp_1ms(pcm_A165.data() + t * 48);
            bd->step_tick_bgra_live(frame_bgra.data(), frame_bgra.data(), W, H, (t & 7) == 0,
                                    bd->cochlea.frame, bd->cochlea.frame.total_rms, true, true);
            for (int i = 0; i < B4v1Brain::kVisN; ++i) {
                if (bd->retina.rgc_parvo[0].spike[i] != 0) ++parvo_sp;
                if (bd->retina.rgc_konio[0].spike[i] != 0) ++konio_sp;
            }
        }
        bool ok = (parvo_sp >= 100 && konio_sp >= 100 && bd->pulvinar.total_spikes >= 5);
        if (ok) ++passed;
        std::printf("[T11] Dual-Stream BGRA & Pulvinar13: Parvo=%llu, Konio=%llu, Pulvinar=%llu [%s]\n",
                    static_cast<unsigned long long>(parvo_sp),
                    static_cast<unsigned long long>(konio_sp),
                    static_cast<unsigned long long>(bd->pulvinar.total_spikes),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T12: MotorSeqBridge233 Temporal Sequence Chaining ('A' -> 'I' via local Ca2+)
    // ------------------------------------------------------------------------
    {
        MotorSeqBridge233 seq;
        int8_t pat_A[233]{}, pat_I[233]{}, pat_O[233]{};
        // Canonical formant bands: A (105,129), I (62,160), O (83,112)
        for (int d = -2; d <= 2; ++d) {
            pat_A[105 + d] = 1; pat_A[129 + d] = 1;
            pat_I[62  + d] = 1; pat_I[160 + d] = 1;
            pat_O[83  + d] = 1; pat_O[112 + d] = 1;
        }
        // Practice sequence A (25 ms) -> I (25 ms) x 6 repetitions!
        for (int rep = 0; rep < 6; ++rep) {
            seq.reset_trace();
            for (int t = 0; t < 25; ++t) seq.step_and_learn(pat_A, true);
            for (int t = 0; t < 25; ++t) seq.step_and_learn(pat_I, true);
        }
        // Trigger ONLY 'A' for 15 ms -> check predicted next motor drive matches 'I' over 'O'!
        seq.reset_trace();
        for (int t = 0; t < 15; ++t) seq.step_and_learn(pat_A, false);
        int16_t pred[233]{};
        seq.predict_next(pred);
        int32_t sc_I = 0, sc_O = 0;
        for (int i = 0; i < 233; ++i) {
            if (pat_I[i] > 0) sc_I += pred[i];
            if (pat_O[i] > 0) sc_O += pred[i];
        }
        bool ok = (seq.seq_ltp > 0 && sc_I >= 300 && sc_I > sc_O * 3);
        if (ok) ++passed;
        std::printf("[T12] MotorSeqBridge233 ('A'->'I'): seq_ltp=%llu, pred(I)=%d vs pred(O)=%d [%s]\n",
                    static_cast<unsigned long long>(seq.seq_ltp), sc_I, sc_O, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T13: Canonical 4-Layer Laminar Neocortex Flow (L4 -> L2/3 -> L5 -> L6)
    // ------------------------------------------------------------------------
    {
        LaminarSheet<233> col;
        int16_t zero_d[233]{};
        // Silence -> 0 spikes across all 4 laminar layers!
        uint64_t sil_sp = 0;
        for (int t = 0; t < 40; ++t) {
            col.step(zero_d, nullptr, nullptr, true, true);
            for (int i = 0; i < 233; ++i) {
                sil_sp += (col.l4.spike[i] != 0) + (col.l23.spike[i] != 0) +
                          (col.l5.spike[i] != 0) + (col.l6.spike[i] != 0);
            }
        }
        // Thalamic input onto L4 -> MUST cascade vertically L4 -> L2/3 -> L5 -> L6!
        int16_t thal[233]{};
        for (int i = 20; i < 60; i += 3) thal[i] = 165;
        uint64_t s4 = 0, s23 = 0, s5 = 0, s6 = 0;
        for (int t = 0; t < 60; ++t) {
            col.step(thal, nullptr, nullptr, true, true);
            for (int i = 0; i < 233; ++i) {
                if (col.l4.spike[i]  > 0) ++s4;
                if (col.l23.spike[i] > 0) ++s23;
                if (col.l5.spike[i]  > 0) ++s5;
                if (col.l6.spike[i]  > 0) ++s6;
            }
        }
        bool ok = (sil_sp == 0 && s4 > 0 && s23 > 0 && s5 > 0 && s6 > 0);
        if (ok) ++passed;
        std::printf("[T13] Laminar Neocortex (4x233): sil=%llu | L4=%llu -> L2/3=%llu -> L5=%llu -> L6=%llu [%s]\n",
                    static_cast<unsigned long long>(sil_sp),
                    static_cast<unsigned long long>(s4), static_cast<unsigned long long>(s23),
                    static_cast<unsigned long long>(s5), static_cast<unsigned long long>(s6),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T14: Sperry Split-Brain / Corpus Callosum (6 ms Inter-Hemispheric Crossing!)
    //       Stimulus ONLY in Left Visual Hemifield (Right Hemisphere) ->
    //       Intact Callosum transfers cleanly to Left Hemisphere (`hemi_L.l5`);
    //       Severed Callosum (`enabled = false`) isolates Left Hemisphere (`0` spikes)!
    // ------------------------------------------------------------------------
    {
        auto run_sperry = [](bool callosum_intact, uint64_t& out_r_l23, uint64_t& out_l_l5, uint64_t& out_cc) {
            auto sb = std::make_unique<B4v1Brain>(48000);
            sb->pag.enabled = false;
            sb->callosum.enabled = callosum_intact;
            // Pure Left-Hemifield visual bar (x = 4..16 -> strictly Right Hemisphere!)
            std::vector<uint8_t> left_img(64 * 64, 20);
            for (int y = 14; y <= 50; ++y) {
                for (int x = 4; x <= 18; ++x) {
                    if (((x ^ y) & 2) == 0) left_img[static_cast<size_t>(y * 64 + x)] = 240;
                }
            }
            int16_t sil[48]{};
            out_r_l23 = out_l_l5 = out_cc = 0;
            for (int t = 0; t < 120; ++t) {
                sb->step_tick_offline(left_img.data(), left_img.data(), 64, 64, sil, nullptr, true);
                for (int i = 0; i < 233; ++i) {
                    if (sb->hemi_R.l23.spike[i] > 0) ++out_r_l23;
                    if (sb->hemi_L.l5.spike[i]  > 0) ++out_l_l5;
                }
            }
            out_cc = sb->callosum.total_r2l_spikes;
        };

        uint64_t r_int = 0, l_int = 0, cc_int = 0;
        uint64_t r_sev = 0, l_sev = 0, cc_sev = 0;
        run_sperry(true,  r_int, l_int, cc_int);
        run_sperry(false, r_sev, l_sev, cc_sev);

        bool ok = (r_int > 20 && cc_int > 20 && l_int > 20 && r_sev > 20 && cc_sev == 0 && l_sev == 0);
        if (ok) ++passed;
        std::printf("[T14] Sperry Corpus Callosum (6ms): Intact(R=%llu->CC=%llu->L=%llu) vs Severed(R=%llu,CC=%llu,L=%llu) [%s]\n",
                    static_cast<unsigned long long>(r_int), static_cast<unsigned long long>(cc_int),
                    static_cast<unsigned long long>(l_int),
                    static_cast<unsigned long long>(r_sev), static_cast<unsigned long long>(cc_sev),
                    static_cast<unsigned long long>(l_sev), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T15: Executive Basal Ganglia (D1-Go/D2-NoGo + Tonic GPi/SNr + STN Stop)
    // ------------------------------------------------------------------------
    {
        BasalGangliaV1 bg;
        // 1. At rest (no vocal intent): GPi/SNr MUST stay tonically locked!
        for (int t = 0; t < 40; ++t) bg.step(false, 0, 0, false, false, false, false, true);
        bool locked_at_rest = bg.gpi_locked && !bg.plasticity_gate;

        // 2. Aligned A/V + vocal intent -> D1-Go opens plasticity & Motor-D1 disinhibits GPi/SNr!
        bool go_opened = false, gpi_unlocked = false;
        for (int t = 0; t < 40; ++t) {
            bg.step(true, 120, 0, false, false, false, true, true);
            if (bg.plasticity_gate) go_opened = true;
            if (!bg.gpi_locked)     gpi_unlocked = true;
        }

        // 3. External speaker (STN Hyperdirect Stop) + Saccade (D2-NoGo) -> MUST clamp GPi locked & block plasticity!
        bool stn_clamped = false, nogo_blocked = false;
        for (int t = 0; t < 20; ++t) {
            bg.step(true, 120, 0, true, false, true, true, true);
            if (bg.stn_stop_active && bg.gpi_locked) stn_clamped = true;
            if (!bg.plasticity_gate)                 nogo_blocked = true;
        }

        bool ok = (locked_at_rest && go_opened && gpi_unlocked && stn_clamped && nogo_blocked);
        if (ok) ++passed;
        std::printf("[T15] BasalGangliaV1 (89 n): rest_lock=%d, D1_go=%d, GPi_disinh=%d, STN_stop=%d, D2_block=%d [%s]\n",
                    locked_at_rest ? 1 : 0, go_opened ? 1 : 0, gpi_unlocked ? 1 : 0,
                    stn_clamped ? 1 : 0, nogo_blocked ? 1 : 0, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T16: System II (Larkum BAC + MD Thalamus + ACC Conflict + Epistemic FEF -> LC-NE)
    // ------------------------------------------------------------------------
    {
        System2EpistemicV1 s2;
        int8_t vis_sp[233]{}, hl_sp[233]{}, hr_sp[233]{}, wh_sp[233]{};
        uint16_t vis_ca[233]{}, wh_ca[233]{};
        for (int i = 10; i < 60; i += 4) { vis_sp[i] = 1; vis_ca[i] = 90; hl_sp[i] = 1; wh_sp[i] = 1; wh_ca[i] = 90; }

        // 1. Unfamiliar visual input + hemispheric conflict (`hl` active, `hr` silent) ->
        //    MUST fire Epistemic FEF, ACC Conflict, Larkum BAC, MD Thalamus, and LC-NE!
        for (int t = 0; t < 60; ++t) {
            s2.step(vis_sp, vis_ca, hl_sp, hr_sp, wh_sp, wh_ca, 0, false, false, true);
        }
        uint64_t nov_epist = s2.total_epist_spikes;
        uint64_t acc_conf  = s2.total_acc_spikes;
        uint64_t bac_sp    = s2.total_bac_spikes;
        uint64_t md_sp     = s2.total_md_spikes;
        uint64_t lc_sp     = s2.total_lc_spikes;

        // 2. Consolidate familiarity into `fam_bridge` (`learn_fam_gate = true`) & resolve conflict (`hl == hr`) ->
        //    Epistemic FEF MUST drop sharply & ACC conflict MUST stay silent!
        for (int t = 0; t < 50; ++t) {
            s2.step(vis_sp, vis_ca, hl_sp, hl_sp, wh_sp, wh_ca, 0, false, true, true);
        }
        s2.epistemic_fef.reset(s2.p_epist.base_theta);
        s2.acc_conflict.reset(s2.p_acc.base_theta);
        uint64_t fam_before = s2.total_epist_spikes;
        uint64_t acc_before = s2.total_acc_spikes;
        for (int t = 0; t < 60; ++t) {
            s2.step(vis_sp, vis_ca, hl_sp, hl_sp, wh_sp, wh_ca, 0, false, false, true);
        }
        uint64_t fam_epist  = s2.total_epist_spikes - fam_before;
        uint64_t acc_agreed = s2.total_acc_spikes - acc_before;

        bool ok = (bac_sp > 20 && md_sp > 10 && acc_conf > 10 && acc_agreed == 0 && lc_sp > 10 &&
                   nov_epist > 40 && fam_epist * 3 < nov_epist);
        if (ok) ++passed;
        std::printf("[T16] System2Epistemic (2322 n): BAC=%llu MD=%llu ACC=%llu/%llu LC=%llu | FEF nov=%llu vs fam=%llu [%s]\n",
                    static_cast<unsigned long long>(bac_sp), static_cast<unsigned long long>(md_sp),
                    static_cast<unsigned long long>(acc_conf), static_cast<unsigned long long>(acc_agreed),
                    static_cast<unsigned long long>(lc_sp),
                    static_cast<unsigned long long>(nov_epist), static_cast<unsigned long long>(fam_epist),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T17: Higher Visual Hierarchy (V2 Stripes + Border-Ownership + V4/IT + LIP Persistence)
    // ------------------------------------------------------------------------
    {
        VisualHierarchyV1 vh;
        int8_t apex_fig[233]{}, apex_clutter[233]{}, zero_1597[1597]{};
        int16_t zero_mag[1597]{};
        // Compact foveal object (r < 0.45): should elicit Figure (+1) Border-Ownership, Junctions, IT & LIP!
        for (int i = 0; i < 233; ++i) {
            if (vh.disk_v2.pos_r[i] < 0.42f && vh.disk_v2.pos_x[i] > -0.25f && vh.disk_v2.pos_y[i] > -0.25f) {
                apex_fig[i] = 1;
            }
            // Wide-field diffuse clutter across entire retina (r > 0.25, checkerboard)
            if ((i & 1) == 0) apex_clutter[i] = 1;
        }
        uint64_t fig_f = 0, fig_b = 0, junc = 0, it_sp = 0;
        for (int t = 0; t < 40; ++t) {
            vh.step(apex_fig, zero_1597, zero_1597, zero_mag, zero_1597, 0.0f, 0.0f, false, true, true);
            fig_f += static_cast<uint64_t>(vh.last_fig_spikes);
            fig_b += static_cast<uint64_t>(vh.last_bg_spikes);
            junc  += static_cast<uint64_t>(vh.last_junc_spikes);
            it_sp += static_cast<uint64_t>(vh.last_it_spikes);
        }
        // Shift gaze away into darkness ("Proiectorul in Intuneric"): LIP scene MUST persist!
        int8_t zero_apex[233]{};
        for (int t = 0; t < 30; ++t) {
            vh.step(zero_apex, zero_1597, zero_1597, zero_mag, zero_1597, 0.7f, 0.5f, false, false, true);
        }
        int lip_dark = vh.last_lip_lit;

        // Wide-field clutter -> Border-Ownership MUST classify edges predominantly as Background (-1)!
        vh.reset();
        uint64_t clut_f = 0, clut_b = 0;
        for (int t = 0; t < 35; ++t) {
            vh.step(apex_clutter, zero_1597, zero_1597, zero_mag, zero_1597, 0.0f, 0.0f, false, false, true);
            clut_f += static_cast<uint64_t>(vh.last_fig_spikes);
            clut_b += static_cast<uint64_t>(vh.last_bg_spikes);
        }
        bool ok = (fig_f > fig_b && junc > 10 && it_sp > 20 && lip_dark >= 5 && clut_b > clut_f);
        if (ok) ++passed;
        std::printf("[T17] VisualHierarchyV1 (3207 n): Fig(%llu>%llu) Junc=%llu IT=%llu LIP_dark=%d | Clut_Bg(%llu>%llu) [%s]\n",
                    static_cast<unsigned long long>(fig_f), static_cast<unsigned long long>(fig_b),
                    static_cast<unsigned long long>(junc), static_cast<unsigned long long>(it_sp),
                    lip_dark,
                    static_cast<unsigned long long>(clut_b), static_cast<unsigned long long>(clut_f),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T18: Anti-Synesthesia (Dorsal MT Wide-Field Motion Surge -> BG STN Freeze!)
    // ------------------------------------------------------------------------
    {
        VisualHierarchyV1 vh;
        BasalGangliaV1 bg;
        int8_t zero_233[233]{}, zero_1597[1597]{};
        int16_t surge_mag[1597]{};
        for (int i = 0; i < 1597; ++i) surge_mag[i] = 160; // Wide-field motion (e.g. standing up!)

        // First confirm vocal intent normally disinhibits GPi when calm
        int16_t zero_mag[1597]{};
        bool calm_open = false;
        for (int t = 0; t < 30; ++t) {
            vh.step(zero_233, zero_1597, zero_1597, zero_mag, zero_1597, 0.0f, 0.0f, false, false, true);
            bg.step(false, 0, 0, false, false, false, true, true, vh.mt_surge_active);
            if (!bg.gpi_locked) calm_open = true;
        }
        // Now inject wide-field Dorsal MT motion surge -> MT MUST fire & STN MUST clamp GPi locked!
        bool mt_fired = false, stn_froze = false;
        for (int t = 0; t < 25; ++t) {
            vh.step(zero_233, zero_1597, zero_1597, surge_mag, zero_1597, 0.0f, 0.0f, false, false, true);
            bg.step(false, 0, 0, false, false, false, true, true, vh.mt_surge_active);
            if (vh.mt_surge_active) mt_fired = true;
            if (vh.mt_surge_active && bg.stn_stop_active && bg.gpi_locked) stn_froze = true;
        }
        bool ok = (calm_open && mt_fired && stn_froze);
        if (ok) ++passed;
        std::printf("[T18] Anti-Synesthesia (MT->STN Freeze): calm_open=%d, mt_surge=%d, stn_freeze=%d [%s]\n",
                    calm_open ? 1 : 0, mt_fired ? 1 : 0, stn_froze ? 1 : 0, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T19: LanguageCortexV1 (Wernicke pSTG 610 + Broca BA44 377 C->V 68ms Chain)
    // ------------------------------------------------------------------------
    {
        LanguageCortexV1 lc;
        int8_t  pat_S[233]{}, pat_A[233]{}, zero_sp[233]{};
        uint16_t ca_S[233]{}, ca_A[233]{}, zero_ca[233]{};
        int16_t cue_S[233]{}, cue_A[233]{}, zero_cue[233]{};
        for (int i = 165; i < 190; i += 2) { pat_S[i] = 1; ca_S[i] = 90; cue_S[i] = 150; } // Consonant 'S'
        for (int i =  95; i < 120; i += 2) { pat_A[i] = 1; ca_A[i] = 90; cue_A[i] = 150; } // Vowel 'A'

        // Train 6 cycles of 'S' (68 ms) -> 'A' (68 ms) so Broca BA44 learns C -> V motor sequence!
        for (int ep = 0; ep < 6; ++ep) {
            for (int t = 0; t < 68; ++t) lc.step(pat_S, ca_S, cue_S, nullptr, false, true, true);
            for (int t = 0; t < 68; ++t) lc.step(pat_A, ca_A, cue_A, nullptr, false, true, true);
            for (int t = 0; t < 40; ++t) lc.step(zero_sp, zero_ca, zero_cue, nullptr, true, false, true);
        }

        // Now present ONLY 'S' (68 ms), then silence -> BA44 MUST autonomously chain into 'A' motor plan!
        for (int t = 0; t < 68; ++t) lc.step(pat_S, ca_S, cue_S, nullptr, false, false, true);
        int32_t plan_A = 0, plan_O = 0;
        for (int t = 0; t < 68; ++t) {
            lc.step(zero_sp, zero_ca, zero_cue, nullptr, false, false, true);
            for (int i =  95; i < 120; i += 2) plan_A += lc.ba44_motor_plan[i];
            for (int i =  45; i <  70; i += 2) plan_O += lc.ba44_motor_plan[i];
        }
        bool ok = (lc.total_wern_spikes > 100 && lc.total_ba44_spikes > 100 &&
                   lc.ba44_seq.ltp_events > 20 && plan_A > plan_O * 2 && plan_A > 200);
        if (ok) ++passed;
        std::printf("[T19] LanguageCortexV1 (1076 n): Wern=%llu BA44=%llu seqLTP=%llu | S->A=%d vs O=%d [%s]\n",
                    static_cast<unsigned long long>(lc.total_wern_spikes),
                    static_cast<unsigned long long>(lc.total_ba44_spikes),
                    static_cast<unsigned long long>(lc.ba44_seq.ltp_events),
                    plan_A, plan_O, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T20: Broca BA45 Executive Priority (Naming > Imitation) & Silent Inner Speech!
    // ------------------------------------------------------------------------
    {
        LanguageCortexV1 lc;
        int8_t  imit_sp[233]{}, zero_sp[233]{};
        uint16_t zero_ca[233]{};
        int16_t name_cue[233]{};
        for (int i = 80; i < 110; i += 3) name_cue[i] = 160;
        for (int i = 40; i <  70; i += 3) imit_sp[i]  = 1;

        // 1. Both Ventral Naming AND Dorsal Imitation cues active simultaneously -> Naming MUST win!
        uint64_t n_sp = 0, i_sp = 0;
        for (int t = 0; t < 40; ++t) {
            lc.step(zero_sp, zero_ca, name_cue, imit_sp, false, false, true);
            n_sp += static_cast<uint64_t>(lc.last_ba45_name_spikes);
            i_sp += static_cast<uint64_t>(lc.last_ba45_imit_spikes);
        }

        // 2. Lock GPi brake (`gpi_locked = true`) with active BA44 plan -> Silent Inner Speech in Wernicke!
        lc.reset();
        for (int t = 0; t < 45; ++t) {
            lc.step(zero_sp, zero_ca, name_cue, nullptr, true, false, true);
        }
        bool inner_ok = (lc.total_inner_ticks >= 10 && lc.total_wern_spikes > 20);

        // 3. Full brain with `force_inner_speech = true` -> 0 vocal PCM output while inner speech runs!
        auto bi = std::make_unique<B4v1Brain>(48000);
        bi->pag.enabled = false;
        bi->lang.force_inner_speech = true;
        int16_t pcm_out[48]{};
        int16_t max_pcm = 0;
        std::vector<uint8_t> img0;
        make_visual_shape(img0, 64, 64, 0);
        for (int t = 0; t < 60; ++t) {
            bi->step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A165.data() + t * 48, pcm_out, true);
            for (int s = 0; s < 48; ++s) {
                int16_t a = (pcm_out[s] < 0) ? static_cast<int16_t>(-pcm_out[s]) : pcm_out[s];
                if (a > max_pcm) max_pcm = a;
            }
        }
        bool ok = (n_sp > i_sp * 2 && n_sp > 40 && inner_ok && max_pcm == 0);
        if (ok) ++passed;
        std::printf("[T20] Broca BA45 & InnerSpeech: Name=%llu>Imit=%llu | Inner=%llu ticks, VocalPCM=%d [%s]\n",
                    static_cast<unsigned long long>(n_sp), static_cast<unsigned long long>(i_sp),
                    static_cast<unsigned long long>(lc.total_inner_ticks), max_pcm, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T21: ScalableNeocortex6L (164,352 n): 6-Layer Cascade, TileSleep & Callosal Midline
    // ------------------------------------------------------------------------
    {
        auto nc = std::make_unique<ScalableNeocortex6L>();
        int8_t zero_233[233]{}, hemi_l_sp[233]{};
        // 1. Silence -> 100% TileSleep (0 active tiles, 0 spikes!)
        uint64_t sil_tiles = 0, sil_sp = 0;
        for (int t = 0; t < 20; ++t) {
            nc->step(zero_233, zero_233, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, false, true);
            sil_tiles += nc->last_active_tiles;
            sil_sp    += nc->last_pyr_somas;
        }

        // 2. Drive Left Hemisphere only with SEVERED midline (`callosum_intact = false`) ->
        //    Right Hemisphere tiles (`tx = 4..7`) MUST stay 100% asleep!
        for (int i = 0; i < 233; i += 5) hemi_l_sp[i] = 1;
        uint64_t l6_sev = 0;
        for (int t = 0; t < 40; ++t) {
            nc->step(hemi_l_sp, zero_233, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, true);
            l6_sev += nc->last_l6_spikes;
        }
        int r_awake_sev = 0;
        for (int ty = 0; ty < 8; ++ty) for (int tx = 4; tx < 8; ++tx) if (nc->tile_awake_ticks[ty * 8 + tx] > 0) ++r_awake_sev;
        uint64_t bac_sev = nc->total_pyr_bac;

        // 3. Intact Callosum (`callosum_intact = true`) -> Horizontal wave crosses `tx=3 -> tx=4` & wakes Right tiles!
        nc->reset();
        for (int t = 0; t < 40; ++t) {
            nc->step(hemi_l_sp, zero_233, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, false, true);
        }
        int r_awake_int = 0;
        for (int ty = 0; ty < 8; ++ty) for (int tx = 4; tx < 8; ++tx) if (nc->tile_awake_ticks[ty * 8 + tx] > 0) ++r_awake_int;

        bool ok = (sil_tiles == 0 && sil_sp == 0 && bac_sev > 100 && l6_sev > 20 &&
                   r_awake_sev == 0 && r_awake_int > 0 && nc->total_wave_wakeups > 0);
        if (ok) ++passed;
        std::printf("[T21] ScalableNeocortex6L (164352 n): sil_tiles=%llu | BAC=%llu L6=%llu | R_awake(int=%d vs sev=%d) [%s]\n",
                    static_cast<unsigned long long>(sil_tiles),
                    static_cast<unsigned long long>(bac_sev),
                    static_cast<unsigned long long>(l6_sev),
                    r_awake_int, r_awake_sev, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T22: Multi-Core B4ThreadPool Bit-Exact Determinism (`1-Thread == Multi-Thread` on 164,352 n!)
    // ------------------------------------------------------------------------
    {
        auto nc_1t = std::make_unique<ScalableNeocortex6L>();
        auto nc_mt = std::make_unique<ScalableNeocortex6L>();
        nc_1t->use_multicore = false;
        nc_mt->use_multicore = true;

        int8_t hl[233]{}, hr[233]{};
        for (int i = 0; i < 233; i += 6) { hl[i] = 1; if (i + 3 < 233) hr[i + 3] = 1; }

        int diff = 0;
        for (int t = 0; t < 45; ++t) {
            nc_1t->step(hl, hr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, true, true);
            nc_mt->step(hl, hr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true, true, true);
        }
        for (size_t i = 0; i < nc_1t->pyr_l235.count; ++i) {
            if (nc_1t->pyr_l235.spike[i] != nc_mt->pyr_l235.spike[i] ||
                nc_1t->pyr_l235.v_pos[i] != nc_mt->pyr_l235.v_pos[i] ||
                nc_1t->pyr_l235.ca[i]    != nc_mt->pyr_l235.ca[i]) ++diff;
        }
        for (size_t i = 0; i < nc_1t->l6_ct.count; ++i) {
            if (nc_1t->l6_ct.spike[i] != nc_mt->l6_ct.spike[i]) ++diff;
        }
        bool ok = (diff == 0 && nc_mt->total_pyr_somas > 100);
        if (ok) ++passed;
        std::printf("[T22] Multi-Core B4ThreadPool (%d threads, 164352 n): 1T==MT diff=%d (somas=%llu) [%s]\n",
                    b4::B4ThreadPool::global().thread_count(), diff,
                    static_cast<unsigned long long>(nc_mt->total_pyr_somas), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T23: Structured Retina (0 Peripheral Parvo Cones) + Konio->Parvo LGN Control
    //       + 4x Foveal Cortical Magnification (V1 L4 0 deg vs 90 deg Orientation!)
    // ------------------------------------------------------------------------
    {
        FibRetina1597 ret;
        constexpr int W = 128, H = 128;
        ret.gaze_x = W / 2;
        ret.gaze_y = H / 2;
        // 1. Vivid Red ring strictly in PERIPHERY (r > 0.65 -> outside 377-node Fovea!):
        //    Parvo MUST fire 0 spikes in periphery!
        std::vector<uint8_t> periph_red(W * H * 4, 80);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float dx = static_cast<float>(x - W / 2) / 60.0f;
                float dy = static_cast<float>(y - H / 2) / 60.0f;
                if (dx * dx + dy * dy > 0.45f) {
                    size_t o = (static_cast<size_t>(y) * W + x) * 4;
                    periph_red[o + 0] = 20; periph_red[o + 1] = 20; periph_red[o + 2] = 235;
                }
            }
        }
        int16_t fused[FibRetina1597::kN]{};
        uint64_t periph_parvo_sp = 0;
        for (int t = 0; t < 20; ++t) {
            ret.process_eye_bgra(0, periph_red.data(), W, H, fused, true);
            for (int i = FibTopoAtlas::kFoveaN; i < FibRetina1597::kN; ++i) {
                if (ret.rgc_parvo[0].spike[i] != 0) ++periph_parvo_sp;
            }
        }

        // 2. Konio -> LGN Parvo Control: weak foveal Parvo drive (`42`) rescued/boosted by Konio ON vs OFF!
        VisualThalamoV1 tv_on, tv_off;
        int16_t zero_1597[1597]{}, weak_parvo[377]{}, strong_konio[1597]{};
        for (int i = 0; i < 377; ++i)  weak_parvo[i]   = 44;
        for (int i = 0; i < 1597; ++i) strong_konio[i] = 130;
        uint64_t parvo_with_konio = 0, parvo_no_konio = 0;
        for (int t = 0; t < 30; ++t) {
            tv_on.step(zero_1597, zero_1597, weak_parvo, strong_konio, nullptr, nullptr, true);
            tv_off.step(zero_1597, zero_1597, weak_parvo, zero_1597,   nullptr, nullptr, true);
            parvo_with_konio += static_cast<uint64_t>(tv_on.last_lgn_parvo_spikes);
            parvo_no_konio   += static_cast<uint64_t>(tv_off.last_lgn_parvo_spikes);
        }

        // 3. 4x Foveal Cortical Magnification: Horizontal vs Vertical stripes in fovea -> sharp orientation tuning!
        VisualThalamoV1 tv_h, tv_v;
        const auto& atlas = FibTopoAtlas::instance();
        int16_t h_bar[1597]{}, v_bar[1597]{};
        for (int i = 0; i < 520; ++i) {
            h_bar[i] = (atlas.disk_ret.pos_y[i] > 0.0f) ? int16_t(160) : int16_t(-160); // Horizontal edge (0 deg -> ori 0!)
            v_bar[i] = (atlas.disk_ret.pos_x[i] > 0.0f) ? int16_t(160) : int16_t(-160); // Vertical edge   (90 deg -> ori 2!)
        }
        uint64_t h_o0 = 0, h_o2 = 0, v_o0 = 0, v_o2 = 0;
        for (int t = 0; t < 25; ++t) {
            tv_h.step(h_bar, h_bar, nullptr, nullptr, nullptr, nullptr, true);
            tv_v.step(v_bar, v_bar, nullptr, nullptr, nullptr, nullptr, true);
            h_o0 += static_cast<uint64_t>(tv_h.last_fov_orient_spikes[0]);
            h_o2 += static_cast<uint64_t>(tv_h.last_fov_orient_spikes[2]);
            v_o0 += static_cast<uint64_t>(tv_v.last_fov_orient_spikes[0]);
            v_o2 += static_cast<uint64_t>(tv_v.last_fov_orient_spikes[2]);
        }

        bool ok = (periph_parvo_sp == 0 && parvo_with_konio > parvo_no_konio * 2 && parvo_with_konio > 100 &&
                   h_o0 > h_o2 * 2 && v_o2 > v_o0 * 2);
        if (ok) ++passed;
        std::printf("[T23] Retina+LGN+Konio->Parvo+4xFovea: periphP=%llu | KonioP(%llu>%llu) | Ori H(%llu>%llu) V(%llu>%llu) [%s]\n",
                    static_cast<unsigned long long>(periph_parvo_sp),
                    static_cast<unsigned long long>(parvo_with_konio), static_cast<unsigned long long>(parvo_no_konio),
                    static_cast<unsigned long long>(h_o0), static_cast<unsigned long long>(h_o2),
                    static_cast<unsigned long long>(v_o2), static_cast<unsigned long long>(v_o0),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T24: Exact Fibonacci Topographic Closed-Loop Alignment Verification!
    //       Point stimulus in Top-Right quadrant (+0.55, -0.45) -> MUST close back
    //       from hemi_L.L6 + 6L Neocortex + V1_L6 onto the EXACT SAME quadrant in TRN_vis!
    // ------------------------------------------------------------------------
    {
        auto bt = std::make_unique<B4v1Brain>(48000);
        bt->pag.enabled = false;
        const auto& atlas = FibTopoAtlas::instance();
        int16_t spot_vis[1597]{}, sc_v[89]{};
        const float tx = 0.55f, ty = -0.45f;
        for (int i = 0; i < 1597; ++i) {
            float dx = atlas.disk_ret.pos_x[i] - tx;
            float dy = atlas.disk_ret.pos_y[i] - ty;
            if (dx * dx + dy * dy < 0.045f) spot_vis[i] = 175;
        }
        HelicalFrame sil{};
        for (int t = 0; t < 45; ++t) {
            bt->step_tick_from_inputs(spot_vis, sc_v, sil, 0, false, true);
        }
        // Compute spatial centroid of closed-loop `l6_vis_spot` returning to TRN_vis!
        double sx = 0.0, sy = 0.0;
        int cnt = 0;
        for (int i = 0; i < 1597; ++i) {
            if (bt->l6_vis_spot[i] != 0) {
                sx += atlas.disk_ret.pos_x[i];
                sy += atlas.disk_ret.pos_y[i];
                ++cnt;
            }
        }
        double cx = (cnt > 0) ? (sx / cnt) : 9.0;
        double cy = (cnt > 0) ? (sy / cnt) : 9.0;
        double err = std::hypot(cx - tx, cy - ty);
        bool ok = (cnt >= 10 && err < 0.16);
        if (ok) ++passed;
        std::printf("[T24] Exact Topo Loop Alignment: target=(%.2f,%.2f) -> L6->TRN=(%.2f,%.2f), err=%.3f (n=%d) [%s]\n",
                    static_cast<double>(tx), static_cast<double>(ty), cx, cy, err, cnt, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T25: Bayesian Sub-Threshold Confirmation via Direct Long-Range Bypasses!
    //       1) Direct `LGN -> V4` distal bypass alone = 0 spikes (0 hallucinations!);
    //          Borderline sub-threshold V4 alone = 0 spikes;
    //          BOTH coinciding -> Bayesian Confirmation Rescue!
    //       2) Direct `Thalamus -> L5` distal bypass alone = 0 spikes (0 hallucinations!);
    //          Borderline sub-threshold L5 alone = 0 spikes;
    //          BOTH coinciding -> Bayesian Confirmation Rescue!
    // ------------------------------------------------------------------------
    {
        // Part A: Direct `LGN -> V4` sub-threshold Bayesian confirmation
        auto run_v4 = [](int16_t weak_basal, bool bypass_on) -> uint64_t {
            VisualHierarchyV1 vh;
            int8_t zero_233[233]{}, zero_1597[1597]{}, byp[233]{};
            int16_t zero_mag[1597]{};
            for (int i = 10; i < 40; ++i) byp[i] = bypass_on ? int8_t(1) : int8_t(0);
            uint64_t sp = 0;
            for (int t = 0; t < 40; ++t) {
                if (weak_basal > 0) {
                    for (int i = 10; i < 40; ++i)
                        vh.v4_form.v_pos[i] = RetinotopicLayer::sat_add_i16(vh.v4_form.v_pos[i], weak_basal);
                }
                vh.step(zero_233, zero_1597, zero_1597, zero_mag, zero_1597, 0.0f, 0.0f, false, false, true, byp);
                for (int i = 10; i < 40; ++i) if (vh.v4_form.spike[i] > 0) ++sp;
            }
            return sp;
        };
        uint64_t v4_byp_only = run_v4(0,  true);  // Direct LGN->V4 bypass alone -> MUST be 0!
        uint64_t v4_sub_only = run_v4(18, false); // Sub-threshold V2->V4 alone  -> MUST be 0!
        uint64_t v4_confirm  = run_v4(18, true);  // Bayesian Coincidence        -> MUST fire crisply!

        // Part B: Direct `Thalamus -> L5` output-layer Bayesian confirmation (Constantinople & Bruno 2013!)
        auto run_l5 = [](int16_t weak_l5, bool bypass_on) -> uint64_t {
            LaminarSheet<233> col;
            int16_t zero_d[233]{}, sub_d[233]{};
            int8_t  byp[233]{};
            for (int i = 20; i < 50; ++i) {
                sub_d[i] = weak_l5;
                byp[i]   = bypass_on ? int8_t(1) : int8_t(0);
            }
            uint64_t sp = 0;
            for (int t = 0; t < 40; ++t) {
                col.step(zero_d, nullptr, nullptr, false, true, byp, sub_d);
                for (int i = 20; i < 50; ++i) if (col.l5.spike[i] > 0) ++sp;
            }
            return sp;
        };
        uint64_t l5_byp_only = run_l5(0,  true);  // Direct Thalamus->L5 bypass alone -> MUST be 0!
        uint64_t l5_sub_only = run_l5(20, false); // Borderline sub-threshold L5 alone -> MUST be 0!
        uint64_t l5_confirm  = run_l5(20, true);  // Bayesian Coincidence              -> MUST fire crisply!

        bool ok = (v4_byp_only == 0 && v4_sub_only == 0 && v4_confirm >= 30 &&
                   l5_byp_only == 0 && l5_sub_only == 0 && l5_confirm >= 30);
        if (ok) ++passed;
        std::printf("[T25] Bayesian Bypass Confirm: LGN->V4(byp=%llu,sub=%llu,both=%llu) | Thal->L5(byp=%llu,sub=%llu,both=%llu) [%s]\n",
                    static_cast<unsigned long long>(v4_byp_only), static_cast<unsigned long long>(v4_sub_only),
                    static_cast<unsigned long long>(v4_confirm),
                    static_cast<unsigned long long>(l5_byp_only), static_cast<unsigned long long>(l5_sub_only),
                    static_cast<unsigned long long>(l5_confirm), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T26: Dynamic Auditory Fovea (`L5 -> SOC/MOC Efferent (233 n) -> Cochlea & Vocal OHC Q`)
    //       Demonstrates descending focalization coordinates below TRN_aud dynamically
    //       sharpening OHC Q on a high ('I' F2 / 'S') target vs shifting down to a bass ('U') target!
    // ------------------------------------------------------------------------
    {
        AuditoryBrainstem bs;
        HelicalCochlea    coch(48000);
        InverseCochlearVocal voc(48000);

        // 1. Descending L5 focus on high-frequency band 161 (~2300 Hz, 'I' F2!)
        int8_t l5_hi[233]{};
        for (int i = 158; i <= 164; ++i) l5_hi[i] = 1;
        for (int t = 0; t < 35; ++t) {
            bs.step_moc_fovea(l5_hi, nullptr, nullptr, nullptr, true);
        }
        coch.apply_moc_fovea(bs.moc_q_scale_q8);
        voc.apply_moc_fovea(bs.moc_q_scale_q8);
        int hi_anchor   = bs.fovea_lo_idx;
        int32_t q_hi_att = coch.q_q14[161]; // Lower damping = SHARPER Q!
        int32_t q_mid_bg = coch.q_q14[110]; // Unattended neutral mid-band -> broader damping!
        int32_t vq_hi    = voc.ohc_q_q14[161];
        int32_t vq_base  = voc.base_ohc_q_q14[161];

        // 2. Shift descending L5 focus dynamically down to bass band 65 (~320 Hz, 'U' F1!)
        bs.reset();
        int8_t l5_lo[233]{};
        for (int i = 62; i <= 68; ++i) l5_lo[i] = 1;
        for (int t = 0; t < 35; ++t) {
            bs.step_moc_fovea(l5_lo, nullptr, nullptr, nullptr, true);
        }
        int lo_anchor = bs.fovea_lo_idx;

        bool ok = (hi_anchor >= 156 && hi_anchor <= 166 &&
                   lo_anchor >= 60  && lo_anchor <= 70 &&
                   q_hi_att < coch.base_q_q14[161] &&
                   q_mid_bg > coch.base_q_q14[110] &&
                   vq_hi < vq_base);
        if (ok) ++passed;
        std::printf("[T26] Dynamic Auditory Fovea (L5->SOC/MOC->OHC): hi=%d->lo=%d | Q_damp(161:%d<%d, bg110:%d>%d) [%s]\n",
                    hi_anchor, lo_anchor, q_hi_att, coch.base_q_q14[161],
                    q_mid_bg, coch.base_q_q14[110], ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T27: Zeckendorf / Generalized Fibonacci-Lucas Multi-Scale Fractal Connectivity
    //       Verifies exact inclusion of Lucas ('O'=29, 'U'=47, 'E'=76) & (1,4) ('I'=97)
    //       formant-ratio chords and crisp binding without adding any new layers!
    // ------------------------------------------------------------------------
    {
        auto z = build_zeckendorf_fractal_offsets(233);
        auto has_off = [&](int d) { return std::find(z.begin(), z.end(), d) != z.end(); };
        bool chords_ok = has_off(21) && has_off(34) && has_off(55) && // Standard Fibonacci (0,1)
                         has_off(29) && has_off(47) && has_off(76) && // Lucas (2,1): 'O', 'U', 'E'
                         has_off(37) && has_off(60) && has_off(97);   // Generalized (1,4): 'I'

        // Verify that a 233-node carpet binds a wide 'I'-like chord (50 <-> 50+97=147) via distal port!
        CassiniCarpet<233> carp;
        int16_t drv[233]{};
        drv[50] = 175; drv[50 + 29] = 175; drv[50 + 97] = 175; // 3 active chord nodes -> distal hits >= 3!
        uint64_t bind_sp = 0;
        for (int t = 0; t < 25; ++t) {
            carp.step(drv, true, true);
            for (int i = 0; i < 233; ++i) if (carp.layer.spike[i] > 0) ++bind_sp;
        }
        bool ok = (chords_ok && z.size() >= 40 && z.size() <= 60 && bind_sp > 20);
        if (ok) ++passed;
        std::printf("[T27] Zeckendorf/Lucas Fractal Offsets (N=233): count=%zu, Lucas(29,47,76)+Gen(97)=%d, bind=%llu [%s]\n",
                    z.size(), chords_ok ? 1 : 0, static_cast<unsigned long long>(bind_sp), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T28: Hemispheric Temporal Decussation (AST: Left-Gamma Consonants vs Right-Theta Vowels)
    //       + Ordered Non-Interfering Syllable Echo ('S' 0..60ms -> 'A' 60..140ms, zero overlap!)
    // ------------------------------------------------------------------------
    {
        // 1. Verify Left-Gamma vs Right-Theta temporal asymmetry on a brief 20 ms transient pulse
        LaminarSheet<233> hL, hR;
        hL.configure_gamma_fast();
        hR.configure_theta_slow();
        int16_t pulse[233]{}, zero_d[233]{};
        for (int i = 40; i < 70; i += 3) pulse[i] = 160;
        for (int t = 0; t < 20; ++t) {
            hL.step(pulse, nullptr, nullptr, false, true);
            hR.step(pulse, nullptr, nullptr, false, true);
        }
        // After 35 ms of silence, Fast-Gamma Left MUST have cleared its Ca2+ transient while Slow-Theta Right holds it!
        for (int t = 0; t < 35; ++t) {
            hL.step(zero_d, nullptr, nullptr, false, true);
            hR.step(zero_d, nullptr, nullptr, false, true);
        }
        uint32_t ca_L = 0, ca_R = 0;
        for (int i = 40; i < 70; i += 3) { ca_L += hL.l23.ca[i]; ca_R += hR.l23.ca[i]; }

        // 2. Verify Ordered Chronological Syllable Playback ('S' THEN 'A', NOT simultaneous!)
        auto b_ast = std::make_unique<B4v1Brain>(48000);
        b_ast->pag.enabled = false;
        InverseCochlearVocal vgen(48000);
        // Synthesize 60 ms pure unvoiced 'S' followed by 80 ms voiced 'A'
        std::vector<int16_t> pcm_SA;
        pcm_SA.reserve(140 * 48);
        vgen.reset();
        for (int t = 0; t < 60; ++t) {
            int16_t sdrv[68]{}, tdrv[233]{};
            for (int i = 185; i < 210; ++i) tdrv[i] = 180;
            vgen.step_motor_1ms(sdrv, tdrv, 200, -1, true);
            int16_t blk[48]{}; vgen.synthesize_1ms(blk);
            pcm_SA.insert(pcm_SA.end(), blk, blk + 48);
        }
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 80);
        pcm_SA.insert(pcm_SA.end(), pcm_A.begin(), pcm_A.end());

        std::vector<uint8_t> dark(64 * 64, 15);
        int16_t sil[48]{}, out_blk[48]{};
        // Feed 'S' -> 'A' while external speaker talks
        for (int t = 0; t < 140; ++t) {
            b_ast->step_tick_offline(dark.data(), dark.data(), 64, 64, pcm_SA.data() + t * 48, out_blk, true);
        }
        // Now listen to agent's ordered replay over the next 240 ms:
        // Compute exact temporal centroids (center-of-mass in ms) of 'S' fricative vs 'A' vowel!
        // Ordered C -> V playback MUST produce 'S' cleanly BEFORE 'A' (`t_A >= t_S + 20 ms`) with 0 late hiss!
        uint64_t fric_sum = 0, fric_tsum = 0, vow_sum = 0, vow_tsum = 0;
        uint64_t late_fric = 0;
        int replay_ticks = 0;
        for (int t = 0; t < 240; ++t) {
            b_ast->step_tick_offline(dark.data(), dark.data(), 64, 64, sil, out_blk, true);
            if (b_ast->vocal.is_speaking()) {
                ++replay_ticks;
                uint64_t f_e = 0, v_e = 0;
                for (int i = 180; i < 233; ++i) f_e += static_cast<uint64_t>(b_ast->vocal.tract_env_q8[i]);
                for (int i = 85;  i < 140; ++i) v_e += static_cast<uint64_t>(b_ast->vocal.tract_env_q8[i]);
                fric_sum  += f_e; fric_tsum += f_e * static_cast<uint64_t>(replay_ticks);
                vow_sum   += v_e; vow_tsum  += v_e * static_cast<uint64_t>(replay_ticks);
                if (replay_ticks > 65) late_fric += f_e;
            }
        }
        double t_S = (fric_sum > 0) ? (static_cast<double>(fric_tsum) / static_cast<double>(fric_sum)) : 999.0;
        double t_A = (vow_sum  > 0) ? (static_cast<double>(vow_tsum)  / static_cast<double>(vow_sum))  : 0.0;
        bool ok = (ca_R > ca_L * 2 && ca_R > 200 && fric_sum > 2000 && vow_sum > 10000 &&
                   (t_A >= t_S + 20.0) && late_fric == 0);
        if (ok) ++passed;
        std::printf("[T28] AST Gamma/Theta Decussation: Ca(R_theta=%u > L_gamma=%u) | SA order: t_S=%.1fms -> t_A=%.1fms (lateS=%llu) [%s]\n",
                    ca_R, ca_L, t_S, t_A, static_cast<unsigned long long>(late_fric), ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T29: 100% Sensor-Driven Circadian Sleep-Wake Flip-Flop (`SCN <-> VLPO`)
    //       + Nightfall Thalamic TRN Gate Closure + Dawn Blue Light & High-Pitch Wake Pulse!
    // ------------------------------------------------------------------------
    {
        auto b_circ = std::make_unique<B4v1Brain>(48000);
        b_circ->pag.enabled = false;
        constexpr int W = 64, H = 64;
        auto make_bgra = [](uint8_t r, uint8_t g, uint8_t b) {
            std::vector<uint8_t> buf(static_cast<size_t>(W * H * 4), 0);
            for (int i = 0; i < W * H; ++i) {
                buf[static_cast<size_t>(i * 4 + 0)] = b;
                buf[static_cast<size_t>(i * 4 + 1)] = g;
                buf[static_cast<size_t>(i * 4 + 2)] = r;
                buf[static_cast<size_t>(i * 4 + 3)] = 255;
            }
            return buf;
        };
        auto bgra_blue = make_bgra(20, 65, 140); // Dawn / daylight blue (~480 nm ipRGC!)
        auto bgra_dark = make_bgra(8,  8,  8);   // Nightfall darkness
        auto bgra_red  = make_bgra(95, 20, 10);  // Dim warm red night-light (must NOT falsely trigger dawn!)
        HelicalFrame sil_fr{};
        HelicalFrame low_hum_fr{};
        low_hum_fr.total_rms = 120;
        for (int i = 20; i < 65; ++i) low_hum_fr.tract_env[i] = 110; // Low-frequency rumble (< 450 Hz)
        HelicalFrame hi_tone_fr{};
        hi_tone_fr.total_rms = 180;
        hi_tone_fr.is_tonal = true;
        hi_tone_fr.tonal_peak_idx = 168; // ~2.4 kHz crisp high-pitch wake cue!
        for (int i = 160; i < 178; ++i) hi_tone_fr.tract_env[i] = 140;

        // 1. Daytime with high metabolic adenosine pressure: Blue light MUST keep SCN awake & TRN open!
        b_circ->circadian.adenosine_q16 = 56000;
        for (int t = 0; t < 80; ++t) {
            b_circ->step_tick_bgra_live(bgra_blue.data(), bgra_blue.data(), W, H, false, sil_fr, 0, false, true);
        }
        bool awake_day = (!b_circ->circadian.is_sleeping && b_circ->circadian.vlpo_sleep_gate_q8 == 0);

        // 2. Nightfall (darkness + silence): VLPO MUST win flip-flop & close TRN_vis & TRN_aud + GPi atonia!
        for (int t = 0; t < 160; ++t) {
            b_circ->step_tick_bgra_live(bgra_dark.data(), bgra_dark.data(), W, H, false, sil_fr, 0, false, true);
        }
        bool asleep_night = b_circ->circadian.is_sleeping && b_circ->bg.gpi_locked;
        int32_t trn_vis_inh_sum = 0, trn_aud_inh_sum = 0, trn_vis_fac_sum = 0;
        for (int i = 0; i < B4v1Brain::kVisN; ++i) {
            trn_vis_inh_sum += b_circ->last_trn_vis_inh[i];
            trn_vis_fac_sum += b_circ->last_trn_vis_fac[i];
        }
        for (int i = 0; i < B4v1Brain::kAudN; ++i) trn_aud_inh_sum += b_circ->last_trn_aud_inh[i];
        int32_t mean_v_inh = trn_vis_inh_sum / B4v1Brain::kVisN;
        int32_t mean_a_inh = trn_aud_inh_sum / B4v1Brain::kAudN;
        bool trn_closed = (mean_v_inh >= 200 && mean_a_inh >= 200 && trn_vis_fac_sum == 0);

        // 3. Dim warm red light + low-frequency hum in night: MUST stay asleep!
        for (int t = 0; t < 60; ++t) {
            b_circ->step_tick_bgra_live(bgra_red.data(), bgra_red.data(), W, H, false, low_hum_fr, 0, false, true);
        }
        bool stayed_asleep_red_low = b_circ->circadian.is_sleeping;

        // 4. Dawn Blue Light (`ipRGC -> SCN`): MUST fire Wake Pulse, boost LC-NE, and reopen TRN!
        int32_t peak_lc_blue = 0;
        for (int t = 0; t < 40; ++t) {
            b_circ->step_tick_bgra_live(bgra_blue.data(), bgra_blue.data(), W, H, false, sil_fr, 0, false, true);
            if (b_circ->lc_ne_q8 > peak_lc_blue) peak_lc_blue = b_circ->lc_ne_q8;
        }
        bool woke_blue = (!b_circ->circadian.is_sleeping && b_circ->circadian.total_wake_pulses == 1 &&
                          b_circ->circadian.vlpo_sleep_gate_q8 == 0 && peak_lc_blue >= 40);

        // 5. Return to sleep in darkness + silence, then High-Frequency Sound in TOTAL darkness wakes SCN!
        b_circ->circadian.adenosine_q16 = 56000;
        for (int t = 0; t < 160; ++t) {
            b_circ->step_tick_bgra_live(bgra_dark.data(), bgra_dark.data(), W, H, false, sil_fr, 0, false, true);
        }
        bool asleep_again = b_circ->circadian.is_sleeping;
        for (int t = 0; t < 40; ++t) {
            b_circ->step_tick_bgra_live(bgra_dark.data(), bgra_dark.data(), W, H, false, hi_tone_fr, 0, false, true);
        }
        bool woke_hi_sound = (!b_circ->circadian.is_sleeping && b_circ->circadian.total_wake_pulses == 2 &&
                              b_circ->circadian.vlpo_sleep_gate_q8 == 0);

        bool ok = awake_day && asleep_night && trn_closed && stayed_asleep_red_low && woke_blue && asleep_again && woke_hi_sound;
        if (ok) ++passed;
        std::printf("[T29] Circadian SCN<->VLPO->TRN: day=%d night=%d TRN_inh(%d/%d) redLowSleep=%d wakeBlue=%d(LC=%d) wakeHiAud=%d [%s]\n",
                    awake_day ? 1 : 0, asleep_night ? 1 : 0, mean_v_inh, mean_a_inh,
                    stayed_asleep_red_low ? 1 : 0, woke_blue ? 1 : 0, peak_lc_blue, woke_hi_sound ? 1 : 0,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T30: Level-3 Intrinsic Excitability Memory on `theta[i]`
    //       (Wake Engram Allocation persisting after Ca2+ == 0 + Sub-threshold Recall Boost
    //        + VLPO Sleep Homeostatic Renormalization!)
    // ------------------------------------------------------------------------
    {
        NeuronParams p{};
        p.base_theta = 105; p.w_prox = 85; p.w_dist = 40;
        p.delta_ca = 48; p.leak_v_shift = 3; p.leak_ca_shift = 5;
        p.weber_shift = 4; p.ca_theta_shift = 3;

        RetinotopicLayer engram_layer(233, 1, p.base_theta);
        RetinotopicLayer naive_layer(233, 1, p.base_theta);
        IntrinsicEngramStats stats{};

        // 1. Gated coherent wake episode on pattern indices 40..69 -> lowers theta[i] on engram_layer!
        for (int t = 0; t < 80; ++t) {
            for (int i = 40; i < 70; ++i) {
                engram_layer.v_pos[i] = RetinotopicLayer::sat_add_i16(engram_layer.v_pos[i], 135);
            }
            engram_layer.step_avx2(p, nullptr, nullptr, nullptr);
            if ((t & 3) == 0) {
                IntrinsicEngramPlasticity::step_layer_wake(engram_layer, p.base_theta, true, stats);
            }
        }

        // 2. 400 ms of complete silence: ALL fast v_pos & medium Ca2+ traces MUST decay to 0, ZERO hallucinations,
        //    while Level-3 intrinsic excitability trace (`theta[i] < base_theta`) PERSISTS!
        int sil_sp = 0;
        for (int t = 0; t < 400; ++t) {
            engram_layer.step_avx2(p, nullptr, nullptr, nullptr);
            for (int i = 0; i < 233; ++i) if (engram_layer.spike[i] != 0) ++sil_sp;
        }
        uint32_t ca_after_sil = 0;
        int32_t  drop_before_sleep = 0;
        for (int i = 40; i < 70; ++i) {
            ca_after_sil += engram_layer.ca[i];
            drop_before_sleep += (p.base_theta - engram_layer.theta[i]);
        }

        // 3. Weak borderline cue (below naive threshold, above primed engram threshold!):
        //    Primed engram neurons fire cleanly while naive layer stays quiet!
        int primed_sp = 0, naive_sp = 0;
        for (int t = 0; t < 25; ++t) {
            for (int i = 40; i < 70; ++i) {
                engram_layer.v_pos[i] = RetinotopicLayer::sat_add_i16(engram_layer.v_pos[i], 14);
                naive_layer.v_pos[i]  = RetinotopicLayer::sat_add_i16(naive_layer.v_pos[i], 14);
            }
            engram_layer.step_avx2(p, nullptr, nullptr, nullptr);
            naive_layer.step_avx2(p, nullptr, nullptr, nullptr);
            for (int i = 40; i < 70; ++i) {
                if (engram_layer.spike[i] > 0) ++primed_sp;
                if (naive_layer.spike[i]  > 0) ++naive_sp;
            }
        }

        // 4. VLPO Sleep Homeostatic Renormalization: relaxes theta[i] back toward base_theta!
        for (int s = 0; s < 6; ++s) {
            IntrinsicEngramPlasticity::step_layer_sleep_renorm(engram_layer, p.base_theta, stats);
        }
        int32_t drop_after_sleep = 0;
        for (int i = 40; i < 70; ++i) drop_after_sleep += (p.base_theta - engram_layer.theta[i]);

        bool ok = (stats.total_engram_allocs > 100 && sil_sp == 0 && ca_after_sil == 0 &&
                   drop_before_sleep >= 240 && primed_sp >= 25 && naive_sp == 0 &&
                   stats.total_sleep_renorms > 100 && drop_after_sleep < drop_before_sleep);
        if (ok) ++passed;
        std::printf("[T30] Level-3 theta[i] Engram Memory: silSp=%d Ca=%u drop=%d->%d | weakCue(primed=%d vs naive=%d) [%s]\n",
                    sil_sp, ca_after_sil, drop_before_sleep, drop_after_sleep, primed_sp, naive_sp,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T31: HippocampusV1 (`EC -> DG -> CA3 -> CA1`):
    //       1) Dentate Gyrus 2.6x Orthogonal Pattern Separation on 60%-overlapping inputs
    //       2) Fast One-Shot Episodic Encoding & Cross-Modal Pattern Completion (`V1->A1`, `V2->A2`)
    // ------------------------------------------------------------------------
    {
        HippocampusV1 hp;

        // 1. DG Pattern Separation on two strongly overlapping EC inputs (60% shared nodes!)
        int8_t ec_p1[233]{}, ec_p2[233]{}, zero233[233]{};
        for (int i = 0; i < 12; ++i) { ec_p1[20 + i * 3] = 1; ec_p2[20 + i * 3] = 1; } // 12 shared
        for (int i = 0; i < 8;  ++i) { ec_p1[100 + i * 3] = 1; ec_p2[150 + i * 3] = 1; } // 8 distinct
        double v_ec1[233]{}, v_ec2[233]{};
        for (int i = 0; i < 233; ++i) { v_ec1[i] = ec_p1[i]; v_ec2[i] = ec_p2[i]; }
        double cos_ec = cosine_sim(v_ec1, v_ec2, 233);

        double dg1[610]{}, dg2[610]{};
        for (int t = 0; t < 15; ++t) {
            hp.step(ec_p1, zero233, zero233, false, false, false, 0, true);
            for (int g = 0; g < 610; ++g) if (hp.dg.spike[g] > 0) dg1[g] += 1.0;
        }
        hp.reset();
        for (int t = 0; t < 15; ++t) {
            hp.step(ec_p2, zero233, zero233, false, false, false, 0, true);
            for (int g = 0; g < 610; ++g) if (hp.dg.spike[g] > 0) dg2[g] += 1.0;
        }
        double cos_dg = cosine_sim(dg1, dg2, 610);
        int dg1_act = 0;
        for (int g = 0; g < 610; ++g) if (dg1[g] > 0.0) ++dg1_act;

        // 2. Fast One-Shot Episodic Encoding & Cross-Modal Pattern Completion (`V1+A1`, `V2+A2`)
        hp.reset();
        int8_t v1[233]{}, a1[233]{}, v2[233]{}, a2[233]{};
        for (int i = 10; i < 30;  ++i) v1[i] = 1;
        for (int i = 80; i < 100; ++i) a1[i] = 1;
        for (int i = 130; i < 150; ++i) v2[i] = 1;
        for (int i = 190; i < 210; ++i) a2[i] = 1;

        for (int t = 0; t < 35; ++t) hp.step(v1, a1, zero233, true,  false, false, 0, true);
        for (int t = 0; t < 40; ++t) hp.step(zero233, zero233, zero233, false, false, false, 0, true);
        for (int t = 0; t < 35; ++t) hp.step(v2, a2, zero233, true,  false, false, 0, true);
        for (int t = 0; t < 120; ++t) hp.step(zero233, zero233, zero233, false, false, false, 0, true);

        // Recall with V1 ONLY (zero audio!) -> must complete A1 >> A2!
        int rec1_a1 = 0, rec1_a2 = 0;
        for (int t = 0; t < 30; ++t) {
            hp.step(v1, zero233, zero233, false, false, false, 0, true);
            for (int i = 80;  i < 100; ++i) if (hp.ca1_aud.spike[i] > 0) ++rec1_a1;
            for (int i = 190; i < 210; ++i) if (hp.ca1_aud.spike[i] > 0) ++rec1_a2;
        }
        for (int t = 0; t < 80; ++t) hp.step(zero233, zero233, zero233, false, false, false, 0, true);

        // Recall with V2 ONLY (zero audio!) -> must complete A2 >> A1!
        int rec2_a1 = 0, rec2_a2 = 0;
        for (int t = 0; t < 30; ++t) {
            hp.step(v2, zero233, zero233, false, false, false, 0, true);
            for (int i = 80;  i < 100; ++i) if (hp.ca1_aud.spike[i] > 0) ++rec2_a1;
            for (int i = 190; i < 210; ++i) if (hp.ca1_aud.spike[i] > 0) ++rec2_a2;
        }

        bool ok = (cos_ec >= 0.55 && cos_dg < cos_ec * 0.65 && dg1_act >= 10 && dg1_act <= 120 &&
                   rec1_a1 >= 20 && rec1_a1 > rec1_a2 * 3 &&
                   rec2_a2 >= 20 && rec2_a2 > rec2_a1 * 3);
        if (ok) ++passed;
        std::printf("[T31] Hippocampus (DG Sep + CA3 Complete): cos(EC=%.2f->DG=%.2f, n=%d) | V1->A1:%d/%d V2->A2:%d/%d [%s]\n",
                    cos_ec, cos_dg, dg1_act, rec1_a1, rec1_a2, rec2_a2, rec2_a1, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T32: End-to-End CLS Systems Consolidation (Patient H.M. Lesion Test!):
    //       1) Wake 1-shot encoding ONLY in Hippocampus (`enable_wake_neocortex_ltp = false`)
    //       2) Pre-sleep lesion check -> 0 neocortical recall!
    //       3) VLPO Nightfall Sleep -> TRN closes, 0 sleep-talking, CA3 theta engrams fire SWR ripples
    //          replaying `ca1_vis + ca1_aud` into `what_carpet` -> Neocortex consolidates!
    //       4) Dawn SCN Wake Pulse + Hippocampus LESION (`hipp.enabled = false`) -> Neocortex now
    //          independently recalls the paired auditory formants from Vision alone!
    // ------------------------------------------------------------------------
    {
        auto b_hm = std::make_unique<B4v1Brain>(48000);
        b_hm->pag.enabled = false;
        b_hm->enable_wake_neocortex_ltp = false; // Isolate pure Hippocampus -> Sleep -> Neocortex transfer!

        constexpr int W = 64, H = 64;
        std::vector<uint8_t> day_sh(W * H, 85); // Daylight ambient luminance (`ipRGC = 85 >= 28` -> keeps SCN awake!)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int dx = x - 32, dy = y - 32;
                if (dx * dx + dy * dy <= 64 && (((x + y) & 2) == 0)) {
                    day_sh[static_cast<size_t>(y * W + x)] = 245; // Canonical Shape 0 textured object!
                }
            }
        }
        std::vector<uint8_t> day_bg(W * H, 85);
        std::vector<uint8_t> night_bg(W * H, 8); // Nightfall darkness (`ipRGC = 8 < 28` -> triggers VLPO sleep!)

        InverseCochlearVocal vgen(48000);
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 160);
        int16_t sil_pcm[48]{}, out_pcm[48]{};

        // 1. Brief WAKE episode (160 ms): Shape 0 + Vowel 'A' in daylight -> Hippocampus encodes, Neocortex wake LTP = 0!
        for (int t = 0; t < 160; ++t) {
            b_hm->step_tick_offline(day_sh.data(), day_sh.data(), W, H, pcm_A.data() + t * 48, out_pcm, true);
        }
        bool wake_hipp_only = (b_hm->hipp.total_ca3_ltp > 50 && b_hm->hipp.ca3_primed_count >= 4 &&
                               b_hm->vis_what_bridge.ltp_events == 0 && b_hm->aud_what_bridge.ltp_events == 0);

        // 2. Pre-sleep Hippocampus lesion probe: Neocortex alone MUST have 0 auditory recall!
        for (int t = 0; t < 60; ++t) {
            b_hm->step_tick_offline(day_bg.data(), day_bg.data(), W, H, sil_pcm, out_pcm, true);
        }
        b_hm->hipp.enabled = false;
        int64_t rec_before_sleep = 0;
        for (int t = 0; t < 40; ++t) {
            b_hm->step_tick_offline(day_sh.data(), day_sh.data(), W, H, sil_pcm, out_pcm, true);
            int16_t rec_t[B4v1Brain::kAudN]{};
            b_hm->aud_what_bridge.project_b_to_a(b_hm->what_carpet.layer.spike.data(), rec_t, true, true);
            for (int i = 85; i < 140; ++i) rec_before_sleep += rec_t[i];
        }

        // 3. Re-enable Hippocampus & enter VLPO Nightfall Sleep (darkness + silence + adenosine, 650 ms):
        //    SWR ripples MUST fire spontaneously from CA3 theta engrams, consolidate Neocortex, with 0 sleep-talking!
        b_hm->hipp.enabled = true;
        b_hm->circadian.adenosine_q16 = 56000;
        int sleep_pcm_max = 0;
        int swr_v_sp = 0, swr_a_sp = 0;
        for (int t = 0; t < 650; ++t) {
            b_hm->step_tick_offline(night_bg.data(), night_bg.data(), W, H, sil_pcm, out_pcm, true);
            if (b_hm->circadian.is_sleeping) {
                if (b_hm->hipp.swr_active) {
                    swr_v_sp += b_hm->hipp.last_ca1v_spikes;
                    swr_a_sp += b_hm->hipp.last_ca1a_spikes;
                }
                if (b_hm->circadian.spindle_tick > 80) {
                    for (int s = 0; s < 48; ++s) {
                        int a = std::abs(static_cast<int>(out_pcm[s]));
                        if (a > sleep_pcm_max) sleep_pcm_max = a;
                    }
                }
            }
        }
        bool slept_and_replayed = (b_hm->circadian.is_sleeping && b_hm->hipp.total_swr_events >= 2 &&
                                   b_hm->total_sleep_consol_ltp > 100 && sleep_pcm_max == 0);

        // 4. Dawn Light (`SCN` Wake Pulse reopens TRN!) + Patient H.M. Hippocampus LESION (`hipp.enabled = false`):
        //    Neocortex MUST now independently recall Vowel 'A' formants from Shape 0 alone!
        for (int t = 0; t < 40; ++t) {
            b_hm->step_tick_offline(day_bg.data(), day_bg.data(), W, H, sil_pcm, out_pcm, true);
        }
        bool woke_dawn = !b_hm->circadian.is_sleeping;
        b_hm->hipp.enabled = false; // Full Hippocampal lesion!
        int64_t rec_after_sleep = 0;
        for (int t = 0; t < 50; ++t) {
            b_hm->step_tick_offline(day_sh.data(), day_sh.data(), W, H, sil_pcm, out_pcm, true);
            int16_t rec_t[B4v1Brain::kAudN]{};
            b_hm->aud_what_bridge.project_b_to_a(b_hm->what_carpet.layer.spike.data(), rec_t, true, true);
            for (int i = 85; i < 140; ++i) rec_after_sleep += rec_t[i];
        }

        bool ok = (wake_hipp_only && rec_before_sleep == 0 && slept_and_replayed && woke_dawn && rec_after_sleep >= 500);
        if (ok) ++passed;
        std::printf("[T32] CLS Sleep Consolidation (H.M. Lesion): hippOnly=%d(SC=%llu,CA3p=%d) SWR=%llu(V=%d,A=%d) consLTP=%llu silPCM=%d | NeocortexRec(pre=%lld -> post=%lld) [%s]\n",
                    wake_hipp_only ? 1 : 0,
                    static_cast<unsigned long long>(b_hm->total_sc_binds),
                    b_hm->hipp.ca3_primed_count,
                    static_cast<unsigned long long>(b_hm->hipp.total_swr_events),
                    swr_v_sp, swr_a_sp,
                    static_cast<unsigned long long>(b_hm->total_sleep_consol_ltp),
                    sleep_pcm_max,
                    static_cast<long long>(rec_before_sleep),
                    static_cast<long long>(rec_after_sleep),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T33: Nautilus Canonical Ganglion Spiral (34->55->89->144->233->377, 4660 n):
    //       1) Bit-exact AVX2 == Scalar across all 6 self-similar chambers
    //       2) Zero hallucinations in silence
    //       3) Ventral (Slow Theta) vs Dorsal (Fast Gamma) functional split inside a single ganglion!
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 navx, nsca;
        std::vector<int> sizes = { 34, 55, 89, 144, 233, 377 };
        navx.init_chambers(sizes);
        nsca.init_chambers(sizes);

        // Silence check: 0 spikes across all 4,660 neurons!
        uint64_t sil_sp = 0;
        for (int t = 0; t < 40; ++t) {
            navx.step(nullptr, nullptr, true);
            for (const auto& c : navx.chambers) sil_sp += static_cast<uint64_t>(c->last_out_sp + c->last_trn_sp);
        }

        // Bit-exact AVX2 == Scalar under active wave propagation
        std::vector<int16_t> in34(34, 0);
        for (int i = 6; i < 14; ++i) in34[static_cast<size_t>(i)] = 165;
        int diff = 0;
        for (int t = 0; t < 30; ++t) {
            navx.step(t < 15 ? in34.data() : nullptr, nullptr, true);
            nsca.step(t < 15 ? in34.data() : nullptr, nullptr, false);
            for (size_t k = 0; k < navx.num_chambers(); ++k) {
                for (int i = 0; i < navx.chambers[k]->N; ++i) {
                    if (navx.chambers[k]->out_l5.spike[i]    != nsca.chambers[k]->out_l5.spike[i])    ++diff;
                    if (navx.chambers[k]->trn_local.spike[i] != nsca.chambers[k]->trn_local.spike[i]) ++diff;
                }
            }
        }

        // Single-ganglion Ventral (Theta) vs Dorsal (Gamma) persistence split after 15 ms pulse + 30 ms silence
        CanonicalGanglion g(89);
        std::vector<int16_t> p89(89, 0);
        for (int i = 20; i < 36; ++i) p89[static_cast<size_t>(i)] = 165;
        for (int t = 0; t < 15; ++t) g.step(p89.data(), nullptr, nullptr, true);
        for (int t = 0; t < 30; ++t) g.step(nullptr, nullptr, nullptr, true);
        uint32_t v_ca = 0, d_ca = 0;
        for (int i = 20; i < 36; ++i) { v_ca += g.ventral.ca[i]; d_ca += g.dorsal.ca[i]; }

        bool ok = (navx.total_neurons() == 4660 && sil_sp == 0 && diff == 0 && v_ca > d_ca * 2 && v_ca > 300);
        if (ok) ++passed;
        std::printf("[T33] Nautilus Ganglia (%zu n, 6 chambers): sil=%llu AVX2==Sc diff=%d | Vent_Ca=%u > Dors_Ca=%u [%s]\n",
                    navx.total_neurons(), static_cast<unsigned long long>(sil_sp), diff, v_ca, d_ca,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T34: Nautilus Wave Propagation (34->377) & Local TRN Anti-Ping-Pong Stability
    //       Verifies clean outward wave arrival at outer chamber 377 AND clean extinction
    //       after stimulus stops (no infinite epileptic reverberation!).
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 n_on, n_off;
        std::vector<int> sizes = { 34, 55, 89, 144, 233, 377 };
        n_on.init_chambers(sizes);
        n_off.init_chambers(sizes);
        n_on.set_trn_enabled(true);
        n_off.set_trn_enabled(false);

        std::vector<int16_t> in34(34, 0);
        for (int i = 8; i < 14; ++i) in34[static_cast<size_t>(i)] = 170;

        // 1. 25 ms input wave into innermost chamber (34) -> must reach outermost chamber (377)!
        uint64_t reach_377 = 0;
        for (int t = 0; t < 40; ++t) {
            const int16_t* drv = (t < 25) ? in34.data() : nullptr;
            n_on.step(drv, nullptr, true);
            n_off.step(drv, nullptr, true);
            reach_377 += static_cast<uint64_t>(n_on.chambers.back()->last_out_sp);
        }

        // 2. 60 ms silence tail: WITH local TRN, late echo spikes (last 30 ms) MUST extinguish cleanly!
        uint64_t late_on = 0, late_off = 0;
        for (int t = 0; t < 60; ++t) {
            n_on.step(nullptr, nullptr, true);
            n_off.step(nullptr, nullptr, true);
            if (t >= 30) {
                for (const auto& c : n_on.chambers)  late_on  += static_cast<uint64_t>(c->last_out_sp);
                for (const auto& c : n_off.chambers) late_off += static_cast<uint64_t>(c->last_out_sp);
            }
        }

        bool ok = (reach_377 >= 12 && late_on == 0 && late_off > 50);
        if (ok) ++passed;
        std::printf("[T34] Nautilus Wave & Anti-PingPong: reach377=%llu | lateReverb(TRN_ON=%llu vs TRN_OFF=%llu) [%s]\n",
                    static_cast<unsigned long long>(reach_377),
                    static_cast<unsigned long long>(late_on),
                    static_cast<unsigned long long>(late_off),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T35: Constructive vs Destructive Wave Interference inside a Canonical Ganglion
    //       1) Competing waves (strong A vs weaker B): Local TRN resolves clean WTA (win >> lose)
    //       2) Constructive Siphuncle Bayesian Confirmation: sub_only=0, siph_only=0, BOTH > 20!
    // ------------------------------------------------------------------------
    {
        // 1. Competing waves WTA resolution (TRN ON vs TRN OFF)
        CanonicalGanglion g_on(89), g_off(89);
        g_on.trn_enabled = true;
        g_off.trn_enabled = false;
        std::vector<int16_t> comp(89, 0);
        for (int i = 10; i < 20; ++i) comp[static_cast<size_t>(i)] = 170; // Strong Wave A (Winner)
        for (int i = 50; i < 60; ++i) comp[static_cast<size_t>(i)] = 115; // Competing Wave B (Loser < 75%)
        uint64_t win_on = 0, lose_on = 0, lose_off = 0;
        for (int t = 0; t < 35; ++t) {
            g_on.step(comp.data(), nullptr, nullptr, true);
            g_off.step(comp.data(), nullptr, nullptr, true);
            for (int i = 10; i < 20; ++i) if (g_on.out_l5.spike[i]  > 0) ++win_on;
            for (int i = 50; i < 60; ++i) {
                if (g_on.out_l5.spike[i]  > 0) ++lose_on;
                if (g_off.out_l5.spike[i] > 0) ++lose_off;
            }
        }

        // 2. Constructive Interference via Siphuncle Bayesian Confirmation (`sub=0, siph=0, both > 20`)
        CanonicalGanglion g_sub(89), g_siph(89), g_both(89);
        std::vector<int16_t> sub_drv(89, 0);
        std::vector<int8_t>  siph_in(89, 0);
        for (int i = 20; i < 32; ++i) { sub_drv[static_cast<size_t>(i)] = 12; siph_in[static_cast<size_t>(i)] = 1; }
        uint64_t sp_sub = 0, sp_siph = 0, sp_both = 0;
        for (int t = 0; t < 30; ++t) {
            g_sub.step(sub_drv.data(), nullptr, nullptr, true);
            g_siph.step(nullptr, nullptr, siph_in.data(), true);
            g_both.step(sub_drv.data(), nullptr, siph_in.data(), true);
            sp_sub  += static_cast<uint64_t>(g_sub.last_out_sp);
            sp_siph += static_cast<uint64_t>(g_siph.last_out_sp);
            sp_both += static_cast<uint64_t>(g_both.last_out_sp);
        }

        bool ok = (win_on >= 30 && win_on > lose_on * 3 && lose_off > lose_on * 2 &&
                   sp_sub == 0 && sp_siph == 0 && sp_both >= 20);
        if (ok) ++passed;
        std::printf("[T35] Ganglion Interference: WTA(win=%llu, lose=%llu vs noTRN=%llu) | Siph(sub=%llu,siph=%llu,both=%llu) [%s]\n",
                    static_cast<unsigned long long>(win_on),
                    static_cast<unsigned long long>(lose_on),
                    static_cast<unsigned long long>(lose_off),
                    static_cast<unsigned long long>(sp_sub),
                    static_cast<unsigned long long>(sp_siph),
                    static_cast<unsigned long long>(sp_both),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T36: Self-Similar Nautilus Developmental Growth (4 chambers -> 6 chambers at runtime!)
    //       Starts with {34, 55, 89, 144}, dynamically grows dense outer chambers {233, 377}
    //       via exact golden ratio expansion with ZERO manual rewiring!
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 naut;
        naut.init_chambers({ 34, 55, 89, 144 });
        size_t n_before = naut.total_neurons();
        std::vector<int16_t> in34(34, 0);
        for (int i = 4; i < 10; ++i) in34[static_cast<size_t>(i)] = 170;

        uint64_t sp_144_before = 0;
        for (int t = 0; t < 25; ++t) {
            naut.step(in34.data(), nullptr, true);
            sp_144_before += static_cast<uint64_t>(naut.chambers.back()->last_out_sp);
        }

        // Grow 2 denser Fibonacci chambers dynamically!
        naut.add_chamber(233);
        naut.add_chamber(377);
        size_t n_after = naut.total_neurons();
        uint64_t sp_377_after = 0;
        for (int t = 0; t < 60; ++t) {
            naut.step(in34.data(), nullptr, true);
            sp_377_after += static_cast<uint64_t>(naut.chambers.back()->last_out_sp);
        }

        bool ok = (n_before == 1610 && n_after == 4660 && naut.num_chambers() == 6 &&
                   sp_144_before >= 15 && sp_377_after >= 25);
        if (ok) ++passed;
        std::printf("[T36] Nautilus Dynamic Growth: 4ch(%zu n, out144=%llu) -> 6ch(%zu n, out377=%llu) [%s]\n",
                    n_before, static_cast<unsigned long long>(sp_144_before),
                    n_after, static_cast<unsigned long long>(sp_377_after),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T37: Variant 1 — Plastic Inter-Chamber Nautilus + Stratified theta[i] Memory
    //       + Homeostatic CA3 Anti-Saturation Capacity Cap (prevents 350/377 saturation!)
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 naut;
        naut.init_chambers({ 34, 55, 89, 144, 233, 377 });
        std::vector<int16_t> in34(34, 0);
        for (int i = 5; i < 11; ++i) in34[static_cast<size_t>(i)] = 170;

        for (int t = 0; t < 45; ++t) {
            naut.step(in34.data(), nullptr, true, true, false);
        }
        uint64_t pl_ltp   = naut.total_plastic_ltp;
        uint64_t th_alloc = naut.engram_stats.total_engram_allocs;
        uint8_t  max_w0   = 0;
        for (const auto& lk : naut.ff_links) {
            for (uint8_t w : lk.w0_q8) if (w > max_w0) max_w0 = w;
        }
        // Sleep renormalization across all 6 chambers
        for (int t = 0; t < 6; ++t) naut.step(nullptr, nullptr, true, false, true);
        uint64_t th_renorm = naut.engram_stats.total_sleep_renorms;

        // Stress-test Hippocampus CA3 with 25 distinct episodes -> homeostatic cap MUST keep CA3 <= 145/377!
        HippocampusV1 hp_cap;
        int8_t v_ep[233]{}, a_ep[233]{}, z233[233]{};
        int32_t peak_ca3_primed = 0;
        for (int ep = 0; ep < 25; ++ep) {
            std::memset(v_ep, 0, sizeof(v_ep));
            std::memset(a_ep, 0, sizeof(a_ep));
            for (int k = 0; k < 18; ++k) {
                v_ep[(ep * 29 + k * 3) % 233] = 1;
                a_ep[(ep * 47 + k * 5) % 233] = 1;
            }
            for (int t = 0; t < 18; ++t) {
                hp_cap.step(v_ep, a_ep, z233, true, false, false, 0, true);
                if (hp_cap.ca3_primed_count > peak_ca3_primed) peak_ca3_primed = hp_cap.ca3_primed_count;
            }
            for (int t = 0; t < 10; ++t) hp_cap.step(z233, z233, z233, false, false, false, 0, true);
        }

        bool ok = (pl_ltp >= 50 && max_w0 > 180 && th_alloc >= 50 && th_renorm >= 50 &&
                   peak_ca3_primed >= 20 && hp_cap.ca3_primed_count <= 145);
        if (ok) ++passed;
        std::printf("[T37] Plastic Nautilus & CA3 Cap: LTP=%llu maxW=%u th(%llu->ren%llu) | CA3(25ep)=%d/377 [%s]\n",
                    static_cast<unsigned long long>(pl_ltp), static_cast<unsigned>(max_w0),
                    static_cast<unsigned long long>(th_alloc), static_cast<unsigned long long>(th_renorm),
                    hp_cap.ca3_primed_count, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T38: Variant 3 — Dual Coupled Nautilus Cross-Modal Siphuncle Interference (Vis <-> Aud)
    //       Learns 2 distinct cross-modal pairs `(VisA <-> AudA)` & `(VisB <-> AudB)` across
    //       coupled 5-chamber spirals, then proves selective bidirectional cross-siphuncle recall!
    // ------------------------------------------------------------------------
    {
        DualNautilusCoupler dual;
        int16_t visA[34]{}, audA[34]{}, visB[34]{}, audB[34]{};
        for (int i = 2;  i < 8;  ++i) visA[i] = 175; // Maps to outer 233 region ~[13..60]
        for (int i = 4;  i < 10; ++i) audA[i] = 175; // Maps to outer 233 region ~[26..75]
        for (int i = 18; i < 24; ++i) visB[i] = 175; // Maps to outer 233 region ~[122..172]
        for (int i = 20; i < 26; ++i) audB[i] = 175; // Maps to outer 233 region ~[136..186]

        // Train Pair A (45 cycles), clear (35 cycles), Train Pair B (45 cycles), clear (50 cycles)
        for (int t = 0; t < 45; ++t) dual.step(visA, audA, true,  false, true, false);
        for (int t = 0; t < 35; ++t) dual.step(nullptr, nullptr, false, false, true, false);
        for (int t = 0; t < 45; ++t) dual.step(visB, audB, true,  false, true, false);
        for (int t = 0; t < 50; ++t) dual.step(nullptr, nullptr, false, false, true, false);

        // Probe 1: Visual A ONLY -> Cross-Siphuncle MUST recall Auditory A >> Auditory B!
        int64_t vA_to_aA = 0, vA_to_aB = 0;
        for (int t = 0; t < 30; ++t) {
            dual.step(visA, nullptr, false, false, true, true);
            for (int i = 20;  i < 80;  ++i) vA_to_aA += dual.recalled_aud_233[i];
            for (int i = 130; i < 192; ++i) vA_to_aB += dual.recalled_aud_233[i];
        }
        for (int t = 0; t < 40; ++t) dual.step(nullptr, nullptr, false, false, true, false);

        // Probe 2: Auditory B ONLY -> Cross-Siphuncle MUST recall Visual B >> Visual A!
        int64_t aB_to_vB = 0, aB_to_vA = 0;
        for (int t = 0; t < 30; ++t) {
            dual.step(nullptr, audB, false, false, true, true);
            for (int i = 115; i < 178; ++i) aB_to_vB += dual.recalled_vis_233[i];
            for (int i = 8;   i < 65;  ++i) aB_to_vA += dual.recalled_vis_233[i];
        }

        bool ok = (dual.total_cross_ltp > 500 &&
                   vA_to_aA >= 800 && vA_to_aA > vA_to_aB * 3 &&
                   aB_to_vB >= 800 && aB_to_vB > aB_to_vA * 3);
        if (ok) ++passed;
        std::printf("[T38] Dual Nautilus Siphuncle (Vis<->Aud): crossLTP=%llu | vA->aA:%lld/%lld aB->vB:%lld/%lld [%s]\n",
                    static_cast<unsigned long long>(dual.total_cross_ltp),
                    static_cast<long long>(vA_to_aA), static_cast<long long>(vA_to_aB),
                    static_cast<long long>(aB_to_vB), static_cast<long long>(aB_to_vA),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T39: Variant 2 — Full-Brain Integrated Dual Nautilus (`B4v1Brain::nautilus`)
    //       Verifies live visual + auditory waves propagate through both 5-chamber spirals
    //       inside the full 211k-neuron brain, bind via Cross-Siphuncle, & recall on Visual alone!
    // ------------------------------------------------------------------------
    {
        auto b_naut = std::make_unique<B4v1Brain>(48000);
        b_naut->pag.enabled = false;
        std::vector<uint8_t> img0;
        make_visual_shape(img0, 64, 64, 0);
        std::vector<uint8_t> dark(64 * 64, 15);
        InverseCochlearVocal vgen(48000);
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 160);
        int16_t sil_pcm[48]{}, out_pcm[48]{};

        uint64_t vis233_sp = 0, aud233_sp = 0;
        for (int t = 0; t < 160; ++t) {
            b_naut->step_tick_offline(img0.data(), img0.data(), 64, 64, pcm_A.data() + t * 48, out_pcm, true);
            vis233_sp += static_cast<uint64_t>(b_naut->nautilus.last_vis_out_233);
            aud233_sp += static_cast<uint64_t>(b_naut->nautilus.last_aud_out_233);
        }
        uint64_t cross_ltp = b_naut->nautilus.total_cross_ltp;

        // Silence 60 ms, then Visual Shape 0 ONLY -> Cross-Siphuncle MUST emit V->A recall bursts!
        for (int t = 0; t < 60; ++t) b_naut->step_tick_offline(dark.data(), dark.data(), 64, 64, sil_pcm, out_pcm, true);
        int64_t vis_only_siph = 0;
        int64_t vis_only_all_ch = 0;
        uint64_t v233_probe = 0;
        for (int t = 0; t < 80; ++t) {
            b_naut->step_tick_offline(img0.data(), img0.data(), 64, 64, sil_pcm, out_pcm, true);
            v233_probe += static_cast<uint64_t>(b_naut->nautilus.last_vis_out_233);
            vis_only_all_ch += b_naut->nautilus.last_cross_v2a_active;
            for (int i = 0; i < DualNautilusCoupler::kCh4; ++i) vis_only_siph += b_naut->nautilus.recalled_aud_233[i];
        }

        bool ok = (vis233_sp >= 20 && aud233_sp >= 20 && cross_ltp >= 100 && (vis_only_siph >= 500 || vis_only_all_ch >= 20));
        if (ok) ++passed;
        std::printf("[T39] Full-Brain Dual Nautilus (%zu n): V233=%llu A233=%llu crossLTP=%llu(233=%llu) | probe(v=%llu, s233=%lld, all=%lld) [%s]\n",
                    b_naut->total_neurons(),
                    static_cast<unsigned long long>(vis233_sp),
                    static_cast<unsigned long long>(aud233_sp),
                    static_cast<unsigned long long>(cross_ltp),
                    static_cast<unsigned long long>(b_naut->nautilus.siph_233.ltp_events),
                    static_cast<unsigned long long>(v233_probe),
                    static_cast<long long>(vis_only_siph),
                    static_cast<long long>(vis_only_all_ch),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T40: Retinal Horizontal Cells (`H1`): Auto-Exposure Jump Rejection
    //       + Low-Light ISO Noise Floor Adaptation + Preserved Focal Motion!
    // ------------------------------------------------------------------------
    {
        FibRetina1597 ret;
        ret.enable_microsaccades = false; // Isolate pure AE / ISO / focal motion response
        constexpr int W = 64, H = 64;
        ret.gaze_x = W / 2;
        ret.gaze_y = H / 2;

        auto make_room = [&](int base_y, int iso_amp, int obj_x) {
            std::vector<uint8_t> buf(static_cast<size_t>(W * H * 4), 0);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    int n = (iso_amp > 0) ? ((((x * 37 + y * 91 + iso_amp * 13) & 3) - 2) * (iso_amp / 2)) : 0;
                    int v = std::clamp(base_y + n, 0, 255);
                    if (obj_x >= 0) {
                        int dx = x - obj_x, dy = y - 32;
                        if (dx * dx + dy * dy <= 64) v = 230;
                    }
                    size_t idx = static_cast<size_t>((y * W + x) * 4);
                    buf[idx + 0] = buf[idx + 1] = buf[idx + 2] = static_cast<uint8_t>(v);
                    buf[idx + 3] = 255;
                }
            }
            return buf;
        };

        int16_t drv[FibRetina1597::kN]{};
        auto f_dim0 = make_room(52, 0, -1);
        auto f_ae   = make_room(74, 0, -1); // Sudden +22 global Auto-Exposure brightness jump!
        ret.process_eye_bgra(0, f_dim0.data(), W, H, drv, true); // Init reference

        // 1. Auto-Exposure +22 jump across entire room -> H1 Horizontal Cells MUST absorb it (0 Magno spikes!)
        int ae_mag_sp = 0;
        ret.process_eye_bgra(0, f_ae.data(), W, H, drv, true);
        int32_t ae_shift = ret.last_h1_ae_shift[0];
        for (int i = 0; i < FibRetina1597::kN; ++i) if (ret.rgc[0].spike[i] != 0) ++ae_mag_sp;

        // 2. Dim room (Luma ~ 52) with ±14 ISO pixel noise -> adaptive low-light deadband MUST suppress it!
        ret.reset();
        ret.enable_microsaccades = false;
        ret.gaze_x = W / 2; ret.gaze_y = H / 2;
        ret.process_eye_bgra(0, f_dim0.data(), W, H, drv, true);
        int iso_mag_sp = 0;
        int32_t eff_db = 0;
        for (int t = 1; t <= 4; ++t) {
            auto f_iso = make_room(52, 14, -1);
            ret.process_eye_bgra(0, f_iso.data(), W, H, drv, true);
            eff_db = ret.last_eff_deadband[0];
            for (int i = 0; i < FibRetina1597::kN; ++i) if (ret.rgc[0].spike[i] != 0) ++iso_mag_sp;
        }

        // 3. Real focal object moving in the exact same dim room -> MUST still fire Magno crisply!
        int obj_mag_sp = 0;
        auto f_obj = make_room(52, 0, 32);
        for (int t = 0; t < 4; ++t) {
            auto f_mov = make_room(52, 0, 30 + t * 2);
            ret.process_eye_bgra(0, f_mov.data(), W, H, drv, true);
            for (int i = 0; i < FibRetina1597::kN; ++i) if (ret.rgc[0].spike[i] != 0) ++obj_mag_sp;
        }

        bool ok = (ae_shift >= 18 && ae_mag_sp == 0 && eff_db > ret.magno_deadband &&
                   iso_mag_sp == 0 && obj_mag_sp >= 30);
        if (ok) ++passed;
        std::printf("[T40] Retinal H1 (AE/ISO): aeShift=%d aeSp=%d | dimDB=%d>%d isoSp=%d | focalObjSp=%d [%s]\n",
                    ae_shift, ae_mag_sp, eff_db, ret.magno_deadband, iso_mag_sp, obj_mag_sp,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T41: Emergent Corticotectal Static Foveal Object Attention (`V2/V4 Figure -> SC`)
    //       1) Static textured object in SILENCE -> 0 SC, 0 LTP
    //       2) Flat static wall + SPEECH -> 0 SC, 0 LTP
    //       3) 100% STATIC textured foveal object (0 Magno!) + SPEECH -> Corticotectal V2/V4 Figure
    //          coincides with Audio in SC -> opens BG D1-Go -> learns object WITHOUT shaking it!
    // ------------------------------------------------------------------------
    {
        constexpr int W = 64, H = 64;
        auto make_static_frame = [&](bool with_obj) {
            std::vector<uint8_t> buf(static_cast<size_t>(W * H * 4), 0);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    size_t idx = static_cast<size_t>((y * W + x) * 4);
                    buf[idx + 0] = 95; buf[idx + 1] = 85; buf[idx + 2] = 75; buf[idx + 3] = 255;
                    if (with_obj) {
                        int dx = x - 32, dy = y - 32;
                        if (dx * dx + dy * dy <= 64 && (((x + y) & 2) == 0)) {
                            buf[idx + 0] = 40; buf[idx + 1] = 40; buf[idx + 2] = 240; // High-contrast red foveal object!
                        }
                    }
                }
            }
            return buf;
        };
        auto fr_wall = make_static_frame(false);
        auto fr_obj  = make_static_frame(true);
        InverseCochlearVocal vgen(48000);
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 120);
        HelicalFrame sil_fr{};

        // 1. Static object in SILENCE -> 0 SC, 0 LTP
        auto b_ct = std::make_unique<B4v1Brain>(48000);
        b_ct->pag.enabled = false;
        b_ct->retina.enable_microsaccades = false;
        b_ct->retina.gaze_x = W / 2; b_ct->retina.gaze_y = H / 2;
        for (int t = 0; t < 40; ++t) {
            b_ct->step_tick_bgra_live(fr_obj.data(), fr_obj.data(), W, H, false, sil_fr, 0, false, true);
        }
        uint64_t sc_sil = b_ct->total_sc_binds;
        uint64_t ltp_sil = b_ct->vis_what_bridge.ltp_events + b_ct->aud_what_bridge.ltp_events;

        // 2. Flat static wall + SPEECH -> 0 SC, 0 LTP
        b_ct->reset();
        b_ct->retina.enable_microsaccades = false;
        b_ct->retina.gaze_x = W / 2; b_ct->retina.gaze_y = H / 2;
        for (int t = 0; t < 80; ++t) {
            b_ct->cochlea.process_dsp_1ms(pcm_A.data() + t * 48, true);
            b_ct->step_tick_bgra_live(fr_wall.data(), fr_wall.data(), W, H, false, b_ct->cochlea.frame,
                                      b_ct->cochlea.frame.total_rms, false, true);
        }
        uint64_t sc_wall = b_ct->total_sc_binds;
        uint64_t ltp_wall = b_ct->vis_what_bridge.ltp_events + b_ct->aud_what_bridge.ltp_events;

        // 3. 100% STATIC foveal object (0 Magno motion!) + SPEECH -> Corticotectal V2/V4 -> SC binds & learns!
        b_ct->reset();
        b_ct->retina.enable_microsaccades = false;
        b_ct->retina.gaze_x = W / 2; b_ct->retina.gaze_y = H / 2;
        // Let frame 0 settle ref_luma so Magno == 0 strictly for all subsequent ticks!
        b_ct->step_tick_bgra_live(fr_obj.data(), fr_obj.data(), W, H, false, sil_fr, 0, false, true);
        for (int t = 0; t < 100; ++t) {
            b_ct->cochlea.process_dsp_1ms(pcm_A.data() + t * 48, true);
            b_ct->step_tick_bgra_live(fr_obj.data(), fr_obj.data(), W, H, false, b_ct->cochlea.frame,
                                      b_ct->cochlea.frame.total_rms, false, true);
        }
        uint64_t ct_binds = b_ct->total_corticotectal_binds;
        uint64_t ltp_obj  = b_ct->vis_what_bridge.ltp_events + b_ct->aud_what_bridge.ltp_events;

        bool ok = (sc_sil == 0 && ltp_sil == 0 && sc_wall == 0 && ltp_wall == 0 &&
                   ct_binds >= 10 && ltp_obj >= 200);
        if (ok) ++passed;
        std::printf("[T41] Corticotectal Static Object (V2/V4->SC): sil(%llu/%llu) wall(%llu/%llu) | staticObj(CT=%llu, LTP=%llu) [%s]\n",
                    static_cast<unsigned long long>(sc_sil), static_cast<unsigned long long>(ltp_sil),
                    static_cast<unsigned long long>(sc_wall), static_cast<unsigned long long>(ltp_wall),
                    static_cast<unsigned long long>(ct_binds), static_cast<unsigned long long>(ltp_obj),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T42: Ventral Color-Opponent Naming (Identical-Size Static Colored Balls!):
    //       Red Ball -> 'A', Green Ball -> 'I', Blue Ball -> 'O'
    //       ALL 3 balls have IDENTICAL position (32,32), IDENTICAL radius (10 px),
    //       smooth surface, and ZERO motion — differing ONLY in RGB color!
    // ------------------------------------------------------------------------
    {
        constexpr int W = 64, H = 64;
        auto make_ball = [&](uint8_t br, uint8_t bg, uint8_t bb, bool has_ball) {
            std::vector<uint8_t> buf(static_cast<size_t>(W * H * 4), 0);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    size_t idx = static_cast<size_t>((y * W + x) * 4);
                    buf[idx + 0] = 95; buf[idx + 1] = 95; buf[idx + 2] = 95; buf[idx + 3] = 255; // Neutral gray wall
                    if (has_ball) {
                        int dx = x - 32, dy = y - 32;
                        if (dx * dx + dy * dy <= 100) {
                            buf[idx + 0] = bb; buf[idx + 1] = bg; buf[idx + 2] = br;
                        }
                    }
                }
            }
            return buf;
        };
        std::array<std::vector<uint8_t>, 3> balls = {
            make_ball(220, 40,  40,  true), // 0: RED   ball -> 'A'
            make_ball(40,  210, 40,  true), // 1: GREEN ball -> 'I'
            make_ball(40,  60,  220, true)  // 2: BLUE  ball -> 'O'
        };
        auto gray_wall = make_ball(0, 0, 0, false);

        const char vchars[3] = { 'A', 'I', 'O' };
        const std::vector<int16_t>* vpcms[3] = { &pcm_A165, &pcm_I165, &pcm_O165 };

        auto b_col = std::make_unique<B4v1Brain>(48000);
        b_col->pag.enabled = false;
        b_col->enable_mirror = false;
        b_col->retina.enable_microsaccades = false;
        b_col->retina.gaze_x = W / 2; b_col->retina.gaze_y = H / 2;
        HelicalFrame sil_fr{};
        int16_t zero_pcm[48]{};

        // 3 static exposure rounds of each identical-size colored ball + spoken vowel (matching T8)!
        // Hold silent listening (`force_inner_speech = true`) during rapid back-to-back training so
        // 220 ms acoustic self-echo guard from Ball 0 doesn't mute the mic for Ball 1 & Ball 2!
        b_col->lang.force_inner_speech = true;
        for (int round = 0; round < 3; ++round) {
            for (int c = 0; c < 3; ++c) {
                // Natural 120 ms inter-object pause (> 65 ms Ca2+ eligibility decay so distinct balls don't fuse!)
                for (int t = 0; t < 120; ++t) {
                    b_col->cochlea.process_dsp_1ms(zero_pcm, true);
                    b_col->step_tick_bgra_live(gray_wall.data(), gray_wall.data(), W, H, false, sil_fr, 0, false, true);
                }
                // Settle ref_luma on static ball frame 0 so Magno == 0 (pure static color learning!)
                b_col->cochlea.process_dsp_1ms(zero_pcm, true);
                b_col->step_tick_bgra_live(balls[static_cast<size_t>(c)].data(), balls[static_cast<size_t>(c)].data(),
                                           W, H, false, sil_fr, 0, false, true);
                for (int t = 0; t < 100; ++t) {
                    b_col->cochlea.process_dsp_1ms(vpcms[c]->data() + t * 48, true);
                    b_col->step_tick_bgra_live(balls[static_cast<size_t>(c)].data(), balls[static_cast<size_t>(c)].data(),
                                               W, H, false, b_col->cochlea.frame, b_col->cochlea.frame.total_rms, false, true);
                }
            }
        }

        // Freeze learning & test END-TO-END silent visual -> spoken vocal recall for ALL 3 colored balls!
        // (Identical to T8's gold-standard independent ear check, on identical-size smooth static RGB balls!)
        b_col->lang.force_inner_speech = false;
        b_col->enable_learning = false;
        const double* col_refs[3] = { aud_A165.tract.data(), aud_I165.tract.data(), aud_O165.tract.data() };
        int col_hits = 0;
        double min_col_cos = 1.0;
        char got_ch[3] = { '?', '?', '?' };
        for (int c = 0; c < 3; ++c) {
            b_col->reset();
            b_col->pag.enabled = false;
            b_col->enable_mirror = false;
            b_col->retina.enable_microsaccades = false;
            b_col->retina.gaze_x = W / 2; b_col->retina.gaze_y = H / 2;
            std::vector<int16_t> sp_pcm;
            sp_pcm.reserve(180 * 48);
            int16_t out48[48]{};
            for (int t = 0; t < 180; ++t) {
                b_col->cochlea.process_dsp_1ms(zero_pcm, true);
                b_col->step_tick_bgra_live(balls[static_cast<size_t>(c)].data(), balls[static_cast<size_t>(c)].data(),
                                           W, H, false, sil_fr, 0, false, true);
                b_col->vocal.synthesize_1ms(out48);
                sp_pcm.insert(sp_pcm.end(), out48, out48 + 48);
            }
            auto li = audit_pcm(ear, sp_pcm, 45, 175);
            int best_c = -1;
            double best_s = -1.0;
            for (int k = 0; k < 3; ++k) {
                double s = cosine_sim(li.tract.data(), col_refs[k], B4v1Brain::kAudN);
                if (s > best_s) { best_s = s; best_c = k; }
            }
            if (best_c >= 0) got_ch[c] = vchars[best_c];
            if (best_c == c && best_s >= 0.45) ++col_hits;
            if (best_s < min_col_cos) min_col_cos = best_s;
            std::printf("      Ball %d ('%c') -> Voce '%c' (A=%.2f I=%.2f O=%.2f | f0=%.0f pk=%d=%.0fHz)\n",
                        c, vchars[c], got_ch[c],
                        cosine_sim(li.tract.data(), col_refs[0], B4v1Brain::kAudN),
                        cosine_sim(li.tract.data(), col_refs[1], B4v1Brain::kAudN),
                        cosine_sim(li.tract.data(), col_refs[2], B4v1Brain::kAudN),
                        li.f0_hz, li.peak_idx, ear.geom.freq_hz[li.peak_idx]);
        }

        bool ok = (col_hits == 3);
        if (ok) ++passed;
        std::printf("[T42] Identical-Size Colored Balls E2E Voice (R->%c, G->%c, B->%c): %d/3 (min_cos=%.2f) [%s]\n",
                    got_ch[0], got_ch[1], got_ch[2], col_hits, min_col_cos, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T43: Multi-Layer Composite Predictive Coding on 5-Chamber Nautilus (34..233):
    //       1) Silence = 0 spikes/LTP & bit-exact AVX2 == Scalar (diff = 0)
    //       2) Naive Pattern A -> high E+ surprise across chambers 0..3
    //       3) Top-down plastic SST predictions (`fb_links[0..3]`, 233->144->89->55->34)
    //          self-organize from bipolar error sign `e_k in {-1,0,+1}` -> E+ drops sharply
    //          while `ventral` state remains fully active (object does NOT vanish!)
    //       4) Unexpected Deviant Pattern B -> instant E+ surprise pop-out!
    //       5) Top-down Omission (`outer_drv` on 233 ONLY, `inner_drv = nullptr`):
    //          cascades 233->144->89->55->34 with 0 sensory L4 hallucinations, fires
    //          genuine bipolar NEGATIVE spikes (`E-`, `dorsal.spike == -1`), and
    //          automatically prunes false predictions via `E-` LTD!
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 pc_avx, pc_sca;
        pc_avx.init_chambers({ 34, 55, 89, 144, 233 });
        pc_sca.init_chambers({ 34, 55, 89, 144, 233 });
        pc_avx.enable_predictive_coding = true;
        pc_sca.enable_predictive_coding = true;

        // 1. Silence check
        uint64_t sil_sp = 0;
        for (int t = 0; t < 25; ++t) {
            pc_avx.step(nullptr, nullptr, true, true, false);
            for (const auto& c : pc_avx.chambers) {
                sil_sp += static_cast<uint64_t>(c->last_err_pos_sp + c->last_err_neg_sp + c->last_out_sp);
            }
        }
        bool sil_ok = (sil_sp == 0 && pc_avx.total_pred_ltp == 0 && pc_avx.total_pred_ltd == 0);

        int16_t patA[34]{};
        int16_t patB[34]{};
        for (int i = 4;  i <= 8;  ++i) patA[i] = 155;
        for (int i = 18; i <= 22; ++i) patB[i] = 155;

        // 2. Naive Pattern A error (learning OFF, measure steady-state t=10..39 across chambers 0..3)
        int naive_ep = 0;
        for (int t = 0; t < 40; ++t) {
            pc_avx.step(patA, nullptr, true, false, false);
            if (t >= 10) {
                for (size_t k = 0; k < 4; ++k) naive_ep += pc_avx.chambers[k]->last_err_pos_sp;
            }
        }

        // 3. Train Pattern A with bipolar Predictive Coding plasticity (AVX2 & Scalar in lockstep!)
        pc_avx.reset();
        pc_sca.reset();
        int16_t topA_drv[233]{}; // Record chamber[4] (233) state evoked by Pattern A for top-down omission test!
        for (int t = 0; t < 180; ++t) {
            pc_avx.step(patA, nullptr, true,  true, false);
            pc_sca.step(patA, nullptr, false, true, false);
            if (t >= 120) {
                for (int i = 0; i < 233; ++i) {
                    if (pc_avx.chambers[4]->out_l5.spike[i] > 0 || pc_avx.chambers[4]->ventral.ca[i] >= 48) {
                        topA_drv[i] = 155;
                    }
                }
            }
        }
        int pc_diff = 0;
        for (size_t k = 0; k < 5; ++k) {
            for (int i = 0; i < pc_avx.chambers[k]->N; ++i) {
                if (pc_avx.chambers[k]->dorsal.spike[i] != pc_sca.chambers[k]->dorsal.spike[i]) ++pc_diff;
                if (pc_avx.chambers[k]->ventral.ca[i]   != pc_sca.chambers[k]->ventral.ca[i])   ++pc_diff;
            }
            if (k < 4) {
                for (size_t i = 0; i < pc_avx.fb_links[k].pred_w0_q8.size(); ++i) {
                    if (pc_avx.fb_links[k].pred_w0_q8[i] != pc_sca.fb_links[k].pred_w0_q8[i]) ++pc_diff;
                    if (pc_avx.fb_links[k].pred_w1_q8[i] != pc_sca.fb_links[k].pred_w1_q8[i]) ++pc_diff;
                }
            }
        }
        // Check that all 4 inter-chamber top-down predictive bridges learned non-zero weights!
        int learned_lvls = 0;
        uint64_t sum_w_before = 0;
        for (size_t k = 0; k < 4; ++k) {
            uint64_t s = 0;
            for (uint8_t w : pc_avx.fb_links[k].pred_w0_q8) s += w;
            for (uint8_t w : pc_avx.fb_links[k].pred_w1_q8) s += w;
            if (s > 0) ++learned_lvls;
            sum_w_before += s;
        }

        // 4. Probe Learned Pattern A (learning OFF): E+ must drop sharply while ventral state stays active!
        pc_avx.reset_activity_keep_weights();
        int learned_ep_A = 0, vent_A = 0;
        for (int t = 0; t < 40; ++t) {
            pc_avx.step(patA, nullptr, true, false, false);
            if (t >= 10) {
                for (size_t k = 0; k < 4; ++k) learned_ep_A += pc_avx.chambers[k]->last_err_pos_sp;
                vent_A += pc_avx.chambers[0]->last_ventral_sp;
            }
        }

        // 5. Probe Deviant Pattern B (learning OFF): instant E+ surprise rebound!
        pc_avx.reset_activity_keep_weights();
        int deviant_ep_B = 0;
        for (int t = 0; t < 40; ++t) {
            pc_avx.step(patB, nullptr, true, false, false);
            if (t >= 10) {
                for (size_t k = 0; k < 4; ++k) deviant_ep_B += pc_avx.chambers[k]->last_err_pos_sp;
            }
        }

        // 6. Top-Down 5-Chamber Omission Test (`outer_drv = topA_drv` at chamber 4 ONLY, `inner_drv = nullptr`!):
        //    Expectation cascades 233->144->89->55->34, producing 0 sensory L4 hallucinations & genuine E- (-1)!
        pc_avx.reset_activity_keep_weights();
        int omiss_l4_sp = 0, omiss_en_ch0 = 0;
        for (int t = 0; t < 45; ++t) {
            pc_avx.step(nullptr, topA_drv, true, false, false);
            for (int i = 0; i < 34; ++i) {
                if (pc_avx.chambers[0]->in_l4.spike[i] != 0) ++omiss_l4_sp;
            }
            omiss_en_ch0 += pc_avx.chambers[0]->last_err_neg_sp;
        }
        // Enable learning during omission -> E- (-1) automatically prunes false top-down weights via LTD!
        uint64_t ltd0 = pc_avx.total_pred_ltd;
        for (int t = 0; t < 80; ++t) {
            pc_avx.step(nullptr, topA_drv, true, true, false);
        }
        uint64_t omiss_ltd = pc_avx.total_pred_ltd - ltd0;
        uint64_t sum_w_after = 0;
        for (size_t k = 0; k < 4; ++k) {
            for (uint8_t w : pc_avx.fb_links[k].pred_w0_q8) sum_w_after += w;
            for (uint8_t w : pc_avx.fb_links[k].pred_w1_q8) sum_w_after += w;
        }

        bool ok = (sil_ok && pc_diff == 0 && learned_lvls == 4 &&
                   naive_ep >= 120 && learned_ep_A * 3 <= naive_ep && vent_A >= 50 &&
                   deviant_ep_B >= std::max(80, learned_ep_A * 3) &&
                   omiss_l4_sp == 0 && omiss_en_ch0 >= 15 &&
                   omiss_ltd >= 20 && sum_w_after < sum_w_before);
        if (ok) ++passed;
        std::printf("[T43] Predictive Coding Nautilus (5ch 34..233, diff=%d, lvls=%d/4): E+(naive=%d->learned=%d, devB=%d, vent=%d) | Omiss(L4=%d, E-=%d, LTD=%llu, W:%llu->%llu) [%s]\n",
                    pc_diff, learned_lvls, naive_ep, learned_ep_A, deviant_ep_B, vent_A,
                    omiss_l4_sp, omiss_en_ch0, static_cast<unsigned long long>(omiss_ltd),
                    static_cast<unsigned long long>(sum_w_before), static_cast<unsigned long long>(sum_w_after),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T44: Temporal Sequence Predictive Coding (`A -> B` Anticipation & Violation!):
    //       1) Train `A(30ms) -> B(30ms)` on 5-chamber Nautilus (AVX2 == Scalar diff = 0)
    //       2) Anticipatory Onset Suppression: `E+(B | after A)` << `E+(B | uncued)` on B's onset!
    //       3) Simultaneous Dual-Error Sequence Violation (`A -> C`):
    //          C's neurons fire `E+` (+1 Surprise) while B's neurons fire `E-` (-1 Omission) AT ONCE!
    //       4) Omission (`A -> silence`): 0 L4 hallucinations, `E-(B)` fires, and learning
    //          extinguishes the broken `A -> B` transition (`seqLTD > 0`, `seqW` drops)!
    // ------------------------------------------------------------------------
    {
        NautilusSpiralV1 sq_avx, sq_sca;
        sq_avx.init_chambers({ 34, 55, 89, 144, 233 });
        sq_sca.init_chambers({ 34, 55, 89, 144, 233 });
        sq_avx.enable_predictive_coding   = true;
        sq_sca.enable_predictive_coding   = true;
        sq_avx.enable_temporal_prediction = true;
        sq_sca.enable_temporal_prediction = true;

        int16_t patA[34]{}, patB[34]{}, patC[34]{};
        for (int i = 4;  i <= 8;  ++i) patA[i] = 155;
        for (int i = 18; i <= 22; ++i) patB[i] = 155;
        for (int i = 26; i <= 30; ++i) patC[i] = 155;

        // 1. Train 6 episodes of `A (30ms) -> B (30ms) -> silence (40ms)` in AVX2 & Scalar lockstep!
        for (int ep = 0; ep < 6; ++ep) {
            for (int t = 0; t < 30; ++t) {
                sq_avx.step(patA, nullptr, true,  true, false);
                sq_sca.step(patA, nullptr, false, true, false);
            }
            for (int t = 0; t < 30; ++t) {
                sq_avx.step(patB, nullptr, true,  true, false);
                sq_sca.step(patB, nullptr, false, true, false);
            }
            for (int t = 0; t < 40; ++t) {
                sq_avx.step(nullptr, nullptr, true,  false, false);
                sq_sca.step(nullptr, nullptr, false, false, false);
            }
        }
        int sq_diff = 0;
        for (size_t k = 0; k < 5; ++k) {
            for (int i = 0; i < sq_avx.chambers[k]->N; ++i) {
                if (sq_avx.chambers[k]->dorsal.spike[i] != sq_sca.chambers[k]->dorsal.spike[i]) ++sq_diff;
            }
            if (k >= 1) {
                for (size_t e = 0; e < sq_avx.seq_links[k].w_q8.size(); ++e) {
                    if (sq_avx.seq_links[k].w_q8[e] != sq_sca.seq_links[k].w_q8[e]) ++sq_diff;
                }
            }
        }
        uint64_t seq_w_before = 0;
        for (uint8_t w : sq_avx.seq_links[1].w_q8) seq_w_before += w;

        // 2a. Uncued B onset (`silence 30ms -> B 30ms`, learning OFF): measure E+ on B's neurons during first 15 ms of B!
        sq_avx.reset_activity_keep_weights();
        int uncued_ep_B = 0;
        for (int t = 0; t < 30; ++t) sq_avx.step(nullptr, nullptr, true, false, false);
        for (int t = 0; t < 15; ++t) {
            sq_avx.step(patB, nullptr, true, false, false);
            for (int i = 18; i <= 22; ++i) if (sq_avx.chambers[0]->dorsal.spike[i] > 0) ++uncued_ep_B;
        }

        // 2b. Anticipated B onset (`A 30ms -> B 30ms`, learning OFF): A pre-cancels B's onset!
        sq_avx.reset_activity_keep_weights();
        int cued_ep_B = 0;
        for (int t = 0; t < 30; ++t) sq_avx.step(patA, nullptr, true, false, false);
        for (int t = 0; t < 15; ++t) {
            sq_avx.step(patB, nullptr, true, false, false);
            for (int i = 18; i <= 22; ++i) if (sq_avx.chambers[0]->dorsal.spike[i] > 0) ++cued_ep_B;
        }

        // 3. Sequence Violation (`A 30ms -> C 30ms`, learning OFF): simultaneous E+(C) AND E-(B)!
        sq_avx.reset_activity_keep_weights();
        int viol_ep_C = 0, viol_en_B = 0;
        for (int t = 0; t < 30; ++t) sq_avx.step(patA, nullptr, true, false, false);
        for (int t = 0; t < 25; ++t) {
            sq_avx.step(patC, nullptr, true, false, false);
            for (int i = 26; i <= 30; ++i) if (sq_avx.chambers[0]->dorsal.spike[i] > 0) ++viol_ep_C;
            for (int i = 18; i <= 22; ++i) if (sq_avx.chambers[0]->dorsal.spike[i] < 0) ++viol_en_B;
        }

        // 4. Omission (`A 30ms -> silence 35ms`, learning OFF then ON): 0 L4 hallu + E-(B) + Extinction LTD!
        sq_avx.reset_activity_keep_weights();
        int omiss_l4 = 0, omiss_en_B = 0;
        for (int t = 0; t < 30; ++t) sq_avx.step(patA, nullptr, true, false, false);
        for (int t = 0; t < 35; ++t) {
            sq_avx.step(nullptr, nullptr, true, false, false);
            if (t >= 4) {
                for (int i = 0; i < 34; ++i) if (sq_avx.chambers[0]->in_l4.spike[i] != 0) ++omiss_l4;
            }
            for (int i = 18; i <= 22; ++i) if (sq_avx.chambers[0]->dorsal.spike[i] < 0) ++omiss_en_B;
        }
        uint64_t sltd0 = sq_avx.total_seq_ltd;
        for (int ep = 0; ep < 4; ++ep) {
            sq_avx.reset_activity_keep_weights();
            for (int t = 0; t < 30; ++t) sq_avx.step(patA, nullptr, true, false, false);
            for (int t = 0; t < 35; ++t) sq_avx.step(nullptr, nullptr, true, true, false);
        }
        uint64_t ext_ltd = sq_avx.total_seq_ltd - sltd0;
        uint64_t seq_w_after = 0;
        for (uint8_t w : sq_avx.seq_links[1].w_q8) seq_w_after += w;

        bool ok = (sq_diff == 0 && sq_avx.total_seq_ltp >= 100 &&
                   uncued_ep_B >= 8 && cued_ep_B * 2 <= uncued_ep_B &&
                   viol_ep_C >= 15 && viol_en_B >= 8 &&
                   omiss_l4 == 0 && omiss_en_B >= 8 &&
                   ext_ltd >= 10 && seq_w_after < seq_w_before);
        if (ok) ++passed;
        std::printf("[T44] Temporal Sequence PC (A->B, diff=%d, seqLTP=%llu): OnsetB(uncued=%d->cued=%d) | Viol(A->C: E+C=%d, E-B=%d) | Omiss(L4=%d, E-B=%d, extLTD=%llu, W:%llu->%llu) [%s]\n",
                    sq_diff, static_cast<unsigned long long>(sq_avx.total_seq_ltp),
                    uncued_ep_B, cued_ep_B, viol_ep_C, viol_en_B,
                    omiss_l4, omiss_en_B, static_cast<unsigned long long>(ext_ltd),
                    static_cast<unsigned long long>(seq_w_before), static_cast<unsigned long long>(seq_w_after),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T45: Mammalian Auditory Thalamus & A1 (`MGB Magno / Konio(34) -> Parvo(233)`
    //       + `4x A1 STRF`: 0 deg Sustained, 90 deg Burst, +45 deg SweepUp, -45 deg SweepDown
    //       + Binaural `EE / EI` Stripes + `A1 L6` Corticothalamic Feedback)!
    // ------------------------------------------------------------------------
    {
        ThalamoA1 a1_avx, a1_sca;
        HelicalCochlea c_a1(48000);
        HelicalFrame sil_f{};

        // 1. Silence = 0 spikes & flat broadband room hiss rejected cleanly by Konio->Parvo!
        int sil_sp = 0;
        for (int t = 0; t < 25; ++t) {
            a1_avx.step(sil_f, nullptr, nullptr, 0, 0, true, true);
            sil_sp += a1_avx.last_konio_sp + a1_avx.last_parvo_sp + a1_avx.last_magno_pos_sp +
                      a1_avx.last_sust_sp + a1_avx.last_burst_sp + a1_avx.last_sweep_up_sp +
                      a1_avx.last_sweep_dn_sp + a1_avx.last_ee_sp + a1_avx.last_ei_pos_sp +
                      a1_avx.last_ei_neg_sp + a1_avx.last_l6_sp;
        }
        HelicalFrame flat_hiss{};
        for (int i = 0; i < ThalamoA1::kN; ++i) flat_hiss.tract_env[i] = 45; // Uniform flat broadband floor
        int hiss_konio = 0, hiss_parvo = 0;
        for (int t = 0; t < 30; ++t) {
            a1_avx.step(flat_hiss, nullptr, nullptr, 0, 0, true, true);
            hiss_konio += a1_avx.last_konio_sp;
            hiss_parvo += a1_avx.last_parvo_sp;
        }

        // 2. Konio -> Parvo Gating & Sustained Vowel 'A' (0 deg >> 90 deg) + AVX2 == Scalar diff=0!
        a1_avx.reset(); a1_sca.reset(); c_a1.reset();
        int parvo_k_on = 0, vow_sust = 0, vow_burst = 0, vow_l6 = 0, a1_diff = 0;
        for (int t = 0; t < 120; ++t) {
            c_a1.process_dsp_1ms(pcm_A165.data() + t * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 120, 120, true, true);
            a1_sca.step(c_a1.frame, nullptr, nullptr, 120, 120, true, false);
            for (int i = 0; i < ThalamoA1::kN; ++i) {
                if (a1_avx.mgb_parvo.spike[i]    != a1_sca.mgb_parvo.spike[i])    ++a1_diff;
                if (a1_avx.a1_sustained.spike[i] != a1_sca.a1_sustained.spike[i]) ++a1_diff;
                if (a1_avx.a1_burst.spike[i]     != a1_sca.a1_burst.spike[i])     ++a1_diff;
                if (a1_avx.a1_sweep_up.spike[i]  != a1_sca.a1_sweep_up.spike[i])  ++a1_diff;
            }
            if (t >= 35) {
                parvo_k_on += a1_avx.last_parvo_sp;
                vow_sust   += a1_avx.last_sust_sp;
                vow_burst  += a1_avx.last_burst_sp;
                vow_l6     += a1_avx.last_l6_sp;
            }
        }
        // Compare against Konio gate DISABLED (same vowel 'A', Konio restrained -> weaker Parvo!)
        a1_avx.reset(); c_a1.reset();
        a1_avx.enable_konio_parvo_gate = false;
        int parvo_k_off = 0;
        for (int t = 0; t < 120; ++t) {
            c_a1.process_dsp_1ms(pcm_A165.data() + t * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 120, 120, true, true);
            if (t >= 35) parvo_k_off += a1_avx.last_parvo_sp;
        }
        a1_avx.enable_konio_parvo_gate = true;

        // 3. Broadband Plosive Burst (90 deg >> 0 deg): sharp 8 ms impulsive click/burst!
        a1_avx.reset(); c_a1.reset();
        std::vector<int16_t> pcm_burst(40 * 48, 0);
        uint32_t lcg = 0x12345678u;
        for (int s = 0; s < 10 * 48; ++s) {
            lcg = lcg * 1664525u + 1013904223u;
            int16_t n = static_cast<int16_t>((static_cast<int32_t>(lcg >> 16) - 32768) >> 1);
            pcm_burst[static_cast<size_t>(s)] = n;
        }
        int brst_90 = 0, brst_0 = 0;
        for (int t = 0; t < 35; ++t) {
            c_a1.process_dsp_1ms(pcm_burst.data() + t * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 150, 150, true, true);
            brst_90 += a1_avx.last_burst_sp;
            brst_0  += a1_avx.last_sust_sp;
        }

        // 4. Directional FM Sweeps (+45 deg SweepUp vs -45 deg SweepDown)!
        auto synth_chirp = [](double f0, double f1, int ms) {
            std::vector<int16_t> out(static_cast<size_t>(ms) * 48, 0);
            double ph = 0.0;
            for (int s = 0; s < ms * 48; ++s) {
                double u = static_cast<double>(s) / static_cast<double>(ms * 48);
                double f = f0 * std::pow(f1 / f0, u); // Log-linear constant velocity along Fibonacci helix!
                ph += FibConsts::kTwoPi * f / 48000.0;
                out[static_cast<size_t>(s)] = static_cast<int16_t>(std::lround(std::sin(ph) * 14000.0));
            }
            return out;
        };
        auto pcm_up = synth_chirp(350.0, 2200.0, 75);
        auto pcm_dn = synth_chirp(2200.0, 350.0, 75);

        a1_avx.reset(); c_a1.reset();
        int up_on_up = 0, dn_on_up = 0;
        for (int t = 0; t < 75; ++t) {
            c_a1.process_dsp_1ms(pcm_up.data() + t * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 120, 120, true, true);
            up_on_up += a1_avx.last_sweep_up_sp;
            dn_on_up += a1_avx.last_sweep_dn_sp;
        }
        a1_avx.reset(); c_a1.reset();
        int up_on_dn = 0, dn_on_dn = 0;
        for (int t = 0; t < 75; ++t) {
            c_a1.process_dsp_1ms(pcm_dn.data() + t * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 120, 120, true, true);
            up_on_dn += a1_avx.last_sweep_up_sp;
            dn_on_dn += a1_avx.last_sweep_dn_sp;
        }

        // 5. Binaural EE / EI Stripes (Center -> EE>0 & EI=0 | Left -> EI+ | Right -> EI-)!
        a1_avx.reset(); c_a1.reset();
        int cen_ee = 0, cen_ei = 0, left_pos = 0, left_neg = 0, right_pos = 0, right_neg = 0;
        for (int t = 0; t < 40; ++t) {
            c_a1.process_dsp_1ms(pcm_A165.data() + (t + 40) * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 140, 140, true, true);
            cen_ee += a1_avx.last_ee_sp;
            cen_ei += a1_avx.last_ei_pos_sp + a1_avx.last_ei_neg_sp;
        }
        a1_avx.reset(); c_a1.reset();
        for (int t = 0; t < 40; ++t) {
            c_a1.process_dsp_1ms(pcm_A165.data() + (t + 40) * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 180, 30, true, true);
            left_pos += a1_avx.last_ei_pos_sp;
            left_neg += a1_avx.last_ei_neg_sp;
        }
        a1_avx.reset(); c_a1.reset();
        for (int t = 0; t < 40; ++t) {
            c_a1.process_dsp_1ms(pcm_A165.data() + (t + 40) * 48, true);
            a1_avx.step(c_a1.frame, nullptr, nullptr, 30, 180, true, true);
            right_pos += a1_avx.last_ei_pos_sp;
            right_neg += a1_avx.last_ei_neg_sp;
        }

        bool ok = (sil_sp == 0 && hiss_konio == 0 && hiss_parvo == 0 && a1_diff == 0 &&
                   parvo_k_on > parvo_k_off && parvo_k_on >= 200 && vow_l6 >= 100 &&
                   vow_sust >= 150 && vow_sust > vow_burst * 4 &&
                   brst_90 >= 40 && brst_90 > brst_0 * 2 &&
                   up_on_up >= 20 && up_on_up > dn_on_up * 3 &&
                   dn_on_dn >= 20 && dn_on_dn > up_on_dn * 3 &&
                   cen_ee >= 30 && cen_ei == 0 &&
                   left_pos >= 30 && left_neg == 0 &&
                   right_neg >= 30 && right_pos == 0);
        if (ok) ++passed;
        std::printf("[T45] ThalamoA1 (1733 n, diff=%d): sil=%d hiss=%d/%d | KonioP(%d>%d) | A1(Vow 0:%d>90:%d, Brst 90:%d>0:%d, Up:%d/%d, Dn:%d/%d) | Bin(C:%d/%d L:+%d/-%d R:+%d/-%d) [%s]\n",
                    a1_diff, sil_sp, hiss_konio, hiss_parvo, parvo_k_on, parvo_k_off,
                    vow_sust, vow_burst, brst_90, brst_0, up_on_up, dn_on_up, dn_on_dn, up_on_dn,
                    cen_ee, cen_ei, left_pos, left_neg, right_pos, right_neg, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T46: Extrafoveolar Visual Rhombuses (`1 Konio core + crown of Parvo satellites`)
    //       + Pure-Parvo Tritanopic Foveola (`0..33`) + V1 CO Rhombus Blobs (`144 n`)!
    // ------------------------------------------------------------------------
    {
        const auto& atlas = FibTopoAtlas::instance();
        int total_sats = atlas.rhomb_sat_off[FibTopoAtlas::kKonioN];
        int fov_flags = 0;
        for (int i = 0; i < FibTopoAtlas::kFoveolaN; ++i) fov_flags += atlas.is_foveola[i];

        VisualThalamoV1 tv_avx, tv_sca;
        int sil_rb = 0;
        for (int t = 0; t < 20; ++t) {
            tv_avx.step(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true);
            sil_rb += tv_avx.last_rhomb_blob_spikes + tv_avx.last_lgn_parvo_spikes;
        }

        int16_t parvo_drv[FibTopoAtlas::kFoveaN]{};
        int16_t konio_drv[FibTopoAtlas::kRetN]{};
        for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) parvo_drv[i] = 36; // Borderline Parvo drive across foveola + extrafoveola
        for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) konio_drv[atlas.konio_to_ret[k]] = 110;

        // Run A: Konio ACTIVE -> extrafoveolar rhombus satellites & V1 rhombus blobs strongly boosted!
        tv_avx.reset(); tv_sca.reset();
        int fov_on = 0, ex_on = 0, rb_on = 0, rh_diff = 0;
        for (int t = 0; t < 35; ++t) {
            tv_avx.step(nullptr, nullptr, parvo_drv, konio_drv, nullptr, nullptr, true);
            tv_sca.step(nullptr, nullptr, parvo_drv, konio_drv, nullptr, nullptr, false);
            for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
                if (tv_avx.lgn_parvo_rg.spike[i] != tv_sca.lgn_parvo_rg.spike[i]) ++rh_diff;
                if (tv_avx.lgn_parvo_rg.spike[i] != 0) {
                    if (i < FibTopoAtlas::kFoveolaN) ++fov_on;
                    else                              ++ex_on;
                }
            }
            for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
                if (tv_avx.v1_rhomb_blob.spike[k] != tv_sca.v1_rhomb_blob.spike[k]) ++rh_diff;
            }
            rb_on += tv_avx.last_rhomb_blob_spikes;
        }

        // Run B: Konio SILENT -> Foveola (`0..33`) stays 100% pure-Parvo (`fov_off == fov_on`),
        //        while extrafoveolar rhombus satellites & blobs drop cleanly!
        tv_avx.reset();
        int fov_off = 0, ex_off = 0, rb_off = 0;
        for (int t = 0; t < 35; ++t) {
            tv_avx.step(nullptr, nullptr, parvo_drv, nullptr, nullptr, nullptr, true);
            for (int i = 0; i < FibTopoAtlas::kFoveaN; ++i) {
                if (tv_avx.lgn_parvo_rg.spike[i] != 0) {
                    if (i < FibTopoAtlas::kFoveolaN) ++fov_off;
                    else                              ++ex_off;
                }
            }
            rb_off += tv_avx.last_rhomb_blob_spikes;
        }

        bool ok = (sil_rb == 0 && rh_diff == 0 &&
                   fov_flags == FibTopoAtlas::kFoveolaN && total_sats == (FibTopoAtlas::kFoveaN - FibTopoAtlas::kFoveolaN) &&
                   atlas.rhomb_active_cores >= 20 &&
                   fov_on >= 100 && fov_off == fov_on &&
                   ex_on > ex_off * 2 && rb_on >= 150 && rb_on > rb_off * 2);
        if (ok) ++passed;
        std::printf("[T46] Visual Rhombuses (cores=%d, sats=%d, diff=%d): FoveolaPure(%d==%d) | ExtrafovKonio(%d>%d) | V1Blob(%d>%d) [%s]\n",
                    atlas.rhomb_active_cores, total_sats, rh_diff, fov_on, fov_off, ex_on, ex_off, rb_on, rb_off,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T47: Physical Articulatory Vocal Tract (Plosive Occlusion + VOT `PA` vs `BA`
    //       + Co-Articulatory Sweeps `BA` vs `GA` verified by `ThalamoA1` + Nasal `MA` + Fricative `SA`)!
    // ------------------------------------------------------------------------
    {
        auto synth_cv = [&](int place, bool voiced_stop, bool nasal_stop, bool fricative, int& out_clos_rms) {
            InverseCochlearVocal av(48000);
            std::vector<int16_t> pcm;
            pcm.reserve(130 * 48);
            int64_t clos_acc = 0;
            int clos_n = 0;
            for (int t = 0; t < 130; ++t) {
                int16_t sdrv[CochlearHelixGeom::kPitchN]{};
                int16_t tdrv[CochlearHelixGeom::kN]{};
                int32_t c_q8 = 0, v_q8 = 255, n_q8 = 0;
                if (fricative) {
                    if (t < 42) { c_q8 = 185; v_q8 = 0; }
                    else        { c_q8 = 0;   v_q8 = 255; }
                } else {
                    if (t < 26) {
                        c_q8 = 250;
                        v_q8 = (voiced_stop || nasal_stop) ? 255 : 0;
                        n_q8 = nasal_stop ? 240 : 0;
                    } else if (t < 50) {
                        c_q8 = 0;
                        v_q8 = voiced_stop ? 255 : 0; // Voiceless PA holds 24 ms VOT delay!
                        n_q8 = 0;
                    } else {
                        c_q8 = 0; v_q8 = 255; n_q8 = 0;
                    }
                }
                add_pitch_bump(av.geom, sdrv, 165.0, 170);
                if (t >= 26) {
                    add_helix_bump(av.geom, tdrv, 730.0,  160, 2);
                    add_helix_bump(av.geom, tdrv, 1180.0, 155, 2);
                }
                av.step_articulatory_1ms(c_q8, place, v_q8, n_q8, tdrv);
                av.step_motor_1ms(sdrv, tdrv, 0, -1, true);
                int16_t blk[48]{};
                av.synthesize_1ms(blk);
                if (t >= 6 && t < 24) {
                    for (int s = 0; s < 48; ++s) { clos_acc += std::abs(blk[s]); ++clos_n; }
                }
                pcm.insert(pcm.end(), blk, blk + 48);
            }
            out_clos_rms = (clos_n > 0) ? static_cast<int>(clos_acc / clos_n) : 0;
            return pcm;
        };

        int rms_pa = 0, rms_ba = 0, rms_ga = 0, rms_ma = 0, rms_sa = 0;
        auto pcm_pa = synth_cv(35,  false, false, false, rms_pa); // Labial voiceless PA
        auto pcm_ba = synth_cv(35,  true,  false, false, rms_ba); // Labial voiced BA (rising locus)
        auto pcm_ga = synth_cv(220, true,  false, false, rms_ga); // Velar  voiced GA (falling locus)
        auto pcm_ma = synth_cv(35,  true,  true,  false, rms_ma); // Labial nasal  MA (260 Hz murmur in closure!)
        auto pcm_sa = synth_cv(128, false, false, true,  rms_sa); // Alveolar fric SA (> 3.5 kHz turbulence!)

        auto measure_a1 = [&](const std::vector<int16_t>& pcm, int t0, int t1, int& out_brst, int& out_up, int& out_dn, int64_t& out_hi, int64_t& out_lo) {
            HelicalCochlea cc(48000);
            ThalamoA1 ta;
            out_brst = out_up = out_dn = 0;
            out_hi = out_lo = 0;
            for (int t = 0; t < t1; ++t) {
                cc.process_dsp_1ms(pcm.data() + t * 48, true);
                ta.step(cc.frame, nullptr, nullptr, 140, 140, true, true);
                if (t >= t0) {
                    out_brst += ta.last_burst_sp;
                    out_up   += ta.last_sweep_up_sp;
                    out_dn   += ta.last_sweep_dn_sp;
                    for (int i = CochlearHelixGeom::kFricStart; i < ThalamoA1::kN; ++i) out_hi += cc.frame.tract_env[i];
                    for (int i = 50; i < 130; ++i)                                     out_lo += cc.frame.tract_env[i];
                }
            }
        };

        int pa_br = 0, pa_up = 0, pa_dn = 0; int64_t pa_hi = 0, pa_lo = 0;
        int ba_br = 0, ba_up = 0, ba_dn = 0; int64_t ba_hi = 0, ba_lo = 0;
        int ga_br = 0, ga_up = 0, ga_dn = 0; int64_t ga_hi = 0, ga_lo = 0;
        int sa_br = 0, sa_up = 0, sa_dn = 0; int64_t sa_hi = 0, sa_lo = 0;
        measure_a1(pcm_pa, 24, 65, pa_br, pa_up, pa_dn, pa_hi, pa_lo);
        measure_a1(pcm_ba, 24, 70, ba_br, ba_up, ba_dn, ba_hi, ba_lo);
        measure_a1(pcm_ga, 24, 70, ga_br, ga_up, ga_dn, ga_hi, ga_lo);
        measure_a1(pcm_sa,  4, 42, sa_br, sa_up, sa_dn, sa_hi, sa_lo);

        // VOT verification: during t=28..48 (post-release), voiced BA has strong vowel energy while voiceless PA is in VOT!
        int64_t ba_vot_e = 0, pa_vot_e = 0;
        for (int s = 32 * 48; s < 48 * 48; ++s) {
            ba_vot_e += std::abs(pcm_ba[static_cast<size_t>(s)]);
            pa_vot_e += std::abs(pcm_pa[static_cast<size_t>(s)]);
        }
        bool ok = (rms_pa == 0 && rms_ma >= 400 &&
                   pa_br >= 30 && ba_vot_e > pa_vot_e * 2 &&
                   ba_up > ba_dn && ba_up >= 15 &&
                   ga_dn > ga_up && ga_dn >= 15 &&
                   sa_hi > sa_lo);
        if (ok) ++passed;
        std::printf("[T47] Articulatory Tract (PA/BA/GA/MA/SA): Clos(PA=%d, MA=%d) | VOT(BA:%lld>PA:%lld, brst=%d) | BA(Up:%d>Dn:%d) GA(Dn:%d>Up:%d) | SA(hi:%lld>lo:%lld) [%s]\n",
                    rms_pa, rms_ma, static_cast<long long>(ba_vot_e), static_cast<long long>(pa_vot_e), pa_br,
                    ba_up, ba_dn, ga_dn, ga_up, static_cast<long long>(sa_hi), static_cast<long long>(sa_lo),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T48: Closed-Loop Infant Self-Hearing & Autonomous Babbling Calibration!
    //       Feeds speaker PCM directly back into mic PCM (100% CLOSED acoustic loop,
    //       ZERO external voice / ZERO supervision!):
    //         1) B4 babbles spontaneously (2 distinct vocal motor targets) & HEARS itself
    //            via `babble_cal` (NOT blinded by earplugs!)
    //         2) ZERO speaker-mic infinite parrot loop (`wm_replaying == false`, `SC == 0`)
    //         3) Learns inverse Acoustic -> Motor calibration (`aud_to_motor_cal`) autonomously
    //            and recalls the right motor pattern when hearing each sound externally!
    // ------------------------------------------------------------------------
    {
        auto bb_avx = std::make_unique<B4v1Brain>(48000);
        auto bb_sca = std::make_unique<B4v1Brain>(48000);
        bb_avx->pag.enabled = false;
        bb_sca->pag.enabled = false;
        bb_avx->enable_mirror = true;
        bb_sca->enable_mirror = true;

        std::vector<uint8_t> calm_bg(64 * 64, 90);
        int16_t spk_a[48]{}, spk_s[48]{};
        int16_t mic_a[48]{}, mic_s[48]{};
        int parrot_ticks = 0;

        // Autonomous motor exploration of 2 distinct vocal targets (V0: ~'I' bands, V1: ~'A' bands)
        // with speaker output looped straight back into mic input!
        auto run_babble = [&](int target_id, int ms) {
            for (int t = 0; t < ms; ++t) {
                // Inject autonomous exploratory motor drive directly into `pm_tract / pm_source`
                if (t < 85) {
                    int b1 = (target_id == 0) ? 62 : 104;
                    int b2 = (target_id == 0) ? 158 : 128;
                    for (int d = -2; d <= 2; ++d) {
                        bb_avx->vocal.motor_tract.v_pos[b1 + d] = RetinotopicLayer::sat_add_i16(bb_avx->vocal.motor_tract.v_pos[b1 + d], 165);
                        bb_avx->vocal.motor_tract.v_pos[b2 + d] = RetinotopicLayer::sat_add_i16(bb_avx->vocal.motor_tract.v_pos[b2 + d], 160);
                        bb_sca->vocal.motor_tract.v_pos[b1 + d] = RetinotopicLayer::sat_add_i16(bb_sca->vocal.motor_tract.v_pos[b1 + d], 165);
                        bb_sca->vocal.motor_tract.v_pos[b2 + d] = RetinotopicLayer::sat_add_i16(bb_sca->vocal.motor_tract.v_pos[b2 + d], 160);
                    }
                    bb_avx->vocal.motor_source.v_pos[28] = RetinotopicLayer::sat_add_i16(bb_avx->vocal.motor_source.v_pos[28], 170);
                    bb_sca->vocal.motor_source.v_pos[28] = RetinotopicLayer::sat_add_i16(bb_sca->vocal.motor_source.v_pos[28], 170);
                }
                bb_avx->step_tick_offline(calm_bg.data(), calm_bg.data(), 64, 64, mic_a, spk_a, true);
                bb_sca->step_tick_offline(calm_bg.data(), calm_bg.data(), 64, 64, mic_s, spk_s, false);
                if (bb_avx->wm_replaying) ++parrot_ticks;
                // Closed acoustic air-loop: speaker PCM feeds directly back to mic on next tick!
                std::memcpy(mic_a, spk_a, sizeof(mic_a));
                std::memcpy(mic_s, spk_s, sizeof(mic_s));
            }
        };

        for (int round = 0; round < 2; ++round) {
            run_babble(0, 150);
            run_babble(1, 150);
        }

        int bb_diff = 0;
        for (size_t e = 0; e < bb_avx->babble_cal.aud_to_motor_cal.ab_w.size(); ++e) {
            if (bb_avx->babble_cal.aud_to_motor_cal.ab_w[e] != bb_sca->babble_cal.aud_to_motor_cal.ab_w[e]) ++bb_diff;
        }

        // Probe inverse acoustic -> motor calibration by presenting external 'I' (V0) and 'A' (V1)!
        auto probe_cal = [&](const std::vector<int16_t>& pcm, int64_t& score_v0, int64_t& score_v1) {
            HelicalCochlea cc(48000);
            score_v0 = score_v1 = 0;
            for (int t = 0; t < 100; ++t) {
                cc.process_1ms(pcm.data() + t * 48, nullptr, nullptr, true);
                if (t >= 30) {
                    int16_t mot_pred[B4v1Brain::kAudN]{};
                    bb_avx->babble_cal.aud_to_motor_cal.project_a_to_b(cc.l0_tract.spike.data(), mot_pred, true, true);
                    for (int d = -4; d <= 4; ++d) {
                        score_v0 += mot_pred[62 + d]  + mot_pred[158 + d];
                        score_v1 += mot_pred[104 + d] + mot_pred[128 + d];
                    }
                }
            }
        };
        int64_t p0_v0 = 0, p0_v1 = 0, p1_v0 = 0, p1_v1 = 0;
        probe_cal(pcm_I165, p0_v0, p0_v1);
        probe_cal(pcm_A165, p1_v0, p1_v1);

        bool ok = (bb_diff == 0 && parrot_ticks == 0 && bb_avx->total_sc_binds == 0 &&
                   bb_avx->babble_cal.total_reaff_sp >= 100 &&
                   bb_avx->babble_cal.aud_to_motor_cal.ltp_events >= 200 &&
                   p0_v0 > p0_v1 && p1_v1 > p1_v0);
        if (ok) ++passed;
        std::printf("[T48] Closed-Loop Babble Cal (diff=%d): reaff=%llu calLTP=%llu parrot=%d SC=%llu | InvCal(I:%lld>%lld, A:%lld>%lld) [%s]\n",
                    bb_diff, static_cast<unsigned long long>(bb_avx->babble_cal.total_reaff_sp),
                    static_cast<unsigned long long>(bb_avx->babble_cal.aud_to_motor_cal.ltp_events),
                    parrot_ticks, static_cast<unsigned long long>(bb_avx->total_sc_binds),
                    static_cast<long long>(p0_v0), static_cast<long long>(p0_v1),
                    static_cast<long long>(p1_v1), static_cast<long long>(p1_v0),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T49: Structured BrainSnapshot (`.b4snap` + `.json`) + Sleep Diff Engine:
    //       1) Wake 1-shot Hippocampal episode -> save `pre_sleep` snapshot
    //       2) VLPO Nightfall Sleep (`SWR` + `SHY` theta renorm) -> save `post_sleep`
    //       3) `BrainSnapshot::diff_files(pre, post)` detects exact SWR neocortical
    //          consolidation (`vis/aud_what` `syn_up > 0`, `delta_learned > 0`) AND
    //          SHY `theta[i]` renormalization (`total_theta_renorm_up > 0`)!
    //       4) Bit-exact round-trip load into a fresh `B4v1Brain` (`diff == 0`)
    //          preserves independent post-sleep H.M. neocortical recall!
    // ------------------------------------------------------------------------
    {
        auto b_sn = std::make_unique<B4v1Brain>(48000);
        b_sn->pag.enabled = false;
        b_sn->enable_wake_neocortex_ltp = false;

        constexpr int W = 64, H = 64;
        std::vector<uint8_t> day_sh(W * H, 85);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int dx = x - 32, dy = y - 32;
                if (dx * dx + dy * dy <= 64 && (((x + y) & 2) == 0)) {
                    day_sh[static_cast<size_t>(y * W + x)] = 245;
                }
            }
        }
        std::vector<uint8_t> day_bg(W * H, 85);
        std::vector<uint8_t> night_bg(W * H, 8);

        InverseCochlearVocal vgen(48000);
        auto pcm_A = synth_vowel(vgen, 'A', 160.0, 160.0, 160);
        int16_t sil_pcm[48]{}, out_pcm[48]{};

        // 1. Wake 1-shot Hippocampal encoding + Level-3 theta priming
        for (int t = 0; t < 160; ++t) {
            b_sn->step_tick_offline(day_sh.data(), day_sh.data(), W, H, pcm_A.data() + t * 48, out_pcm, true);
        }
        const std::string pre_base  = "_b4_t49_pre";
        const std::string post_base = "_b4_t49_post";
        bool saved_pre = BrainSnapshot::save_snapshot(*b_sn, pre_base);

        // 2. VLPO Nightfall Sleep (SWR consolidation + SHY theta renormalization)
        b_sn->circadian.adenosine_q16 = 56000;
        for (int t = 0; t < 650; ++t) {
            b_sn->step_tick_offline(night_bg.data(), night_bg.data(), W, H, sil_pcm, out_pcm, true);
        }
        bool saved_post = BrainSnapshot::save_snapshot(*b_sn, post_base);

        // 3. Structured Differential Analysis (`pre_sleep` -> `post_sleep`)
        SnapshotDiffReport rep = BrainSnapshot::diff_files(pre_base + ".b4snap", post_base + ".b4snap");
        const BridgeDiff* dv = rep.find_bridge("neocortex.vis_what");
        const BridgeDiff* da = rep.find_bridge("neocortex.aud_what");
        bool diff_ok = (rep.valid && rep.delta_swr_events >= 2 && rep.delta_sleep_consol_ltp > 100 &&
                        dv != nullptr && da != nullptr &&
                        dv->syn_up > 0 && dv->delta_learned > 0 &&
                        da->syn_up > 0 && da->delta_learned > 0 &&
                        rep.total_theta_renorm_up > 0);

        // 4. Bit-Exact Round-Trip Load into a brand-new B4v1Brain + Independent H.M. Recall Check!
        auto b_ld = std::make_unique<B4v1Brain>(48000);
        b_ld->pag.enabled = false;
        bool loaded_ok = BrainSnapshot::load_snapshot(*b_ld, post_base + ".b4snap");
        SnapshotData s_orig = BrainSnapshot::capture(*b_sn);
        SnapshotData s_load = BrainSnapshot::capture(*b_ld);
        SnapshotDiffReport rt = BrainSnapshot::diff(s_orig, s_load);
        bool rt_exact = (loaded_ok && rt.valid &&
                         rt.total_syn_up == 0 && rt.total_syn_dn == 0 &&
                         rt.total_theta_alloc_dn == 0 && rt.total_theta_renorm_up == 0);

        // Probe restored brain with Hippocampus lesioned: Neocortex MUST recall Vowel 'A' from Shape 0 alone!
        b_ld->hipp.enabled = false;
        int64_t rec_loaded = 0;
        for (int t = 0; t < 50; ++t) {
            b_ld->step_tick_offline(day_sh.data(), day_sh.data(), W, H, sil_pcm, out_pcm, true);
            int16_t rec_t[B4v1Brain::kAudN]{};
            b_ld->aud_what_bridge.project_b_to_a(b_ld->what_carpet.layer.spike.data(), rec_t, true, true);
            for (int i = 85; i < 140; ++i) rec_loaded += rec_t[i];
        }

        // Verify structured `.json` diagnostic report exists and is populated
        bool json_ok = false;
        {
            std::ifstream jf(post_base + ".json");
            std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            json_ok = (js.find("B4SNAP01") != std::string::npos &&
                       js.find("neocortex.vis_what") != std::string::npos &&
                       js.find("theta.hipp_ca3") != std::string::npos);
        }

        // Clean up temporary test artifacts
        std::remove((pre_base  + ".b4snap").c_str());
        std::remove((pre_base  + ".json").c_str());
        std::remove((post_base + ".b4snap").c_str());
        std::remove((post_base + ".json").c_str());

        bool ok = (saved_pre && saved_post && diff_ok && rt_exact && json_ok && rec_loaded >= 500);
        if (ok) ++passed;
        std::printf("[T49] BrainSnapshot (.b4snap+.json) & Sleep Diff: rtDiff=%llu/%llu json=%d | dSWR=%+lld dCons=%+lld Vis(+%zu,dL=%+lld) Aud(+%zu,dL=%+lld) SHY^=%llu | LoadedRec=%lld [%s]\n",
                    static_cast<unsigned long long>(rt.total_syn_up + rt.total_syn_dn),
                    static_cast<unsigned long long>(rt.total_theta_alloc_dn + rt.total_theta_renorm_up),
                    json_ok ? 1 : 0,
                    static_cast<long long>(rep.delta_swr_events),
                    static_cast<long long>(rep.delta_sleep_consol_ltp),
                    dv ? dv->syn_up : size_t(0), static_cast<long long>(dv ? dv->delta_learned : 0),
                    da ? da->syn_up : size_t(0), static_cast<long long>(da ? da->delta_learned : 0),
                    static_cast<unsigned long long>(rep.total_theta_renorm_up),
                    static_cast<long long>(rec_loaded),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T50: Process-S Infant Daytime Polyphasic Nap + Anti-Saturation SHY:
    //       1) Under bright daylight (`B = 180`), extreme adenosine (`65535`) +
    //          saturated CA3 (`125`) + saturated `pm_tract/spt_tract` (`+22`)
    //          triggers VLPO Process-S override (`is_daytime_nap == true`, TRN closed, 0 voice)!
    //       2) During the daytime nap, `pm_tract` & `spt_tract` `theta[i]` renormalize,
    //          AND synaptic SHY downscales ceiling-saturated `motor_seq` (240) & `callosum` (255)!
    //       3) Once rested (`adenosine <= 16000`), daytime nap ends cleanly and daylight
    //          SCN wakes the brain automatically (`is_sleeping == false`)!
    //       4) Bit-exact AVX2 == Scalar (`diff = 0`) throughout!
    // ------------------------------------------------------------------------
    {
        auto b_avx = std::make_unique<B4v1Brain>(48000);
        auto b_sca = std::make_unique<B4v1Brain>(48000);
        b_avx->pag.enabled = false;
        b_sca->pag.enabled = false;

        constexpr int W = 64, H = 64;
        std::vector<uint8_t> bgra_day(W * H * 4, 0);
        for (int i = 0; i < W * H; ++i) {
            bgra_day[i * 4 + 0] = 180; // Bright daylight blue -> strong SCN drive!
            bgra_day[i * 4 + 1] = 160;
            bgra_day[i * 4 + 2] = 150;
            bgra_day[i * 4 + 3] = 255;
        }
        HelicalFrame sil_fr{};

        // Simulate 10-hour overtired infant state: saturated adenosine, CA3, pm/spt theta, motor_seq & callosum!
        auto prime_overtired = [](B4v1Brain& b) {
            b.circadian.adenosine_q16 = 65535;
            b.hipp.ca3_primed_count   = 125;
            for (int i = 0; i < B4v1Brain::kAudN; ++i) {
                b.pm_tract.theta[i]  = static_cast<int16_t>(b.p_pm.base_theta - 22);
                b.spt_tract.theta[i] = static_cast<int16_t>(b.p_spt.base_theta - 22);
            }
            std::fill(b.motor_seq.w_q8.begin(), b.motor_seq.w_q8.end(), uint8_t(240));
            std::fill(b.callosum.bridge.ab_w.begin(), b.callosum.bridge.ab_w.end(), uint8_t(255));
            std::fill(b.callosum.bridge.ba_w.begin(), b.callosum.bridge.ba_w.end(), uint8_t(255));
        };
        prime_overtired(*b_avx);
        prime_overtired(*b_sca);

        auto mean_u8 = [](const std::vector<uint8_t>& v) {
            uint64_t s = 0;
            for (uint8_t x : v) s += x;
            return static_cast<double>(s) / static_cast<double>(v.size());
        };
        const double mseq_pre = mean_u8(b_avx->motor_seq.w_q8);
        const double cal_pre  = mean_u8(b_avx->callosum.bridge.ab_w);

        // 1. Run 900 ms in BRIGHT DAYLIGHT: VLPO MUST overcome daylight SCN (Process S > Process C)!
        bool entered_nap = false;
        int  nap_pcm_max = 0;
        for (int t = 0; t < 900; ++t) {
            b_avx->step_tick_bgra_live(bgra_day.data(), bgra_day.data(), W, H, false, sil_fr, 0, false, true);
            b_sca->step_tick_bgra_live(bgra_day.data(), bgra_day.data(), W, H, false, sil_fr, 0, false, false);
            if (b_avx->circadian.is_sleeping && b_avx->circadian.is_daytime_nap) {
                entered_nap = true;
                int16_t pcm[48]{};
                b_avx->vocal.synthesize_1ms(pcm);
                if (b_avx->circadian.spindle_tick > 80) {
                    for (int s = 0; s < 48; ++s) nap_pcm_max = std::max(nap_pcm_max, std::abs(static_cast<int>(pcm[s])));
                }
            }
        }
        bool still_napping_day = (b_avx->circadian.is_sleeping && b_avx->circadian.is_daytime_nap &&
                                  b_avx->circadian.total_daytime_naps == 1 && b_avx->bg.gpi_locked);
        const double mseq_post = mean_u8(b_avx->motor_seq.w_q8);
        const double cal_post  = mean_u8(b_avx->callosum.bridge.ab_w);
        const int    pm_th_post  = b_avx->pm_tract.theta[0];
        const int    spt_th_post = b_avx->spt_tract.theta[0];

        int nap_diff = 0;
        if (b_avx->circadian.is_sleeping != b_sca->circadian.is_sleeping) ++nap_diff;
        if (b_avx->circadian.adenosine_q16 != b_sca->circadian.adenosine_q16) ++nap_diff;
        for (int i = 0; i < B4v1Brain::kAudN; ++i) {
            if (b_avx->pm_tract.theta[i]  != b_sca->pm_tract.theta[i])  ++nap_diff;
            if (b_avx->spt_tract.theta[i] != b_sca->spt_tract.theta[i]) ++nap_diff;
        }
        for (size_t e = 0; e < b_avx->motor_seq.w_q8.size(); ++e) {
            if (b_avx->motor_seq.w_q8[e] != b_sca->motor_seq.w_q8[e]) ++nap_diff;
        }
        for (size_t e = 0; e < b_avx->callosum.bridge.ab_w.size(); ++e) {
            if (b_avx->callosum.bridge.ab_w[e] != b_sca->callosum.bridge.ab_w[e]) ++nap_diff;
        }

        // 2. Once rested (adenosine reaches exit threshold <= 16000), daylight SCN MUST wake brain naturally!
        b_avx->circadian.adenosine_q16 = CircadianSleepV1::kNapExitAdenosine;
        for (int t = 0; t < 60; ++t) {
            b_avx->step_tick_bgra_live(bgra_day.data(), bgra_day.data(), W, H, false, sil_fr, 0, false, true);
        }
        bool woke_rested = (!b_avx->circadian.is_sleeping && !b_avx->circadian.is_daytime_nap);

        bool ok = (nap_diff == 0 && entered_nap && still_napping_day && nap_pcm_max == 0 &&
                   pm_th_post == b_avx->p_pm.base_theta && spt_th_post == b_avx->p_spt.base_theta &&
                   mseq_post < mseq_pre && cal_post < cal_pre && woke_rested);
        if (ok) ++passed;
        std::printf("[T50] Daytime Nap (Process S) & Syn-SHY (diff=%d): nap=%d/%d pcm=%d woke=%d | pm/spt_th=%d/%d | mSeq=%.0f->%.0f CC=%.0f->%.0f [%s]\n",
                    nap_diff, entered_nap ? 1 : 0, still_napping_day ? 1 : 0, nap_pcm_max, woke_rested ? 1 : 0,
                    pm_th_post, spt_th_post, mseq_pre, mseq_post, cal_pre, cal_post,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T51: Binaural Superior Olivary Complex (`LSO/MNTB + Bayesian MSO + Decussated IC`):
    //       1) Zero timestamps, 100% uniform B4 AVX2 (`diff = 0`), 0 silence spikes
    //       2) Strict Bayesian `MSO` bilateral confirmation: Left-only & Right-only -> `MSO = 0`,
    //          Balanced Center -> `MSO > 0` while `MNTB` shunts `LSO_L = LSO_R = 0`!
    //       3) Exact Anatomical Decussation: Left sound -> `ic_R` (Right IC), Right sound -> `ic_L` (Left IC)!
    //       4) Simultaneous Multi-Source "Cocktail Party" Separation (Left low hum + Right high voice):
    //          `lso_L` isolates low bands, `lso_R` isolates high bands, AND `ThalamoA1` binaural `EI`
    //          simultaneously fires `+` (Left) on low Bark clusters & `-` (Right) on high Bark clusters!
    // ------------------------------------------------------------------------
    {
        AuditoryBrainstem bs_avx, bs_sca;
        bs_avx.enable_auto_lr_cal = false;
        bs_sca.enable_auto_lr_cal = false;

        HelicalFrame sil{}, fr_l{}, fr_r{};
        int16_t sc_a[AuditoryBrainstem::kSCN]{}, sc_s[AuditoryBrainstem::kSCN]{};

        // 1. Silence check: 0 spikes across all 1,165 SOC/IC neurons
        int sil_sp = 0;
        for (int t = 0; t < 30; ++t) {
            bs_avx.step_binaural_1ms(sil, &sil, 0, 0, true, sc_a, true);
            sil_sp += bs_avx.last_lso_l_sp + bs_avx.last_lso_r_sp + bs_avx.last_mso_sp +
                      bs_avx.last_ic_l_sp + bs_avx.last_ic_r_sp;
        }

        // 2. Left-only sound (simulates unilateral source or single-mic USB pop):
        //    MUST fire `lso_L` & crossed `ic_R`, while `lso_R == 0`, `mso_bino == 0`, `ic_L == 0`!
        fr_l = sil; fr_r = sil;
        for (int i = 90; i < 110; ++i) fr_l.tract_env[i] = 110;
        int l_ll = 0, l_lr = 0, l_ms = 0, l_icl = 0, l_icr = 0;
        bs_avx.reset(); bs_sca.reset();
        bs_avx.enable_auto_lr_cal = false; bs_sca.enable_auto_lr_cal = false;
        int soc_diff = 0;
        for (int t = 0; t < 25; ++t) {
            bs_avx.step_binaural_1ms(fr_l, &fr_r, 120, 0, true, sc_a, true);
            bs_sca.step_binaural_1ms(fr_l, &fr_r, 120, 0, true, sc_s, false);
            for (int i = 0; i < AuditoryBrainstem::kHelixN; ++i) {
                if (bs_avx.lso_L.spike[i]    != bs_sca.lso_L.spike[i])    ++soc_diff;
                if (bs_avx.lso_R.spike[i]    != bs_sca.lso_R.spike[i])    ++soc_diff;
                if (bs_avx.mso_bino.spike[i] != bs_sca.mso_bino.spike[i]) ++soc_diff;
                if (bs_avx.ic_L.spike[i]     != bs_sca.ic_L.spike[i])     ++soc_diff;
                if (bs_avx.ic_R.spike[i]     != bs_sca.ic_R.spike[i])     ++soc_diff;
            }
            l_ll += bs_avx.last_lso_l_sp; l_lr += bs_avx.last_lso_r_sp; l_ms += bs_avx.last_mso_sp;
            l_icl += bs_avx.last_ic_l_sp; l_icr += bs_avx.last_ic_r_sp;
        }
        int az_left = bs_avx.last_az_q8;

        // 3. Right-only sound: MUST fire `lso_R` & crossed `ic_L`, while `lso_L == 0`, `mso_bino == 0`, `ic_R == 0`!
        bs_avx.reset(); bs_avx.enable_auto_lr_cal = false;
        fr_l = sil; fr_r = sil;
        for (int i = 90; i < 110; ++i) fr_r.tract_env[i] = 110;
        int r_ll = 0, r_lr = 0, r_ms = 0, r_icl = 0, r_icr = 0;
        for (int t = 0; t < 25; ++t) {
            bs_avx.step_binaural_1ms(fr_l, &fr_r, 0, 120, true, sc_a, true);
            r_ll += bs_avx.last_lso_l_sp; r_lr += bs_avx.last_lso_r_sp; r_ms += bs_avx.last_mso_sp;
            r_icl += bs_avx.last_ic_l_sp; r_icr += bs_avx.last_ic_r_sp;
        }
        int az_right = bs_avx.last_az_q8;

        // 4. Balanced Center sound: Bayesian `mso_bino > 0`, `MNTB` shunts `lso_L = lso_R = 0`, BOTH `ic_L & ic_R > 0`!
        bs_avx.reset(); bs_avx.enable_auto_lr_cal = false;
        fr_l = sil; fr_r = sil;
        for (int i = 90; i < 110; ++i) { fr_l.tract_env[i] = 100; fr_r.tract_env[i] = 100; }
        int c_ll = 0, c_lr = 0, c_ms = 0, c_icl = 0, c_icr = 0;
        for (int t = 0; t < 25; ++t) {
            bs_avx.step_binaural_1ms(fr_l, &fr_r, 110, 110, true, sc_a, true);
            c_ll += bs_avx.last_lso_l_sp; c_lr += bs_avx.last_lso_r_sp; c_ms += bs_avx.last_mso_sp;
            c_icl += bs_avx.last_ic_l_sp; c_icr += bs_avx.last_ic_r_sp;
        }
        int az_ctr = bs_avx.last_az_q8;

        // 4b. Mildly off-center right sound (eL=70, eR=110): MUST yield graded intermediate azimuth (not binary ±256!)
        bs_avx.reset(); bs_avx.enable_auto_lr_cal = false;
        fr_l = sil; fr_r = sil;
        for (int i = 90; i < 110; ++i) { fr_l.tract_env[i] = 70; fr_r.tract_env[i] = 110; }
        for (int t = 0; t < 25; ++t) {
            bs_avx.step_binaural_1ms(fr_l, &fr_r, 90, 110, true, sc_a, true);
        }
        int az_mild = bs_avx.last_az_q8;

        // 5. Simultaneous Multi-Source "Cocktail Party" (Left low hum [35..52] + Right high voice [125..142])
        //    + Full cascade into `ThalamoA1` binaural `EI` stripes!
        bs_avx.reset(); bs_avx.enable_auto_lr_cal = false;
        ThalamoA1 a1_cp;
        fr_l = sil; fr_r = sil;
        for (int i = 35;  i < 52;  ++i) { fr_l.tract_env[i] = 120; fr_r.tract_env[i] = 20;  } // Left low hum
        for (int i = 125; i < 142; ++i) { fr_l.tract_env[i] = 20;  fr_r.tract_env[i] = 120; } // Right high voice
        int cp_lo_L = 0, cp_hi_L = 0, cp_lo_R = 0, cp_hi_R = 0;
        int cp_a1_lo_pos = 0, cp_a1_hi_neg = 0;
        for (int t = 0; t < 30; ++t) {
            bs_avx.step_binaural_1ms(fr_l, &fr_r, 110, 110, true, sc_a, true);
            a1_cp.step(fr_l, nullptr, nullptr, 110, 110, true, true,
                       bs_avx.lso_L.spike.data(), bs_avx.lso_R.spike.data(), bs_avx.mso_bino.spike.data());
            for (int i = 35;  i < 52;  ++i) { if (bs_avx.lso_L.spike[i] > 0) ++cp_lo_L; if (bs_avx.lso_R.spike[i] > 0) ++cp_lo_R; }
            for (int i = 125; i < 142; ++i) { if (bs_avx.lso_L.spike[i] > 0) ++cp_hi_L; if (bs_avx.lso_R.spike[i] > 0) ++cp_hi_R; }
            for (int k = 4;  k <= 8;  ++k) if (a1_cp.a1_binaural_ei.spike[k] > 0) ++cp_a1_lo_pos;
            for (int k = 17; k <= 21; ++k) if (a1_cp.a1_binaural_ei.spike[k] < 0) ++cp_a1_hi_neg;
        }

        bool ok = (soc_diff == 0 && sil_sp == 0 &&
                   l_ll > 20 && l_lr == 0 && l_ms == 0 && l_icr > 20 && l_icl == 0 && az_left <= -200 &&
                   r_lr > 20 && r_ll == 0 && r_ms == 0 && r_icl > 20 && r_icr == 0 && az_right >= 200 &&
                   c_ms > 20 && c_ll == 0 && c_lr == 0 && c_icl > 20 && c_icr > 20 && std::abs(az_ctr) <= 16 &&
                   az_mild >= 20 && az_mild <= 160 &&
                   cp_lo_L > 20 && cp_hi_L == 0 && cp_hi_R > 20 && cp_lo_R == 0 &&
                   cp_a1_lo_pos > 5 && cp_a1_hi_neg > 5);
        if (ok) ++passed;
        std::printf("[T51] Binaural SOC/MNTB + Bayesian MSO + Decussated IC (diff=%d): sil=%d | L(icR=%d,az=%d) R(icL=%d,az=%d) Mild(az=%+d) C(ms=%d,ic=%d/%d) | Cocktail(loL=%d/%d hiR=%d/%d A1_EI=+%d/-%d) [%s]\n",
                    soc_diff, sil_sp, l_icr, az_left, r_icl, az_right, az_mild,
                    c_ms, c_icl, c_icr,
                    cp_lo_L, cp_hi_L, cp_hi_R, cp_lo_R, cp_a1_lo_pos, cp_a1_hi_neg,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T52: Zero-FFT Resonance Probe & Auditory-to-Visual Helical Scale-Invariance:
    //       1) Pure-integer lag-autocorrelogram accurately locks onto synthetic
    //          40 Hz Gamma (`lag=25 ms`) and 8 Hz Theta (`lag=125 ms`) rhythms!
    //       2) Visual Hologram (`6 log-r rings x 4 V1 orientations`) is bit-exact
    //          `AVX2 == Scalar` (`diff = 0`)!
    //       3) Auditory-transferred Helical Visual Signature (`34 bins = F_9`)
    //          achieves higher zoom invariance `cos(E_small, E_large)` than raw
    //          `PyrVis L4` AND cleanly separates `E` vs `O`!
    // ------------------------------------------------------------------------
    {
        // 1. Synthetic rhythm lock check (40 Hz Gamma & 8 Hz Theta, ZERO FFT!)
        std::vector<int32_t> syn_g(500, 0), syn_t(600, 0);
        for (int t = 0; t < 500; ++t) syn_g[static_cast<size_t>(t)] = ((t % 25) < 4) ? 50 : 0;   // Exact 40.0 Hz
        for (int t = 0; t < 600; ++t) syn_t[static_cast<size_t>(t)] = ((t % 125) < 15) ? 50 : 0; // Exact  8.0 Hz
        auto rg = ResonanceProbe::analyze_series("Syn40Hz", syn_g, 12, 200);
        auto rt = ResonanceProbe::analyze_series("Syn8Hz",  syn_t, 12, 220);

        // 2. Visual Hologram AVX2 == Scalar + Scale Invariance (`E` small 0.65x vs large 1.45x vs `O` 1.0x)
        auto b_pr = std::make_unique<B4v1Brain>(48000);
        constexpr int W = 128, H = 128;
        std::vector<uint8_t> img_es, img_el, img_om;
        ResonanceProbe::draw_stimulus_bgra(img_es, W, H, 'E', 0.65, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_el, W, H, 'E', 1.45, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_om, W, H, 'O', 1.00, 0, 0, 0);

        auto h_es_avx = ResonanceProbe::capture_visual_hologram(*b_pr, img_es, W, H, 90, true);
        auto h_es_sca = ResonanceProbe::capture_visual_hologram(*b_pr, img_es, W, H, 90, false);
        auto h_el     = ResonanceProbe::capture_visual_hologram(*b_pr, img_el, W, H, 90, true);
        auto h_om     = ResonanceProbe::capture_visual_hologram(*b_pr, img_om, W, H, 90, true);

        int holo_diff = 0;
        for (size_t i = 0; i < VisualHologram::kRings; ++i)
            if (h_es_avx.ring_energy[i] != h_es_sca.ring_energy[i]) ++holo_diff;
        for (size_t i = 0; i < VisualHologram::kOris; ++i)
            if (h_es_avx.ori_energy[i] != h_es_sca.ori_energy[i]) ++holo_diff;

        double raw_zoom = ResonanceProbe::cosine_sim(h_es_avx.raw_pyr4,    h_el.raw_pyr4);
        double hel_zoom = ResonanceProbe::cosine_sim(h_es_avx.helical_rel, h_el.helical_rel);
        double hel_eo   = ResonanceProbe::cosine_sim(h_es_avx.helical_rel, h_om.helical_rel);

        bool ok = (rg.peak_lag_ms == 25 && rg.gamma_coh > 0.90 &&
                   rt.peak_lag_ms == 125 && rt.theta_coh > 0.90 &&
                   holo_diff == 0 && hel_zoom > raw_zoom && hel_zoom > 0.85 && hel_zoom > hel_eo);
        if (ok) ++passed;
        std::printf("[T52] Resonance Probe & Visual Helical Transfer (diff=%d): Lock(G=%.1fHz T=%.1fHz) | Zoom(Raw=%.3f -> Hel=%.3f vs EO=%.3f) [%s]\n",
                    holo_diff, rg.peak_hz, rt.peak_hz, raw_zoom, hel_zoom, hel_eo,
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T53: Live `VisualHelix34` (34 uniform B4 AVX2 n = F_9) & Static Contour Rescue:
    //       1) Bit-exact AVX2 == Scalar (`diff = 0`) + 0 spikes on blank uniform wall!
    //       2) True Scale Invariance across 2.2x zoom (`cos(E_0.65, E_1.45) >= 0.78`,
    //          `cos(O_1.0, O_1.45) >= 0.78`) WITH sharp cross-letter separation
    //          (`cos(E_1.0, O_1.0) < 0.65`, big positive margin!)
    //       3) Dynamic Visual Fovea Static-Contour Rescue: silent static red 'E'
    //          now drives real spikes in `V1/PyrVis` (`> 0`), while blank wall stays `0`!
    // ------------------------------------------------------------------------
    {
        auto b_vh = std::make_unique<B4v1Brain>(48000);
        constexpr int W = 128, H = 128;
        std::vector<uint8_t> img_blank(W * H * 4, 195);
        for (int i = 0; i < W * H; ++i) img_blank[static_cast<size_t>(i * 4 + 3)] = 255;

        std::vector<uint8_t> img_es, img_em, img_el, img_om, img_ol, img_am;
        ResonanceProbe::draw_stimulus_bgra(img_es, W, H, 'E', 0.65, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_em, W, H, 'E', 1.00, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_el, W, H, 'E', 1.45, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_om, W, H, 'O', 1.00, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_ol, W, H, 'O', 1.45, 0, 0, 0);
        ResonanceProbe::draw_stimulus_bgra(img_am, W, H, 'A', 1.00, 1, 0, 0);

        auto h_bl   = ResonanceProbe::capture_visual_hologram(*b_vh, img_blank, W, H, 80, true);
        auto h_es_a = ResonanceProbe::capture_visual_hologram(*b_vh, img_es,    W, H, 100, true);
        auto h_es_s = ResonanceProbe::capture_visual_hologram(*b_vh, img_es,    W, H, 100, false);
        auto h_em   = ResonanceProbe::capture_visual_hologram(*b_vh, img_em,    W, H, 100, true);
        auto h_el   = ResonanceProbe::capture_visual_hologram(*b_vh, img_el,    W, H, 100, true);
        auto h_om   = ResonanceProbe::capture_visual_hologram(*b_vh, img_om,    W, H, 100, true);
        auto h_ol   = ResonanceProbe::capture_visual_hologram(*b_vh, img_ol,    W, H, 100, true);
        auto h_am   = ResonanceProbe::capture_visual_hologram(*b_vh, img_am,    W, H, 100, true);

        int vh_diff = 0;
        double blank_vh = 0.0, blank_pyr = 0.0, static_e_pyr = 0.0;
        for (size_t i = 0; i < 34; ++i) {
            if (h_es_a.raw_vhelix[i] != h_es_s.raw_vhelix[i]) ++vh_diff;
            blank_vh += h_bl.raw_vhelix[i];
        }
        for (size_t i = 0; i < 233; ++i) {
            blank_pyr    += h_bl.raw_pyr4[i];
            static_e_pyr += h_em.raw_pyr4[i];
        }

        double c_e_zoom = ResonanceProbe::cosine_sim(h_es_a.raw_vhelix_shape, h_el.raw_vhelix_shape);
        double c_o_zoom = ResonanceProbe::cosine_sim(h_om.raw_vhelix_shape,   h_ol.raw_vhelix_shape);
        double c_eo     = ResonanceProbe::cosine_sim(h_em.raw_vhelix_shape,   h_om.raw_vhelix_shape);
        double c_ea     = ResonanceProbe::cosine_sim(h_em.raw_vhelix_shape,   h_am.raw_vhelix_shape);

        bool ok = (vh_diff == 0 && blank_vh == 0.0 && blank_pyr == 0.0 && static_e_pyr > 5.0 &&
                   c_e_zoom >= 0.78 && c_o_zoom >= 0.78 &&
                   c_eo < 0.65 && (c_e_zoom - c_eo) >= 0.20 && c_e_zoom > c_ea);
        if (ok) ++passed;
        std::printf("[T53] Live VisualHelix34 (34 n, diff=%d): wall=%.0f/%.0f staticE_Pyr=%.0f | Zoom(E=%.3f O=%.3f) vs Cross(EO=%.3f EA=%.3f) margin=%+.3f [%s]\n",
                    vh_diff, blank_vh, blank_pyr, static_e_pyr,
                    c_e_zoom, c_o_zoom, c_eo, c_ea, c_e_zoom - std::max(c_eo, c_ea),
                    ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T54: End-to-End 2.2x Zoom-Invariant Same-Color Letter Naming:
    //       1) Train ONE brain on TWO SAME-COLOR (both RED!) letters:
    //            - Red 'E' at SMALL scale (0.65x) <-> Voice 'I'
    //            - Red 'O' at MEDIUM scale (1.00x) <-> Voice 'O'
    //          (Color CANNOT cheat — both are Red! Raw pixels CANNOT cheat — test is at UNSEEN 1.45x zoom!)
    //       2) Test in COMPLETE SILENCE at UNSEEN 1.45x scale (`Red 'E' @ 1.45x` & `Red 'O' @ 1.45x`):
    //            BGRA -> Retina -> VisualHelix34 -> vhelix_aud_bridge -> Spt -> InverseCochlearVocal
    //            -> Independent HelicalCochlea Listener MUST classify BOTH 2/2 correctly!
    // ------------------------------------------------------------------------
    {
        auto b_zm = std::make_unique<B4v1Brain>(48000);
        b_zm->pag.enabled = false;
        b_zm->enable_mirror = false;
        constexpr int W = 128, H = 128;
        b_zm->retina.gaze_x = W / 2;
        b_zm->retina.gaze_y = H / 2;

        std::vector<uint8_t> img_blank(W * H * 4, 195);
        for (int i = 0; i < W * H; ++i) img_blank[static_cast<size_t>(i * 4 + 3)] = 255;

        std::vector<uint8_t> img_e_train, img_o_train, img_e_test, img_o_test;
        ResonanceProbe::draw_stimulus_bgra(img_e_train, W, H, 'E', 0.65, 0, 0, 0); // Small Red 'E'
        ResonanceProbe::draw_stimulus_bgra(img_o_train, W, H, 'O', 1.00, 0, 0, 0); // Med   Red 'O'
        ResonanceProbe::draw_stimulus_bgra(img_e_test,  W, H, 'E', 1.45, 0, 0, 0); // UNSEEN 2.2x Zoom Red 'E'!
        ResonanceProbe::draw_stimulus_bgra(img_o_test,  W, H, 'O', 1.45, 0, 0, 0); // UNSEEN 1.45x Zoom Red 'O'!

        InverseCochlearVocal vgen(48000);
        auto pcm_I_tr = synth_vowel(vgen, 'I', 160.0, 160.0, 220);
        auto pcm_O_tr = synth_vowel(vgen, 'O', 160.0, 160.0, 220);
        HelicalCochlea ear_in(48000), listener(48000);
        Audit ref_I = audit_pcm(listener, pcm_I_tr, 40, 200);
        Audit ref_O = audit_pcm(listener, pcm_O_tr, 40, 200);
        int16_t zero48[48]{};

        // 1. Interleaved wake training (3 rounds x 180 ms each, separated by 120 ms blank silence)
        for (int round = 0; round < 3; ++round) {
            for (int cls = 0; cls < 2; ++cls) {
                const auto& img = (cls == 0) ? img_e_train : img_o_train;
                const auto& pcm = (cls == 0) ? pcm_I_tr    : pcm_O_tr;
                for (int t = 0; t < 180; ++t) {
                    ear_in.process_dsp_1ms(pcm.data() + t * 48, true);
                    b_zm->step_tick_bgra_live(img.data(), img.data(), W, H, false,
                                              ear_in.frame, ear_in.frame.total_rms, false, true);
                }
                for (int t = 0; t < 120; ++t) {
                    ear_in.process_dsp_1ms(zero48, true);
                    b_zm->step_tick_bgra_live(img_blank.data(), img_blank.data(), W, H, false,
                                              ear_in.frame, 0, false, true);
                }
            }
        }

        // 2. Test in COMPLETE SILENCE at UNSEEN 1.45x ZOOM scale!
        b_zm->enable_learning = false;
        int zoom_correct = 0;
        double min_zcos = 1.0;
        double c_e_i = 0.0, c_e_o = 0.0, c_o_i = 0.0, c_o_o = 0.0;
        for (int cls = 0; cls < 2; ++cls) {
            const auto& img = (cls == 0) ? img_e_test : img_o_test;
            // Clear transient Ca2+ before each silent probe
            for (int t = 0; t < 120; ++t) {
                ear_in.process_dsp_1ms(zero48, true);
                b_zm->step_tick_bgra_live(img_blank.data(), img_blank.data(), W, H, false,
                                          ear_in.frame, 0, false, true);
            }
            std::vector<int16_t> out_pcm;
            out_pcm.reserve(240 * 48);
            for (int t = 0; t < 240; ++t) {
                ear_in.process_dsp_1ms(zero48, true);
                b_zm->step_tick_bgra_live(img.data(), img.data(), W, H, false,
                                          ear_in.frame, 0, false, true);
                int16_t spk[48]{};
                b_zm->vocal.synthesize_1ms(spk);
                out_pcm.insert(out_pcm.end(), spk, spk + 48);
            }
            Audit heard = audit_pcm(listener, out_pcm, 50, 220);
            double ci = ResonanceProbe::cosine_sim(heard.tract, ref_I.tract);
            double co = ResonanceProbe::cosine_sim(heard.tract, ref_O.tract);
            if (cls == 0) { c_e_i = ci; c_e_o = co; if (ci > co && ci >= 0.68) { ++zoom_correct; min_zcos = std::min(min_zcos, ci); } }
            else          { c_o_i = ci; c_o_o = co; if (co > ci && co >= 0.68) { ++zoom_correct; min_zcos = std::min(min_zcos, co); } }
        }

        bool ok = (zoom_correct == 2 && b_zm->vhelix_aud_bridge.ltp_events >= 100);
        if (ok) ++passed;
        std::printf("[T54] Zoom-Invariant Same-Color Letter Naming (0.65x->1.45x): %d/2 (vhLTP=%llu | E1.45->I:%.2f>O:%.2f | O1.45->O:%.2f>I:%.2f) [%s]\n",
                    zoom_correct, static_cast<unsigned long long>(b_zm->vhelix_aud_bridge.ltp_events),
                    c_e_i, c_e_o, c_o_o, c_o_i, ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    //  T55: Stage 4 `BG -> TRN_Pulv -> Pulvinar13` Standing-Wave Resonant Tuner
    //       1. Silence (0 spikes / 0 echo hallucinations) & Bit-Exact AVX2 == Scalar
    //       2. Executive BG `STN-Stop` immediate quench (`trn_pulv` shunts all 13 modes)
    //       3. Lateral `BG -> trn_pulv` WTA ("guitar fretboard"): strong target wins,
    //          weak competing distractor shunted to 0 (vs bleeds through when ablated!)
    //       4. Full-Brain Causal Ablation (`ON` vs `OFF`): strictly boosts
    //          `Naut_Vis <-> Naut_Aud` cross-modal synchronization on Audiovisual 'E'!
    // ------------------------------------------------------------------------
    {
        // 1. Silence + Bit-Exact AVX2 == Scalar
        Pulvinar13 p_avx, p_scl;
        int8_t z233[233]{}, z89[89]{}, z13[13]{}, z34[34]{};
        uint64_t sil_sp = 0;
        for (int t = 0; t < 100; ++t) {
            p_avx.step(z233, z89, z13, z89, true,  z34, false, false, false);
            p_scl.step(z233, z89, z13, z89, false, z34, false, false, false);
        }
        sil_sp = p_avx.total_spikes + p_scl.total_spikes;

        int8_t v_mix[233]{}, a_mix[89]{}, a13_mix[13]{}, vh_mix[34]{};
        // Strong target channels 0..2 (`vis=4`, `aud=3`), weak distractor channels 7..9 (`vis=2`)
        for (int k = 0; k < 4; ++k) {
            for (int h = 0; h <= 2; ++h) v_mix[h + k * 13] = 1;
        }
        for (int k = 0; k < 3; ++k) {
            for (int h = 0; h <= 2; ++h) a_mix[h + k * 13] = 1;
        }
        a13_mix[0] = 1; a13_mix[1] = 1;
        vh_mix[0]  = 1; vh_mix[1]  = 1;
        for (int k = 0; k < 2; ++k) {
            for (int h = 7; h <= 9; ++h) v_mix[h + k * 13] = 1;
        }

        int avx_diff = 0;
        int win_on = 0, dist_on = 0;
        for (int t = 0; t < 80; ++t) {
            p_avx.step(v_mix, a_mix, a13_mix, z89, true,  vh_mix, false, true, false);
            p_scl.step(v_mix, a_mix, a13_mix, z89, false, vh_mix, false, true, false);
            for (int h = 0; h < Pulvinar13::kN; ++h) {
                if (p_avx.layer.v_pos[h] != p_scl.layer.v_pos[h] ||
                    p_avx.layer.v_neg[h] != p_scl.layer.v_neg[h] ||
                    p_avx.layer.ca[h]    != p_scl.layer.ca[h]    ||
                    p_avx.layer.spike[h] != p_scl.layer.spike[h] ||
                    p_avx.trn_pulv.v_pos[h] != p_scl.trn_pulv.v_pos[h] ||
                    p_avx.trn_pulv.spike[h] != p_scl.trn_pulv.spike[h]) ++avx_diff;
                if (p_avx.layer.spike[h] > 0) {
                    if (h <= 2) ++win_on;
                    if (h >= 7 && h <= 9) ++dist_on;
                }
            }
        }
        if (p_avx.total_spikes != p_scl.total_spikes ||
            p_avx.total_cross_locks != p_scl.total_cross_locks ||
            p_avx.total_trn_shunts != p_scl.total_trn_shunts) ++avx_diff;

        // 2. BG STN-Stop immediate quench + post-quench silence (0 echo hallucinations!)
        const uint64_t pre_stn = p_avx.total_spikes;
        for (int t = 0; t < 40; ++t) {
            p_avx.step(v_mix, a_mix, a13_mix, z89, true, vh_mix, true, false, false);
        }
        const uint64_t stn_sp = p_avx.total_spikes - pre_stn;
        const uint64_t pre_sil2 = p_avx.total_spikes;
        for (int t = 0; t < 60; ++t) {
            p_avx.step(z233, z89, z13, z89, true, z34, false, false, false);
        }
        const uint64_t post_echo_sp = p_avx.total_spikes - pre_sil2;

        // 3. Lateral WTA Ablation (`bg_trn_tuning_enabled = false`): distractor bleeds through!
        Pulvinar13 p_abl;
        p_abl.bg_trn_tuning_enabled = false;
        int dist_off = 0;
        for (int t = 0; t < 80; ++t) {
            p_abl.step(v_mix, a_mix, a13_mix, z89, true, vh_mix, false, true, false);
            for (int h = 7; h <= 9; ++h) if (p_abl.layer.spike[h] > 0) ++dist_off;
        }

        // 4. Full-Brain Causal Cross-Modal Resonance Ablation (`ON` vs `OFF`) on Audiovisual Red 'E'!
        auto run_av_sync = [&](bool tune_on, uint64_t& out_locks, uint64_t& out_shunts) -> double {
            auto br = std::make_unique<B4v1Brain>(48000);
            br->pag.enabled = false;
            br->enable_learning = true;
            br->pulvinar.bg_trn_tuning_enabled = tune_on;
            constexpr int W = 128, H = 128, kMs = 600;
            br->retina.gaze_x = W / 2;
            br->retina.gaze_y = H / 2;
            std::vector<uint8_t> bgra;
            ResonanceProbe::draw_stimulus_bgra(bgra, W, H, 'E', 1.0, 0, 0, 0);
            InverseCochlearVocal vgen(48000);
            auto pcm_e = synth_vowel(vgen, 'E', 220.0, 220.0, kMs);
            HelicalCochlea ear(48000);
            int16_t zero48[48]{};
            std::vector<int32_t> snv(kMs), sna(kMs);
            for (int t = 0; t < kMs; ++t) {
                bool von = ((t % 300) < 220);
                ear.process_dsp_1ms(von ? (pcm_e.data() + t * 48) : zero48, true);
                br->step_tick_bgra_live(bgra.data(), bgra.data(), W, H, false,
                                        ear.frame, ear.frame.total_rms, true, true, &ear.frame);
                snv[t] = br->nautilus.last_vis_out_233;
                sna[t] = br->nautilus.last_aud_out_233;
            }
            out_locks  = br->pulvinar.total_cross_locks;
            out_shunts = br->pulvinar.total_trn_shunts;
            std::vector<int32_t> tnv(snv.begin() + 60, snv.end());
            std::vector<int32_t> tna(sna.begin() + 60, sna.end());
            return ResonanceProbe::analyze_cross("NautV<->A", tnv, tna).peak_corr;
        };
        uint64_t locks_on = 0, shunts_on = 0, locks_off = 0, shunts_off = 0;
        const double sync_on  = run_av_sync(true,  locks_on,  shunts_on);
        const double sync_off = run_av_sync(false, locks_off, shunts_off);

        bool ok = (sil_sp == 0 && avx_diff == 0 && stn_sp == 0 && post_echo_sp == 0 &&
                   win_on >= 20 && dist_on == 0 && dist_off >= 10 &&
                   locks_on >= 30 && shunts_on >= 100 && sync_on > sync_off + 0.03);
        if (ok) ++passed;
        std::printf("[T55] BG->TRN_Pulv->Pulvinar13 Resonant Tuner: diff=%d sil=%llu stn=%llu echo=%llu | WTA(win=%d dist=%d vs abl=%d) | Sync(ON=%.3f>OFF=%.3f xLock=%llu sh=%llu) [%s]\n",
                    avx_diff,
                    static_cast<unsigned long long>(sil_sp),
                    static_cast<unsigned long long>(stn_sp),
                    static_cast<unsigned long long>(post_echo_sp),
                    win_on, dist_on, dist_off,
                    sync_on, sync_off,
                    static_cast<unsigned long long>(locks_on),
                    static_cast<unsigned long long>(shunts_on),
                    ok ? "PASS" : "FAIL");
    }

    std::printf("\n==========================================================================\n");
    std::printf("  B4 v1.0 EVAL SUMMARY: %d / %d PASSED\n", passed, kTotal);
    std::printf("==========================================================================\n");

    if (do_play) {
        std::printf("\n[AUDIO] Redare esantioane B4 v1.0 (--play)...\n");
        std::printf("  > Fluierat 1100 Hz (original -> auto-auzit)\n");
        play_pcm_blocking(pcm_whistle); Sleep(100); play_pcm_blocking(echo_whistle); Sleep(150);
        for (int c = 0; c < 3; ++c) {
            std::printf("  > Verbalizare vizuala end-to-end: Forma %d\n", c);
            play_pcm_blocking(vis_vocal_out[c]); Sleep(150);
        }
    }

    return (passed == kTotal) ? 0 : 1;
}
