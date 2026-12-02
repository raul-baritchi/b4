// ============================================================================
//  B4 v1.0 | Spectral & Holographic Resonance Probe (`b4_v1_probe.cpp`)
//
//  Measures:
//    1. Retinal Spatial-Frequency Hologram (`6 log-r rings x 4 V1 orientations`)
//       + Scale-Invariance Benchmark (`E / O / A` at Small/Med/Large + Square Moire)
//       comparing Raw `PyrVis L4` vs `IT/VWFA` vs `Helical Relative-Interval Transfer (34)`!
//    2. Standing-Wave Base Frequencies (`4..83 Hz`, Theta/Alpha/Beta/Gamma) across
//       `V1/PyrVis`, `A1`, `WHAT`, `Hemi_L`, `Hemi_R`, `Naut_Vis`, `Naut_Aud`, `TRN_Vis`!
//    3. Retinotopic <-> Tonotopic Cross-Modal Phase-Locking & Lag (`V1<->A1`, `Naut_V<->A`)!
// ============================================================================

#include "../core/resonance_probe.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace b4v1;

static std::vector<int16_t> synth_female_vowel(char vowel, int dur_ms) {
    InverseCochlearVocal v(48000);
    double f1 = 530.0, f2 = 1840.0; // Clear female 'E' (220 Hz)
    if (vowel == 'A') { f1 = 820.0; f2 = 1220.0; }
    else if (vowel == 'O') { f1 = 500.0; f2 = 900.0; }
    else if (vowel == 'I') { f1 = 310.0; f2 = 2500.0; }
    int b1 = v.geom.nearest_node(f1);
    int b2 = v.geom.nearest_node(f2);
    int p0 = v.geom.nearest_pitch_node(220.0);
    std::vector<int16_t> pcm;
    pcm.reserve(static_cast<size_t>(dur_ms * 48));
    for (int t = 0; t < dur_ms; ++t) {
        int16_t sd[CochlearHelixGeom::kPitchN]{}, td[CochlearHelixGeom::kN]{};
        sd[p0] = 180;
        for (int d = -2; d <= 2; ++d) {
            if (b1 + d >= 0 && b1 + d < CochlearHelixGeom::kN) td[b1 + d] = 175;
            if (b2 + d >= 0 && b2 + d < CochlearHelixGeom::kN) td[b2 + d] = 170;
        }
        v.step_motor_1ms(sd, td, 0, -1, true);
        int16_t out[48]{};
        v.synthesize_1ms(out);
        pcm.insert(pcm.end(), out, out + 48);
    }
    return pcm;
}

static void print_hologram_row(const char* label, const VisualHologram& h) {
    std::printf("  %-14s | Rings[%4lld %4lld %4lld %4lld %4lld %4lld] | Ori[%4lld %4lld %4lld %4lld] | P=%4lld K=%4lld J=%3lld\n",
                label,
                static_cast<long long>(h.ring_energy[0]), static_cast<long long>(h.ring_energy[1]),
                static_cast<long long>(h.ring_energy[2]), static_cast<long long>(h.ring_energy[3]),
                static_cast<long long>(h.ring_energy[4]), static_cast<long long>(h.ring_energy[5]),
                static_cast<long long>(h.ori_energy[0]),  static_cast<long long>(h.ori_energy[1]),
                static_cast<long long>(h.ori_energy[2]),  static_cast<long long>(h.ori_energy[3]),
                static_cast<long long>(h.parvo_sp), static_cast<long long>(h.konio_sp),
                static_cast<long long>(h.junc_sp));
}

static void run_tuning_condition(const char* title,
                                 char vis_kind,
                                 int color_id,
                                 bool with_voice,
                                 char vowel,
                                 bool micro_saccade = false) {
    auto brain = std::make_unique<B4v1Brain>(48000);
    brain->pag.enabled = false;
    brain->enable_learning = true;
    constexpr int W = 128, H = 128;
    constexpr int kMs = 600;
    brain->retina.gaze_x = W / 2;
    brain->retina.gaze_y = H / 2;

    std::vector<uint8_t> bgra;
    ResonanceProbe::draw_stimulus_bgra(bgra, W, H, vis_kind, 1.0, color_id, 0, 0);
    std::vector<int16_t> pcm;
    if (with_voice) pcm = synth_female_vowel(vowel, kMs);
    HelicalCochlea ear(48000);
    HelicalFrame sil{};

    std::vector<int32_t> s_v1(kMs), s_a1(kMs), s_what(kMs), s_hl(kMs), s_hr(kMs), s_nv(kMs), s_na(kMs), s_trn(kMs), s_pulv(kMs);

    for (int t = 0; t < kMs; ++t) {
        if (micro_saccade && (t % 80) == 0 && t > 0) {
            int dx = ((t / 80) & 1) ? 4 : -4;
            ResonanceProbe::draw_stimulus_bgra(bgra, W, H, vis_kind, 1.0, color_id, dx, 0);
        }
        const HelicalFrame* afr = &sil;
        if (with_voice) {
            // Rhythmic 220 ms syllable bursts separated by 80 ms pauses (realistic speech envelope!)
            bool voice_on = ((t % 300) < 220);
            int16_t zero[48]{};
            ear.process_dsp_1ms(voice_on ? (pcm.data() + t * 48) : zero, true);
            afr = &ear.frame;
        }
        brain->step_tick_bgra_live(bgra.data(), bgra.data(), W, H, false, *afr, afr->total_rms, with_voice, true, with_voice ? afr : nullptr);

        int c_v1 = 0, c_a1 = 0, c_wh = 0, c_hl = 0, c_hr = 0, c_trn = 0;
        for (int i = 0; i < B4v1Brain::kWhatN; ++i) {
            if (brain->pyr_vis.lvl[4].spike[i] != 0) ++c_v1;
            if (brain->thalamo_a1.a1_sustained.spike[i] > 0 || brain->thalamo_a1.a1_burst.spike[i] > 0) ++c_a1;
            if (brain->what_carpet.layer.spike[i] != 0) ++c_wh;
            if (brain->hemi_L.l23.spike[i] > 0) ++c_hl;
            if (brain->hemi_R.l23.spike[i] > 0) ++c_hr;
        }
        for (int i = 0; i < B4v1Brain::kVisN; ++i) {
            if (brain->trn_vis.trn.spike[i] > 0) ++c_trn;
        }
        s_v1[t]   = c_v1;
        s_a1[t]   = c_a1;
        s_what[t] = c_wh;
        s_hl[t]   = c_hl;
        s_hr[t]   = c_hr;
        s_nv[t]   = brain->nautilus.last_vis_out_233;
        s_na[t]   = brain->nautilus.last_aud_out_233;
        s_trn[t]  = c_trn;
        s_pulv[t] = brain->pulvinar.active_modes;
    }

    auto trim = [](const std::vector<int32_t>& v) {
        return std::vector<int32_t>(v.begin() + 60, v.end());
    };
    auto tv1 = trim(s_v1), ta1 = trim(s_a1), twh = trim(s_what), thl = trim(s_hl),
         thr = trim(s_hr), tnv = trim(s_nv), tna = trim(s_na), ttr = trim(s_trn), tpu = trim(s_pulv);

    std::printf("\n--- %s (%d ms steady-state | Pulvinar xLocks=%llu TRN_Shunts=%llu) ---\n",
                title, static_cast<int>(tv1.size()),
                static_cast<unsigned long long>(brain->pulvinar.total_cross_locks),
                static_cast<unsigned long long>(brain->pulvinar.total_trn_shunts));
    std::printf("  %-12s %8s %7s %8s %7s | %6s %6s %6s %6s\n",
                "HUB", "SPIKES", "LAG_ms", "PEAK_Hz", "COH", "THETA", "ALPHA", "BETA", "GAMMA");
    std::printf("  ----------------------------------------------------------------------------\n");
    auto show_hub = [](const char* nm, const std::vector<int32_t>& s) {
        auto r = ResonanceProbe::analyze_series(nm, s, 12, 220);
        std::printf("  %-12s %8lld %7d %8.1f %7.3f | %6.3f %6.3f %6.3f %6.3f\n",
                    nm, static_cast<long long>(r.total_spikes), r.peak_lag_ms, r.peak_hz, r.peak_coh,
                    r.theta_coh, r.alpha_coh, r.beta_coh, r.gamma_coh);
    };
    show_hub("V1/PyrVis",  tv1);
    show_hub("A1_STRF",    ta1);
    show_hub("WHAT_233",   twh);
    show_hub("Hemi_L",     thl);
    show_hub("Hemi_R",     thr);
    show_hub("Naut_Vis",   tnv);
    show_hub("Naut_Aud",   tna);
    show_hub("TRN_Vis",    ttr);
    show_hub("Pulvinar13", tpu);

    if (with_voice) {
        auto c_va  = ResonanceProbe::analyze_cross("V1 <-> A1",     tv1, ta1);
        auto c_vw  = ResonanceProbe::analyze_cross("V1 <-> WHAT",   tv1, twh);
        auto c_aw  = ResonanceProbe::analyze_cross("A1 <-> WHAT",   ta1, twh);
        auto c_nva = ResonanceProbe::analyze_cross("NautV <-> A",   tnv, tna);
        std::printf("  Cross-Modal Sync:\n");
        auto show_c = [](const CrossSyncResult& c) {
            std::printf("    %-14s : peak_corr=%+.3f @ lag=%+3d ms (zero_lag=%+.3f)\n",
                        c.pair_name.c_str(), c.peak_corr, c.best_lag_ms, c.zero_corr);
        };
        show_c(c_va); show_c(c_vw); show_c(c_aw); show_c(c_nva);
    }
}

int main() {
    std::printf("=========================================================================================\n");
    std::printf("  B4 v1.0 | RETINAL HOLOGRAM & STANDING-WAVE RESONANCE PROBE (Zero-FFT Pure Integer)\n");
    std::printf("=========================================================================================\n\n");

    auto brain = std::make_unique<B4v1Brain>(48000);
    constexpr int W = 128, H = 128;

    auto cap = [&](char kind, double sc, int col) {
        std::vector<uint8_t> img;
        ResonanceProbe::draw_stimulus_bgra(img, W, H, kind, sc, col, 0, 0);
        return ResonanceProbe::capture_visual_hologram(*brain, img, W, H, 110, true);
    };

    std::printf("[PART 1] RETINAL SPATIAL-FREQUENCY HOLOGRAM (6 log-r Rings x 4 V1 Orientations)\n");
    auto hE_s = cap('E', 0.65, 0);
    auto hE_m = cap('E', 1.00, 0);
    auto hE_l = cap('E', 1.45, 0);
    auto hO_m = cap('O', 1.00, 0);
    auto hO_l = cap('O', 1.45, 0);
    auto hA_m = cap('A', 1.00, 1);
    auto hM_m = cap('M', 1.00, 0);

    print_hologram_row("E_red (0.65x)", hE_s);
    print_hologram_row("E_red (1.00x)", hE_m);
    print_hologram_row("E_red (1.45x)", hE_l);
    print_hologram_row("O_red (1.00x)", hO_m);
    print_hologram_row("O_red (1.45x)", hO_l);
    print_hologram_row("A_blu (1.00x)", hA_m);
    print_hologram_row("Moire (1.00x)", hM_m);

    std::printf("\n  Scale-Invariance Comparison (Same-Letter Zoom vs Cross-Letter Separation):\n");
    std::printf("    %-28s | cos(E_0.65, E_1.45) | cos(E_1.0, O_1.0) | cos(E_1.0, A_1.0) | Margin(Zoom - Cross)\n", "REPRESENTATION");
    std::printf("    --------------------------------------------------------------------------------------------------\n");
    auto show_inv = [&](const char* nm, double c_zoom, double c_eo, double c_ea) {
        double cross_max = std::max(c_eo, c_ea);
        std::printf("    %-28s |       %6.3f        |       %6.3f      |       %6.3f      |       %+6.3f\n",
                    nm, c_zoom, c_eo, c_ea, c_zoom - cross_max);
    };
    show_inv("Raw PyrVis L4 (233)",
             ResonanceProbe::cosine_sim(hE_s.raw_pyr4, hE_l.raw_pyr4),
             ResonanceProbe::cosine_sim(hE_m.raw_pyr4, hO_m.raw_pyr4),
             ResonanceProbe::cosine_sim(hE_m.raw_pyr4, hA_m.raw_pyr4));
    show_inv("Current IT/VWFA (233)",
             ResonanceProbe::cosine_sim(hE_s.raw_it, hE_l.raw_it),
             ResonanceProbe::cosine_sim(hE_m.raw_it, hO_m.raw_it),
             ResonanceProbe::cosine_sim(hE_m.raw_it, hA_m.raw_it));
    show_inv("Live VisualHelix34 (all 34)",
             ResonanceProbe::cosine_sim(hE_s.raw_vhelix, hE_l.raw_vhelix),
             ResonanceProbe::cosine_sim(hE_m.raw_vhelix, hO_m.raw_vhelix),
             ResonanceProbe::cosine_sim(hE_m.raw_vhelix, hA_m.raw_vhelix));
    show_inv("Live VisualHelix34 (shape26)",
             ResonanceProbe::cosine_sim(hE_s.raw_vhelix_shape, hE_l.raw_vhelix_shape),
             ResonanceProbe::cosine_sim(hE_m.raw_vhelix_shape, hO_m.raw_vhelix_shape),
             ResonanceProbe::cosine_sim(hE_m.raw_vhelix_shape, hA_m.raw_vhelix_shape));
    show_inv("Helical Transfer (34 = F_9)",
             ResonanceProbe::cosine_sim(hE_s.helical_rel, hE_l.helical_rel),
             ResonanceProbe::cosine_sim(hE_m.helical_rel, hO_m.helical_rel),
             ResonanceProbe::cosine_sim(hE_m.helical_rel, hA_m.helical_rel));

    std::printf("\n[PART 2 & 3] STANDING-WAVE BASE FREQUENCIES & CROSS-MODAL TUNING\n");
    run_tuning_condition("1. Static Red Letter 'E'",                   'E', 0, false, 'E', false);
    run_tuning_condition("2. Square Moire Pattern (w/ micro-saccades)", 'M', 0, false, 'E', true);
    run_tuning_condition("3. Audiovisual Red 'E' + 220Hz Female 'E'", 'E', 0, true,  'E', false);

    std::printf("\n=========================================================================================\n");
    return 0;
}
