#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"
#include "topo_atlas.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  BasalGangliaV1 (`F_11 = 89` uniform B4 AVX2 neurons!):
//    Complete Mammalian Direct / Indirect / Hyperdirect Executive Circuit:
//      - `d1_go`    (21 n, F_8): Direct pathway -> opens plasticity & action GO
//      - `d2_nogo`  (21 n, F_8): Indirect pathway -> suppresses plasticity on saccade/echo/familiarity
//      - `motor_d1` (21 n, F_8): Striatal Vocal Motor-D1 -> disinhibits GPi/SNr for clean syllables
//                                using native distal Ca2+ mixer adaptation (prevents pumping!)
//      - `gpi_snr`  (13 n, F_7): Tonic Globus Pallidus Internus / SNr vocal brake pacemaker
//      - `stn`      (13 n, F_7): Subthalamic Nucleus Hyperdirect Stop (external speech / crash / conflict!)
// ============================================================================
class BasalGangliaV1 {
public:
    static constexpr int kStrN   = 21; // F_8
    static constexpr int kOutN   = 13; // F_7 PRIME

    NeuronParams p_d1;
    NeuronParams p_d2;
    NeuronParams p_md1;
    NeuronParams p_gpi;
    NeuronParams p_stn;

    RetinotopicLayer d1_go;     // 21 n: Direct Plasticity GO
    RetinotopicLayer d2_nogo;   // 21 n: Indirect Plasticity NoGo
    RetinotopicLayer motor_d1;  // 21 n: Vocal Motor-D1 disinhibitor
    RetinotopicLayer gpi_snr;   // 13 n: Tonic GPi/SNr vocal brake
    RetinotopicLayer stn;       // 13 n: Hyperdirect STN emergency stop

    bool     plasticity_gate   = false;
    bool     gpi_locked        = true;
    bool     stn_stop_active   = false;
    int32_t  d1_gaba_q8        = 0;
    int32_t  tonic_brake_q8    = 220;

    uint64_t total_go_ticks    = 0;
    uint64_t total_nogo_blocks = 0;
    uint64_t total_gpi_locked  = 0;
    uint64_t total_stn_stops   = 0;

    BasalGangliaV1()
        : d1_go(kStrN, 1, 80),
          d2_nogo(kStrN, 1, 80),
          motor_d1(kStrN, 1, 85),
          gpi_snr(kOutN, 1, 70),
          stn(kOutN, 1, 80) {
        p_d1.base_theta     = 80;
        p_d1.w_prox         = 0;
        p_d1.w_dist         = 0;
        p_d1.delta_ca       = 28;
        p_d1.leak_v_shift   = 3;
        p_d1.leak_ca_shift  = 6;
        p_d1.weber_shift    = 5;
        p_d1.ca_theta_shift = 4;

        p_d2 = p_d1;

        // Striatal Motor-D1: gentle Ca2+ adaptation keeps multi-hundred-ms phrases smooth & stops runaway pumping
        p_md1.base_theta     = 85;
        p_md1.w_prox         = 0;
        p_md1.w_dist         = 24;
        p_md1.delta_ca       = 14;
        p_md1.leak_v_shift   = 3;
        p_md1.leak_ca_shift  = 7;
        p_md1.weber_shift    = 5;
        p_md1.ca_theta_shift = 3;

        // GPi/SNr Tonic Pacemaker: fast, non-fatiguing tonic inhibition onto vocal premotor/Spt
        p_gpi.base_theta     = 70;
        p_gpi.w_prox         = 0;
        p_gpi.w_dist         = 0;
        p_gpi.delta_ca       = 6;
        p_gpi.leak_v_shift   = 2;
        p_gpi.leak_ca_shift  = 6;
        p_gpi.weber_shift    = 5;
        p_gpi.ca_theta_shift = 4;

        // STN Hyperdirect Stop: fast, sharp response to external human speech, acoustic crashes, or ACC conflict
        p_stn.base_theta     = 80;
        p_stn.w_prox         = 0;
        p_stn.w_dist         = 0;
        p_stn.delta_ca       = 48;
        p_stn.leak_v_shift   = 3;
        p_stn.leak_ca_shift  = 6; // ~64-90 ms turn-taking pause tail after external speech stops!
        p_stn.weber_shift    = 4;
        p_stn.ca_theta_shift = 4;

        md1_dist_.resize(kStrN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return d1_go.count + d2_nogo.count + motor_d1.count + gpi_snr.count + stn.count;
    }

    void reset() noexcept {
        d1_go.reset(p_d1.base_theta);
        d2_nogo.reset(p_d2.base_theta);
        motor_d1.reset(p_md1.base_theta);
        gpi_snr.reset(p_gpi.base_theta);
        stn.reset(p_stn.base_theta);
        plasticity_gate   = false;
        gpi_locked        = true;
        stn_stop_active   = false;
        d1_gaba_q8        = 0;
        tonic_brake_q8    = 220;
        total_go_ticks    = 0;
        total_nogo_blocks = 0;
        total_gpi_locked  = 0;
        total_stn_stops   = 0;
    }

    // Step 1 ms of the complete Basal Ganglia (Direct D1, Indirect D2, Hyperdirect STN, Tonic GPi/SNr):
    //   - `av_coincidence` : Superior Colliculus A/V binding active
    //   - `lc_arousal_q8`  : Locus Coeruleus noradrenergic novelty [0..255]
    //   - `acc_conflict`   : Anterior Cingulate Cortex conflict spikes count
    //   - `in_saccade`     : Retina saccade jump in progress
    //   - `in_self_echo`   : Speaking or acoustic self-echo window
    //   - `ext_speaking`   : External speaker active right now
    //   - `vocal_intent`   : Coherent recall or working-memory mirror intent wants to speak
    void step(bool    av_coincidence,
              int32_t lc_arousal_q8,
              int     acc_conflict,
              bool    in_saccade,
              bool    in_self_echo,
              bool    ext_speaking,
              bool    vocal_intent,
              bool    use_avx2 = true,
              bool    mt_motion_surge = false,
              bool    sleep_atonia = false) noexcept {
        // 1. STN Hyperdirect Stop (13 n): external speech, wide-field Dorsal MT motion surge (standing up!),
        //    or strong ACC inter-hemispheric conflict! Prevents visual-to-vocal synesthetic noise!
        int16_t stn_drv = 0;
        if (ext_speaking)            stn_drv = 95;
        else if (mt_motion_surge)    stn_drv = 90;
        else if (acc_conflict >= 12) stn_drv = 55;
        if (stn_drv > 0) {
            int16_t* svp = stn.v_pos.data();
            for (int i = 0; i < kOutN; ++i) svp[i] = RetinotopicLayer::sat_add_i16(svp[i], stn_drv);
        }
        if (use_avx2) stn.step_avx2(p_stn, nullptr, nullptr, nullptr);
        else          stn.step_scalar(p_stn, nullptr, nullptr, nullptr);

        int stn_act = 0;
        for (int i = 0; i < kOutN; ++i) {
            if (stn.spike[i] > 0 || stn.ca[i] >= 28) ++stn_act;
        }
        stn_stop_active = (stn_act >= 4);
        if (stn_stop_active) ++total_stn_stops;

        // 2. Direct D1-Go (21 n) vs Indirect D2-NoGo (21 n) Plasticity Gate!
        const bool hard_block = in_saccade || in_self_echo || mt_motion_surge || sleep_atonia;
        int16_t go_drv   = (!hard_block && av_coincidence)
                               ? static_cast<int16_t>(std::min<int32_t>(110, 58 + (lc_arousal_q8 >> 2)))
                               : int16_t(0);
        int16_t nogo_drv = hard_block
                               ? int16_t(105)
                               : ((!av_coincidence) ? int16_t(52) : int16_t(0));
        int16_t* vp1 = d1_go.v_pos.data();
        int16_t* vp2 = d2_nogo.v_pos.data();
        for (int i = 0; i < kStrN; ++i) {
            if (go_drv > 0)   vp1[i] = RetinotopicLayer::sat_add_i16(vp1[i], go_drv);
            if (nogo_drv > 0) vp2[i] = RetinotopicLayer::sat_add_i16(vp2[i], nogo_drv);
        }
        if (use_avx2) {
            d1_go.step_avx2(p_d1, nullptr, nullptr, nullptr);
            d2_nogo.step_avx2(p_d2, nullptr, nullptr, nullptr);
        } else {
            d1_go.step_scalar(p_d1, nullptr, nullptr, nullptr);
            d2_nogo.step_scalar(p_d2, nullptr, nullptr, nullptr);
        }

        int d1_sp = 0, d2_sp = 0;
        for (int i = 0; i < kStrN; ++i) {
            if (d1_go.spike[i] > 0)   ++d1_sp;
            if (d2_nogo.spike[i] > 0) ++d2_sp;
        }
        if (hard_block) {
            plasticity_gate = false;
            ++total_nogo_blocks;
        } else if (d1_sp >= 4 && d2_sp == 0) {
            plasticity_gate = true;
        } else if (d2_sp >= 4 || !av_coincidence) {
            plasticity_gate = false;
        }
        if (plasticity_gate) ++total_go_ticks;

        // 3. Striatal Motor-D1 (21 n): disinhibits GPi/SNr when coherent vocal intent arrives & STN/sleep are clear!
        const bool motor_blocked = stn_stop_active || sleep_atonia;
        int16_t* mvp = motor_d1.v_pos.data();
        int16_t* mvn = motor_d1.v_neg.data();
        const int16_t md1_exc = (vocal_intent && !motor_blocked) ? int16_t(56) : int16_t(0);
        const int8_t  md1_d   = (vocal_intent && !motor_blocked) ? int8_t(1) : int8_t(0);
        for (int i = 0; i < kStrN; ++i) {
            md1_dist_[i] = md1_d;
            if (md1_exc > 0) mvp[i] = RetinotopicLayer::sat_add_i16(mvp[i], md1_exc);
            if (motor_blocked) mvn[i] = mvp[i]; // Hyperdirect STN or VLPO sleep atonia immediately clamps Motor-D1!
        }
        if (use_avx2) motor_d1.step_avx2(p_md1, nullptr, nullptr, md1_dist_.data());
        else          motor_d1.step_scalar(p_md1, nullptr, nullptr, md1_dist_.data());

        int md1_sp = 0;
        for (int i = 0; i < kStrN; ++i) if (motor_d1.spike[i] > 0) ++md1_sp;

        d1_gaba_q8 -= (d1_gaba_q8 + 15) >> 4; // ~16 ms striato-pallidal GABA_A window
        if (md1_sp >= 4 && !motor_blocked) d1_gaba_q8 = 235;
        if (motor_blocked)                 d1_gaba_q8 = 0;

        // 4. Tonic GPi/SNr Vocal Brake (13 n): tonically active at rest & during sleep atonia, silenced by Motor-D1 GABA!
        int16_t* gvp = gpi_snr.v_pos.data();
        int16_t* gvn = gpi_snr.v_neg.data();
        const int16_t gpi_drive = motor_blocked ? int16_t(96) : int16_t(42);
        const bool disinhibited = (d1_gaba_q8 >= 48 && !motor_blocked);
        for (int i = 0; i < kOutN; ++i) {
            gvp[i] = RetinotopicLayer::sat_add_i16(gvp[i], gpi_drive);
            if (disinhibited) gvn[i] = gvp[i]; // Striatal Motor-D1 disinhibits GPi/SNr!
        }
        if (use_avx2) gpi_snr.step_avx2(p_gpi, nullptr, nullptr, nullptr);
        else          gpi_snr.step_scalar(p_gpi, nullptr, nullptr, nullptr);

        int gpi_sp = 0;
        for (int i = 0; i < kOutN; ++i) if (gpi_snr.spike[i] > 0) ++gpi_sp;

        tonic_brake_q8 -= (tonic_brake_q8 + 7) >> 3;
        if (gpi_sp >= 4 || motor_blocked) {
            tonic_brake_q8 = std::min<int32_t>(255, tonic_brake_q8 + 110);
        }
        gpi_locked = (tonic_brake_q8 >= 96) || motor_blocked;
        if (gpi_locked) ++total_gpi_locked;
    }

private:
    AlignedBuffer<int8_t> md1_dist_;
};

// ============================================================================
//  System2EpistemicV1 (`2,322` uniform B4 AVX2 neurons + `15,844` plastic Cassini synapses!):
//    Fibonacci-Prime System II Executive Cortex & Neural Epistemic Curiosity:
//      1. Larkum BAC Pyramidal Columns (`233` columns × 7 compartments = `1,631 n`):
//           - `pyr_basal`  (233 × 4 = 932 n): Bottom-up sensory/hemispheric + learned familiarity
//           - `pyr_apical` (233 × 2 = 466 n): Top-down L6_WM + MD Thalamus context
//           - `pyr_soma`   (233 n)          : BAC Coincidence Soma (basal + apical -> confirmed belief!)
//      2. `l6_wm`         (233 n, F_13): Slow ~128 ms Ca2+ Working-Memory wave
//      3. `md_thalamus`   (34 n,  F_9 ): Mediodorsal Matrix Thalamus ("System II Konio" attention hub!)
//      4. `trn_pfc`       (34 n,  F_9 ): Prefrontal TRN shunting inactive/conflicting MD sectors
//      5. `acc_conflict`  (34 n,  F_9 ): Anterior Cingulate Hyperdirect Conflict Detector (`v_neg <= v_pos`)
//      6. `epistemic_fef` (233 n, F_13): FEF/LIP Spatial Epistemic Uncertainty Map (unfamiliar objects pop out!)
//      7. `lc_ne`         (34 n,  F_9 ): Locus Coeruleus Noradrenergic Arousal (100% neuronal `lc_ne_q8`!)
//      8. `fam_bridge`    (`CassiniBridge<233, 233>`, `15,844` plastic synapses): learns visual familiarity!
// ============================================================================
class System2EpistemicV1 {
public:
    static constexpr int kN      = 233; // F_13 PRIME
    static constexpr int kHubN   = 34;  // F_9
    static constexpr int kBasalN = kN * 4; // 932
    static constexpr int kApicN  = kN * 2; // 466

    NeuronParams p_basal;
    NeuronParams p_apical;
    NeuronParams p_soma;
    NeuronParams p_wm;
    NeuronParams p_md;
    NeuronParams p_trn;
    NeuronParams p_acc;
    NeuronParams p_epist;
    NeuronParams p_lc;

    RetinotopicLayer        pyr_basal;     // 932 n (4 basal branches per column)
    RetinotopicLayer        pyr_apical;    // 466 n (2 apical branches per column)
    RetinotopicLayer        pyr_soma;      // 233 n (Larkum BAC coincidence soma)
    RetinotopicLayer        l6_wm;         // 233 n (slow Ca2+ Working-Memory wave)
    RetinotopicLayer        md_thalamus;   //  34 n (Mediodorsal Matrix Thalamus)
    RetinotopicLayer        trn_pfc;       //  34 n (Prefrontal TRN)
    RetinotopicLayer        acc_conflict;  //  34 n (ACC Conflict Detector)
    RetinotopicLayer        epistemic_fef; // 233 n (FEF/LIP Epistemic Uncertainty Map)
    RetinotopicLayer        lc_ne;         //  34 n (Locus Coeruleus Noradrenergic Arousal)
    CassiniBridge<kN, kN>   fam_bridge;    // 15,844 plastic synapses: Visual Apex <-> Familiarity

    // Live outputs
    uint8_t  md_sector_spot[kHubN]{}; // Top-down endogenous attention spotlight across 34 sectors
    bool     md_attn_active     = false;
    bool     fef_sacc_active    = false;
    int      fef_target_idx     = -1; // Peak uncertainty node on 233-disk -> curiosity saccade target!
    int32_t  lc_arousal_q8      = 0;  // 100% neuronal LC-NE readout [0..255]
    int      last_bac_spikes    = 0;
    int      last_acc_spikes    = 0;
    int      last_epist_spikes  = 0;
    int      last_lc_spikes     = 0;
    int      last_md_spikes     = 0;

    uint64_t total_bac_spikes   = 0;
    uint64_t total_acc_spikes   = 0;
    uint64_t total_epist_spikes = 0;
    uint64_t total_lc_spikes    = 0;
    uint64_t total_md_spikes    = 0;

    System2EpistemicV1()
        : pyr_basal(kBasalN, 1, 95),
          pyr_apical(kApicN, 1, 95),
          pyr_soma(kN, 1, 130),
          l6_wm(kN, 1, 95),
          md_thalamus(kHubN, 1, 90),
          trn_pfc(kHubN, 1, 95),
          acc_conflict(kHubN, 1, 78),
          epistemic_fef(kN, 1, 88),
          lc_ne(kHubN, 1, 82) {
        auto set_p = [](NeuronParams& p, int16_t th, int16_t wp, int16_t wd, uint8_t dca, uint8_t lv, uint8_t lca, uint8_t ct) {
            p.base_theta     = th;
            p.w_prox         = wp;
            p.w_dist         = wd;
            p.delta_ca       = dca;
            p.leak_v_shift   = lv;
            p.leak_ca_shift  = lca;
            p.weber_shift    = 4;
            p.ca_theta_shift = ct;
        };
        set_p(p_basal,  95,  75, 0,  36, 3, 5, 3);
        set_p(p_apical, 95,  75, 0,  36, 3, 5, 3);
        // Larkum BAC Soma: single basal (65) or single apical (65) subthreshold; BOTH coinciding -> BAC burst!
        set_p(p_soma,  130,  65, 65, 48, 2, 5, 3);
        set_p(p_wm,     95,  80, 0,  52, 4, 7, 3); // ~128 ms slow Working-Memory Ca2+ wave!
        set_p(p_md,     90,  80, 0,  40, 3, 6, 3);
        set_p(p_trn,    95,  80, 0,  32, 2, 5, 4);
        set_p(p_acc,    78,  80, 0,  40, 2, 5, 3);
        set_p(p_epist,  88,  80, 0,  38, 3, 6, 2); // Strong local habituation -> familiar items fade out!
        set_p(p_lc,     82,  80, 0,  44, 3, 6, 3);

        soma_pa_.resize(kN, 0);
        soma_pd_.resize(kN, 0);
        md_pb_.resize(kHubN, 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return pyr_basal.count + pyr_apical.count + pyr_soma.count +
               l6_wm.count + md_thalamus.count + trn_pfc.count +
               acc_conflict.count + epistemic_fef.count + lc_ne.count;
    }

    size_t total_synapses() const noexcept {
        return fam_bridge.total_synapses();
    }

    void reset() noexcept {
        pyr_basal.reset(p_basal.base_theta);
        pyr_apical.reset(p_apical.base_theta);
        pyr_soma.reset(p_soma.base_theta);
        l6_wm.reset(p_wm.base_theta);
        md_thalamus.reset(p_md.base_theta);
        trn_pfc.reset(p_trn.base_theta);
        acc_conflict.reset(p_acc.base_theta);
        epistemic_fef.reset(p_epist.base_theta);
        lc_ne.reset(p_lc.base_theta);
        std::memset(md_sector_spot, 0, sizeof(md_sector_spot));
        md_attn_active     = false;
        fef_sacc_active    = false;
        fef_target_idx     = -1;
        lc_arousal_q8      = 0;
        last_bac_spikes    = 0;
        last_acc_spikes    = 0;
        last_epist_spikes  = 0;
        last_lc_spikes     = 0;
        last_md_spikes     = 0;
        total_bac_spikes   = 0;
        total_acc_spikes   = 0;
        total_epist_spikes = 0;
        total_lc_spikes    = 0;
        total_md_spikes    = 0;
    }

    void step(const int8_t*   vis_apex_sp,
              const uint16_t* vis_apex_ca,
              const int8_t*   hemi_l_l23_sp,
              const int8_t*   hemi_r_l23_sp,
              const int8_t*   what_sp,
              const uint16_t* what_ca,
              int32_t         loom_q8,
              bool            ext_hearing_now,
              bool            learn_fam_gate,
              bool            use_avx2 = true,
              int32_t         scn_wake_boost = 0,
              bool            is_sleeping = false) noexcept {
        // 1. Familiarity prediction via plastic Cassini bridge (`vis_apex -> familiarity[233]`)
        int16_t fam_pred[kN]{};
        if (vis_apex_sp) {
            fam_bridge.project_a_to_b(vis_apex_sp, fam_pred, false, true);
        }

        // 2. Larkum Pyramidal Basal (932 n) & Apical (466 n) Dendritic Branches!
        int16_t* bvp = pyr_basal.v_pos.data();
        int16_t* avp = pyr_apical.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            const int b0 = i * 4;
            const int a0 = i * 2;
            if (vis_apex_sp && vis_apex_sp[i] != 0)     bvp[b0 + 0] = RetinotopicLayer::sat_add_i16(bvp[b0 + 0], 110);
            if (hemi_l_l23_sp && hemi_l_l23_sp[i] > 0)  bvp[b0 + 1] = RetinotopicLayer::sat_add_i16(bvp[b0 + 1], 110);
            if (hemi_r_l23_sp && hemi_r_l23_sp[i] > 0)  bvp[b0 + 2] = RetinotopicLayer::sat_add_i16(bvp[b0 + 2], 110);
            if (fam_pred[i] >= 35)                      bvp[b0 + 3] = RetinotopicLayer::sat_add_i16(bvp[b0 + 3], 105);

            // Apical branches receive top-down Working Memory (`l6_wm`) + exact spatial MD Thalamus + WHAT!
            if (l6_wm.spike[i] > 0 || l6_wm.ca[i] >= 32) avp[a0 + 0] = RetinotopicLayer::sat_add_i16(avp[a0 + 0], 105);
            const int sec = FibTopoAtlas::instance().v2_to_md[i];
            if (md_thalamus.spike[sec] > 0 || (what_sp && what_sp[i] > 0)) {
                avp[a0 + 1] = RetinotopicLayer::sat_add_i16(avp[a0 + 1], 105);
            }
        }
        if (use_avx2) {
            pyr_basal.step_avx2(p_basal, nullptr, nullptr, nullptr);
            pyr_apical.step_avx2(p_apical, nullptr, nullptr, nullptr);
        } else {
            pyr_basal.step_scalar(p_basal, nullptr, nullptr, nullptr);
            pyr_apical.step_scalar(p_apical, nullptr, nullptr, nullptr);
        }

        // 3. Larkum BAC Soma (233 n): fires on Basal + Apical coincidence!
        int8_t* spa = soma_pa_.data();
        int8_t* spd = soma_pd_.data();
        int16_t* svp = pyr_soma.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            const int b0 = i * 4;
            const int a0 = i * 2;
            const bool b_hit = (pyr_basal.spike[b0] > 0 || pyr_basal.spike[b0 + 1] > 0 ||
                                pyr_basal.spike[b0 + 2] > 0 || pyr_basal.spike[b0 + 3] > 0);
            const bool a_hit = (pyr_apical.spike[a0] > 0 || pyr_apical.spike[a0 + 1] > 0);
            spa[i] = b_hit ? int8_t(1) : int8_t(0);
            spd[i] = a_hit ? int8_t(1) : int8_t(0);
            if (b_hit && a_hit) svp[i] = RetinotopicLayer::sat_add_i16(svp[i], 35);
        }
        if (use_avx2) pyr_soma.step_avx2(p_soma, spa, nullptr, spd);
        else          pyr_soma.step_scalar(p_soma, spa, nullptr, spd);

        int bac_cnt = 0;
        int16_t* wmvp = l6_wm.v_pos.data();
        for (int i = 0; i < kN; ++i) {
            if (pyr_soma.spike[i] > 0) {
                ++bac_cnt;
                wmvp[i] = RetinotopicLayer::sat_add_i16(wmvp[i], 115);
            } else if (what_sp && what_sp[i] > 0) {
                wmvp[i] = RetinotopicLayer::sat_add_i16(wmvp[i], 65);
            }
        }
        last_bac_spikes = bac_cnt;
        total_bac_spikes += static_cast<uint64_t>(bac_cnt);

        // 4. Slow Working-Memory Wave `l6_wm` (233 n)
        if (use_avx2) l6_wm.step_avx2(p_wm, nullptr, nullptr, nullptr);
        else          l6_wm.step_scalar(p_wm, nullptr, nullptr, nullptr);

        // 5. Mediodorsal Matrix Thalamus (`md_thalamus 34 n`) + Prefrontal TRN (`trn_pfc 34 n`)!
        //    Exact Fibonacci topographic pooling (`atlas.v2_to_md[i]`), ZERO arbitrary `i % 34`!
        const auto& atlas = FibTopoAtlas::instance();
        int32_t sec_drv[kHubN]{};
        int32_t sec_max = 0;
        for (int i = 0; i < kN; ++i) {
            int s = atlas.v2_to_md[i];
            if (pyr_soma.spike[i] > 0) sec_drv[s] += 48;
            if (l6_wm.spike[i] > 0)    sec_drv[s] += 36;
            if (sec_drv[s] > sec_max)  sec_max = sec_drv[s];
        }
        int16_t* trn_vp = trn_pfc.v_pos.data();
        for (int s = 0; s < kHubN; ++s) {
            if (sec_max >= 48 && sec_drv[s] * 2 < sec_max) {
                trn_vp[s] = RetinotopicLayer::sat_add_i16(trn_vp[s], 110); // Shunt weak/competing sectors!
            }
        }
        if (use_avx2) trn_pfc.step_avx2(p_trn, nullptr, nullptr, nullptr);
        else          trn_pfc.step_scalar(p_trn, nullptr, nullptr, nullptr);

        int16_t* md_vp = md_thalamus.v_pos.data();
        int8_t*  md_pb = md_pb_.data();
        for (int s = 0; s < kHubN; ++s) {
            if (sec_drv[s] > 0) md_vp[s] = RetinotopicLayer::sat_add_i16(md_vp[s], static_cast<int16_t>(std::min<int32_t>(160, sec_drv[s])));
            md_pb[s] = (trn_pfc.spike[s] > 0) ? int8_t(1) : int8_t(0);
        }
        if (use_avx2) md_thalamus.step_avx2(p_md, nullptr, md_pb, nullptr);
        else          md_thalamus.step_scalar(p_md, nullptr, md_pb, nullptr);

        int md_cnt = 0;
        for (int s = 0; s < kHubN; ++s) {
            bool on = (md_thalamus.spike[s] > 0 || md_thalamus.ca[s] >= 28);
            md_sector_spot[s] = on ? uint8_t(1) : uint8_t(0);
            if (md_thalamus.spike[s] > 0) ++md_cnt;
        }
        last_md_spikes = md_cnt;
        total_md_spikes += static_cast<uint64_t>(md_cnt);
        md_attn_active = (md_cnt > 0);

        // 6. Anterior Cingulate Cortex (`acc_conflict 34 n`, GABA_A shunting `v_neg <= v_pos`):
        //    Fires when Left and Right hemispheres strongly disagree (unmatched activity across sectors),
        //    shunted cleanly when both hemispheres agree!
        int32_t l_sec[kHubN]{}, r_sec[kHubN]{};
        if (hemi_l_l23_sp && hemi_r_l23_sp) {
            for (int i = 0; i < kN; ++i) {
                int s = atlas.v2_to_md[i];
                if (hemi_l_l23_sp[i] > 0) ++l_sec[s];
                if (hemi_r_l23_sp[i] > 0) ++r_sec[s];
            }
        }
        int16_t* acc_vp = acc_conflict.v_pos.data();
        int16_t* acc_vn = acc_conflict.v_neg.data();
        for (int s = 0; s < kHubN; ++s) {
            int32_t active = l_sec[s] + r_sec[s];
            int32_t agreed = std::min(l_sec[s], r_sec[s]) * 2;
            if (active >= 1) {
                int16_t exc = static_cast<int16_t>(std::min<int32_t>(120, active * 55));
                int16_t sh  = static_cast<int16_t>(std::min<int32_t>(exc, agreed * 55));
                acc_vp[s] = RetinotopicLayer::sat_add_i16(acc_vp[s], exc);
                acc_vn[s] = std::min<int16_t>(acc_vp[s], RetinotopicLayer::sat_add_i16(acc_vn[s], sh));
            }
        }
        if (use_avx2) acc_conflict.step_avx2(p_acc, nullptr, nullptr, nullptr);
        else          acc_conflict.step_scalar(p_acc, nullptr, nullptr, nullptr);

        int acc_cnt = 0;
        for (int s = 0; s < kHubN; ++s) if (acc_conflict.spike[s] > 0) ++acc_cnt;
        last_acc_spikes = acc_cnt;
        total_acc_spikes += static_cast<uint64_t>(acc_cnt);

        // 7. FEF/LIP Spatial Epistemic Uncertainty Map (`epistemic_fef 233 n`, GABA_A shunting):
        //    Sensory evidence (`vis_apex`) excites `v_pos`, while learned familiarity (`fam_pred`)
        //    shunts `v_neg <= v_pos` -> UNFAMILIAR objects fire crisply, FAMILIAR objects stay calm!
        int16_t* evp = epistemic_fef.v_pos.data();
        int16_t* evn = epistemic_fef.v_neg.data();
        if (vis_apex_sp) {
            for (int i = 0; i < kN; ++i) {
                if (vis_apex_sp[i] != 0) {
                    evp[i] = RetinotopicLayer::sat_add_i16(evp[i], 105);
                    if (fam_pred[i] > 0) {
                        int16_t sh = static_cast<int16_t>(std::min<int32_t>(105, fam_pred[i] * 2));
                        evn[i] = std::min<int16_t>(evp[i], RetinotopicLayer::sat_add_i16(evn[i], sh));
                    }
                }
            }
        }
        if (use_avx2) epistemic_fef.step_avx2(p_epist, nullptr, nullptr, nullptr);
        else          epistemic_fef.step_scalar(p_epist, nullptr, nullptr, nullptr);

        int epist_cnt = 0;
        int best_ep_idx = -1;
        int best_ep_score = 0;
        for (int i = 0; i < kN; ++i) {
            if (epistemic_fef.spike[i] > 0) {
                ++epist_cnt;
                int sc = static_cast<int>(epistemic_fef.v_pos[i]) + 100 - static_cast<int>(epistemic_fef.ca[i] >> 1);
                if (sc > best_ep_score) { best_ep_score = sc; best_ep_idx = i; }
            }
        }
        last_epist_spikes = epist_cnt;
        total_epist_spikes += static_cast<uint64_t>(epist_cnt);
        fef_sacc_active = (best_ep_idx >= 0);
        fef_target_idx  = best_ep_idx;

        // 8. Locus Coeruleus Noradrenergic Arousal (`lc_ne 34 n`):
        //    100% neuronal arousal from Epistemic Curiosity + ACC Conflict + Looming + External Speech + SCN Wake Pulse!
        int32_t lc_drv = 0;
        if (!is_sleeping) {
            if (epist_cnt >= 3)  lc_drv += std::min<int32_t>(55, epist_cnt * 4);
            if (acc_cnt >= 2)    lc_drv += std::min<int32_t>(45, acc_cnt * 8);
            if (loom_q8 >= 45)   lc_drv += std::min<int32_t>(55, loom_q8 >> 2);
            if (ext_hearing_now) lc_drv += 48;
        }
        if (scn_wake_boost > 0) lc_drv += scn_wake_boost;
        if (lc_drv > 0) {
            int16_t* lvp = lc_ne.v_pos.data();
            const int16_t d16 = static_cast<int16_t>(std::min<int32_t>(145, lc_drv));
            for (int s = 0; s < kHubN; ++s) lvp[s] = RetinotopicLayer::sat_add_i16(lvp[s], d16);
        }
        if (use_avx2) lc_ne.step_avx2(p_lc, nullptr, nullptr, nullptr);
        else          lc_ne.step_scalar(p_lc, nullptr, nullptr, nullptr);

        int lc_cnt = 0;
        int32_t lc_ca_sum = 0;
        for (int s = 0; s < kHubN; ++s) {
            if (lc_ne.spike[s] > 0) ++lc_cnt;
            lc_ca_sum += lc_ne.ca[s];
        }
        last_lc_spikes = lc_cnt;
        total_lc_spikes += static_cast<uint64_t>(lc_cnt);
        lc_arousal_q8 = std::min<int32_t>(255, (lc_ca_sum / kHubN) * 2 + lc_cnt * 6);

        // 9. Learn visual familiarity onto `fam_bridge` when plasticity gate opens!
        if (learn_fam_gate && vis_apex_ca && vis_apex_sp && what_ca && what_sp) {
            fam_bridge.learn_gated(vis_apex_ca, vis_apex_sp, what_ca, what_sp, true, false);
        }
    }

private:
    AlignedBuffer<int8_t> soma_pa_;
    AlignedBuffer<int8_t> soma_pd_;
    AlignedBuffer<int8_t> md_pb_;
};

} // namespace b4v1
