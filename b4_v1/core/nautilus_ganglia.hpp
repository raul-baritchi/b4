#pragma once

#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"
#include "circadian_sleep.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  CanonicalGanglion:
//    A SINGLE self-similar, reusable B4 computational ganglion (macro-column)
//    of ANY Fibonacci size `N = F_m` (e.g., 13, 21, 34, 55, 89, 144, 233, 377, 610)!
//    100% uniform B4 AVX2 neurons (`src/neuron.hpp` untouched: 5 x N neurons/ganglion):
//
//      1. `in_l4`     (N n): Granular arrival layer (receives external & inter-chamber waves)
//      2. `ventral`   (N n): WHAT / Identity branch — Slow Theta (`leak_v=4, leak_ca=6`)
//                            + Zeckendorf/Fibonacci intra-chamber fractal chords + Level-3 `theta[i]`!
//      3. `dorsal`    (N n): WHERE / Change branch  — Fast Gamma (`leak_v=2, leak_ca=4`)
//                            detects sharp temporal onsets & spatial transitions!
//      4. `trn_local` (N n): Local Decisional TRN / Septal Gate (strictly shunting GABA_A `vn <= vp`):
//                            - Suppresses weak competing waves (Winner-Take-All decision selection!)
//                            - Prevents destructive wave smearing & infinite inter-chamber ping-pong!
//                            - Disinhibits the winning Ventral x Dorsal hypothesis!
//      5. `out_l5`    (N n): Decision output + Bayesian Siphuncle distal confirmation port
//                            (`w_dist = 22, leak_v = 2` -> 0 hallucinations from Siphuncle alone,
//                             rescues sub-threshold constructive coincidence!)
//
//    100% pure integer, bit-exact `AVX2 == Scalar`, zero `rand()`, zero float, zero per-tick alloc!
// ============================================================================
class CanonicalGanglion {
public:
    int N = 0;

    NeuronParams p_l4;
    NeuronParams p_ventral;
    NeuronParams p_dorsal;
    NeuronParams p_trn;
    NeuronParams p_out;

    RetinotopicLayer in_l4;
    RetinotopicLayer ventral;
    RetinotopicLayer dorsal;
    RetinotopicLayer trn_local;
    RetinotopicLayer out_l5;

    std::vector<int> sw_offsets; // Zeckendorf / Lucas fractal intra-chamber chords

    // Diagnostics
    bool     trn_enabled           = true; // Toggle off in ablation tests to observe uncontrolled interference!
    int      last_ventral_sp       = 0;
    int      last_dorsal_sp        = 0;
    int      last_err_pos_sp       = 0; // Bipolar E+ surprise spikes (`dorsal.spike > 0`)
    int      last_err_neg_sp       = 0; // Bipolar E- omission spikes (`dorsal.spike < 0`)
    int      last_trn_sp           = 0;
    int      last_out_sp           = 0;
    uint64_t total_out_spikes      = 0;
    uint64_t total_err_pos_spikes  = 0;
    uint64_t total_err_neg_spikes  = 0;

    explicit CanonicalGanglion(int size_fib)
        : N(size_fib),
          in_l4(size_fib, 1, 100),
          ventral(size_fib, 1, 105),
          dorsal(size_fib, 1, 95),
          trn_local(size_fib, 1, 90),
          out_l5(size_fib, 1, 105) {
        p_l4.base_theta     = 100;
        p_l4.w_prox         = 0;
        p_l4.w_dist         = 40;
        p_l4.delta_ca       = 44;
        p_l4.leak_v_shift   = 3;
        p_l4.leak_ca_shift  = 5;
        p_l4.weber_shift    = 4;
        p_l4.ca_theta_shift = 4;

        p_ventral.base_theta     = 105;
        p_ventral.w_prox         = 0;
        p_ventral.w_dist         = 55;
        p_ventral.delta_ca       = 52;
        p_ventral.leak_v_shift   = 4;
        p_ventral.leak_ca_shift  = 6;
        p_ventral.weber_shift    = 4;
        p_ventral.ca_theta_shift = 4;

        p_dorsal.base_theta     = 95;
        p_dorsal.w_prox         = 0;
        p_dorsal.w_dist         = 45;
        p_dorsal.delta_ca       = 40;
        p_dorsal.leak_v_shift   = 2;
        p_dorsal.leak_ca_shift  = 4;
        p_dorsal.weber_shift    = 4;
        p_dorsal.ca_theta_shift = 3;

        p_trn.base_theta     = 90;
        p_trn.w_prox         = 0;
        p_trn.w_dist         = 45;
        p_trn.delta_ca       = 36;
        p_trn.leak_v_shift   = 3;
        p_trn.leak_ca_shift  = 5;
        p_trn.weber_shift    = 4;
        p_trn.ca_theta_shift = 4;

        p_out.base_theta     = 105;
        p_out.w_prox         = 0;
        p_out.w_dist         = 22;
        p_out.delta_ca       = 52;
        p_out.leak_v_shift   = 2;
        p_out.leak_ca_shift  = 5;
        p_out.weber_shift    = 4;
        p_out.ca_theta_shift = 3;

        sw_offsets = build_zeckendorf_fractal_offsets(N);
        prev_in_.assign(static_cast<size_t>(N), 0);
        hits_scratch_.assign(static_cast<size_t>(N), 0);
        vent_dist_.resize(static_cast<size_t>(N), 0);
        out_dist_.resize(static_cast<size_t>(N), 0);
        reset();
    }

    size_t total_neurons() const noexcept {
        return in_l4.count + ventral.count + dorsal.count + trn_local.count + out_l5.count;
    }

    void reset() noexcept {
        in_l4.reset(p_l4.base_theta);
        ventral.reset(p_ventral.base_theta);
        dorsal.reset(p_dorsal.base_theta);
        trn_local.reset(p_trn.base_theta);
        out_l5.reset(p_out.base_theta);
        std::fill(prev_in_.begin(), prev_in_.end(), 0);
        last_ventral_sp      = 0;
        last_dorsal_sp       = 0;
        last_err_pos_sp      = 0;
        last_err_neg_sp      = 0;
        last_trn_sp          = 0;
        last_out_sp          = 0;
        total_out_spikes     = 0;
        total_err_pos_spikes = 0;
        total_err_neg_spikes = 0;
    }

    // Step 1 ms of a Canonical Ganglion (zero heap allocations!)
    // Optional `pred_td[N]` supplies plastic top-down prediction from chamber[k+1] (SST subtraction
    // onto `dorsal.v_neg`), turning `dorsal` into a native bipolar B4 Prediction-Error layer:
    //   `spike == +1` (E+ positive surprise), `spike == -1` (E- omission error), `spike == 0` (predicted!).
    void step(const int16_t* ext_drv,
              const int16_t* fb_drv,
              const int8_t*  siph_confirm,
              bool           use_avx2 = true,
              const int16_t* pred_td = nullptr) noexcept {
        if (N <= 0) return;

        // 1. Granular arrival (`in_l4`) + local `trn_local` septal gating (anti-ping-pong + WTA competition!)
        int16_t* l4vp = in_l4.v_pos.data();
        int16_t* l4vn = in_l4.v_neg.data();
        const int8_t*   tsp = trn_local.spike.data();
        const uint16_t* tca = trn_local.ca.data();

        int32_t peak_drv = 0;
        for (int i = 0; i < N; ++i) {
            int32_t d = (ext_drv ? std::max<int32_t>(0, ext_drv[i]) : 0) +
                        (fb_drv  ? std::max<int32_t>(0, fb_drv[i])  : 0);
            if (d > peak_drv) peak_drv = d;
        }
        const int32_t wta_thr = (peak_drv * 3) >> 2; // Top 75% competing hypothesis wins!

        int16_t* tvp = trn_local.v_pos.data();
        int16_t* tvn = trn_local.v_neg.data();
        for (int i = 0; i < N; ++i) {
            int32_t ed = ext_drv ? std::max<int32_t>(0, ext_drv[i]) : 0;
            int32_t fd = fb_drv  ? std::max<int32_t>(0, fb_drv[i])  : 0;
            int32_t d  = ed + fd;
            if (d > 0) {
                l4vp[i] = RetinotopicLayer::sat_add_i16(l4vp[i], static_cast<int16_t>(std::min<int32_t>(220, d)));
                if (trn_enabled) {
                    const bool echo_now = (ed == 0 && fd > 0 && (out_l5.ca[i] >= 16 || in_l4.ca[i] >= 16));
                    int32_t inh = (tsp[i] > 0 ? 120 : 0) + (static_cast<int32_t>(tca[i]) >> 1) + (echo_now ? 180 : 0);
                    if (inh > 0) l4vn[i] = std::min<int16_t>(l4vp[i], RetinotopicLayer::sat_add_i16(l4vn[i], static_cast<int16_t>(inh)));
                }
            }
            if (trn_enabled) {
                const bool is_winner = (peak_drv >= 60 && d >= wta_thr && ed > 0);
                const bool is_loser  = (peak_drv >= 60 && d > 0 && d < wta_thr);
                const bool ref_brake = ((out_l5.ca[i] >= 16 || in_l4.ca[i] >= 16) && ed == 0 && fd > 0);
                if (is_loser) {
                    tvp[i] = RetinotopicLayer::sat_add_i16(tvp[i], 135);
                } else if (ref_brake) {
                    tvp[i] = RetinotopicLayer::sat_add_i16(tvp[i], 145);
                } else if (is_winner) {
                    tvn[i] = tvp[i]; // Disinhibit local TRN spotlight on winning hypothesis!
                }
            }
        }
        if (use_avx2) {
            trn_local.step_avx2(p_trn, nullptr, nullptr, nullptr);
            in_l4.step_avx2(p_l4, nullptr, nullptr, nullptr);
        } else {
            trn_local.step_scalar(p_trn, nullptr, nullptr, nullptr);
            in_l4.step_scalar(p_l4, nullptr, nullptr, nullptr);
        }

        // 2. Bifurcate L4 into Ventral (Slow Theta WHAT + Zeckendorf chords) & Dorsal (Fast Gamma CHANGE / Pred Error)!
        const int8_t* l4sp = in_l4.spike.data();
        int16_t* vvp = ventral.v_pos.data();
        int16_t* dvp = dorsal.v_pos.data();
        int16_t* dvn = dorsal.v_neg.data();
        int8_t*  vd  = vent_dist_.data();

        int v_act_prev = 0;
        for (int i = 0; i < N; ++i) {
            vd[i] = 0;
            if (ventral.spike[i] > 0) ++v_act_prev;
        }
        if (v_act_prev >= 2) {
            std::fill(hits_scratch_.begin(), hits_scratch_.end(), 0);
            for (int j = 0; j < N; ++j) {
                if (ventral.spike[j] <= 0) continue;
                for (int off : sw_offsets) {
                    int dst = j - off;
                    if (dst < 0) dst += N;
                    if (dst >= N) dst -= N;
                    if (hits_scratch_[static_cast<size_t>(dst)] < 255) ++hits_scratch_[static_cast<size_t>(dst)];
                }
            }
            for (int i = 0; i < N; ++i) if (hits_scratch_[static_cast<size_t>(i)] >= 2) vd[i] = 1;
        }

        for (int i = 0; i < N; ++i) {
            const int8_t cur_on = (l4sp[i] > 0) ? int8_t(1) : int8_t(0);
            if (cur_on > 0) {
                vvp[i] = RetinotopicLayer::sat_add_i16(vvp[i], 125);
                // In predictive-coding mode (`pred_td != nullptr`), `dorsal` compares continuous bottom-up
                // reality (`v_pos`) directly against top-down SST prediction (`v_neg` = `pred_td[i]`)!
                int16_t d_drv = pred_td
                    ? int16_t(145)
                    : ((prev_in_[static_cast<size_t>(i)] == 0) ? int16_t(145) : int16_t(55));
                dvp[i] = RetinotopicLayer::sat_add_i16(dvp[i], d_drv);
            }
            if (pred_td && pred_td[i] > 0) {
                dvn[i] = RetinotopicLayer::sat_add_i16(dvn[i], pred_td[i]);
            }
            prev_in_[static_cast<size_t>(i)] = cur_on;
        }

        if (use_avx2) {
            ventral.step_avx2(p_ventral, nullptr, nullptr, vd);
            dorsal.step_avx2(p_dorsal, nullptr, nullptr, nullptr);
        } else {
            ventral.step_scalar(p_ventral, nullptr, nullptr, vd);
            dorsal.step_scalar(p_dorsal, nullptr, nullptr, nullptr);
        }

        // 3. Decision Output (`out_l5`):
        //    Combines Ventral (WHAT) + Dorsal (CHANGE) gated by `trn_local`, PLUS direct Siphuncle
        //    distal Bayesian confirmation (`w_dist = 22`: 0 spikes alone, rescues borderline sub-threshold waves!)
        int16_t* ovp = out_l5.v_pos.data();
        int16_t* ovn = out_l5.v_neg.data();
        int8_t*  od  = out_dist_.data();
        const int8_t*   vsp = ventral.spike.data();
        const int8_t*   dsp = dorsal.spike.data();
        const int8_t*   tsp_now = trn_local.spike.data();
        const uint16_t* tca_now = trn_local.ca.data();

        for (int i = 0; i < N; ++i) {
            int32_t drive = 0;
            if (vsp[i] > 0) drive += 85;
            if (dsp[i] > 0) drive += 65;
            if (drive == 0 && (in_l4.v_pos[i] >= 48 || ventral.ca[i] >= 24) && ext_drv && ext_drv[i] >= 10) {
                drive = 22;
            }
            if (drive > 0) {
                ovp[i] = RetinotopicLayer::sat_add_i16(ovp[i], static_cast<int16_t>(std::min<int32_t>(185, drive)));
                if (trn_enabled) {
                    int32_t inh = (tsp_now[i] > 0 ? 120 : 0) + (static_cast<int32_t>(tca_now[i]) >> 1);
                    if (inh > 0) ovn[i] = std::min<int16_t>(ovp[i], RetinotopicLayer::sat_add_i16(ovn[i], static_cast<int16_t>(inh)));
                }
            }
            od[i] = (siph_confirm && siph_confirm[i] > 0) ? int8_t(1) : int8_t(0);
        }

        if (use_avx2) out_l5.step_avx2(p_out, nullptr, nullptr, od);
        else          out_l5.step_scalar(p_out, nullptr, nullptr, od);

        int v_cnt = 0, d_pos = 0, d_neg = 0, t_cnt = 0, o_cnt = 0;
        for (int i = 0; i < N; ++i) {
            if (vsp[i] > 0)          ++v_cnt;
            if (dsp[i] > 0)          ++d_pos;
            else if (dsp[i] < 0)     ++d_neg;
            if (tsp_now[i] > 0)      ++t_cnt;
            if (out_l5.spike[i] > 0) ++o_cnt;
        }
        last_ventral_sp       = v_cnt;
        last_dorsal_sp        = d_pos;
        last_err_pos_sp       = d_pos;
        last_err_neg_sp       = d_neg;
        last_trn_sp           = t_cnt;
        last_out_sp           = o_cnt;
        total_out_spikes     += static_cast<uint64_t>(o_cnt);
        total_err_pos_spikes += static_cast<uint64_t>(d_pos);
        total_err_neg_spikes += static_cast<uint64_t>(d_neg);
    }

private:
    std::vector<int8_t>   prev_in_;
    std::vector<uint8_t>  hits_scratch_;
    AlignedBuffer<int8_t> vent_dist_;
    AlignedBuffer<int8_t> out_dist_;
};

// ============================================================================
//  NautilusSpiralV1:
//    Self-Similar Logarithmic Fibonacci Nautilus of Canonical B4 Ganglia!
//    - Dynamically grows outward by Golden Ratio `phi`: e.g., `34 -> 55 -> 89 -> 144 -> 233 -> 377`
//    - Plastic inter-chamber Q8 synaptic weights (`w0_q8`, `w1_q8`) + per-chamber Level-3 `theta[i]`
//      stratified engrams (coarse invariant memory in inner chambers, fine detail in outer dense chambers!)
//    - Central Siphuncle (`k -> k+2`) delivers fast long-range Bayesian sub-threshold confirmation!
//    - Zero per-tick heap allocations (pre-allocated scratch buffers!).
// ============================================================================
class NautilusSpiralV1 {
public:
    struct ChamberLink {
        int src_n = 0;
        int dst_n = 0;
        std::vector<int16_t> dst0;
        std::vector<int16_t> dst1;
        std::vector<uint8_t> w0_q8;      // Plastic feedforward Q8 weight [64..195], default 150
        std::vector<uint8_t> w1_q8;      // Plastic feedforward Q8 weight [64..195], default 135
        std::vector<uint8_t> pred_w0_q8; // Plastic top-down SST predictive weight [0..210], init 0 (naive!)
        std::vector<uint8_t> pred_w1_q8; // Plastic top-down SST predictive weight [0..210], init 0 (naive!)

        void build(int n_src, int n_dst, uint8_t init_w0 = 150, uint8_t init_w1 = 135) {
            src_n = n_src;
            dst_n = n_dst;
            dst0.resize(static_cast<size_t>(n_src));
            dst1.resize(static_cast<size_t>(n_src));
            w0_q8.assign(static_cast<size_t>(n_src), init_w0);
            w1_q8.assign(static_cast<size_t>(n_src), init_w1);
            pred_w0_q8.assign(static_cast<size_t>(n_src), 0);
            pred_w1_q8.assign(static_cast<size_t>(n_src), 0);
            for (int i = 0; i < n_src; ++i) {
                int j0 = (i * n_dst) / n_src;
                int j1 = (j0 + 1) % n_dst;
                dst0[static_cast<size_t>(i)] = static_cast<int16_t>(j0);
                dst1[static_cast<size_t>(i)] = static_cast<int16_t>(j1);
            }
        }
    };

    struct TemporalPredLink {
        static constexpr int kDelay = 24; // 24 ms causal sequence conduction delay (A -> B)
        static constexpr int kFan   = 21; // F_8 deterministic Cassini golden-permuted sources per target

        int N = 0;
        std::vector<int16_t> src_idx; // [N * kFan]
        std::vector<uint8_t> w_q8;    // [N * kFan], init 0 (naive!)
        std::array<std::vector<uint8_t>, kDelay> ring;
        std::vector<uint8_t> cur_act;
        int ring_pos = 0;

        void build(int n_ch) {
            N = n_ch;
            src_idx.resize(static_cast<size_t>(N) * kFan);
            w_q8.assign(static_cast<size_t>(N) * kFan, 0);
            cur_act.assign(static_cast<size_t>(N), 0);
            for (int d = 0; d < kDelay; ++d) ring[static_cast<size_t>(d)].assign(static_cast<size_t>(N), 0);
            ring_pos = 0;
            if (N <= 0) return;
            const int stride = FibConsts::cassini_stride(N);
            const int conj   = FibConsts::cassini_conjugate(N);
            for (int j = 0; j < N; ++j) {
                int base = (j * stride) % N;
                for (int s = 0; s < kFan; ++s) {
                    int src = (base + s * conj + ((s * (s + 1)) >> 1)) % N;
                    src_idx[static_cast<size_t>(j) * kFan + s] = static_cast<int16_t>(src);
                }
            }
        }

        void reset_activity() noexcept {
            std::fill(cur_act.begin(), cur_act.end(), uint8_t(0));
            for (int d = 0; d < kDelay; ++d) {
                std::fill(ring[static_cast<size_t>(d)].begin(), ring[static_cast<size_t>(d)].end(), uint8_t(0));
            }
            ring_pos = 0;
        }

        void reset_all() noexcept {
            std::fill(w_q8.begin(), w_q8.end(), uint8_t(0));
            reset_activity();
        }
    };

    std::vector<std::unique_ptr<CanonicalGanglion>> chambers;
    std::vector<ChamberLink>      ff_links;   // Outward expansion: chamber[k] -> chamber[k+1]
    std::vector<ChamberLink>      fb_links;   // Inward feedback  : chamber[k+1] -> chamber[k]
    std::vector<ChamberLink>      siph_links; // Siphuncle skip   : chamber[k] -> chamber[k+2]
    std::vector<TemporalPredLink> seq_links;  // Lateral causal sequence predictors on chambers[0..C-1] (active on k>=1)

    bool     enable_feedback            = true;
    bool     enable_siphuncle           = true;
    bool     enable_predictive_coding   = false; // Canonical Rao-Ballard SST top-down prediction + bipolar E+/E- learning!
    bool     enable_temporal_prediction = false; // Causal sequence anticipation (`A -> B` lateral delay + top-down SST!)
    uint64_t total_plastic_ltp          = 0;
    uint64_t total_pred_ltp             = 0;     // Top-down predictive LTP driven by E+ (+1 surprise)
    uint64_t total_pred_ltd             = 0;     // Top-down predictive LTD driven by E- (-1 omission)
    uint64_t total_seq_ltp              = 0;     // Temporal sequence A->B LTP
    uint64_t total_seq_ltd              = 0;     // Temporal sequence omission-extinction LTD driven by E- (-1)
    IntrinsicEngramStats engram_stats{};

    NautilusSpiralV1() = default;

    void add_chamber(int size_fib) {
        chambers.push_back(std::make_unique<CanonicalGanglion>(size_fib));
        rebuild_links_();
    }

    void init_chambers(const std::vector<int>& sizes) {
        chambers.clear();
        for (int sz : sizes) chambers.push_back(std::make_unique<CanonicalGanglion>(sz));
        rebuild_links_();
    }

    size_t num_chambers() const noexcept { return chambers.size(); }

    size_t total_neurons() const noexcept {
        size_t s = 0;
        for (const auto& c : chambers) s += c->total_neurons();
        return s;
    }

    size_t total_plastic_synapses() const noexcept {
        size_t s = 0;
        for (const auto& lk : ff_links) s += lk.w0_q8.size() * 2;
        return s;
    }

    void set_trn_enabled(bool en) noexcept {
        for (auto& c : chambers) c->trn_enabled = en;
    }

    void reset() noexcept {
        for (auto& c : chambers) c->reset();
        for (auto& lk : ff_links) {
            std::fill(lk.w0_q8.begin(), lk.w0_q8.end(), uint8_t(150));
            std::fill(lk.w1_q8.begin(), lk.w1_q8.end(), uint8_t(135));
            std::fill(lk.pred_w0_q8.begin(), lk.pred_w0_q8.end(), uint8_t(0));
            std::fill(lk.pred_w1_q8.begin(), lk.pred_w1_q8.end(), uint8_t(0));
        }
        for (auto& lk : fb_links) {
            std::fill(lk.pred_w0_q8.begin(), lk.pred_w0_q8.end(), uint8_t(0));
            std::fill(lk.pred_w1_q8.begin(), lk.pred_w1_q8.end(), uint8_t(0));
        }
        for (auto& sl : seq_links) sl.reset_all();
        for (auto& sa : seq_antic_) std::fill(sa.begin(), sa.end(), uint8_t(0));
        total_plastic_ltp = 0;
        total_pred_ltp    = 0;
        total_pred_ltd    = 0;
        total_seq_ltp     = 0;
        total_seq_ltd     = 0;
        engram_stats = IntrinsicEngramStats{};
    }

    // Clear transient membrane/calcium states while keeping learned weights (`w_q8`, `pred_w_q8`, `seq_w_q8`) intact!
    void reset_activity_keep_weights() noexcept {
        for (auto& c : chambers) c->reset();
        for (auto& sl : seq_links) sl.reset_activity();
        for (auto& sa : seq_antic_) std::fill(sa.begin(), sa.end(), uint8_t(0));
    }

    // Step 1 ms of the entire Nautilus Spiral (zero heap allocations, optional inter-chamber plasticity & sleep renorm!)
    // Optional `cross_siph_in[k]` supplies external cross-modal Siphuncle confirmation (0/1) per chamber!
    void step(const int16_t* inner_drv,
              const int16_t* outer_drv,
              bool           use_avx2 = true,
              bool           learn_gate = false,
              bool           is_sleeping = false,
              const std::vector<const int8_t*>* cross_siph_in = nullptr,
              const std::vector<const int16_t*>* cross_ext_in = nullptr) noexcept {
        const size_t C = chambers.size();
        if (C == 0) return;

        for (size_t k = 0; k < C; ++k) {
            const int nk = chambers[k]->N;
            std::memcpy(prev_out_[k].data(), chambers[k]->out_l5.spike.data(), static_cast<size_t>(nk));
            std::memcpy(prev_vca_[k].data(), chambers[k]->ventral.ca.data(), static_cast<size_t>(nk) * sizeof(uint16_t));
        }

        // Temporal Sequence Anticipation (`A(t - 24ms) -> B(t)` on higher chambers k >= 1):
        // Uses strictly bottom-up `in_l4` reality (immune to top-down imagination, fast transition!)
        // to drive the 24 ms causal delay line `ring[ring_pos]` and compute anticipatory `seq_antic_[k][j]`!
        if (enable_predictive_coding && enable_temporal_prediction) {
            for (size_t k = 1; k < C; ++k) {
                auto& sl = seq_links[k];
                auto& sa = seq_antic_[k];
                const int nk = sl.N;
                const auto& delayed = sl.ring[static_cast<size_t>(sl.ring_pos)];
                const int8_t*   l4sp = chambers[k]->in_l4.spike.data();
                const uint16_t* l4ca = chambers[k]->in_l4.ca.data();
                for (int i = 0; i < nk; ++i) {
                    sl.cur_act[static_cast<size_t>(i)] = (l4sp[i] > 0 || l4ca[i] >= 28) ? uint8_t(1) : uint8_t(0);
                }
                for (int j = 0; j < nk; ++j) {
                    const size_t off = static_cast<size_t>(j) * TemporalPredLink::kFan;
                    int32_t sum = 0;
                    for (int s = 0; s < TemporalPredLink::kFan; ++s) {
                        if (delayed[static_cast<size_t>(sl.src_idx[off + s])] > 0) {
                            sum += sl.w_q8[off + s];
                        }
                    }
                    sa[static_cast<size_t>(j)] = (sum >= 120) ? uint8_t(1) : uint8_t(0);
                }
            }
        }

        for (size_t k = 0; k < C; ++k) {
            const int nk = chambers[k]->N;
            auto& ext_buf  = scratch_ext_[k];
            auto& fb_buf   = scratch_fb_[k];
            auto& pred_buf = scratch_pred_[k];
            auto& siph_buf = scratch_siph_[k];
            std::fill(ext_buf.begin(),  ext_buf.end(),  int16_t(0));
            std::fill(fb_buf.begin(),   fb_buf.end(),   int16_t(0));
            std::fill(pred_buf.begin(), pred_buf.end(), int16_t(0));
            std::fill(siph_buf.begin(), siph_buf.end(), int8_t(0));

            if (k == 0 && inner_drv) {
                for (int i = 0; i < nk; ++i) ext_buf[static_cast<size_t>(i)] = inner_drv[i];
            }
            if (k == C - 1 && outer_drv) {
                for (int i = 0; i < nk; ++i) {
                    ext_buf[static_cast<size_t>(i)] = static_cast<int16_t>(
                        std::min<int32_t>(220, ext_buf[static_cast<size_t>(i)] + outer_drv[i]));
                }
            }
            if (cross_ext_in && k < cross_ext_in->size() && (*cross_ext_in)[k]) {
                const int16_t* ce = (*cross_ext_in)[k];
                for (int i = 0; i < nk; ++i) {
                    if (ce[i] > 0) {
                        ext_buf[static_cast<size_t>(i)] = static_cast<int16_t>(
                            std::min<int32_t>(220, ext_buf[static_cast<size_t>(i)] + ce[i]));
                    }
                }
            }

            // Outward plastic feedforward from chamber[k-1] -> chamber[k]
            if (k > 0) {
                const auto& lk = ff_links[k - 1];
                const auto& sp = prev_out_[k - 1];
                for (int i = 0; i < lk.src_n; ++i) {
                    if (sp[static_cast<size_t>(i)] <= 0) continue;
                    int j0 = lk.dst0[static_cast<size_t>(i)];
                    int j1 = lk.dst1[static_cast<size_t>(i)];
                    ext_buf[static_cast<size_t>(j0)] = static_cast<int16_t>(
                        std::min<int32_t>(220, ext_buf[static_cast<size_t>(j0)] + lk.w0_q8[static_cast<size_t>(i)]));
                    ext_buf[static_cast<size_t>(j1)] = static_cast<int16_t>(
                        std::min<int32_t>(220, ext_buf[static_cast<size_t>(j1)] + lk.w1_q8[static_cast<size_t>(i)]));
                }
            }

            // Inward feedback from chamber[k+1] -> chamber[k]:
            //   - Standard mode (`!enable_predictive_coding`): symmetric inward wave into `fb_buf`
            //   - Predictive Coding mode (`enable_predictive_coding`): plastic top-down SST prediction
            //     `pred_w0_q8 / pred_w1_q8` projected onto `pred_buf` (`dorsal.v_neg`)!
            //     Sensory `L4` stays 100% pure bottom-up reality (0 hallucinations), while higher intermediate
            //     chambers (`k >= 1`) can cascade top-down generative expectations during omission/imagination!
            if (enable_predictive_coding && k + 1 < C) {
                const auto& lk   = fb_links[k];
                const auto& sp   = prev_out_[k + 1];
                const auto& vca  = prev_vca_[k + 1];
                const auto& sa   = seq_antic_[k + 1];
                for (int i = 0; i < lk.src_n; ++i) {
                    const bool antic_i = (enable_temporal_prediction && sa[static_cast<size_t>(i)] > 0);
                    if (sp[static_cast<size_t>(i)] <= 0 && vca[static_cast<size_t>(i)] < 36 && !antic_i) continue;
                    int j0 = lk.dst0[static_cast<size_t>(i)];
                    int j1 = lk.dst1[static_cast<size_t>(i)];
                    int32_t p0 = lk.pred_w0_q8[static_cast<size_t>(i)] >> 1;
                    int32_t p1 = lk.pred_w1_q8[static_cast<size_t>(i)] >> 1;
                    if (p0 > 0) pred_buf[static_cast<size_t>(j0)] = static_cast<int16_t>(std::min<int32_t>(155, pred_buf[static_cast<size_t>(j0)] + p0));
                    if (p1 > 0) pred_buf[static_cast<size_t>(j1)] = static_cast<int16_t>(std::min<int32_t>(155, pred_buf[static_cast<size_t>(j1)] + p1));
                }
                if (k >= 1) {
                    int16_t* vvp = chambers[k]->ventral.v_pos.data();
                    for (int j = 0; j < nk; ++j) {
                        if (pred_buf[static_cast<size_t>(j)] >= 18) {
                            int16_t gdrv = static_cast<int16_t>(std::min<int32_t>(160, pred_buf[static_cast<size_t>(j)] * 2));
                            vvp[j] = RetinotopicLayer::sat_add_i16(vvp[j], gdrv);
                        }
                    }
                }
            } else if (enable_feedback && k + 1 < C) {
                const auto& lk = fb_links[k];
                const auto& sp = prev_out_[k + 1];
                for (int i = 0; i < lk.src_n; ++i) {
                    if (sp[static_cast<size_t>(i)] <= 0) continue;
                    int j0 = lk.dst0[static_cast<size_t>(i)];
                    int j1 = lk.dst1[static_cast<size_t>(i)];
                    fb_buf[static_cast<size_t>(j0)] = static_cast<int16_t>(std::min<int32_t>(200, fb_buf[static_cast<size_t>(j0)] + 155));
                    fb_buf[static_cast<size_t>(j1)] = static_cast<int16_t>(std::min<int32_t>(200, fb_buf[static_cast<size_t>(j1)] + 140));
                }
            }

            // Long-range intra-spiral Siphuncle skip-confirmation from chamber[k-2] -> chamber[k]
            if (enable_siphuncle && k >= 2) {
                const auto& lk = siph_links[k - 2];
                const auto& sp = prev_out_[k - 2];
                for (int i = 0; i < lk.src_n; ++i) {
                    if (sp[static_cast<size_t>(i)] <= 0) continue;
                    siph_buf[static_cast<size_t>(lk.dst0[static_cast<size_t>(i)])] = 1;
                    siph_buf[static_cast<size_t>(lk.dst1[static_cast<size_t>(i)])] = 1;
                }
            }

            // External cross-modal Siphuncle confirmation (e.g. from partner Nautilus spiral!)
            if (cross_siph_in && k < cross_siph_in->size() && (*cross_siph_in)[k]) {
                const int8_t* cs = (*cross_siph_in)[k];
                for (int i = 0; i < nk; ++i) {
                    if (cs[i] > 0) siph_buf[static_cast<size_t>(i)] = 1;
                }
            }

            const int16_t* pred_ptr = (enable_predictive_coding && k + 1 < C) ? pred_buf.data() : nullptr;
            chambers[k]->step(ext_buf.data(), fb_buf.data(), siph_buf.data(), use_avx2, pred_ptr);
        }

        // Stratified Plasticity:
        //   1. Predictive Coding bipolar error-sign rule (`Δw_td = +η · e_k · s_{k+1}`):
        //      E+ (+1 surprise) -> LTP, E- (-1 omission) -> LTD, E == 0 -> exact fixed-point convergence!
        //   2. Inter-Chamber Feedforward Hebbian LTP (error-modulated when predictive coding is active!)
        //   3. Per-Chamber Level-3 `theta[i]` Engrams!
        if (learn_gate && !is_sleeping) {
            if (enable_predictive_coding) {
                for (size_t k = 0; k + 1 < C; ++k) {
                    auto& lk = fb_links[k];
                    const int8_t*   err_lo  = chambers[k]->dorsal.spike.data();
                    const auto&     sp_hi   = prev_out_[k + 1];
                    const uint16_t* vca_hi  = chambers[k + 1]->ventral.ca.data();
                    for (int i = 0; i < lk.src_n; ++i) {
                        if (sp_hi[static_cast<size_t>(i)] <= 0 && vca_hi[i] < 36) continue;
                        int j0 = lk.dst0[static_cast<size_t>(i)];
                        int j1 = lk.dst1[static_cast<size_t>(i)];
                        int8_t e0 = err_lo[j0];
                        int8_t e1 = err_lo[j1];
                        if (e0 > 0) {
                            uint8_t& w = lk.pred_w0_q8[static_cast<size_t>(i)];
                            if (w < 210) { w = static_cast<uint8_t>(std::min<int>(210, w + 10)); ++total_pred_ltp; }
                        } else if (e0 < 0) {
                            uint8_t& w = lk.pred_w0_q8[static_cast<size_t>(i)];
                            if (w > 0) { w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - 12)); ++total_pred_ltd; }
                        }
                        if (e1 > 0) {
                            uint8_t& w = lk.pred_w1_q8[static_cast<size_t>(i)];
                            if (w < 210) { w = static_cast<uint8_t>(std::min<int>(210, w + 10)); ++total_pred_ltp; }
                        } else if (e1 < 0) {
                            uint8_t& w = lk.pred_w1_q8[static_cast<size_t>(i)];
                            if (w > 0) { w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - 12)); ++total_pred_ltd; }
                        }
                    }
                }
            }
            if (enable_predictive_coding && enable_temporal_prediction) {
                // Causal Temporal Sequence Plasticity (`A(t-24ms) -> B(t)` LTP + E- Omission Extinction LTD!)
                for (size_t k = 1; k < C; ++k) {
                    auto& sl = seq_links[k];
                    const auto& sa      = seq_antic_[k];
                    const auto& delayed = sl.ring[static_cast<size_t>(sl.ring_pos)];
                    const auto& fb_dn     = fb_links[k - 1];
                    const int8_t*   err_dn = chambers[k - 1]->dorsal.spike.data();
                    const int8_t*   l4_sp  = chambers[k]->in_l4.spike.data();
                    for (int j = 0; j < sl.N; ++j) {
                        const size_t off = static_cast<size_t>(j) * TemporalPredLink::kFan;
                        int j0 = fb_dn.dst0[static_cast<size_t>(j)];
                        int j1 = fb_dn.dst1[static_cast<size_t>(j)];
                        const bool omiss_dn = (err_dn[j0] < 0 || err_dn[j1] < 0);
                        if (sa[static_cast<size_t>(j)] > 0 && omiss_dn) {
                            // Omission extinction LTD: we anticipated `j`, and lower chamber reported E- (-1)!
                            for (int s = 0; s < TemporalPredLink::kFan; ++s) {
                                int src = sl.src_idx[off + s];
                                if (delayed[static_cast<size_t>(src)] > 0) {
                                    uint8_t& w = sl.w_q8[off + s];
                                    if (w > 0) { w = static_cast<uint8_t>(std::max<int>(0, static_cast<int>(w) - 16)); ++total_seq_ltd; }
                                }
                            }
                        } else if (l4_sp[j] > 0) {
                            // Causal transition LTP: `src` ended 24 ms ago while `j` fires a REAL bottom-up L4 spike now!
                            for (int s = 0; s < TemporalPredLink::kFan; ++s) {
                                int src = sl.src_idx[off + s];
                                if (src != j && delayed[static_cast<size_t>(src)] > 0 && sl.cur_act[static_cast<size_t>(src)] == 0) {
                                    uint8_t& w = sl.w_q8[off + s];
                                    if (w < 200) { w = static_cast<uint8_t>(std::min<int>(200, w + 14)); ++total_seq_ltp; }
                                }
                            }
                        }
                    }
                }
            }
            for (size_t k = 0; k + 1 < C; ++k) {
                auto& lk = ff_links[k];
                const auto& sp_pre = prev_out_[k];
                const int8_t*   err_pre = chambers[k]->dorsal.spike.data();
                const int8_t*   sp_post = chambers[k + 1]->out_l5.spike.data();
                const uint16_t* ca_post = chambers[k + 1]->out_l5.ca.data();
                for (int i = 0; i < lk.src_n; ++i) {
                    if (sp_pre[static_cast<size_t>(i)] <= 0) continue;
                    if (enable_predictive_coding && err_pre[i] <= 0) continue; // Only learn FF on unresolved E+!
                    int j0 = lk.dst0[static_cast<size_t>(i)];
                    int j1 = lk.dst1[static_cast<size_t>(i)];
                    if (sp_post[j0] > 0 || ca_post[j0] >= 36) {
                        uint8_t& w = lk.w0_q8[static_cast<size_t>(i)];
                        if (w < 195) { w = static_cast<uint8_t>(std::min<int>(195, w + 10)); ++total_plastic_ltp; }
                    }
                    if (sp_post[j1] > 0 || ca_post[j1] >= 36) {
                        uint8_t& w = lk.w1_q8[static_cast<size_t>(i)];
                        if (w < 195) { w = static_cast<uint8_t>(std::min<int>(195, w + 10)); ++total_plastic_ltp; }
                    }
                }
            }
            for (size_t k = 0; k < C; ++k) {
                IntrinsicEngramPlasticity::step_layer_wake(chambers[k]->ventral, chambers[k]->p_ventral.base_theta, true, engram_stats);
            }
        } else if (is_sleeping) {
            for (size_t k = 0; k < C; ++k) {
                IntrinsicEngramPlasticity::step_layer_sleep_renorm(chambers[k]->ventral, chambers[k]->p_ventral.base_theta, engram_stats);
            }
        }

        // Advance causal 24 ms delay lines at end of tick (100% deterministic, zero per-tick alloc!)
        if (enable_predictive_coding && enable_temporal_prediction) {
            for (size_t k = 1; k < C; ++k) {
                auto& sl = seq_links[k];
                std::memcpy(sl.ring[static_cast<size_t>(sl.ring_pos)].data(), sl.cur_act.data(), sl.cur_act.size());
                sl.ring_pos = (sl.ring_pos + 1) % TemporalPredLink::kDelay;
            }
        }
    }

private:
    std::vector<std::vector<int8_t>>   prev_out_;
    std::vector<std::vector<uint16_t>> prev_vca_;
    std::vector<std::vector<int16_t>>  scratch_ext_;
    std::vector<std::vector<int16_t>>  scratch_fb_;
    std::vector<std::vector<int16_t>>  scratch_pred_;
    std::vector<std::vector<int8_t>>   scratch_siph_;
    std::vector<std::vector<uint8_t>>  seq_antic_;

    void rebuild_links_() {
        const size_t C = chambers.size();
        ff_links.clear();
        fb_links.clear();
        siph_links.clear();
        seq_links.resize(C);
        prev_out_.resize(C);
        prev_vca_.resize(C);
        scratch_ext_.resize(C);
        scratch_fb_.resize(C);
        scratch_pred_.resize(C);
        scratch_siph_.resize(C);
        seq_antic_.resize(C);
        for (size_t k = 0; k < C; ++k) {
            const size_t nk = static_cast<size_t>(chambers[k]->N);
            seq_links[k].build(chambers[k]->N);
            prev_out_[k].assign(nk, 0);
            prev_vca_[k].assign(nk, 0);
            scratch_ext_[k].assign(nk, 0);
            scratch_fb_[k].assign(nk, 0);
            scratch_pred_[k].assign(nk, 0);
            scratch_siph_[k].assign(nk, 0);
            seq_antic_[k].assign(nk, 0);
        }
        if (C < 2) return;
        ff_links.resize(C - 1);
        fb_links.resize(C - 1);
        for (size_t k = 0; k + 1 < C; ++k) {
            ff_links[k].build(chambers[k]->N, chambers[k + 1]->N, 150, 135);
            fb_links[k].build(chambers[k + 1]->N, chambers[k]->N, 155, 140);
        }
        if (C >= 3) {
            siph_links.resize(C - 2);
            for (size_t k = 0; k + 2 < C; ++k) {
                siph_links[k].build(chambers[k]->N, chambers[k + 2]->N, 150, 135);
            }
        }
    }
};

// ============================================================================
//  DualNautilusCoupler:
//    Two Coupled 5-Chamber Fibonacci Nautilus Spirals (Visual <-> Auditory):
//      - `naut_vis`: `34 -> 55 -> 89 -> 144 -> 233` (2,775 uniform B4 AVX2 neurons)
//      - `naut_aud`: `34 -> 55 -> 89 -> 144 -> 233` (2,775 uniform B4 AVX2 neurons)
//      - Plastic Cross-Modal Siphuncle Bridges (`89 <-> 89`, `144 <-> 144`, `233 <-> 233`)
//        connecting dense outer chambers across modalities!
//    Demonstrates true 2D cross-modal wave interference:
//      - Coincident Vis + Aud waves bind the cross-siphuncle bridges (`ltp_gate`)
//      - Later, a Visual wave alone sends cross-siphuncle confirmation/recall into `naut_aud`
//        (and vice-versa Aud -> Vis!) with zero cross-talk on mismatched pairs!
// ============================================================================
class DualNautilusCoupler {
public:
    static constexpr int kCh0 = 34;
    static constexpr int kCh1 = 55;
    static constexpr int kCh2 = 89;
    static constexpr int kCh3 = 144;
    static constexpr int kCh4 = 233;

    NautilusSpiralV1 naut_vis;
    NautilusSpiralV1 naut_aud;

    // Bidirectional sparse O(N) Cassini Cross-Modal Siphuncle Bridges on chambers 2, 3, 4!
    CassiniBridge<kCh2, kCh2, 13> siph_89;
    CassiniBridge<kCh3, kCh3, 21> siph_144;
    CassiniBridge<kCh4, kCh4, 21> siph_233;

    // Cross-modal readout & diagnostics
    int16_t  recalled_aud_233[kCh4]{};
    int16_t  recalled_vis_233[kCh4]{};
    int      last_vis_out_233      = 0;
    int      last_aud_out_233      = 0;
    int      last_cross_v2a_active = 0;
    int      last_cross_a2v_active = 0;
    uint64_t total_cross_ltp       = 0;
    uint64_t total_cross_bursts    = 0;

    DualNautilusCoupler() {
        naut_vis.init_chambers({ 34, 55, 89, 144, 233 });
        naut_aud.init_chambers({ 34, 55, 89, 144, 233 });
        reset();
    }

    size_t total_neurons() const noexcept {
        return naut_vis.total_neurons() + naut_aud.total_neurons();
    }

    size_t total_plastic_synapses() const noexcept {
        return naut_vis.total_plastic_synapses() + naut_aud.total_plastic_synapses() +
               siph_89.total_synapses() + siph_144.total_synapses() + siph_233.total_synapses();
    }

    void reset() noexcept {
        naut_vis.reset();
        naut_aud.reset();
        siph_89.init();
        siph_144.init();
        siph_233.init();
        std::memset(recalled_aud_233, 0, sizeof(recalled_aud_233));
        std::memset(recalled_vis_233, 0, sizeof(recalled_vis_233));
        last_vis_out_233      = 0;
        last_aud_out_233      = 0;
        last_cross_v2a_active = 0;
        last_cross_a2v_active = 0;
        total_cross_ltp       = 0;
        total_cross_bursts    = 0;
    }

    // Step 1 cycle of the coupled Visual <-> Auditory Nautilus Spirals!
    // Optional `pulv_sync_13`: Pulvinar13 -> L1/Apical Distal Bayesian phase-locking pulse
    // (0 hallucinations alone; synchronizes Vis <-> Aud chamber firing timing when both are active!).
    void step(const int16_t* vis_in_34,
              const int16_t* aud_in_34,
              bool           learn_gate,
              bool           is_sleeping = false,
              bool           use_avx2 = true,
              bool           enable_cross_recall = true,
              const int8_t*  pulv_sync_13 = nullptr) noexcept {
        // 1. Project learned Cross-Modal Siphuncle confirmation across dense chambers (89, 144, 233)
        int16_t v2a_89[kCh2]{},  a2v_89[kCh2]{};
        int16_t v2a_144[kCh3]{}, a2v_144[kCh3]{};
        int16_t v2a_233[kCh4]{}, a2v_233[kCh4]{};
        int8_t  cs_a_89[kCh2]{}, cs_v_89[kCh2]{};
        int8_t  cs_a_144[kCh3]{}, cs_v_144[kCh3]{};
        int8_t  cs_a_233[kCh4]{}, cs_v_233[kCh4]{};

        int cross_v2a = 0, cross_a2v = 0;
        if (enable_cross_recall && !is_sleeping) {
            siph_89.project_a_to_b(naut_vis.chambers[2]->out_l5.spike.data(),  v2a_89,  true, true);
            siph_89.project_b_to_a(naut_aud.chambers[2]->out_l5.spike.data(),  a2v_89,  true, true);
            siph_144.project_a_to_b(naut_vis.chambers[3]->out_l5.spike.data(), v2a_144, true, true);
            siph_144.project_b_to_a(naut_aud.chambers[3]->out_l5.spike.data(), a2v_144, true, true);
            siph_233.project_a_to_b(naut_vis.chambers[4]->out_l5.spike.data(), v2a_233, true, true);
            siph_233.project_b_to_a(naut_aud.chambers[4]->out_l5.spike.data(), a2v_233, true, true);

            for (int i = 0; i < kCh2; ++i) {
                if (v2a_89[i]  > 45) { cs_a_89[i]  = 1; ++cross_v2a; }
                if (a2v_89[i]  > 45) { cs_v_89[i]  = 1; ++cross_a2v; }
            }
            for (int i = 0; i < kCh3; ++i) {
                if (v2a_144[i] > 45) { cs_a_144[i] = 1; ++cross_v2a; }
                if (a2v_144[i] > 45) { cs_v_144[i] = 1; ++cross_a2v; }
            }
            for (int i = 0; i < kCh4; ++i) {
                recalled_aud_233[i] = v2a_233[i];
                recalled_vis_233[i] = a2v_233[i];
                if (v2a_233[i] > 45) { cs_a_233[i] = 1; ++cross_v2a; }
                if (a2v_233[i] > 45) { cs_v_233[i] = 1; ++cross_a2v; }
            }
        } else {
            std::memset(recalled_aud_233, 0, sizeof(recalled_aud_233));
            std::memset(recalled_vis_233, 0, sizeof(recalled_vis_233));
        }

        last_cross_v2a_active = cross_v2a;
        last_cross_a2v_active = cross_a2v;
        if (cross_v2a > 0 || cross_a2v > 0) ++total_cross_bursts;

        // 1b. Optional Higher-Order Pulvinar13 -> Association Chambers (`ch2=89, ch3=144, ch4=233`) L1 Distal Phase-Lock!
        //     Strictly targets the 3 higher-order association chambers that carry the cross-modal Siphuncle
        //     (leaving primary sensory `ch0=34` and `ch1=55` 100% untouched!): 0 hallucinations, locks Vis <-> Aud!
        if (pulv_sync_13 && !is_sleeping) {
            for (int i = 0; i < kCh2; ++i) if (pulv_sync_13[i % 13] > 0) { cs_v_89[i]  = 1; cs_a_89[i]  = 1; }
            for (int i = 0; i < kCh3; ++i) if (pulv_sync_13[i % 13] > 0) { cs_v_144[i] = 1; cs_a_144[i] = 1; }
            for (int i = 0; i < kCh4; ++i) if (pulv_sync_13[i % 13] > 0) { cs_v_233[i] = 1; cs_a_233[i] = 1; }
        }

        // 2. Step both spirals synchronously with cross-siphuncle & Pulvinar Bayesian distal confirmation!
        std::vector<const int8_t*> cs_for_vis = { nullptr, nullptr, cs_v_89, cs_v_144, cs_v_233 };
        std::vector<const int8_t*> cs_for_aud = { nullptr, nullptr, cs_a_89, cs_a_144, cs_a_233 };
        naut_vis.step(is_sleeping ? nullptr : vis_in_34, nullptr, use_avx2, learn_gate, is_sleeping, &cs_for_vis);
        naut_aud.step(is_sleeping ? nullptr : aud_in_34, nullptr, use_avx2, learn_gate, is_sleeping, &cs_for_aud);

        last_vis_out_233 = naut_vis.chambers[4]->last_out_sp;
        last_aud_out_233 = naut_aud.chambers[4]->last_out_sp;

        // 3. Gated Cross-Modal Siphuncle Hebbian Binding:
        //    Requires overlapping Ca2+ activity (`ca >= 32`) in BOTH Visual and Auditory chambers
        //    so 1-2 tick spike stagger still binds cleanly (`T38`), while single-modality pauses
        //    never heterosynaptically erase previously learned cross-modal weights (`T39`)!
        if (learn_gate && !is_sleeping) {
            auto has_ca = [](const CanonicalGanglion& g) noexcept {
                const uint16_t* ca = g.out_l5.ca.data();
                const int8_t*   sp = g.out_l5.spike.data();
                for (int i = 0; i < g.N; ++i) if (sp[i] > 0 || ca[i] >= 32) return true;
                return false;
            };
            const uint64_t l0 = siph_89.ltp_events + siph_144.ltp_events + siph_233.ltp_events;
            if (has_ca(*naut_vis.chambers[2]) && has_ca(*naut_aud.chambers[2])) {
                siph_89.learn_gated(naut_vis.chambers[2]->out_l5.ca.data(),  naut_vis.chambers[2]->out_l5.spike.data(),
                                    naut_aud.chambers[2]->out_l5.ca.data(),  naut_aud.chambers[2]->out_l5.spike.data(), true);
            }
            if (has_ca(*naut_vis.chambers[3]) && has_ca(*naut_aud.chambers[3])) {
                siph_144.learn_gated(naut_vis.chambers[3]->out_l5.ca.data(), naut_vis.chambers[3]->out_l5.spike.data(),
                                     naut_aud.chambers[3]->out_l5.ca.data(), naut_aud.chambers[3]->out_l5.spike.data(), true);
            }
            if (has_ca(*naut_vis.chambers[4]) && has_ca(*naut_aud.chambers[4])) {
                siph_233.learn_gated(naut_vis.chambers[4]->out_l5.ca.data(), naut_vis.chambers[4]->out_l5.spike.data(),
                                     naut_aud.chambers[4]->out_l5.ca.data(), naut_aud.chambers[4]->out_l5.spike.data(), true);
            }
            total_cross_ltp += (siph_89.ltp_events + siph_144.ltp_events + siph_233.ltp_events - l0);
        }
    }
};

} // namespace b4v1
