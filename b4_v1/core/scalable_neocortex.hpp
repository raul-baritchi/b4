#pragma once

#include "../../src/b4_pool.hpp"
#include "../../src/neuron.hpp"
#include "fib_geometry.hpp"
#include "cassini_carpet.hpp"
#include "topo_atlas.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace b4v1 {

using b4::AlignedBuffer;
using b4::B4ThreadPool;
using b4::NeuronParams;
using b4::RetinotopicLayer;

// ============================================================================
//  ScalableNeocortex6L (`164,352` uniform B4 AVX2 neurons + `82,139` plastic Cassini synapses!):
//    Multi-Core 6-Layer Cortical Sheet with TileSleep & Callosal Midline Seam!
//    - 64×64 = 4,096 mini-columns partitioned into 8×8 = 64 Spatial Tiles (64 mini-cols/tile):
//        * Left  Hemisphere tiles: tx = 0..3 (32 tiles, 2,048 mini-columns)
//        * Right Hemisphere tiles: tx = 4..7 (32 tiles, 2,048 mini-columns)
//        * Corpus Callosum midline seam (`tx=3 <-> tx=4`): respects `callosum_intact` flag!
//    - 6 Complete Biological Cortical Layers (`164,352` uniform AVX2 neurons = 10,272 AVX2 regs):
//        1. `l1_umbrella` (  256 n): L1 Konio Matrix Umbrellas (16×16 macro-columns, BCM fatigue)
//        2. `md_hubs`     (  256 n): Mediodorsal Matrix Thalamus macro-relays (16×16)
//        3. `l4_granule`  (32,768 n = 4,096 × 8 ): Granular L4 feedforward sensory lamina
//        4. `l23_pv`      (32,768 n = 4,096 × 8 ): L2/3 PV/SOM GABA_A shunting interneurons
//        5. `pyr_l235`    (65,536 n = 4,096 × 16): Full 16-B4 Larkum BAC Pyramidal Clusters (L2/3 + L5)
//        6. `l6_ct`       (32,768 n = 4,096 × 8 ): Infragranular L6 slow working-memory wave (~128 ms)
//    - 5 Sparse O(N) Plastic Cassini Macro-Cortical Bridges (`82,139` synapses total):
//        * `macro_assoc` (256 <-> 256), `it_macro` (233 <-> 256), `what_macro` (233 <-> 256),
//          `wern_macro` (610 <-> 256), `ba44_macro` (377 <-> 256)
//    - Determinism & Speed:
//        * Sleeping tiles (`tile_awake_ticks[t] == 0`) cost 0 CPU!
//        * Travelling horizontal waves wake adjacent neighbor tiles ahead of the wavefront (`wave_wakeups`).
//        * Active tiles execute in parallel via lock-free `B4ThreadPool::global()` on disjoint AVX2
//          slices, reading ONLY previous-tick snapshots -> 100% BIT-EXACT `1T == MT` AND `AVX2 == Scalar`!
// ============================================================================
class ScalableNeocortex6L {
public:
    static constexpr int kU           = 64;
    static constexpr int kV           = 64;
    static constexpr int kNumCols     = kU * kV;                 // 4,096 mini-columns
    static constexpr int kTileU       = 8;
    static constexpr int kTileV       = 8;
    static constexpr int kColsPerTile = kTileU * kTileV;         // 64 mini-columns / tile
    static constexpr int kTilesX      = kU / kTileU;             // 8
    static constexpr int kTilesY      = kV / kTileV;             // 8
    static constexpr int kNumTiles    = kTilesX * kTilesY;       // 64 tiles
    static constexpr int kMacroU      = 16;
    static constexpr int kMacroV      = 16;
    static constexpr int kNumMacros   = kMacroU * kMacroV;       // 256 macro-columns

    static constexpr int kPyrSlots    = 16;
    static constexpr int kL4Slots     = 8;
    static constexpr int kL2Slots     = 8;
    static constexpr int kL6Slots     = 8;

    static constexpr int kPyrPerTile  = kColsPerTile * kPyrSlots; // 1,024 (64 AVX2 regs)
    static constexpr int kL4PerTile   = kColsPerTile * kL4Slots;  //   512 (32 AVX2 regs)
    static constexpr int kL2PerTile   = kColsPerTile * kL2Slots;  //   512 (32 AVX2 regs)
    static constexpr int kL6PerTile   = kColsPerTile * kL6Slots;  //   512 (32 AVX2 regs)

    static constexpr int kTotalPyrN   = kNumCols * kPyrSlots;     // 65,536
    static constexpr int kTotalL4N    = kNumCols * kL4Slots;      // 32,768
    static constexpr int kTotalL2N    = kNumCols * kL2Slots;      // 32,768
    static constexpr int kTotalL6N    = kNumCols * kL6Slots;      // 32,768

    // 6 Uniform B4 AVX2 Laminar Populations (`164,352` neurons!)
    RetinotopicLayer l1_umbrella; //   256 n
    RetinotopicLayer md_hubs;     //   256 n
    RetinotopicLayer l4_granule;  // 32,768 n
    RetinotopicLayer l23_pv;      // 32,768 n
    RetinotopicLayer pyr_l235;    // 65,536 n
    RetinotopicLayer l6_ct;       // 32,768 n

    NeuronParams p_umb;
    NeuronParams p_md;
    NeuronParams p_l4;
    NeuronParams p_l2;
    NeuronParams p_pyr;
    NeuronParams p_l6;

    // 5 Sparse O(N) Plastic Cassini Macro-Cortical Bridges (`82,139` plastic synapses!)
    CassiniBridge<kNumMacros, kNumMacros, 34> macro_assoc; // 17,408 syn (inter-macro cortical association)
    CassiniBridge<233,        kNumMacros, 34> it_macro;    // 16,626 syn (IT/VWFA <-> Neocortex 6L)
    CassiniBridge<233,        kNumMacros, 34> what_macro;  // 16,626 syn (WHAT <-> Neocortex 6L)
    CassiniBridge<610,        kNumMacros, 21> wern_macro;  // 18,186 syn (Wernicke 610 <-> Neocortex 6L)
    CassiniBridge<377,        kNumMacros, 21> ba44_macro;  // 13,293 syn (Broca BA44 377 <-> Neocortex 6L)

    // TileSleep & wave propagation state
    uint8_t tile_awake_ticks[kNumTiles]{};
    uint8_t tile_wave_out[kNumTiles]{}; // bit0=W, bit1=E, bit2=N, bit3=S
    int32_t umb_fatigue[kNumMacros]{};

    // Macro-column summary maps (exports L6_CT back to TRN & MD!)
    int8_t   macro_l5_sp[kNumMacros]{};
    uint16_t macro_l5_ca[kNumMacros]{};
    uint8_t  l6_ct_map[kNumMacros]{};

    // Live telemetry
    bool     use_multicore        = true;
    size_t   last_active_tiles    = 0;
    size_t   last_l4_spikes       = 0;
    size_t   last_pyr_somas       = 0;
    size_t   last_pyr_bac         = 0;
    size_t   last_l6_spikes       = 0;
    size_t   last_wave_wakeups    = 0;
    uint64_t total_tiles_stepped  = 0;
    uint64_t total_tiles_skipped  = 0;
    uint64_t total_pyr_somas      = 0;
    uint64_t total_pyr_bac        = 0;
    uint64_t total_wave_wakeups   = 0;

    ScalableNeocortex6L()
        : l1_umbrella(kNumMacros, 1, 68),
          md_hubs(kNumMacros, 1, 68),
          l4_granule(kTotalL4N, 1, 68),
          l23_pv(kTotalL2N, 1, 64),
          pyr_l235(kTotalPyrN, 1, 82),
          l6_ct(kTotalL6N, 1, 72),
          pyr_pa_(kTotalPyrN, 0),
          pyr_pd_(kTotalPyrN, 0),
          prev_soma_(kNumCols, 0),
          prev_wave_(kNumCols, 0),
          prev_l4_(kNumCols, 0),
          prev_l2_(kNumCols, 0),
          prev_l6_(kNumCols, 0) {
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
        set_p(p_umb, 68,  0,  0, 44, 3, 5, 3);
        set_p(p_md,  68,  0,  0, 72, 3, 7, 3);
        set_p(p_l4,  68,  0,  0, 40, 3, 5, 3);
        set_p(p_l2,  64,  0,  0, 36, 2, 5, 3);
        // Larkum BAC Pyramidal cluster: basal + apical coincidence!
        set_p(p_pyr, 82, 48, 56, 52, 3, 5, 3);
        set_p(p_l6,  72,  0,  0, 84, 3, 7, 3); // ~128 ms L6 slow working-memory wave!
        reset();
    }

    size_t total_neurons() const noexcept {
        return l1_umbrella.count + md_hubs.count + l4_granule.count +
               l23_pv.count + pyr_l235.count + l6_ct.count;
    }

    size_t total_synapses() const noexcept {
        return macro_assoc.total_synapses() + it_macro.total_synapses() +
               what_macro.total_synapses() + wern_macro.total_synapses() +
               ba44_macro.total_synapses();
    }

    void reset() noexcept {
        l1_umbrella.reset(p_umb.base_theta);
        md_hubs.reset(p_md.base_theta);
        l4_granule.reset(p_l4.base_theta);
        l23_pv.reset(p_l2.base_theta);
        pyr_l235.reset(p_pyr.base_theta);
        l6_ct.reset(p_l6.base_theta);
        std::memset(tile_awake_ticks, 0, sizeof(tile_awake_ticks));
        std::memset(tile_wave_out, 0, sizeof(tile_wave_out));
        std::memset(umb_fatigue, 0, sizeof(umb_fatigue));
        std::memset(macro_l5_sp, 0, sizeof(macro_l5_sp));
        std::memset(macro_l5_ca, 0, sizeof(macro_l5_ca));
        std::memset(l6_ct_map, 0, sizeof(l6_ct_map));
        std::fill(prev_soma_.begin(), prev_soma_.end(), 0);
        std::fill(prev_wave_.begin(), prev_wave_.end(), 0);
        std::fill(prev_l4_.begin(),   prev_l4_.end(),   0);
        std::fill(prev_l2_.begin(),   prev_l2_.end(),   0);
        std::fill(prev_l6_.begin(),   prev_l6_.end(),   0);
        last_active_tiles   = 0;
        last_l4_spikes      = 0;
        last_pyr_somas      = 0;
        last_pyr_bac        = 0;
        last_l6_spikes      = 0;
        last_wave_wakeups   = 0;
        total_tiles_stepped = 0;
        total_tiles_skipped = 0;
        total_pyr_somas     = 0;
        total_pyr_bac       = 0;
        total_wave_wakeups  = 0;
        sheet_tick_         = 0;
    }

    // Tile-major column index: tile `t = ty*8 + tx`, local `(ly*8 + lx)` -> flat column `[0..4095]`
    static inline int col_of(int u, int v) noexcept {
        const int tx = u >> 3;
        const int ty = v >> 3;
        const int lx = u & 7;
        const int ly = v & 7;
        return ((ty * kTilesX + tx) * kColsPerTile) + (ly * kTileU + lx);
    }

    // Step 1 ms of the complete 164,352-neuron 6-Layer Multi-Core Neocortex with TileSleep!
    //   - `hemi_l_l4`, `hemi_r_l4` (233 each): Thalamic/hemispheric sensory drive into Left/Right tiles!
    //   - `it_sp`, `what_sp` (233 each), `wern_sp` (610), `ba44_sp` (377): Multimodal cortical streams
    //   - `callosum_intact`: Controls whether horizontal waves cross the midline seam `tx=3 <-> tx=4`!
    //   - `learn_gate`: Opens 4 ms Gamma consolidation on the 5 macro-cortical Cassini bridges
    void step(const int8_t*   hemi_l_l4,
              const int8_t*   hemi_r_l4,
              const int8_t*   it_sp,
              const uint16_t* it_ca,
              const int8_t*   what_sp,
              const uint16_t* what_ca,
              const int8_t*   wern_sp,
              const uint16_t* wern_ca,
              const int8_t*   ba44_sp,
              const uint16_t* ba44_ca,
              bool            callosum_intact,
              bool            learn_gate,
              bool            use_avx2 = true,
              const int8_t*   konio_144_sp = nullptr) noexcept {
        // 1. Gather compact 256-macro-column sensory + associative drive!
        //    Left Hemisphere macros (`mu = 0..7`) driven by `hemi_L` + `Wernicke`/`Broca`;
        //    Right Hemisphere macros (`mu = 8..15`) driven by `hemi_R` + `IT`;
        //    Shared ventral `WHAT` & `macro_assoc` bridge across macros!
        int16_t macro_drv[kNumMacros]{};
        int16_t from_it[kNumMacros]{};
        int16_t from_what[kNumMacros]{};
        int16_t from_wern[kNumMacros]{};
        int16_t from_ba44[kNumMacros]{};
        int16_t from_assoc[kNumMacros]{};

        if (it_sp)   it_macro.project_a_to_b(it_sp, from_it, false, true);
        if (what_sp) what_macro.project_a_to_b(what_sp, from_what, false, true);
        if (wern_sp) wern_macro.project_a_to_b(wern_sp, from_wern, false, true);
        if (ba44_sp) ba44_macro.project_a_to_b(ba44_sp, from_ba44, false, true);
        macro_assoc.project_a_to_b(macro_l5_sp, from_assoc, false, true);

        const auto& atlas = FibTopoAtlas::instance();
        if (hemi_l_l4) {
            for (int i = 0; i < 233; ++i) {
                if (hemi_l_l4[i] > 0) {
                    // Exact Optic-Chiasm topographic macro-column in Left Hemisphere (`mu = 0..7`)!
                    int m = atlas.v2_to_macro_L[i];
                    macro_drv[m] = static_cast<int16_t>(std::min<int32_t>(185, macro_drv[m] + 105));
                }
            }
        }
        if (hemi_r_l4) {
            for (int i = 0; i < 233; ++i) {
                if (hemi_r_l4[i] > 0) {
                    // Exact Optic-Chiasm topographic macro-column in Right Hemisphere (`mu = 8..15`)!
                    int m = atlas.v2_to_macro_R[i];
                    macro_drv[m] = static_cast<int16_t>(std::min<int32_t>(185, macro_drv[m] + 105));
                }
            }
        }
        for (int m = 0; m < kNumMacros; ++m) {
            int32_t add = (from_it[m] >> 1) + (from_what[m] >> 1) + (from_wern[m] >> 1) +
                          (from_ba44[m] >> 1) + (from_assoc[m] >> 1);
            if (add > 0) macro_drv[m] = static_cast<int16_t>(std::min<int32_t>(195, macro_drv[m] + add));
        }

        // 2. Step L1 Konio Umbrellas (256 n) & Mediodorsal Matrix Hubs (256 n)
        //    Direct Thalamo-Cortical Matrix Bypass: LGN Konio (144) -> L1 Umbrellas -> Pyramidal Apical Tufts!
        int16_t* uvp = l1_umbrella.v_pos.data();
        int16_t* mvp = md_hubs.v_pos.data();
        if (konio_144_sp) {
            for (int k = 0; k < FibTopoAtlas::kKonioN; ++k) {
                if (konio_144_sp[k] != 0) {
                    int m = atlas.konio_to_macro[k];
                    uvp[m] = RetinotopicLayer::sat_add_i16(uvp[m], 52);
                }
            }
        }
        for (int m = 0; m < kNumMacros; ++m) {
            umb_fatigue[m] -= (umb_fatigue[m] + 31) >> 5; // Slow BCM fatigue
            if (macro_drv[m] > 20) {
                int16_t eff = static_cast<int16_t>(std::max<int32_t>(0, macro_drv[m] - (umb_fatigue[m] >> 3)));
                if (eff > 0) uvp[m] = RetinotopicLayer::sat_add_i16(uvp[m], eff);
            }
            if (macro_l5_sp[m] > 0 || l6_ct_map[m] >= 36) {
                mvp[m] = RetinotopicLayer::sat_add_i16(mvp[m], 78);
            }
        }
        if (use_avx2) {
            l1_umbrella.step_avx2(p_umb, nullptr, nullptr, nullptr);
            md_hubs.step_avx2(p_md, nullptr, nullptr, nullptr);
        } else {
            l1_umbrella.step_scalar(p_umb, nullptr, nullptr, nullptr);
            md_hubs.step_scalar(p_md, nullptr, nullptr, nullptr);
        }
        for (int m = 0; m < kNumMacros; ++m) {
            if (l1_umbrella.spike[m] > 0) umb_fatigue[m] = std::min<int32_t>(512, umb_fatigue[m] + 48);
        }

        // 3. TileSleep Wake-Up Manager:
        //    - Wake tiles receiving L4 sensory drive or L1 umbrella spikes
        //    - Wake adjacent tiles receiving travelling horizontal waves (`tile_wave_out`)
        //      (Midline seam `tx=3 <-> tx=4` crosses ONLY when `callosum_intact == true`!)
        size_t wave_wakeups = 0;
        for (int ty = 0; ty < kTilesY; ++ty) {
            for (int tx = 0; tx < kTilesX; ++tx) {
                const int t = ty * kTilesX + tx;
                bool has_input = false;
                for (int dy = 0; dy < 2 && !has_input; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int m = (ty * 2 + dy) * kMacroU + (tx * 2 + dx);
                        if (macro_drv[m] >= 40 || l1_umbrella.spike[m] > 0) { has_input = true; break; }
                    }
                }
                if (has_input) {
                    tile_awake_ticks[t] = 28; // Wake tile for ~28 ms decay window
                }
            }
        }
        for (int ty = 0; ty < kTilesY; ++ty) {
            for (int tx = 0; tx < kTilesX; ++tx) {
                const int t = ty * kTilesX + tx;
                const uint8_t wmask = tile_wave_out[t];
                if (!wmask) continue;
                auto wake_nbr = [&](int ntx, int nty) {
                    if (ntx < 0 || ntx >= kTilesX || nty < 0 || nty >= kTilesY) return;
                    // Corpus Callosum midline gate between Left (`tx=3`) and Right (`tx=4`) hemispheres!
                    if (!callosum_intact && ((tx <= 3 && ntx >= 4) || (tx >= 4 && ntx <= 3))) return;
                    const int nt = nty * kTilesX + ntx;
                    if (tile_awake_ticks[nt] == 0) ++wave_wakeups;
                    if (tile_awake_ticks[nt] < 16) tile_awake_ticks[nt] = 16;
                };
                if (wmask & 1u) wake_nbr(tx - 1, ty);
                if (wmask & 2u) wake_nbr(tx + 1, ty);
                if (wmask & 4u) wake_nbr(tx, ty - 1);
                if (wmask & 8u) wake_nbr(tx, ty + 1);
            }
        }

        // Build compact list of active tiles to step this tick (sleeping tiles = 0 CPU!)
        int active_list[kNumTiles];
        int n_active = 0;
        for (int t = 0; t < kNumTiles; ++t) {
            if (tile_awake_ticks[t] > 0) active_list[n_active++] = t;
            else                         tile_wave_out[t] = 0;
        }
        last_active_tiles    = static_cast<size_t>(n_active);
        last_wave_wakeups    = wave_wakeups;
        total_tiles_stepped += static_cast<uint64_t>(n_active);
        total_tiles_skipped += static_cast<uint64_t>(kNumTiles - n_active);
        total_wave_wakeups  += static_cast<uint64_t>(wave_wakeups);

        if (n_active == 0) {
            last_l4_spikes = last_pyr_somas = last_pyr_bac = last_l6_spikes = 0;
            std::memset(macro_l5_sp, 0, sizeof(macro_l5_sp));
            for (int m = 0; m < kNumMacros; ++m) {
                if (l6_ct_map[m] > 0) l6_ct_map[m] = static_cast<uint8_t>(l6_ct_map[m] - ((l6_ct_map[m] + 7) >> 3));
            }
            return;
        }

        // 4. Snapshot previous-tick column states for active tiles (guarantees 100% deterministic 1T == MT!)
        for (int a = 0; a < n_active; ++a) {
            const int t = active_list[a];
            const int c0 = t * kColsPerTile;
            const int8_t* sp_l4  = l4_granule.spike.data();
            const int8_t* sp_l2  = l23_pv.spike.data();
            const int8_t* sp_pyr = pyr_l235.spike.data();
            const int8_t* sp_l6  = l6_ct.spike.data();
            for (int lc = 0; lc < kColsPerTile; ++lc) {
                const int c = c0 + lc;
                prev_l4_[c]   = sp_l4[c * kL4Slots];
                prev_l2_[c]   = sp_l2[c * kL2Slots];
                prev_soma_[c] = sp_pyr[c * kPyrSlots + 15];
                prev_wave_[c] = (sp_pyr[c * kPyrSlots + 15] > 0 || sp_pyr[c * kPyrSlots + 4] > 0) ? int8_t(1) : int8_t(0);
                prev_l6_[c]   = sp_l6[c * kL6Slots];
            }
        }

        // 5. Parallel Multi-Core Tile Execution (`B4ThreadPool::global()`, disjoint slices -> 1T == MT bit-exact!)
        struct TileStats {
            uint32_t l4_sp  = 0;
            uint32_t somas  = 0;
            uint32_t bac    = 0;
            uint32_t l6_sp  = 0;
        };
        TileStats tile_stats[kNumTiles]{};

        struct WorkerCtx {
            ScalableNeocortex6L* self;
            const int*           active_list;
            int                  n_active;
            const int16_t*       macro_drv;
            bool                 callosum_intact;
            bool                 use_avx2;
            TileStats*           stats;
        };
        WorkerCtx ctx{ this, active_list, n_active, macro_drv, callosum_intact, use_avx2, tile_stats };

        auto worker_fn = [](int wid, int nw, void* raw) noexcept {
            auto* c = static_cast<WorkerCtx*>(raw);
            auto* s = c->self;
            for (int a = wid; a < c->n_active; a += nw) {
                const int t  = c->active_list[a];
                const int tx = t % kTilesX;
                const int ty = t / kTilesX;
                const int c0 = t * kColsPerTile;
                const int l4_b = t * kL4PerTile, l4_e = l4_b + kL4PerTile;
                const int l2_b = t * kL2PerTile, l2_e = l2_b + kL2PerTile;
                const int py_b = t * kPyrPerTile, py_e = py_b + kPyrPerTile;
                const int l6_b = t * kL6PerTile, l6_e = l6_b + kL6PerTile;

                int16_t* l4_vp = s->l4_granule.v_pos.data();
                int16_t* l2_vp = s->l23_pv.v_pos.data();
                int16_t* py_vp = s->pyr_l235.v_pos.data();
                int16_t* py_vn = s->pyr_l235.v_neg.data();
                int8_t*  py_pa = s->pyr_pa_.data();
                int8_t*  py_pd = s->pyr_pd_.data();
                int16_t* l6_vp = s->l6_ct.v_pos.data();

                // Prepare tile L4, L2/3 PV, Pyramidal (16 slots), and L6 inputs from immutable snapshots
                for (int ly = 0; ly < kTileV; ++ly) {
                    const int v = ty * kTileV + ly;
                    const int mv = v >> 2;
                    for (int lx = 0; lx < kTileU; ++lx) {
                        const int u  = tx * kTileU + lx;
                        const int mu = u >> 2;
                        const int m  = mv * kMacroU + mu;
                        const int col = c0 + ly * kTileU + lx;

                        // L4 Granule (8 neurons/col)
                        const int16_t d4 = c->macro_drv[m];
                        if (d4 > 0) {
                            int b = col * kL4Slots;
                            for (int k = 0; k < kL4Slots; ++k) l4_vp[b + k] = RetinotopicLayer::sat_add_i16(l4_vp[b + k], d4);
                        }

                        // L2/3 PV/SOM Shunting Interneurons (8 neurons/col, driven by local soma + L4)
                        if (s->prev_soma_[col] > 0 || s->prev_l4_[col] > 0) {
                            const int16_t d2 = (s->prev_soma_[col] > 0 ? 75 : 0) + (s->prev_l4_[col] > 0 ? 35 : 0);
                            int b = col * kL2Slots;
                            for (int k = 0; k < kL2Slots; ++k) l2_vp[b + k] = RetinotopicLayer::sat_add_i16(l2_vp[b + k], d2);
                        }

                        // Horizontal L2/3 wave neighbors (N/S/E/W, respecting Callosal midline seam!)
                        auto sample_wave = [&](int nu, int nv) noexcept -> int8_t {
                            if (nu < 0 || nu >= kU || nv < 0 || nv >= kV) return 0;
                            if (!c->callosum_intact && ((u < 32 && nu >= 32) || (u >= 32 && nu < 32))) return 0;
                            return s->prev_wave_[col_of(nu, nv)];
                        };
                        const int8_t wW = sample_wave(u - 1, v);
                        const int8_t wE = sample_wave(u + 1, v);
                        const int8_t wN = sample_wave(u, v - 1);
                        const int8_t wS = sample_wave(u, v + 1);
                        const bool has_wave = (wW > 0 || wE > 0 || wN > 0 || wS > 0);
                        const bool has_l4   = (s->prev_l4_[col] > 0);
                        const bool has_l6   = (s->prev_l6_[col] > 0);
                        const bool has_umb  = (s->l1_umbrella.spike[m] > 0);
                        const bool has_md   = (s->md_hubs.spike[m] > 0);
                        const bool pv_inh   = (s->prev_l2_[col] > 0);

                        // 16-slot Larkum BAC Pyramidal cluster!
                        const int pb0 = col * kPyrSlots;
                        for (int k = 0; k < kPyrSlots; ++k) { py_pa[pb0 + k] = 0; py_pd[pb0 + k] = 0; }
                        if (has_l4) {
                            for (int k = 0; k < 4; ++k) py_vp[pb0 + k] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + k], 90);
                        }
                        if (wW > 0) py_vp[pb0 + 4] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 4], 88);
                        if (wE > 0) py_vp[pb0 + 5] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 5], 88);
                        if (wN > 0) py_vp[pb0 + 6] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 6], 88);
                        if (wS > 0) py_vp[pb0 + 7] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 7], 88);
                        if (has_l6) {
                            for (int k = 8; k < 12; ++k) py_vp[pb0 + k] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + k], 55);
                        }
                        if (has_umb) {
                            py_vp[pb0 + 12] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 12], 95);
                            py_vp[pb0 + 13] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 13], 85);
                        }
                        if (has_md) {
                            py_vp[pb0 + 14] = RetinotopicLayer::sat_add_i16(py_vp[pb0 + 14], 90);
                        }
                        // Soma [15]: Larkum BAC coincidence (`pa = basal`, `pd = apical`) + PV GABA_A shunting!
                        py_pa[pb0 + 15] = (has_l4 || has_wave) ? int8_t(1) : int8_t(0);
                        py_pd[pb0 + 15] = (has_umb || has_md || has_l6) ? int8_t(1) : int8_t(0);
                        if (pv_inh) {
                            py_vn[pb0 + 15] = std::min<int16_t>(py_vp[pb0 + 15], RetinotopicLayer::sat_add_i16(py_vn[pb0 + 15], 32));
                        }

                        // L6 Cortico-Thalamic Working-Memory Wave (8 neurons/col, driven by Soma + L4)
                        if (s->prev_soma_[col] > 0 || has_l4) {
                            const int16_t d6 = (s->prev_soma_[col] > 0 ? 78 : 0) + (has_l4 ? 32 : 0);
                            int b = col * kL6Slots;
                            for (int k = 0; k < kL6Slots; ++k) l6_vp[b + k] = RetinotopicLayer::sat_add_i16(l6_vp[b + k], d6);
                        }
                    }
                }

                // Step all 4 tiled populations on this tile's aligned AVX2 range!
                if (c->use_avx2) {
                    s->l4_granule.step_range_avx2(s->p_l4, nullptr, nullptr, nullptr, l4_b, l4_e);
                    s->l23_pv.step_range_avx2(s->p_l2, nullptr, nullptr, nullptr, l2_b, l2_e);
                    s->pyr_l235.step_range_avx2(s->p_pyr, py_pa, nullptr, py_pd, py_b, py_e);
                    s->l6_ct.step_range_avx2(s->p_l6, nullptr, nullptr, nullptr, l6_b, l6_e);
                } else {
                    s->l4_granule.step_range_scalar(s->p_l4, nullptr, nullptr, nullptr, l4_b, l4_e);
                    s->l23_pv.step_range_scalar(s->p_l2, nullptr, nullptr, nullptr, l2_b, l2_e);
                    s->pyr_l235.step_range_scalar(s->p_pyr, py_pa, nullptr, py_pd, py_b, py_e);
                    s->l6_ct.step_range_scalar(s->p_l6, nullptr, nullptr, nullptr, l6_b, l6_e);
                }

                // Collect tile border wave-out flags & per-tile spike counts
                uint8_t wout = 0;
                TileStats st{};
                const int8_t* sp_l4  = s->l4_granule.spike.data();
                const int8_t* sp_pyr = s->pyr_l235.spike.data();
                const int8_t* sp_l6  = s->l6_ct.spike.data();
                for (int ly = 0; ly < kTileV; ++ly) {
                    for (int lx = 0; lx < kTileU; ++lx) {
                        const int col = c0 + ly * kTileU + lx;
                        if (sp_l4[col * kL4Slots] > 0) ++st.l4_sp;
                        if (sp_l6[col * kL6Slots] > 0) ++st.l6_sp;
                        const int soma_i = col * kPyrSlots + 15;
                        if (sp_pyr[soma_i] > 0) {
                            ++st.somas;
                            if (py_pa[soma_i] > 0 && py_pd[soma_i] > 0) ++st.bac;
                            if (lx == 0)          wout |= 1u; // West border wave
                            if (lx == kTileU - 1) wout |= 2u; // East border wave
                            if (ly == 0)          wout |= 4u; // North border wave
                            if (ly == kTileV - 1) wout |= 8u; // South border wave
                        }
                    }
                }
                s->tile_wave_out[t] = wout;
                c->stats[t] = st;

                // Keep tile awake if any spikes fired; otherwise count down smoothly to TileSleep!
                if (st.l4_sp > 0 || st.somas > 0 || st.l6_sp > 0) {
                    if (s->tile_awake_ticks[t] < 18) s->tile_awake_ticks[t] = 18;
                } else if (s->tile_awake_ticks[t] > 0) {
                    --s->tile_awake_ticks[t];
                }
            }
        };

        if (use_multicore && n_active >= 2) {
            B4ThreadPool::global().run(n_active, worker_fn, &ctx);
        } else {
            worker_fn(0, 1, &ctx);
        }

        // 6. Deterministic reduction across tiles + export macro L5 / L6_CT maps
        size_t s_l4 = 0, s_soma = 0, s_bac = 0, s_l6 = 0;
        std::memset(macro_l5_sp, 0, sizeof(macro_l5_sp));
        for (int a = 0; a < n_active; ++a) {
            const int t = active_list[a];
            if (tile_awake_ticks[t] == 0) {
                const int c0 = t * kColsPerTile;
                std::memset(prev_soma_.data() + c0, 0, kColsPerTile);
                std::memset(prev_wave_.data() + c0, 0, kColsPerTile);
                std::memset(prev_l4_.data()   + c0, 0, kColsPerTile);
                std::memset(prev_l2_.data()   + c0, 0, kColsPerTile);
                std::memset(prev_l6_.data()   + c0, 0, kColsPerTile);
            }
            s_l4   += tile_stats[t].l4_sp;
            s_soma += tile_stats[t].somas;
            s_bac  += tile_stats[t].bac;
            s_l6   += tile_stats[t].l6_sp;

            const int tx = t % kTilesX;
            const int ty = t / kTilesX;
            const int c0 = t * kColsPerTile;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int m = (ty * 2 + dy) * kMacroU + (tx * 2 + dx);
                    int l5_hits = 0, l6_hits = 0;
                    for (int ly = dy * 4; ly < dy * 4 + 4; ++ly) {
                        for (int lx = dx * 4; lx < dx * 4 + 4; ++lx) {
                            const int col = c0 + ly * kTileU + lx;
                            if (pyr_l235.spike[col * kPyrSlots + 15] > 0) ++l5_hits;
                            if (l6_ct.spike[col * kL6Slots] > 0)          ++l6_hits;
                        }
                    }
                    if (l5_hits > 0) {
                        macro_l5_sp[m] = 1;
                        macro_l5_ca[m] = static_cast<uint16_t>(std::min<int>(255, macro_l5_ca[m] + 48));
                    } else if (macro_l5_ca[m] > 0) {
                        macro_l5_ca[m] = static_cast<uint16_t>(macro_l5_ca[m] - ((macro_l5_ca[m] + 15) >> 4));
                    }
                    if (l6_hits > 0) {
                        l6_ct_map[m] = static_cast<uint8_t>(std::min<int>(255, l6_ct_map[m] + l6_hits * 28));
                    } else if (l6_ct_map[m] > 0) {
                        l6_ct_map[m] = static_cast<uint8_t>(l6_ct_map[m] - ((l6_ct_map[m] + 7) >> 3));
                    }
                }
            }
        }
        last_l4_spikes   = s_l4;
        last_pyr_somas   = s_soma;
        last_pyr_bac     = s_bac;
        last_l6_spikes   = s_l6;
        total_pyr_somas += static_cast<uint64_t>(s_soma);
        total_pyr_bac   += static_cast<uint64_t>(s_bac);

        // 7. 4 ms Gamma consolidation on the 5 Cassini macro-cortical bridges when plasticity gate opens!
        ++sheet_tick_;
        if (learn_gate && s_soma > 0 && ((sheet_tick_ & 3u) == 0u)) {
            macro_assoc.learn_gated(macro_l5_ca, macro_l5_sp, macro_l5_ca, macro_l5_sp, true, false);
            if (it_sp && it_ca)     it_macro.learn_gated(it_ca, it_sp, macro_l5_ca, macro_l5_sp, true, false);
            if (what_sp && what_ca) what_macro.learn_gated(what_ca, what_sp, macro_l5_ca, macro_l5_sp, true, false);
            if (wern_sp && wern_ca) wern_macro.learn_gated(wern_ca, wern_sp, macro_l5_ca, macro_l5_sp, true, false);
            if (ba44_sp && ba44_ca) ba44_macro.learn_gated(ba44_ca, ba44_sp, macro_l5_ca, macro_l5_sp, true, false);
        }
    }

private:
    uint32_t              sheet_tick_ = 0;
    AlignedBuffer<int8_t> pyr_pa_;
    AlignedBuffer<int8_t> pyr_pd_;
    std::vector<int8_t>   prev_soma_;
    std::vector<int8_t>   prev_wave_;
    std::vector<int8_t>   prev_l4_;
    std::vector<int8_t>   prev_l2_;
    std::vector<int8_t>   prev_l6_;
};

} // namespace b4v1
