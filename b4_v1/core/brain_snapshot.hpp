#pragma once

#include "../brain/b4_v1_brain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace b4v1 {

// ============================================================================
//  BrainSnapshot (`B4SNAP01`):
//    Self-describing structured binary TLV checkpoint (`.b4snap`) + human-readable
//    structured JSON report (`.json`) + exact before/after differential analyzer
//    (designed for scientific pre-sleep vs. post-sleep consolidation studies).
//
//    STRICT BIOLOGICAL INVARIANT:
//      - Disk save/load is 100% manual/diagnostic and COMPLETELY dissociated from
//        biological sleep (`SCN <-> VLPO -> TRN / SWR`). Saving never triggers sleep,
//        and sleep never triggers saving.
//      - Captures 100% of plastic synapses (`uint8_t`), 100% of Level-3 `theta[i]`
//        engrams (`int16_t`), and key cumulative telemetry counters bit-for-bit.
// ============================================================================

enum class SnapChunkType : uint16_t {
    CassiniPair = 1, // Paired directional CassiniBridge (ab_w + ba_w)
    WeightVecU8 = 2, // Single directional uint8_t weight vector (e.g. motor_seq, nautilus links)
    ThetaI16    = 3, // Level-3 intrinsic excitability engram layer (int16_t theta[i])
    MetaI64     = 4, // Named 64-bit integer telemetry counter
};

#pragma pack(push, 1)
struct SnapFileHeader {
    char     magic[8];               // "B4SNAP01"
    uint32_t version;                // 1
    uint32_t flags;                  // 0
    uint64_t tick_count;
    uint64_t total_neurons;
    uint64_t total_synapses;
    uint64_t total_sc_binds;
    uint64_t total_sleep_entries;
    uint64_t total_sleep_ticks;
    uint64_t total_swr_events;
    uint64_t total_sleep_consol_ltp;
    uint64_t total_engram_allocs;
    uint64_t total_sleep_renorms;
    uint64_t timestamp_unix;
    int32_t  is_sleeping;
    int32_t  adenosine_q16;
    uint32_t chunk_count;
    uint32_t reserved;
    uint64_t payload_fnv64;          // Exact FNV-1a 64-bit integrity checksum over all chunk bytes
};

struct SnapChunkHeader {
    uint16_t type;                   // SnapChunkType
    uint16_t flags;
    uint32_t payload_bytes;          // Exact byte length following this header
    char     name[48];               // Null-terminated hierarchical chunk name
    uint32_t count_a;                // Primary element count (e.g. ab_w.size() or theta.size())
    uint32_t count_b;                // Secondary element count (e.g. ba_w.size(), or base_theta for ThetaI16)
    uint64_t aux_u64;                // ltp_events / meta value
};
#pragma pack(pop)

static_assert(sizeof(SnapFileHeader)  == 128, "SnapFileHeader packed size check");
static_assert(sizeof(SnapChunkHeader) == 72,  "SnapChunkHeader packed size check");

// Portable in-memory representation of a loaded `.b4snap` file (needs NO B4v1Brain instance!)
struct SnapBridgeChunk {
    std::string          name;
    SnapChunkType        type       = SnapChunkType::CassiniPair;
    uint32_t             count_a    = 0;
    uint32_t             count_b    = 0;
    uint64_t             ltp_events = 0;
    std::vector<uint8_t> weights;   // [0..count_a) = ab_w (or w_q8), [count_a..count_a+count_b) = ba_w
};

struct SnapThetaChunk {
    std::string          name;
    int16_t              base_theta = 0;
    std::vector<int16_t> theta;
};

struct SnapMetaEntry {
    std::string name;
    int64_t     value = 0;
};

struct SnapshotData {
    SnapFileHeader               header{};
    std::vector<SnapBridgeChunk> bridges;
    std::vector<SnapThetaChunk>  engrams;
    std::vector<SnapMetaEntry>   meta;

    const SnapBridgeChunk* find_bridge(const std::string& n) const noexcept {
        for (const auto& b : bridges) if (b.name == n) return &b;
        return nullptr;
    }
    const SnapThetaChunk* find_engram(const std::string& n) const noexcept {
        for (const auto& e : engrams) if (e.name == n) return &e;
        return nullptr;
    }
    bool find_meta(const std::string& n, int64_t& out_v) const noexcept {
        for (const auto& m : meta) if (m.name == n) { out_v = m.value; return true; }
        return false;
    }
};

struct BridgeStats {
    size_t   synapses        = 0;
    uint64_t ltp_events      = 0;
    double   mean_w          = 0.0;
    uint8_t  min_w           = 0;
    uint8_t  max_w           = 0;
    size_t   learned_gt40    = 0;
    size_t   strong_ge128    = 0;
    size_t   saturated_ge220 = 0;
    std::array<size_t, 8> hist8{}; // 8 bins of width 32: [0..31], [32..63], ..., [224..255]
};

struct EngramStats {
    size_t  neurons      = 0;
    int16_t base_theta   = 0;
    int16_t min_theta    = 0;
    int16_t max_theta    = 0;
    size_t  primed_ge4   = 0; // base_theta - theta[i] >= 4
    size_t  deep_ge12    = 0; // base_theta - theta[i] >= 12
    size_t  raised_ge4   = 0; // theta[i] - base_theta >= 4 (anti-runaway brake)
    double  mean_drop    = 0.0;
    std::vector<std::pair<int, int>> top_primed; // (neuron_idx, drop)
};

struct BridgeDiff {
    std::string name;
    size_t   synapses        = 0;
    size_t   syn_up          = 0;
    size_t   syn_dn          = 0;
    size_t   ab_up           = 0;
    size_t   ab_dn           = 0;
    size_t   ba_up           = 0;
    size_t   ba_dn           = 0;
    uint64_t sum_abs_delta   = 0;
    int32_t  max_up          = 0;
    int32_t  max_dn          = 0;
    size_t   learned_before  = 0;
    size_t   learned_after   = 0;
    int64_t  delta_learned   = 0;
    size_t   strong_before   = 0;
    size_t   strong_after    = 0;
    int64_t  delta_strong    = 0;
    double   mean_w_before   = 0.0;
    double   mean_w_after    = 0.0;
    double   delta_mean_w    = 0.0;
    double   cos_sim         = 1.0;
    int64_t  delta_ltp       = 0;
};

struct EngramDiff {
    std::string name;
    size_t   neurons          = 0;
    int16_t  base_theta       = 0;
    size_t   primed_before    = 0;
    size_t   primed_after     = 0;
    int64_t  delta_primed     = 0;
    size_t   alloc_dn         = 0; // theta decreased (new wake priming)
    size_t   renorm_up        = 0; // theta increased toward base_theta (SHY sleep homeostasis!)
    double   mean_drop_before = 0.0;
    double   mean_drop_after  = 0.0;
    double   delta_mean_drop  = 0.0;
    int64_t  sum_abs_dtheta   = 0;
    std::vector<std::pair<int, int>> top_changes; // (neuron_idx, d_theta = after - before)
};

struct SnapshotDiffReport {
    bool     valid                  = false;
    int64_t  delta_ticks            = 0;
    int64_t  delta_sc_binds         = 0;
    int64_t  delta_sleep_entries    = 0;
    int64_t  delta_sleep_ticks      = 0;
    int64_t  delta_swr_events       = 0;
    int64_t  delta_sleep_consol_ltp = 0;
    int64_t  delta_engram_allocs    = 0;
    int64_t  delta_sleep_renorms    = 0;
    int64_t  delta_adenosine_q16    = 0;

    uint64_t total_syn_up           = 0;
    uint64_t total_syn_dn           = 0;
    int64_t  total_delta_learned    = 0;
    int64_t  total_delta_strong     = 0;
    uint64_t total_theta_alloc_dn   = 0;
    uint64_t total_theta_renorm_up  = 0;

    std::vector<BridgeDiff> bridges;
    std::vector<EngramDiff> engrams;
    std::vector<std::pair<std::string, int64_t>> meta_deltas;

    const BridgeDiff* find_bridge(const std::string& n) const noexcept {
        for (const auto& b : bridges) if (b.name == n) return &b;
        return nullptr;
    }
    const EngramDiff* find_engram(const std::string& n) const noexcept {
        for (const auto& e : engrams) if (e.name == n) return &e;
        return nullptr;
    }
};

class BrainSnapshot {
public:
    static constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    static constexpr uint64_t kFnvPrime  = 1099511628211ULL;

    static inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= kFnvPrime;
        }
        return h;
    }

    static inline BridgeStats compute_bridge_stats(const SnapBridgeChunk& b) noexcept {
        BridgeStats s{};
        s.synapses   = b.weights.size();
        s.ltp_events = b.ltp_events;
        if (b.weights.empty()) return s;
        uint64_t sum = 0;
        uint8_t mn = 255, mx = 0;
        for (uint8_t w : b.weights) {
            sum += w;
            if (w < mn) mn = w;
            if (w > mx) mx = w;
            if (w > 40)   ++s.learned_gt40;
            if (w >= 128) ++s.strong_ge128;
            if (w >= 220) ++s.saturated_ge220;
            ++s.hist8[w >> 5];
        }
        s.mean_w = static_cast<double>(sum) / static_cast<double>(b.weights.size());
        s.min_w  = mn;
        s.max_w  = mx;
        return s;
    }

    static inline EngramStats compute_engram_stats(const SnapThetaChunk& e) {
        EngramStats s{};
        s.neurons    = e.theta.size();
        s.base_theta = e.base_theta;
        if (e.theta.empty()) return s;
        int16_t mn = e.theta[0], mx = e.theta[0];
        int64_t sum_drop = 0;
        std::vector<std::pair<int, int>> drops;
        drops.reserve(32);
        for (size_t i = 0; i < e.theta.size(); ++i) {
            int16_t th = e.theta[i];
            if (th < mn) mn = th;
            if (th > mx) mx = th;
            int drop = static_cast<int>(e.base_theta) - static_cast<int>(th);
            sum_drop += drop;
            if (drop >= 4) {
                ++s.primed_ge4;
                drops.emplace_back(static_cast<int>(i), drop);
            }
            if (drop >= 12) ++s.deep_ge12;
            if (drop <= -4) ++s.raised_ge4;
        }
        std::sort(drops.begin(), drops.end(), [](const auto& a, const auto& b) {
            return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
        });
        if (drops.size() > 8) drops.resize(8);
        s.min_theta  = mn;
        s.max_theta  = mx;
        s.mean_drop  = static_cast<double>(sum_drop) / static_cast<double>(e.theta.size());
        s.top_primed = std::move(drops);
        return s;
    }

    // Extract a complete, self-describing SnapshotData from a live or offline B4v1Brain
    static SnapshotData capture(const B4v1Brain& brain) {
        SnapshotData snap{};
        std::memcpy(snap.header.magic, "B4SNAP01", 8);
        snap.header.version                = 1;
        snap.header.flags                  = 0;
        snap.header.tick_count             = brain.tick_count;
        snap.header.total_neurons          = brain.total_neurons();
        snap.header.total_synapses         = brain.total_plastic_synapses();
        snap.header.total_sc_binds         = brain.total_sc_binds;
        snap.header.total_sleep_entries    = brain.circadian.total_sleep_entries;
        snap.header.total_sleep_ticks      = brain.circadian.total_sleep_ticks;
        snap.header.total_swr_events       = brain.hipp.total_swr_events;
        snap.header.total_sleep_consol_ltp = brain.total_sleep_consol_ltp;
        snap.header.total_engram_allocs    = brain.circadian.engram_stats.total_engram_allocs;
        snap.header.total_sleep_renorms    = brain.circadian.engram_stats.total_sleep_renorms;
        snap.header.timestamp_unix         = static_cast<uint64_t>(std::time(nullptr));
        snap.header.is_sleeping            = brain.circadian.is_sleeping ? 1 : 0;
        snap.header.adenosine_q16          = brain.circadian.adenosine_q16;

        auto add_cassini = [&](const char* name, const auto& br) {
            SnapBridgeChunk c{};
            c.name       = name;
            c.type       = SnapChunkType::CassiniPair;
            c.count_a    = static_cast<uint32_t>(br.ab_w.size());
            c.count_b    = static_cast<uint32_t>(br.ba_w.size());
            c.ltp_events = br.ltp_events;
            c.weights.reserve(br.ab_w.size() + br.ba_w.size());
            c.weights.insert(c.weights.end(), br.ab_w.begin(), br.ab_w.end());
            c.weights.insert(c.weights.end(), br.ba_w.begin(), br.ba_w.end());
            snap.bridges.push_back(std::move(c));
        };

        auto add_vec_u8 = [&](const char* name, const std::vector<uint8_t>& v, uint64_t ltp) {
            SnapBridgeChunk c{};
            c.name       = name;
            c.type       = SnapChunkType::WeightVecU8;
            c.count_a    = static_cast<uint32_t>(v.size());
            c.count_b    = 0;
            c.ltp_events = ltp;
            c.weights    = v;
            snap.bridges.push_back(std::move(c));
        };

        auto add_nautilus_spiral = [&](const char* prefix, const NautilusSpiralV1& ns) {
            std::vector<uint8_t> ff_all;
            for (const auto& lk : ns.ff_links) {
                ff_all.insert(ff_all.end(), lk.w0_q8.begin(), lk.w0_q8.end());
                ff_all.insert(ff_all.end(), lk.w1_q8.begin(), lk.w1_q8.end());
            }
            add_vec_u8((std::string(prefix) + ".ff_links").c_str(), ff_all, ns.total_plastic_ltp);

            std::vector<uint8_t> pred_all;
            for (const auto& lk : ns.fb_links) {
                pred_all.insert(pred_all.end(), lk.pred_w0_q8.begin(), lk.pred_w0_q8.end());
                pred_all.insert(pred_all.end(), lk.pred_w1_q8.begin(), lk.pred_w1_q8.end());
            }
            add_vec_u8((std::string(prefix) + ".fb_pred").c_str(), pred_all, ns.total_pred_ltp);

            std::vector<uint8_t> seq_all;
            for (const auto& sl : ns.seq_links) {
                seq_all.insert(seq_all.end(), sl.w_q8.begin(), sl.w_q8.end());
            }
            add_vec_u8((std::string(prefix) + ".seq_links").c_str(), seq_all, ns.total_seq_ltp);
        };

        auto add_theta = [&](const char* name, const RetinotopicLayer& layer, int16_t base_th) {
            SnapThetaChunk e{};
            e.name       = name;
            e.base_theta = base_th;
            e.theta.assign(layer.theta.data(), layer.theta.data() + layer.count);
            snap.engrams.push_back(std::move(e));
        };

        auto add_meta = [&](const char* name, int64_t val) {
            snap.meta.push_back(SnapMetaEntry{ name, val });
        };

        // 1. ALL Plastic Cassini Bridges & Directional Weight Vectors
        add_cassini("neocortex.vis_what",        brain.vis_what_bridge);
        add_cassini("neocortex.aud_what",        brain.aud_what_bridge);
        add_cassini("neocortex.src_what",        brain.src_what_bridge);
        add_cassini("neocortex.aud_l2_what",     brain.aud_l2_what_bridge);
        add_cassini("neocortex.vhelix_aud",      brain.vhelix_aud_bridge);
        add_cassini("callosum.bridge",           brain.callosum.bridge);
        add_cassini("neocortex6l.macro_assoc",   brain.neocortex.macro_assoc);
        add_cassini("neocortex6l.it_macro",      brain.neocortex.it_macro);
        add_cassini("neocortex6l.what_macro",    brain.neocortex.what_macro);
        add_cassini("neocortex6l.wern_macro",    brain.neocortex.wern_macro);
        add_cassini("neocortex6l.ba44_macro",    brain.neocortex.ba44_macro);
        add_cassini("sys2.fam_bridge",           brain.sys2.fam_bridge);
        add_cassini("vis_hier.v4_it_bridge",     brain.vis_hier.v4_it_bridge);
        add_cassini("lang.aud_to_wern",          brain.lang.aud_to_wern);
        add_cassini("lang.wern_seq",             brain.lang.wern_seq);
        add_cassini("lang.cue_to_ba44",          brain.lang.cue_to_ba44);
        add_cassini("lang.ba44_seq",             brain.lang.ba44_seq);
        add_cassini("hipp.ec_to_ca3",            brain.hipp.ec_to_ca3);
        add_cassini("hipp.ca3_rec",              brain.hipp.ca3_rec);
        add_cassini("hipp.ca3_to_ca1v",          brain.hipp.ca3_to_ca1v);
        add_cassini("hipp.ca3_to_ca1a",          brain.hipp.ca3_to_ca1a);
        add_cassini("nautilus.siph_89",          brain.nautilus.siph_89);
        add_cassini("nautilus.siph_144",         brain.nautilus.siph_144);
        add_cassini("nautilus.siph_233",         brain.nautilus.siph_233);
        add_nautilus_spiral("nautilus.vis",      brain.nautilus.naut_vis);
        add_nautilus_spiral("nautilus.aud",      brain.nautilus.naut_aud);
        add_vec_u8("motor.motor_seq",            brain.motor_seq.w_q8, brain.motor_seq.seq_ltp);
        add_cassini("babble.aud_to_motor_cal",   brain.babble_cal.aud_to_motor_cal);

        // 2. ALL Level-3 Intrinsic Excitability Engrams (`theta[i]`)
        add_theta("theta.what_carpet",   brain.what_carpet.layer, brain.what_carpet.params.base_theta);
        add_theta("theta.vis_it_vwfa",   brain.vis_hier.it_vwfa,  brain.vis_hier.p_it.base_theta);
        add_theta("theta.hemi_L_l23",    brain.hemi_L.l23,        brain.hemi_L.p_l23.base_theta);
        add_theta("theta.hemi_R_l23",    brain.hemi_R.l23,        brain.hemi_R.p_l23.base_theta);
        add_theta("theta.lang_wernicke", brain.lang.wernicke,     brain.lang.p_wern.base_theta);
        add_theta("theta.lang_ba44",     brain.lang.ba44,         brain.lang.p_ba44.base_theta);
        add_theta("theta.hipp_ca3",      brain.hipp.ca3,          brain.hipp.p_ca3.base_theta);
        add_theta("theta.pm_tract",      brain.pm_tract,          brain.p_pm.base_theta);
        add_theta("theta.spt_tract",     brain.spt_tract,         brain.p_spt.base_theta);
        for (size_t k = 0; k < brain.nautilus.naut_vis.chambers.size(); ++k) {
            char nm[48];
            std::snprintf(nm, sizeof(nm), "theta.naut_vis_c%zu", k);
            add_theta(nm, brain.nautilus.naut_vis.chambers[k]->ventral,
                      brain.nautilus.naut_vis.chambers[k]->p_ventral.base_theta);
        }
        for (size_t k = 0; k < brain.nautilus.naut_aud.chambers.size(); ++k) {
            char nm[48];
            std::snprintf(nm, sizeof(nm), "theta.naut_aud_c%zu", k);
            add_theta(nm, brain.nautilus.naut_aud.chambers[k]->ventral,
                      brain.nautilus.naut_aud.chambers[k]->p_ventral.base_theta);
        }

        // 3. Key Structured Telemetry Metadata Counters
        add_meta("hipp.ca3_primed_count",        brain.hipp.ca3_primed_count);
        add_meta("hipp.total_encode_ticks",      static_cast<int64_t>(brain.hipp.total_encode_ticks));
        add_meta("hipp.total_swr_ticks",         static_cast<int64_t>(brain.hipp.total_swr_ticks));
        add_meta("hipp.total_ca3_ltp",           static_cast<int64_t>(brain.hipp.total_ca3_ltp));
        add_meta("hipp.ca3_engram_allocs",       static_cast<int64_t>(brain.hipp.ca3_engram_stats.total_engram_allocs));
        add_meta("hipp.ca3_sleep_renorms",       static_cast<int64_t>(brain.hipp.ca3_engram_stats.total_sleep_renorms));
        add_meta("nautilus.total_cross_ltp",     static_cast<int64_t>(brain.nautilus.total_cross_ltp));
        add_meta("nautilus.total_cross_bursts",  static_cast<int64_t>(brain.nautilus.total_cross_bursts));
        add_meta("babble.total_cal_ticks",       static_cast<int64_t>(brain.babble_cal.total_cal_ticks));
        add_meta("babble.total_reaff_sp",        static_cast<int64_t>(brain.babble_cal.total_reaff_sp));
        add_meta("circadian.total_wake_pulses",  static_cast<int64_t>(brain.circadian.total_wake_pulses));
        add_meta("circadian.total_daytime_naps", static_cast<int64_t>(brain.circadian.total_daytime_naps));
        add_meta("circadian.last_overload_q8",   static_cast<int64_t>(brain.circadian.last_overload_q8));
        add_meta("lang.total_wern_spikes",       static_cast<int64_t>(brain.lang.total_wern_spikes));
        add_meta("lang.total_ba44_spikes",       static_cast<int64_t>(brain.lang.total_ba44_spikes));
        add_meta("brain.total_corticotectal",    static_cast<int64_t>(brain.total_corticotectal_binds));
        add_meta("brain.aud_noise_floor_q8",     static_cast<int64_t>(brain.aud_noise_floor_q8));

        snap.header.chunk_count = static_cast<uint32_t>(
            snap.bridges.size() + snap.engrams.size() + snap.meta.size());
        return snap;
    }

    // Apply a loaded SnapshotData back into B4v1Brain (100% bit-exact plastic weights + theta[i] + counters!)
    static bool restore(B4v1Brain& brain, const SnapshotData& snap) noexcept {
        if (std::memcmp(snap.header.magic, "B4SNAP01", 8) != 0 || snap.header.version != 1) {
            return false;
        }
        auto load_cassini = [&](const char* name, auto& br) -> bool {
            const auto* c = snap.find_bridge(name);
            if (!c || c->type != SnapChunkType::CassiniPair) return false;
            if (c->count_a != br.ab_w.size() || c->count_b != br.ba_w.size()) return false;
            if (c->weights.size() != static_cast<size_t>(c->count_a) + c->count_b) return false;
            std::memcpy(br.ab_w.data(), c->weights.data(), c->count_a);
            std::memcpy(br.ba_w.data(), c->weights.data() + c->count_a, c->count_b);
            br.ltp_events = c->ltp_events;
            return true;
        };

        auto load_vec_u8 = [&](const char* name, std::vector<uint8_t>& v, uint64_t& ltp) -> bool {
            const auto* c = snap.find_bridge(name);
            if (!c || c->type != SnapChunkType::WeightVecU8) return false;
            if (c->weights.size() != v.size()) return false;
            std::memcpy(v.data(), c->weights.data(), v.size());
            ltp = c->ltp_events;
            return true;
        };

        auto load_nautilus_spiral = [&](const char* prefix, NautilusSpiralV1& ns) -> bool {
            if (const auto* c = snap.find_bridge(std::string(prefix) + ".ff_links")) {
                size_t pos = 0;
                for (auto& lk : ns.ff_links) {
                    if (pos + lk.w0_q8.size() + lk.w1_q8.size() > c->weights.size()) return false;
                    std::memcpy(lk.w0_q8.data(), c->weights.data() + pos, lk.w0_q8.size());
                    pos += lk.w0_q8.size();
                    std::memcpy(lk.w1_q8.data(), c->weights.data() + pos, lk.w1_q8.size());
                    pos += lk.w1_q8.size();
                }
                ns.total_plastic_ltp = c->ltp_events;
            }
            if (const auto* c = snap.find_bridge(std::string(prefix) + ".fb_pred")) {
                size_t pos = 0;
                for (auto& lk : ns.fb_links) {
                    if (pos + lk.pred_w0_q8.size() + lk.pred_w1_q8.size() > c->weights.size()) return false;
                    std::memcpy(lk.pred_w0_q8.data(), c->weights.data() + pos, lk.pred_w0_q8.size());
                    pos += lk.pred_w0_q8.size();
                    std::memcpy(lk.pred_w1_q8.data(), c->weights.data() + pos, lk.pred_w1_q8.size());
                    pos += lk.pred_w1_q8.size();
                }
                ns.total_pred_ltp = c->ltp_events;
            }
            if (const auto* c = snap.find_bridge(std::string(prefix) + ".seq_links")) {
                size_t pos = 0;
                for (auto& sl : ns.seq_links) {
                    if (pos + sl.w_q8.size() > c->weights.size()) return false;
                    std::memcpy(sl.w_q8.data(), c->weights.data() + pos, sl.w_q8.size());
                    pos += sl.w_q8.size();
                }
                ns.total_seq_ltp = c->ltp_events;
            }
            return true;
        };

        auto load_theta = [&](const char* name, RetinotopicLayer& layer) -> bool {
            const auto* e = snap.find_engram(name);
            if (!e || e->theta.size() != layer.count) return false;
            std::memcpy(layer.theta.data(), e->theta.data(), layer.count * sizeof(int16_t));
            return true;
        };

        bool ok = true;
        ok = ok && load_cassini("neocortex.vis_what",        brain.vis_what_bridge);
        ok = ok && load_cassini("neocortex.aud_what",        brain.aud_what_bridge);
        ok = ok && load_cassini("neocortex.src_what",        brain.src_what_bridge);
        ok = ok && load_cassini("neocortex.aud_l2_what",     brain.aud_l2_what_bridge);
        if (snap.find_bridge("neocortex.vhelix_aud")) {
            ok = ok && load_cassini("neocortex.vhelix_aud",  brain.vhelix_aud_bridge);
        }
        ok = ok && load_cassini("callosum.bridge",           brain.callosum.bridge);
        ok = ok && load_cassini("neocortex6l.macro_assoc",   brain.neocortex.macro_assoc);
        ok = ok && load_cassini("neocortex6l.it_macro",      brain.neocortex.it_macro);
        ok = ok && load_cassini("neocortex6l.what_macro",    brain.neocortex.what_macro);
        ok = ok && load_cassini("neocortex6l.wern_macro",    brain.neocortex.wern_macro);
        ok = ok && load_cassini("neocortex6l.ba44_macro",    brain.neocortex.ba44_macro);
        ok = ok && load_cassini("sys2.fam_bridge",           brain.sys2.fam_bridge);
        ok = ok && load_cassini("vis_hier.v4_it_bridge",     brain.vis_hier.v4_it_bridge);
        ok = ok && load_cassini("lang.aud_to_wern",          brain.lang.aud_to_wern);
        ok = ok && load_cassini("lang.wern_seq",             brain.lang.wern_seq);
        ok = ok && load_cassini("lang.cue_to_ba44",          brain.lang.cue_to_ba44);
        ok = ok && load_cassini("lang.ba44_seq",             brain.lang.ba44_seq);
        ok = ok && load_cassini("hipp.ec_to_ca3",            brain.hipp.ec_to_ca3);
        ok = ok && load_cassini("hipp.ca3_rec",              brain.hipp.ca3_rec);
        ok = ok && load_cassini("hipp.ca3_to_ca1v",          brain.hipp.ca3_to_ca1v);
        ok = ok && load_cassini("hipp.ca3_to_ca1a",          brain.hipp.ca3_to_ca1a);
        ok = ok && load_cassini("nautilus.siph_89",          brain.nautilus.siph_89);
        ok = ok && load_cassini("nautilus.siph_144",         brain.nautilus.siph_144);
        ok = ok && load_cassini("nautilus.siph_233",         brain.nautilus.siph_233);
        ok = ok && load_nautilus_spiral("nautilus.vis",      brain.nautilus.naut_vis);
        ok = ok && load_nautilus_spiral("nautilus.aud",      brain.nautilus.naut_aud);
        ok = ok && load_vec_u8("motor.motor_seq",            brain.motor_seq.w_q8, brain.motor_seq.seq_ltp);
        ok = ok && load_cassini("babble.aud_to_motor_cal",   brain.babble_cal.aud_to_motor_cal);

        ok = ok && load_theta("theta.what_carpet",   brain.what_carpet.layer);
        ok = ok && load_theta("theta.vis_it_vwfa",   brain.vis_hier.it_vwfa);
        ok = ok && load_theta("theta.hemi_L_l23",    brain.hemi_L.l23);
        ok = ok && load_theta("theta.hemi_R_l23",    brain.hemi_R.l23);
        ok = ok && load_theta("theta.lang_wernicke", brain.lang.wernicke);
        ok = ok && load_theta("theta.lang_ba44",     brain.lang.ba44);
        ok = ok && load_theta("theta.hipp_ca3",      brain.hipp.ca3);
        ok = ok && load_theta("theta.pm_tract",      brain.pm_tract);
        ok = ok && load_theta("theta.spt_tract",     brain.spt_tract);
        for (size_t k = 0; k < brain.nautilus.naut_vis.chambers.size(); ++k) {
            char nm[48];
            std::snprintf(nm, sizeof(nm), "theta.naut_vis_c%zu", k);
            ok = ok && load_theta(nm, brain.nautilus.naut_vis.chambers[k]->ventral);
        }
        for (size_t k = 0; k < brain.nautilus.naut_aud.chambers.size(); ++k) {
            char nm[48];
            std::snprintf(nm, sizeof(nm), "theta.naut_aud_c%zu", k);
            ok = ok && load_theta(nm, brain.nautilus.naut_aud.chambers[k]->ventral);
        }

        if (!ok) return false;

        // Restore cumulative telemetry counters (keeps biological sleep state cleanly awake/calm!)
        brain.tick_count                               = snap.header.tick_count;
        brain.total_sc_binds                           = snap.header.total_sc_binds;
        brain.circadian.total_sleep_entries            = snap.header.total_sleep_entries;
        brain.circadian.total_sleep_ticks              = snap.header.total_sleep_ticks;
        brain.hipp.total_swr_events                    = snap.header.total_swr_events;
        brain.total_sleep_consol_ltp                   = snap.header.total_sleep_consol_ltp;
        brain.circadian.engram_stats.total_engram_allocs = snap.header.total_engram_allocs;
        brain.circadian.engram_stats.total_sleep_renorms = snap.header.total_sleep_renorms;
        brain.circadian.adenosine_q16                  = snap.header.adenosine_q16;

        int64_t mv = 0;
        if (snap.find_meta("hipp.ca3_primed_count", mv))       brain.hipp.ca3_primed_count = static_cast<int32_t>(mv);
        if (snap.find_meta("hipp.total_encode_ticks", mv))     brain.hipp.total_encode_ticks = static_cast<uint64_t>(mv);
        if (snap.find_meta("hipp.total_swr_ticks", mv))        brain.hipp.total_swr_ticks = static_cast<uint64_t>(mv);
        if (snap.find_meta("hipp.total_ca3_ltp", mv))          brain.hipp.total_ca3_ltp = static_cast<uint64_t>(mv);
        if (snap.find_meta("hipp.ca3_engram_allocs", mv))      brain.hipp.ca3_engram_stats.total_engram_allocs = static_cast<uint64_t>(mv);
        if (snap.find_meta("hipp.ca3_sleep_renorms", mv))      brain.hipp.ca3_engram_stats.total_sleep_renorms = static_cast<uint64_t>(mv);
        if (snap.find_meta("nautilus.total_cross_ltp", mv))    brain.nautilus.total_cross_ltp = static_cast<uint64_t>(mv);
        if (snap.find_meta("nautilus.total_cross_bursts", mv)) brain.nautilus.total_cross_bursts = static_cast<uint64_t>(mv);
        if (snap.find_meta("babble.total_cal_ticks", mv))      brain.babble_cal.total_cal_ticks = static_cast<uint64_t>(mv);
        if (snap.find_meta("babble.total_reaff_sp", mv))       brain.babble_cal.total_reaff_sp = static_cast<uint64_t>(mv);
        if (snap.find_meta("circadian.total_wake_pulses", mv))  brain.circadian.total_wake_pulses = static_cast<uint64_t>(mv);
        if (snap.find_meta("circadian.total_daytime_naps", mv)) brain.circadian.total_daytime_naps = static_cast<uint64_t>(mv);
        if (snap.find_meta("circadian.last_overload_q8", mv))   brain.circadian.last_overload_q8 = static_cast<int32_t>(mv);
        if (snap.find_meta("lang.total_wern_spikes", mv))      brain.lang.total_wern_spikes = static_cast<uint64_t>(mv);
        if (snap.find_meta("lang.total_ba44_spikes", mv))      brain.lang.total_ba44_spikes = static_cast<uint64_t>(mv);
        if (snap.find_meta("brain.total_corticotectal", mv))   brain.total_corticotectal_binds = static_cast<uint64_t>(mv);
        if (snap.find_meta("brain.aud_noise_floor_q8", mv))    brain.aud_noise_floor_q8 = static_cast<int32_t>(mv);
        return true;
    }

    // Write structured binary `.b4snap` file with exact FNV-1a 64-bit integrity checksum
    static bool write_binary(const SnapshotData& snap, const std::string& b4snap_path) {
        std::vector<uint8_t> payload;
        payload.reserve(512 * 1024);

        auto push_bytes = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            payload.insert(payload.end(), b, b + n);
        };

        auto make_ch = [&](SnapChunkType type, const std::string& name,
                           uint32_t payload_bytes, uint32_t ca, uint32_t cb, uint64_t aux) {
            SnapChunkHeader ch{};
            ch.type          = static_cast<uint16_t>(type);
            ch.flags         = 0;
            ch.payload_bytes = payload_bytes;
            const size_t nlen = std::min(name.size(), sizeof(ch.name) - 1);
            std::memcpy(ch.name, name.data(), nlen);
            ch.name[nlen] = '\0';
            ch.count_a       = ca;
            ch.count_b       = cb;
            ch.aux_u64       = aux;
            return ch;
        };

        for (const auto& b : snap.bridges) {
            auto ch = make_ch(b.type, b.name, static_cast<uint32_t>(b.weights.size()),
                              b.count_a, b.count_b, b.ltp_events);
            push_bytes(&ch, sizeof(ch));
            if (!b.weights.empty()) push_bytes(b.weights.data(), b.weights.size());
        }
        for (const auto& e : snap.engrams) {
            uint32_t nbytes = static_cast<uint32_t>(e.theta.size() * sizeof(int16_t));
            auto ch = make_ch(SnapChunkType::ThetaI16, e.name, nbytes,
                              static_cast<uint32_t>(e.theta.size()),
                              static_cast<uint32_t>(static_cast<uint16_t>(e.base_theta)), 0);
            push_bytes(&ch, sizeof(ch));
            if (nbytes > 0) push_bytes(e.theta.data(), nbytes);
        }
        for (const auto& m : snap.meta) {
            auto ch = make_ch(SnapChunkType::MetaI64, m.name, 0, 0, 0,
                              static_cast<uint64_t>(m.value));
            push_bytes(&ch, sizeof(ch));
        }

        SnapFileHeader hdr = snap.header;
        hdr.chunk_count   = static_cast<uint32_t>(snap.bridges.size() + snap.engrams.size() + snap.meta.size());
        hdr.payload_fnv64 = fnv1a_update(kFnvOffset, payload.data(), payload.size());

        std::ofstream ofs(b4snap_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        return ofs.good();
    }

    // Read & verify `.b4snap` binary file (validates magic, version, and FNV-1a 64-bit checksum!)
    static bool read_binary(const std::string& b4snap_path, SnapshotData& out_snap) {
        out_snap = SnapshotData{};
        std::ifstream ifs(b4snap_path, std::ios::binary);
        if (!ifs) return false;

        SnapFileHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || std::memcmp(hdr.magic, "B4SNAP01", 8) != 0 || hdr.version != 1) return false;

        std::vector<uint8_t> payload((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());
        uint64_t chk = fnv1a_update(kFnvOffset, payload.data(), payload.size());
        if (chk != hdr.payload_fnv64) return false;

        out_snap.header = hdr;
        size_t pos = 0;
        for (uint32_t c = 0; c < hdr.chunk_count; ++c) {
            if (pos + sizeof(SnapChunkHeader) > payload.size()) return false;
            SnapChunkHeader ch{};
            std::memcpy(&ch, payload.data() + pos, sizeof(ch));
            pos += sizeof(ch);
            if (pos + ch.payload_bytes > payload.size()) return false;

            char nm_buf[49]{};
            std::memcpy(nm_buf, ch.name, sizeof(ch.name));
            std::string nm(nm_buf);
            const auto ctype = static_cast<SnapChunkType>(ch.type);

            if (ctype == SnapChunkType::CassiniPair || ctype == SnapChunkType::WeightVecU8) {
                SnapBridgeChunk b{};
                b.name       = std::move(nm);
                b.type       = ctype;
                b.count_a    = ch.count_a;
                b.count_b    = ch.count_b;
                b.ltp_events = ch.aux_u64;
                b.weights.resize(ch.payload_bytes);
                if (ch.payload_bytes > 0) std::memcpy(b.weights.data(), payload.data() + pos, ch.payload_bytes);
                out_snap.bridges.push_back(std::move(b));
            } else if (ctype == SnapChunkType::ThetaI16) {
                if (ch.payload_bytes != ch.count_a * sizeof(int16_t)) return false;
                SnapThetaChunk e{};
                e.name       = std::move(nm);
                e.base_theta = static_cast<int16_t>(static_cast<uint16_t>(ch.count_b));
                e.theta.resize(ch.count_a);
                if (ch.payload_bytes > 0) std::memcpy(e.theta.data(), payload.data() + pos, ch.payload_bytes);
                out_snap.engrams.push_back(std::move(e));
            } else if (ctype == SnapChunkType::MetaI64) {
                out_snap.meta.push_back(SnapMetaEntry{ std::move(nm), static_cast<int64_t>(ch.aux_u64) });
            }
            pos += ch.payload_bytes;
        }
        return true;
    }

    // Write structured human-readable JSON report alongside `.b4snap` for external inspection / plotting
    static bool write_json_report(const SnapshotData& snap, const std::string& json_path) {
        FILE* f = std::fopen(json_path.c_str(), "wb");
        if (!f) return false;

        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"format\": \"B4SNAP01\",\n");
        std::fprintf(f, "  \"header\": {\n");
        std::fprintf(f, "    \"tick_count\": %llu,\n",             static_cast<unsigned long long>(snap.header.tick_count));
        std::fprintf(f, "    \"seconds\": %.3f,\n",                static_cast<double>(snap.header.tick_count) * 0.001);
        std::fprintf(f, "    \"total_neurons\": %llu,\n",          static_cast<unsigned long long>(snap.header.total_neurons));
        std::fprintf(f, "    \"total_synapses\": %llu,\n",         static_cast<unsigned long long>(snap.header.total_synapses));
        std::fprintf(f, "    \"total_sc_binds\": %llu,\n",         static_cast<unsigned long long>(snap.header.total_sc_binds));
        std::fprintf(f, "    \"is_sleeping\": %s,\n",              snap.header.is_sleeping ? "true" : "false");
        std::fprintf(f, "    \"adenosine_q16\": %d,\n",            snap.header.adenosine_q16);
        std::fprintf(f, "    \"total_sleep_entries\": %llu,\n",    static_cast<unsigned long long>(snap.header.total_sleep_entries));
        std::fprintf(f, "    \"total_sleep_ticks\": %llu,\n",      static_cast<unsigned long long>(snap.header.total_sleep_ticks));
        std::fprintf(f, "    \"total_swr_events\": %llu,\n",       static_cast<unsigned long long>(snap.header.total_swr_events));
        std::fprintf(f, "    \"total_sleep_consol_ltp\": %llu,\n", static_cast<unsigned long long>(snap.header.total_sleep_consol_ltp));
        std::fprintf(f, "    \"total_engram_allocs\": %llu,\n",    static_cast<unsigned long long>(snap.header.total_engram_allocs));
        std::fprintf(f, "    \"total_sleep_renorms\": %llu,\n",    static_cast<unsigned long long>(snap.header.total_sleep_renorms));
        std::fprintf(f, "    \"timestamp_unix\": %llu\n",          static_cast<unsigned long long>(snap.header.timestamp_unix));
        std::fprintf(f, "  },\n");

        std::fprintf(f, "  \"meta\": {\n");
        for (size_t i = 0; i < snap.meta.size(); ++i) {
            std::fprintf(f, "    \"%s\": %lld%s\n",
                         snap.meta[i].name.c_str(),
                         static_cast<long long>(snap.meta[i].value),
                         (i + 1 < snap.meta.size()) ? "," : "");
        }
        std::fprintf(f, "  },\n");

        std::fprintf(f, "  \"bridges\": [\n");
        for (size_t i = 0; i < snap.bridges.size(); ++i) {
            const auto& b = snap.bridges[i];
            const auto  s = compute_bridge_stats(b);
            std::fprintf(f, "    {\"name\": \"%s\", \"synapses\": %zu, \"ltp\": %llu, \"mean_w\": %.3f, \"min_w\": %u, \"max_w\": %u, "
                            "\"learned_gt40\": %zu, \"strong_ge128\": %zu, \"sat_ge220\": %zu, "
                            "\"hist8\": [%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu]}%s\n",
                         b.name.c_str(), s.synapses, static_cast<unsigned long long>(s.ltp_events),
                         s.mean_w, static_cast<unsigned>(s.min_w), static_cast<unsigned>(s.max_w),
                         s.learned_gt40, s.strong_ge128, s.saturated_ge220,
                         s.hist8[0], s.hist8[1], s.hist8[2], s.hist8[3],
                         s.hist8[4], s.hist8[5], s.hist8[6], s.hist8[7],
                         (i + 1 < snap.bridges.size()) ? "," : "");
        }
        std::fprintf(f, "  ],\n");

        std::fprintf(f, "  \"engrams\": [\n");
        for (size_t i = 0; i < snap.engrams.size(); ++i) {
            const auto& e = snap.engrams[i];
            const auto  s = compute_engram_stats(e);
            std::fprintf(f, "    {\"name\": \"%s\", \"neurons\": %zu, \"base_theta\": %d, \"min_theta\": %d, \"max_theta\": %d, "
                            "\"primed_ge4\": %zu, \"deep_ge12\": %zu, \"raised_ge4\": %zu, \"mean_drop\": %.3f, \"top_primed\": [",
                         e.name.c_str(), s.neurons, static_cast<int>(s.base_theta),
                         static_cast<int>(s.min_theta), static_cast<int>(s.max_theta),
                         s.primed_ge4, s.deep_ge12, s.raised_ge4, s.mean_drop);
            for (size_t k = 0; k < s.top_primed.size(); ++k) {
                std::fprintf(f, "[%d,%d]%s", s.top_primed[k].first, s.top_primed[k].second,
                             (k + 1 < s.top_primed.size()) ? "," : "");
            }
            std::fprintf(f, "]}%s\n", (i + 1 < snap.engrams.size()) ? "," : "");
        }
        std::fprintf(f, "  ]\n");
        std::fprintf(f, "}\n");
        std::fclose(f);
        return true;
    }

    // Convenience: capture + write `<base_path>.b4snap` AND `<base_path>.json`
    static bool save_snapshot(const B4v1Brain& brain, const std::string& base_path) {
        SnapshotData snap = capture(brain);
        std::string bin_path  = base_path;
        std::string json_path = base_path;
        if (bin_path.size() >= 7 && bin_path.compare(bin_path.size() - 7, 7, ".b4snap") == 0) {
            json_path = bin_path.substr(0, bin_path.size() - 7) + ".json";
        } else {
            bin_path  += ".b4snap";
            json_path += ".json";
        }
        return write_binary(snap, bin_path) && write_json_report(snap, json_path);
    }

    // Convenience: read `.b4snap` + restore directly into `brain`
    static bool load_snapshot(B4v1Brain& brain, const std::string& b4snap_path) {
        SnapshotData snap{};
        if (!read_binary(b4snap_path, snap)) return false;
        return restore(brain, snap);
    }

    // Exact structural diff between two snapshots (e.g. Pre-Sleep vs. Post-Sleep!)
    static SnapshotDiffReport diff(const SnapshotData& before, const SnapshotData& after) {
        SnapshotDiffReport r{};
        r.valid                  = true;
        r.delta_ticks            = static_cast<int64_t>(after.header.tick_count) - static_cast<int64_t>(before.header.tick_count);
        r.delta_sc_binds         = static_cast<int64_t>(after.header.total_sc_binds) - static_cast<int64_t>(before.header.total_sc_binds);
        r.delta_sleep_entries    = static_cast<int64_t>(after.header.total_sleep_entries) - static_cast<int64_t>(before.header.total_sleep_entries);
        r.delta_sleep_ticks      = static_cast<int64_t>(after.header.total_sleep_ticks) - static_cast<int64_t>(before.header.total_sleep_ticks);
        r.delta_swr_events       = static_cast<int64_t>(after.header.total_swr_events) - static_cast<int64_t>(before.header.total_swr_events);
        r.delta_sleep_consol_ltp = static_cast<int64_t>(after.header.total_sleep_consol_ltp) - static_cast<int64_t>(before.header.total_sleep_consol_ltp);
        r.delta_engram_allocs    = static_cast<int64_t>(after.header.total_engram_allocs) - static_cast<int64_t>(before.header.total_engram_allocs);
        r.delta_sleep_renorms    = static_cast<int64_t>(after.header.total_sleep_renorms) - static_cast<int64_t>(before.header.total_sleep_renorms);
        r.delta_adenosine_q16    = static_cast<int64_t>(after.header.adenosine_q16) - static_cast<int64_t>(before.header.adenosine_q16);

        for (const auto& ba : after.bridges) {
            const auto* bb = before.find_bridge(ba.name);
            if (!bb || bb->weights.size() != ba.weights.size()) continue;

            BridgeDiff d{};
            d.name     = ba.name;
            d.synapses = ba.weights.size();
            d.delta_ltp = static_cast<int64_t>(ba.ltp_events) - static_cast<int64_t>(bb->ltp_events);

            uint64_t sum0 = 0, sum1 = 0;
            double dot = 0.0, n0 = 0.0, n1 = 0.0;
            for (size_t i = 0; i < d.synapses; ++i) {
                const int32_t w0 = bb->weights[i];
                const int32_t w1 = ba.weights[i];
                const int32_t dw = w1 - w0;
                sum0 += static_cast<uint64_t>(w0);
                sum1 += static_cast<uint64_t>(w1);
                dot += static_cast<double>(w0) * static_cast<double>(w1);
                n0  += static_cast<double>(w0) * static_cast<double>(w0);
                n1  += static_cast<double>(w1) * static_cast<double>(w1);
                if (w0 > 40)  ++d.learned_before;
                if (w1 > 40)  ++d.learned_after;
                if (w0 >= 128) ++d.strong_before;
                if (w1 >= 128) ++d.strong_after;
                if (dw > 0) {
                    ++d.syn_up;
                    d.sum_abs_delta += static_cast<uint64_t>(dw);
                    if (dw > d.max_up) d.max_up = dw;
                    if (i < ba.count_a) ++d.ab_up; else ++d.ba_up;
                } else if (dw < 0) {
                    ++d.syn_dn;
                    d.sum_abs_delta += static_cast<uint64_t>(-dw);
                    if (-dw > d.max_dn) d.max_dn = -dw;
                    if (i < ba.count_a) ++d.ab_dn; else ++d.ba_dn;
                }
            }
            d.delta_learned = static_cast<int64_t>(d.learned_after) - static_cast<int64_t>(d.learned_before);
            d.delta_strong  = static_cast<int64_t>(d.strong_after)  - static_cast<int64_t>(d.strong_before);
            d.mean_w_before = d.synapses ? (static_cast<double>(sum0) / static_cast<double>(d.synapses)) : 0.0;
            d.mean_w_after  = d.synapses ? (static_cast<double>(sum1) / static_cast<double>(d.synapses)) : 0.0;
            d.delta_mean_w  = d.mean_w_after - d.mean_w_before;
            d.cos_sim       = (n0 > 0.0 && n1 > 0.0) ? (dot / std::sqrt(n0 * n1)) : 1.0;

            r.total_syn_up        += d.syn_up;
            r.total_syn_dn        += d.syn_dn;
            r.total_delta_learned += d.delta_learned;
            r.total_delta_strong  += d.delta_strong;
            r.bridges.push_back(std::move(d));
        }

        for (const auto& ea : after.engrams) {
            const auto* eb = before.find_engram(ea.name);
            if (!eb || eb->theta.size() != ea.theta.size()) continue;

            EngramDiff d{};
            d.name       = ea.name;
            d.neurons    = ea.theta.size();
            d.base_theta = ea.base_theta;
            int64_t sd0 = 0, sd1 = 0;
            std::vector<std::pair<int, int>> chg;
            for (size_t i = 0; i < d.neurons; ++i) {
                const int t0 = eb->theta[i];
                const int t1 = ea.theta[i];
                const int dt = t1 - t0;
                const int drop0 = static_cast<int>(eb->base_theta) - t0;
                const int drop1 = static_cast<int>(ea.base_theta) - t1;
                sd0 += drop0;
                sd1 += drop1;
                if (drop0 >= 4) ++d.primed_before;
                if (drop1 >= 4) ++d.primed_after;
                if (dt < 0) {
                    ++d.alloc_dn;
                    d.sum_abs_dtheta += (-dt);
                    chg.emplace_back(static_cast<int>(i), dt);
                } else if (dt > 0) {
                    ++d.renorm_up;
                    d.sum_abs_dtheta += dt;
                    chg.emplace_back(static_cast<int>(i), dt);
                }
            }
            std::sort(chg.begin(), chg.end(), [](const auto& a, const auto& b) {
                int ma = std::abs(a.second), mb = std::abs(b.second);
                return (ma != mb) ? (ma > mb) : (a.first < b.first);
            });
            if (chg.size() > 6) chg.resize(6);
            d.delta_primed     = static_cast<int64_t>(d.primed_after) - static_cast<int64_t>(d.primed_before);
            d.mean_drop_before = d.neurons ? (static_cast<double>(sd0) / static_cast<double>(d.neurons)) : 0.0;
            d.mean_drop_after  = d.neurons ? (static_cast<double>(sd1) / static_cast<double>(d.neurons)) : 0.0;
            d.delta_mean_drop  = d.mean_drop_after - d.mean_drop_before;
            d.top_changes      = std::move(chg);

            r.total_theta_alloc_dn  += d.alloc_dn;
            r.total_theta_renorm_up += d.renorm_up;
            r.engrams.push_back(std::move(d));
        }

        for (const auto& ma : after.meta) {
            int64_t v0 = 0;
            if (before.find_meta(ma.name, v0)) {
                r.meta_deltas.emplace_back(ma.name, ma.value - v0);
            }
        }
        return r;
    }

    static SnapshotDiffReport diff_files(const std::string& path_before, const std::string& path_after) {
        SnapshotData sb{}, sa{};
        if (!read_binary(path_before, sb) || !read_binary(path_after, sa)) {
            return SnapshotDiffReport{};
        }
        return diff(sb, sa);
    }

    // Pretty-print single snapshot report to FILE* (stdout)
    static void print_summary(const SnapshotData& snap, FILE* out = stdout) {
        std::fprintf(out, "======================================================================================\n");
        std::fprintf(out, "  B4 v1.0 STRUCTURED BRAIN SNAPSHOT (B4SNAP01)\n");
        std::fprintf(out, "======================================================================================\n");
        std::fprintf(out, "  Time: %.3f s (%llu ticks) | State: %s | Adenosine: %d/65535\n",
                     static_cast<double>(snap.header.tick_count) * 0.001,
                     static_cast<unsigned long long>(snap.header.tick_count),
                     snap.header.is_sleeping ? "SLEEP" : "WAKE",
                     snap.header.adenosine_q16);
        std::fprintf(out, "  Core: %llu neurons | %llu plastic synapses | SC binds: %llu\n",
                     static_cast<unsigned long long>(snap.header.total_neurons),
                     static_cast<unsigned long long>(snap.header.total_synapses),
                     static_cast<unsigned long long>(snap.header.total_sc_binds));
        std::fprintf(out, "  Sleep/Consolidation: entries=%llu sleep_s=%.2f SWR=%llu ConsolLTP=%llu | Engram(alloc=%llu SHY=%llu)\n",
                     static_cast<unsigned long long>(snap.header.total_sleep_entries),
                     static_cast<double>(snap.header.total_sleep_ticks) * 0.001,
                     static_cast<unsigned long long>(snap.header.total_swr_events),
                     static_cast<unsigned long long>(snap.header.total_sleep_consol_ltp),
                     static_cast<unsigned long long>(snap.header.total_engram_allocs),
                     static_cast<unsigned long long>(snap.header.total_sleep_renorms));
        std::fprintf(out, "\n  %-26s %8s %10s %7s %7s %8s %8s\n",
                     "PLASTIC BRIDGE", "SYNAPSES", "LTP_EVT", "MEAN_W", "MAX_W", "W>40", "W>=128");
        std::fprintf(out, "  ------------------------------------------------------------------------------------\n");
        for (const auto& b : snap.bridges) {
            const auto s = compute_bridge_stats(b);
            std::fprintf(out, "  %-26s %8zu %10llu %7.2f %7u %8zu %8zu\n",
                         b.name.c_str(), s.synapses,
                         static_cast<unsigned long long>(s.ltp_events),
                         s.mean_w, static_cast<unsigned>(s.max_w),
                         s.learned_gt40, s.strong_ge128);
        }
        std::fprintf(out, "\n  %-26s %8s %6s %7s %7s %8s %9s\n",
                     "LEVEL-3 ENGRAM (theta[i])", "NEURONS", "BASE", "MIN_TH", "PRIMED", "DEEP>=12", "MEAN_DROP");
        std::fprintf(out, "  ------------------------------------------------------------------------------------\n");
        for (const auto& e : snap.engrams) {
            const auto s = compute_engram_stats(e);
            std::fprintf(out, "  %-26s %8zu %6d %7d %7zu %8zu %+9.3f\n",
                         e.name.c_str(), s.neurons, static_cast<int>(s.base_theta),
                         static_cast<int>(s.min_theta), s.primed_ge4, s.deep_ge12, s.mean_drop);
        }
        std::fprintf(out, "======================================================================================\n");
    }

    // Pretty-print quantitative before/after diff table (e.g., Pre-Sleep vs. Post-Sleep!)
    static void print_diff(const SnapshotDiffReport& r, FILE* out = stdout) {
        std::fprintf(out, "=================================================================================================\n");
        std::fprintf(out, "  B4 v1.0 STRUCTURED DIFFERENTIAL REPORT (BEFORE -> AFTER)\n");
        std::fprintf(out, "=================================================================================================\n");
        std::fprintf(out, "  Delta Time : %+.3f s (%+lld ticks) | Delta SC binds: %+lld | Delta Adenosine: %+lld\n",
                     static_cast<double>(r.delta_ticks) * 0.001,
                     static_cast<long long>(r.delta_ticks),
                     static_cast<long long>(r.delta_sc_binds),
                     static_cast<long long>(r.delta_adenosine_q16));
        std::fprintf(out, "  Delta Sleep: entries=%+lld sleep_s=%+.2f SWR=%+lld ConsolLTP=%+lld | Engram(alloc=%+lld SHY=%+lld)\n",
                     static_cast<long long>(r.delta_sleep_entries),
                     static_cast<double>(r.delta_sleep_ticks) * 0.001,
                     static_cast<long long>(r.delta_swr_events),
                     static_cast<long long>(r.delta_sleep_consol_ltp),
                     static_cast<long long>(r.delta_engram_allocs),
                     static_cast<long long>(r.delta_sleep_renorms));
        std::fprintf(out, "  Totals     : SynUP=%llu SynDN=%llu | d(W>40)=%+lld d(W>=128)=%+lld | Theta(allocDN=%llu SHY_UP=%llu)\n",
                     static_cast<unsigned long long>(r.total_syn_up),
                     static_cast<unsigned long long>(r.total_syn_dn),
                     static_cast<long long>(r.total_delta_learned),
                     static_cast<long long>(r.total_delta_strong),
                     static_cast<unsigned long long>(r.total_theta_alloc_dn),
                     static_cast<unsigned long long>(r.total_theta_renorm_up));

        std::fprintf(out, "\n  %-26s %7s %7s %8s %8s %8s %8s %9s\n",
                     "PLASTIC BRIDGE (CHANGED)", "SYN_UP", "SYN_DN", "d(W>40)", "d(>=128)", "dMEAN_W", "COS_SIM", "dLTP_EVT");
        std::fprintf(out, "  -----------------------------------------------------------------------------------------------\n");
        int shown_b = 0;
        for (const auto& d : r.bridges) {
            if (d.syn_up == 0 && d.syn_dn == 0 && d.delta_ltp == 0) continue;
            ++shown_b;
            std::fprintf(out, "  %-26s %7zu %7zu %+8lld %+8lld %+8.3f %8.4f %+9lld\n",
                         d.name.c_str(), d.syn_up, d.syn_dn,
                         static_cast<long long>(d.delta_learned),
                         static_cast<long long>(d.delta_strong),
                         d.delta_mean_w, d.cos_sim,
                         static_cast<long long>(d.delta_ltp));
        }
        if (shown_b == 0) {
            std::fprintf(out, "  (nici o sinapsa plastica modificata intre cele doua snapshot-uri)\n");
        }

        std::fprintf(out, "\n  %-26s %7s %7s %8s %9s %9s  %s\n",
                     "ENGRAM theta[i] (CHANGED)", "ALLOC_v", "SHY_^", "dPRIMED", "DROP_PRE", "DROP_POST", "TOP_dTHETA");
        std::fprintf(out, "  -----------------------------------------------------------------------------------------------\n");
        int shown_e = 0;
        for (const auto& d : r.engrams) {
            if (d.alloc_dn == 0 && d.renorm_up == 0) continue;
            ++shown_e;
            std::fprintf(out, "  %-26s %7zu %7zu %+8lld %+9.3f %+9.3f  ",
                         d.name.c_str(), d.alloc_dn, d.renorm_up,
                         static_cast<long long>(d.delta_primed),
                         d.mean_drop_before, d.mean_drop_after);
            for (size_t k = 0; k < d.top_changes.size() && k < 4; ++k) {
                std::fprintf(out, "#%d(%+d) ", d.top_changes[k].first, d.top_changes[k].second);
            }
            std::fprintf(out, "\n");
        }
        if (shown_e == 0) {
            std::fprintf(out, "  (nici un prag theta[i] modificat intre cele doua snapshot-uri)\n");
        }

        bool any_meta = false;
        for (const auto& kv : r.meta_deltas) if (kv.second != 0) { any_meta = true; break; }
        if (any_meta) {
            std::fprintf(out, "\n  TELEMETRY DELTAS:\n");
            for (const auto& kv : r.meta_deltas) {
                if (kv.second != 0) {
                    std::fprintf(out, "    %-28s : %+lld\n", kv.first.c_str(), static_cast<long long>(kv.second));
                }
            }
        }
        std::fprintf(out, "=================================================================================================\n");
    }
};

} // namespace b4v1
