// ============================================================================
//  B4 v1.0 | Structured Brain Snapshot Inspector & Differential Analyzer
//
//  Usage:
//    b4_v1_inspect.exe <snap.b4snap>
//        Prints structured table of all plastic bridges, Level-3 theta[i] engrams,
//        and sleep/SWR/consolidation counters.
//
//    b4_v1_inspect.exe <before.b4snap> <after.b4snap> [--json-diff <out.json>]
//        Computes exact synapse-by-synapse & neuron-by-neuron diff (ideal for
//        Pre-Sleep vs. Post-Sleep consolidation & SHY renormalization studies).
// ============================================================================

#include "../core/brain_snapshot.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace b4v1;

static bool write_json_diff(const SnapshotDiffReport& r, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"format\": \"B4SNAP01_DIFF\",\n");
    std::fprintf(f, "  \"summary\": {\n");
    std::fprintf(f, "    \"delta_ticks\": %lld,\n",            static_cast<long long>(r.delta_ticks));
    std::fprintf(f, "    \"delta_seconds\": %.3f,\n",          static_cast<double>(r.delta_ticks) * 0.001);
    std::fprintf(f, "    \"delta_sc_binds\": %lld,\n",         static_cast<long long>(r.delta_sc_binds));
    std::fprintf(f, "    \"delta_sleep_entries\": %lld,\n",    static_cast<long long>(r.delta_sleep_entries));
    std::fprintf(f, "    \"delta_sleep_ticks\": %lld,\n",      static_cast<long long>(r.delta_sleep_ticks));
    std::fprintf(f, "    \"delta_swr_events\": %lld,\n",       static_cast<long long>(r.delta_swr_events));
    std::fprintf(f, "    \"delta_sleep_consol_ltp\": %lld,\n", static_cast<long long>(r.delta_sleep_consol_ltp));
    std::fprintf(f, "    \"delta_engram_allocs\": %lld,\n",    static_cast<long long>(r.delta_engram_allocs));
    std::fprintf(f, "    \"delta_sleep_renorms\": %lld,\n",    static_cast<long long>(r.delta_sleep_renorms));
    std::fprintf(f, "    \"delta_adenosine_q16\": %lld,\n",    static_cast<long long>(r.delta_adenosine_q16));
    std::fprintf(f, "    \"total_syn_up\": %llu,\n",           static_cast<unsigned long long>(r.total_syn_up));
    std::fprintf(f, "    \"total_syn_dn\": %llu,\n",           static_cast<unsigned long long>(r.total_syn_dn));
    std::fprintf(f, "    \"total_delta_learned\": %lld,\n",    static_cast<long long>(r.total_delta_learned));
    std::fprintf(f, "    \"total_delta_strong\": %lld,\n",     static_cast<long long>(r.total_delta_strong));
    std::fprintf(f, "    \"total_theta_alloc_dn\": %llu,\n",   static_cast<unsigned long long>(r.total_theta_alloc_dn));
    std::fprintf(f, "    \"total_theta_renorm_up\": %llu\n",   static_cast<unsigned long long>(r.total_theta_renorm_up));
    std::fprintf(f, "  },\n");

    std::fprintf(f, "  \"bridges\": [\n");
    for (size_t i = 0; i < r.bridges.size(); ++i) {
        const auto& d = r.bridges[i];
        std::fprintf(f, "    {\"name\": \"%s\", \"synapses\": %zu, \"syn_up\": %zu, \"syn_dn\": %zu, "
                        "\"ab_up\": %zu, \"ab_dn\": %zu, \"ba_up\": %zu, \"ba_dn\": %zu, "
                        "\"delta_learned\": %lld, \"delta_strong\": %lld, \"mean_w_before\": %.4f, "
                        "\"mean_w_after\": %.4f, \"delta_mean_w\": %.4f, \"cos_sim\": %.6f, \"delta_ltp\": %lld}%s\n",
                     d.name.c_str(), d.synapses, d.syn_up, d.syn_dn,
                     d.ab_up, d.ab_dn, d.ba_up, d.ba_dn,
                     static_cast<long long>(d.delta_learned), static_cast<long long>(d.delta_strong),
                     d.mean_w_before, d.mean_w_after, d.delta_mean_w, d.cos_sim,
                     static_cast<long long>(d.delta_ltp),
                     (i + 1 < r.bridges.size()) ? "," : "");
    }
    std::fprintf(f, "  ],\n");

    std::fprintf(f, "  \"engrams\": [\n");
    for (size_t i = 0; i < r.engrams.size(); ++i) {
        const auto& d = r.engrams[i];
        std::fprintf(f, "    {\"name\": \"%s\", \"neurons\": %zu, \"base_theta\": %d, "
                        "\"alloc_dn\": %zu, \"renorm_up\": %zu, \"primed_before\": %zu, \"primed_after\": %zu, "
                        "\"delta_primed\": %lld, \"mean_drop_before\": %.4f, \"mean_drop_after\": %.4f}%s\n",
                     d.name.c_str(), d.neurons, static_cast<int>(d.base_theta),
                     d.alloc_dn, d.renorm_up, d.primed_before, d.primed_after,
                     static_cast<long long>(d.delta_primed), d.mean_drop_before, d.mean_drop_after,
                     (i + 1 < r.engrams.size()) ? "," : "");
    }
    std::fprintf(f, "  ]\n");
    std::fprintf(f, "}\n");
    std::fclose(f);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Utilizare:\n");
        std::printf("  b4_v1_inspect.exe <fisier.b4snap>\n");
        std::printf("  b4_v1_inspect.exe <inainte.b4snap> <dupa.b4snap> [--json-diff <out.json>]\n");
        return 1;
    }

    std::string p1 = argv[1];
    std::string p2;
    std::string json_diff_out;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json-diff") == 0 && i + 1 < argc) {
            json_diff_out = argv[++i];
        } else if (p2.empty()) {
            p2 = argv[i];
        }
    }

    if (p2.empty()) {
        SnapshotData snap{};
        if (!BrainSnapshot::read_binary(p1, snap)) {
            std::fprintf(stderr, "[EROARE] Nu pot citi sau valida snapshot-ul: %s\n", p1.c_str());
            return 2;
        }
        BrainSnapshot::print_summary(snap, stdout);
        return 0;
    }

    SnapshotData before{}, after{};
    if (!BrainSnapshot::read_binary(p1, before)) {
        std::fprintf(stderr, "[EROARE] Snapshot 'inainte' invalid: %s\n", p1.c_str());
        return 2;
    }
    if (!BrainSnapshot::read_binary(p2, after)) {
        std::fprintf(stderr, "[EROARE] Snapshot 'dupa' invalid: %s\n", p2.c_str());
        return 2;
    }

    SnapshotDiffReport rep = BrainSnapshot::diff(before, after);
    BrainSnapshot::print_diff(rep, stdout);
    if (!json_diff_out.empty()) {
        if (write_json_diff(rep, json_diff_out)) {
            std::printf("[OK] Diff JSON structurat salvat in: %s\n", json_diff_out.c_str());
        } else {
            std::fprintf(stderr, "[EROARE] Nu pot scrie diff JSON in: %s\n", json_diff_out.c_str());
            return 3;
        }
    }
    return 0;
}
