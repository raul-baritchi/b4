// ============================================================================
//  B4 v1.0 | Complete Unified Multimodal Autonomous Agent (`b4_v1_live.cpp`)
//
//  Unifies ALL verified B4 architectural pillars live on real hardware:
//    - 2x Stereo Cameras (`AsyncCameraBGRA 320x240`, UVC auto-matched)
//        -> FibRetina1597 (Magno + Parvo R-G + Konio B-Y + Stereo Disparity + Looming)
//        -> VisualPyramid1597 (1597->987->610->377->233, T3 Meta-Efference Gamma 40 Hz)
//    - 2x Stereo Microphones (`AsyncHelicalMicWASAPI`, 48 kHz integer)
//        -> HelicalCochlea(233, F_oct=34) + Licklider F0 + Pure-Tone Whistle Detector
//        -> AuditoryBrainstem (CN->SOC ILD->IC 6ms) + AuditoryPyramid233 (233->...->13)
//    - Subcortical & Neocortical Integration:
//        -> SC(89) Dorsal Magno+Near x Audio WHERE coincidence gate (0 noise LTP!)
//        -> Closed-Loop TRN_vis(1597) & TRN_aud(233) w/ real L6 spotlight & 1:1 corollary
//        -> Pulvinar13 (F_7=13) Trans-Thalamic Hub + WHAT(233) Cassini O(N) Sheet
//        -> MotorSeqBridge233 + Spt Turn-Taking (Speech + Whistles!) + Cerebellar Theta Smoother
//    - 1x Speaker (`AsyncNativeVocalWASAPI`, 48 kHz Q14 InverseCochlearVocal + PAG34)
//
//  Interactive Hotkeys (in HUD window):
//    [1] Retina Color   [2] Magno ON/OFF   [3] Parvo R-G   [4] Konio B-Y
//    [B] Toggle PAG34   [M] Toggle Mirror  [L] Toggle LTP  [C] Toggle TRN Corollary
//    [A] Toggle L6 Att  [S] Toggle Saccade [F] Swap L/R    [+/-] Magno Deadband
//    [W] Save Snapshot (.b4snap + .json)   [O] Load Latest Snapshot
//    [R] Reset Brain    [ESC] Quit
//
//  CLI flags:
//    --duration <sec>      Run for N seconds and exit cleanly
//    --headless            Run without Win32 HUD window
//    --no-audio-out        Disable speaker output
//    --load <file.b4snap>  Load structured brain snapshot at startup
// ============================================================================

#include "../../src/camera_mf.hpp"
#include "../brain/b4_v1_brain.hpp"
#include "../core/brain_snapshot.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace b4v1;

static std::atomic<bool> g_quit{false};
static std::atomic<int>  g_cmd_key{0};

static LRESULT CALLBACK live_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_CLOSE || msg == WM_DESTROY) {
        g_quit.store(true, std::memory_order_release);
        PostQuitMessage(0);
        return 0;
    }
    if (msg == WM_KEYDOWN) {
        if (wp == VK_ESCAPE) {
            g_quit.store(true, std::memory_order_release);
            PostQuitMessage(0);
            return 0;
        }
        g_cmd_key.store(static_cast<int>(wp), std::memory_order_release);
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static inline uint32_t mk_rgb(int r, int g, int b) noexcept {
    r = std::clamp(r, 0, 255);
    g = std::clamp(g, 0, 255);
    b = std::clamp(b, 0, 255);
    return (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
}

static inline void put_px(uint32_t* fb, int W, int H, int x, int y, uint32_t c) noexcept {
    if (x >= 0 && x < W && y >= 0 && y < H) fb[y * W + x] = c;
}

static void draw_dot(uint32_t* fb, int W, int H, int cx, int cy, int r, uint32_t c) noexcept {
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            if (dx * dx + dy * dy <= r * r) put_px(fb, W, H, cx + dx, cy + dy, c);
        }
    }
}

static std::string get_snapshots_dir() {
    char exe_path[MAX_PATH]{};
    DWORD n = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
    std::string dir = (n > 0 && n < MAX_PATH) ? std::string(exe_path, n) : std::string(".");
    size_t slash = dir.find_last_of("\\/");
    if (slash != std::string::npos) dir = dir.substr(0, slash);
    // If launched from ...\build\b4_v1_live.exe, place snapshots in sibling ...\snapshots
    if (dir.size() >= 6) {
        std::string tail = dir.substr(dir.size() - 6);
        if (tail == "\\build" || tail == "/build") dir = dir.substr(0, dir.size() - 6);
    }
    std::string sdir = dir + "\\snapshots";
    CreateDirectoryA(sdir.c_str(), nullptr);
    return sdir;
}

static std::string find_latest_snapshot(const std::string& sdir) {
    WIN32_FIND_DATAA fd{};
    HANDLE h = FindFirstFileA((sdir + "\\*.b4snap").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return {};
    std::string best;
    FILETIME best_ft{};
    bool found = false;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        if (!found || CompareFileTime(&fd.ftLastWriteTime, &best_ft) > 0) {
            best_ft = fd.ftLastWriteTime;
            best    = sdir + "\\" + fd.cFileName;
            found   = true;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return best;
}

int main(int argc, char** argv) {
    double      max_duration_s = 0.0;
    bool        headless       = false;
    bool        no_audio_out   = false;
    std::string load_snap_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless") == 0) headless = true;
        else if (std::strcmp(argv[i], "--no-audio-out") == 0) no_audio_out = true;
        else if (std::strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            max_duration_s = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--load") == 0 && i + 1 < argc) {
            load_snap_path = argv[++i];
        }
    }

    std::printf("==========================================================================\n");
    std::printf("  B4 v1.0 UNIFIED LIVE AGENT | Full Dual-Stream + Pyramids + Helix 233\n");
    std::printf("==========================================================================\n");

    b4::CameraMF::init_mf();
    auto cams = b4::CameraMF::enumerate();
    auto mics = enumerate_mics_v1();
    std::printf("[HW] Cameras found: %zu | Microphones found: %zu\n", cams.size(), mics.size());
    for (const auto& c : cams) std::printf("     Cam %d: %s\n", c.index, c.name.c_str());
    for (const auto& m : mics) std::printf("     Mic %d: %s\n", m.index, m.name.c_str());

    constexpr int kCamW = 320, kCamH = 240;
    b4::AsyncCameraBGRA cam0, cam1;
    bool has_cam0 = (!cams.empty())   && cam0.start(0, kCamW, kCamH);
    bool has_cam1 = (cams.size() > 1) && cam1.start(1, kCamW, kCamH);

    AsyncHelicalMicWASAPI mic0, mic1;
    bool has_mic0 = (!mics.empty())   && mic0.start(0);
    bool has_mic1 = (mics.size() > 1) && mic1.start(1);

    AsyncNativeVocalWASAPI speaker;
    bool has_spk = (!no_audio_out) && speaker.start();

    std::printf("[HW] Started: Cam0=%s Cam1=%s (BGRA 320x240) | Mic0=%s Mic1=%s | Speaker=%s\n",
                has_cam0 ? "OK" : "OFF", has_cam1 ? "OK" : "OFF",
                has_mic0 ? "OK" : "OFF", has_mic1 ? "OK" : "OFF",
                has_spk  ? "OK" : "OFF");

    auto brain_ptr = std::make_unique<B4v1Brain>(48000);
    B4v1Brain& brain = *brain_ptr;
    brain.retina.gaze_x = kCamW / 2;
    brain.retina.gaze_y = kCamH / 2;

    std::printf("[B4] Full core: %zu uniform AVX2 neurons | %zu plastic Cassini synapses\n",
                brain.total_neurons(), brain.total_plastic_synapses());
    const std::string snap_dir = get_snapshots_dir();
    std::string snap_banner;
    int snap_banner_ms = 0;
    if (!load_snap_path.empty()) {
        if (BrainSnapshot::load_snapshot(brain, load_snap_path)) {
            std::printf("[SNAP] Loaded successfully from %s (t=%.1fs, SWR=%llu, Cons=%llu)\n",
                        load_snap_path.c_str(),
                        static_cast<double>(brain.tick_count) * 0.001,
                        static_cast<unsigned long long>(brain.hipp.total_swr_events),
                        static_cast<unsigned long long>(brain.total_sleep_consol_ltp));
            snap_banner = "SNAP LOADED";
            snap_banner_ms = 3000;
        } else {
            std::printf("[SNAP] ERROR loading %s - starting fresh.\n", load_snap_path.c_str());
        }
    }
    std::fflush(stdout);

    int  retina_view   = 1;    // 1=Color, 2=Magno, 3=Parvo, 4=Konio
    bool nautilus_view = false; // Toggle with [N] to inspect live 5-chamber Dual Nautilus Spirals!
    bool auto_saccade  = true; // ON by default (toggle with [S] for Dorsal SC + Epistemic FEF saccades!)
    bool swap_lr      = false;
    int  saccade_cd   = 0;
    uint64_t sacc_sc_cnt  = 0;
    uint64_t sacc_fef_cnt = 0;
    int  sacc_last_kind   = 0; // 1 = Dorsal SC motion, 2 = Epistemic FEF curiosity
    int  trail_x[8]{}, trail_y[8]{};
    int  trail_len = 0;
    bool mic_floor_cal = false;

    constexpr int kHudW = 1180, kHudH = 700;
    HWND hwnd = nullptr;
    HFONT hud_font = nullptr;
    std::vector<uint32_t> fb;
    if (!headless) {
        WNDCLASSA wc{};
        wc.lpfnWndProc   = live_wnd_proc;
        wc.hInstance     = GetModuleHandleA(nullptr);
        wc.lpszClassName = "B4v1UnifiedLiveHUD";
        wc.hCursor       = LoadCursor(nullptr, IDC_ARROW);
        RegisterClassA(&wc);
        RECT rc{ 0, 0, kHudW, kHudH };
        AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
        hwnd = CreateWindowA(wc.lpszClassName, "B4 v1.0 - Unified Fibonacci Spiking Agent",
                             WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                             CW_USEDEFAULT, CW_USEDEFAULT,
                             rc.right - rc.left, rc.bottom - rc.top,
                             nullptr, nullptr, wc.hInstance, nullptr);
        hud_font = CreateFontA(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                               ANSI_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                               CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
        fb.assign(static_cast<size_t>(kHudW * kHudH), 0);
    }

    timeBeginPeriod(1);
    auto t_start    = std::chrono::steady_clock::now();
    auto t_next     = t_start;
    auto t_last_hud = t_start;
    auto t_last_log = t_start;
    double ema_us   = 180.0;
    HelicalFrame empty_aud{};

    while (!g_quit.load(std::memory_order_acquire)) {
        auto tick_t0 = std::chrono::steady_clock::now();

        int key = g_cmd_key.exchange(0, std::memory_order_acq_rel);
        if (key == '1') retina_view = 1;
        if (key == '2') retina_view = 2;
        if (key == '3') retina_view = 3;
        if (key == '4') retina_view = 4;
        if (key == 'B') brain.pag.enabled         = !brain.pag.enabled;
        if (key == 'M') brain.enable_mirror       = !brain.enable_mirror;
        if (key == 'L') brain.enable_learning     = !brain.enable_learning;
        if (key == 'C') brain.enable_corollary    = !brain.enable_corollary;
        if (key == 'A') brain.enable_l6_attention = !brain.enable_l6_attention;
        if (key == 'K') brain.callosum.enabled        = !brain.callosum.enabled;
        if (key == 'I') brain.lang.force_inner_speech = !brain.lang.force_inner_speech;
        if (key == 'T') brain.neocortex.use_multicore = !brain.neocortex.use_multicore;
        if (key == 'S') auto_saccade                  = !auto_saccade;
        if (key == 'N') nautilus_view                 = !nautilus_view;
        if (key == 'F') { swap_lr = !swap_lr; brain.retina.notify_saccade_jump(); brain.saccade_hold_ms = 60; }
        if (key == VK_OEM_PLUS || key == VK_ADD)
            brain.retina.magno_deadband = static_cast<int16_t>(std::min(36, brain.retina.magno_deadband + 2));
        if (key == VK_OEM_MINUS || key == VK_SUBTRACT)
            brain.retina.magno_deadband = static_cast<int16_t>(std::max(4, brain.retina.magno_deadband - 2));
        if (key == VK_OEM_6) // ']' -> Louder voice
            brain.vocal.output_gain_q8 = std::min<int32_t>(768, brain.vocal.output_gain_q8 + 64);
        if (key == VK_OEM_4) // '[' -> Softer voice
            brain.vocal.output_gain_q8 = std::max<int32_t>(128, brain.vocal.output_gain_q8 - 64);
        if (key == 'W') {
            SYSTEMTIME st{};
            GetLocalTime(&st);
            char fname[256];
            std::snprintf(fname, sizeof(fname), "%s\\b4_snap_%04u%02u%02u_%02u%02u%02u_t%llus",
                          snap_dir.c_str(),
                          static_cast<unsigned>(st.wYear), static_cast<unsigned>(st.wMonth), static_cast<unsigned>(st.wDay),
                          static_cast<unsigned>(st.wHour), static_cast<unsigned>(st.wMinute), static_cast<unsigned>(st.wSecond),
                          static_cast<unsigned long long>(brain.tick_count / 1000ULL));
            if (BrainSnapshot::save_snapshot(brain, fname)) {
                std::printf("[SNAP] Saved: %s.b4snap (+ .json)\n", fname);
                snap_banner = "SNAP SAVED";
                snap_banner_ms = 3000;
            } else {
                std::printf("[SNAP] ERROR saving %s.b4snap\n", fname);
                snap_banner = "SNAP ERROR";
                snap_banner_ms = 3000;
            }
            std::fflush(stdout);
        }
        if (key == 'O') {
            std::string latest = find_latest_snapshot(snap_dir);
            if (!latest.empty() && BrainSnapshot::load_snapshot(brain, latest)) {
                std::printf("[SNAP] Loaded latest: %s (t=%.1fs, SWR=%llu, Cons=%llu)\n",
                            latest.c_str(),
                            static_cast<double>(brain.tick_count) * 0.001,
                            static_cast<unsigned long long>(brain.hipp.total_swr_events),
                            static_cast<unsigned long long>(brain.total_sleep_consol_ltp));
                snap_banner = "SNAP LOADED";
                snap_banner_ms = 3000;
            } else {
                std::printf("[SNAP] No valid .b4snap found in %s\n", snap_dir.c_str());
                snap_banner = "NO SNAP FOUND";
                snap_banner_ms = 3000;
            }
            std::fflush(stdout);
        }
        if (key == 'R') {
            brain.reset();
            brain.retina.gaze_x = kCamW / 2;
            brain.retina.gaze_y = kCamH / 2;
            sacc_sc_cnt = sacc_fef_cnt = 0;
            trail_len = 0;
            mic_floor_cal = false;
        }

        // 1. Wait-free Stereo BGRA fetch + Stereo Helical Mic fetch
        bool new0 = false, new1 = false;
        const uint8_t* f0 = has_cam0 ? cam0.latest_bgra(&new0) : nullptr;
        const uint8_t* f1 = has_cam1 ? cam1.latest_bgra(&new1) : nullptr;
        const uint8_t* bgra_l = swap_lr ? f1 : f0;
        const uint8_t* bgra_r = swap_lr ? f0 : f1;

        const HelicalFrame& fr0 = has_mic0 ? mic0.acquire_latest() : empty_aud;
        const HelicalFrame& fr1 = has_mic1 ? mic1.acquire_latest() : fr0;
        const HelicalFrame& aud_l = (has_mic1 && swap_lr) ? fr1 : fr0;
        const HelicalFrame& aud_r = (has_mic1 && swap_lr) ? fr0 : fr1;

        // Instant ambient room noise-floor snap on the very first non-zero live mic packet!
        if (!mic_floor_cal && has_mic0 && aud_l.total_rms > 0) {
            brain.aud_noise_floor_q8 = aud_l.total_rms << 8;
            mic_floor_cal = true;
        }

        // 2. Full Unified B4 v1.0 1000 Hz Tick (Dual-Stream BGRA + Full Binaural SOC/IC + Pyramids + Helix!)
        const bool do_disp = (new0 || new1 || (brain.tick_count & 15u) == 0);
        brain.step_tick_bgra_live(bgra_l, bgra_r, kCamW, kCamH, do_disp,
                                  aud_l, aud_r.total_rms, has_mic1, true, has_mic1 ? &aud_r : nullptr);

        // Dorsal Magno + Epistemic FEF Curiosity Saccades (toggle with [S]; pauses calmly during VLPO sleep!)
        if (saccade_cd > 0) --saccade_cd;
        if (auto_saccade && saccade_cd == 0 && !brain.circadian.is_sleeping) {
            auto push_saccade = [&](int nx, int ny, int kind, int cd_ms) {
                int old_x = brain.retina.gaze_x;
                int old_y = brain.retina.gaze_y;
                if (std::abs(nx - old_x) < 4 && std::abs(ny - old_y) < 4) return;
                if (trail_len < 8) {
                    trail_x[trail_len] = old_x;
                    trail_y[trail_len] = old_y;
                    ++trail_len;
                } else {
                    for (int k = 0; k < 7; ++k) { trail_x[k] = trail_x[k + 1]; trail_y[k] = trail_y[k + 1]; }
                    trail_x[7] = old_x; trail_y[7] = old_y;
                }
                brain.retina.gaze_x = nx;
                brain.retina.gaze_y = ny;
                brain.retina.notify_saccade_jump();
                brain.saccade_hold_ms = 60;
                saccade_cd = cd_ms;
                sacc_last_kind = kind;
                if (kind == 1) ++sacc_sc_cnt; else ++sacc_fef_cnt;
            };

            int best_s = -1;
            int16_t bv = 42;
            for (int s = 0; s < B4v1Brain::kSCN; ++s) {
                if (brain.last_sc_vis[s] > bv) { bv = brain.last_sc_vis[s]; best_s = s; }
            }
            // Chromatic / Near Foreground Object Attraction (so gaze snaps to colored balls held in front of cameras
            // rather than drifting to monochrome white door/window edges!)
            int best_col_i = -1;
            int best_col_sc = 88;
            for (int i = 0; i < B4v1Brain::kVisN; i += 4) {
                int c_rg = std::abs(static_cast<int>(brain.retina.cur_rg[0][i]));
                int c_by = std::abs(static_cast<int>(brain.retina.cur_by[0][i]));
                int near_b = (brain.retina.disp_conf[i] > 0 && brain.retina.disp_px[i] >= 8) ? 45 : 0;
                int sc = std::max(c_rg, c_by) + near_b;
                if (sc > best_col_sc && brain.retina.disk.pos_r[i] > 0.16f) {
                    best_col_sc = sc;
                    best_col_i  = i;
                }
            }
            if (best_s >= 0 && brain.retina.sc_disk.pos_r[best_s] > 0.22f) {
                int dx = static_cast<int>(std::lround(brain.retina.sc_disk.pos_x[best_s] * 42.0f));
                int dy = static_cast<int>(std::lround(brain.retina.sc_disk.pos_y[best_s] * 42.0f));
                int nx = std::clamp(brain.retina.gaze_x + dx, 72, kCamW - 72);
                int ny = std::clamp(brain.retina.gaze_y + dy, 60, kCamH - 60);
                push_saccade(nx, ny, 1, 210);
            } else if (best_col_i >= 0) {
                int dx = static_cast<int>(std::lround(brain.retina.fov_x[best_col_i] * 38.0f));
                int dy = static_cast<int>(std::lround(brain.retina.fov_y[best_col_i] * 38.0f));
                int nx = std::clamp(brain.retina.gaze_x + dx, 72, kCamW - 72);
                int ny = std::clamp(brain.retina.gaze_y + dy, 60, kCamH - 60);
                push_saccade(nx, ny, 2, 220);
            } else if (brain.brainstem.binaural_active && !brain.vocal.is_speaking() && brain.self_echo_guard_ms == 0 &&
                       std::abs(brain.brainstem.last_az_q8) >= 64 &&
                       (brain.brainstem.last_lso_l_sp + brain.brainstem.last_lso_r_sp) >= 3) {
                // Binaural IC -> SC Auditory Orienting Saccade: turn gaze smoothly toward lateralized voice!
                int dx = (brain.brainstem.last_az_q8 * 36) / 256;
                int nx = std::clamp(brain.retina.gaze_x + dx, 72, kCamW - 72);
                int ny = brain.retina.gaze_y;
                push_saccade(nx, ny, 1, 240);
            } else if (brain.sys2.fef_sacc_active && brain.sys2.fef_target_idx >= 0) {
                int ti = brain.sys2.fef_target_idx;
                float fx = brain.pyr_vis.pos_x[4][ti];
                float fy = brain.pyr_vis.pos_y[4][ti];
                if (fx * fx + fy * fy > 0.10f) {
                    int dx = static_cast<int>(std::lround(fx * 34.0f));
                    int dy = static_cast<int>(std::lround(fy * 34.0f));
                    int nx = std::clamp(brain.retina.gaze_x + dx, 72, kCamW - 72);
                    int ny = std::clamp(brain.retina.gaze_y + dy, 60, kCamH - 60);
                    push_saccade(nx, ny, 2, 260);
                }
            }
        }

        // 3. Wait-free publish motor state -> 48 kHz Native Vocal WASAPI speaker!
        if (has_spk) speaker.publish(brain.vocal);

        auto tick_t1 = std::chrono::steady_clock::now();
        double dt_us = std::chrono::duration<double, std::micro>(tick_t1 - tick_t0).count();
        ema_us = ema_us * 0.98 + dt_us * 0.02;

        double elapsed_s = std::chrono::duration<double>(tick_t1 - t_start).count();
        if (max_duration_s > 0.0 && elapsed_s >= max_duration_s) break;

        // Render 6-Zone Cockpit HUD at ~30 FPS
        if (hwnd && std::chrono::duration<double>(tick_t1 - t_last_hud).count() >= 0.033) {
            t_last_hud = tick_t1;
            MSG msg{};
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
            }
            if (g_quit.load(std::memory_order_acquire)) break;

            for (int i = 0; i < kHudW * kHudH; ++i) fb[i] = 0x0010141Au;

            // 1. Retina Fibonacci F17=1597 (Top-Left: Structured Foveal Parvo 377 + Sparse Konio 144 + Full Magno!)
            const int rx = 160, ry = 185, rrad = 132;
            const auto& atlas = FibTopoAtlas::instance();
            for (int i = 0; i < B4v1Brain::kVisN; ++i) {
                int x = rx + static_cast<int>(brain.retina.fov_x[i] * rrad);
                int y = ry + static_cast<int>(brain.retina.fov_y[i] * rrad);
                uint32_t col = mk_rgb(24, 30, 38);
                int dot_r = 2;
                if (retina_view == 1) {
                    if (brain.retina.is_fovea[i]) {
                        col = mk_rgb(brain.retina.cur_r[0][i], brain.retina.cur_g[0][i], brain.retina.cur_b[0][i]);
                    } else {
                        // Peripheral rod/Magno vision: subtle desaturated luminance + sparse Konio blue-yellow!
                        int l = brain.retina.cur_luma[0][i];
                        if (atlas.is_konio_anchor[i]) {
                            col = mk_rgb((l + brain.retina.cur_r[0][i]) >> 1, (l + brain.retina.cur_g[0][i]) >> 1, (l + brain.retina.cur_b[0][i]) >> 1);
                        } else {
                            col = mk_rgb(l, l, l);
                        }
                    }
                } else if (retina_view == 2) {
                    int g = brain.retina.cur_luma[0][i] >> 2;
                    col = mk_rgb(g, g + 8, g + 14);
                    if (brain.retina.rgc[0].spike[i] > 0)      col = mk_rgb(40, 245, 255);
                    else if (brain.retina.rgc[0].spike[i] < 0) col = mk_rgb(255, 125, 35);
                } else if (retina_view == 3) {
                    if (brain.retina.is_fovea[i]) {
                        int rg = brain.retina.cur_rg[0][i];
                        col = mk_rgb(80 + std::max(0, rg), 80 + std::max(0, -rg), 60);
                        if (brain.thalamo_v1.lgn_parvo_rg.spike[i] > 0)      col = mk_rgb(255, 70, 90);
                        else if (brain.thalamo_v1.lgn_parvo_rg.spike[i] < 0) col = mk_rgb(70, 255, 110);
                    } else {
                        int g = brain.retina.cur_luma[0][i] >> 3;
                        col = mk_rgb(g, g, g + 6); // Dark rod periphery (0 Parvo cones!)
                        dot_r = 1;
                    }
                } else {
                    if (atlas.is_konio_anchor[i]) {
                        int by = brain.retina.cur_by[0][i];
                        col = mk_rgb(90 + std::max(0, -by), 90 + std::max(0, -by), 90 + std::max(0, by));
                        int km = atlas.ret_to_konio[i];
                        if (brain.thalamo_v1.konio_kernel.spike[km] > 0)      col = mk_rgb(80, 165, 255);
                        else if (brain.thalamo_v1.konio_kernel.spike[km] < 0) col = mk_rgb(255, 235, 50);
                        dot_r = 3;
                    } else {
                        col = mk_rgb(20, 24, 30);
                        dot_r = 1;
                    }
                }
                draw_dot(fb.data(), kHudW, kHudH, x, y, dot_r, col);
            }
            // Draw crisp Fovea boundary ring (`r_bio(377) ~= 0.35 * rrad`) on Retina panel!
            for (int a = 0; a < 72; ++a) {
                double th = FibConsts::kTwoPi * a / 72.0;
                put_px(fb.data(), kHudW, kHudH,
                       rx + static_cast<int>(std::cos(th) * (rrad * 0.355)),
                       ry + static_cast<int>(std::sin(th) * (rrad * 0.355)),
                       mk_rgb(180, 165, 90));
            }

            // 2. Stereo Disparity Depth + Looming (Top-Mid-Left)
            const int dx = 450, dy = 185, drad = 132;
            for (int i = 0; i < B4v1Brain::kVisN; ++i) {
                int x = dx + static_cast<int>(brain.retina.fov_x[i] * drad);
                int y = dy + static_cast<int>(brain.retina.fov_y[i] * drad);
                uint32_t col = mk_rgb(22, 26, 34);
                if (brain.retina.disp_conf[i] > 0) {
                    int d = brain.retina.disp_px[i];
                    if (d >= 12)      col = mk_rgb(255, 65, 50);
                    else if (d >= 6)  col = mk_rgb(255, 195, 50);
                    else if (d >= 0)  col = mk_rgb(60, 210, 140);
                    else              col = mk_rgb(65, 130, 255);
                }
                draw_dot(fb.data(), kHudW, kHudH, x, y, (brain.retina.disp_conf[i] > 0) ? 2 : 1, col);
            }

            // 3. Helical Cochlea F13=233 (Top-Mid-Right) + Live Golden Auditory Fovea Targets (SOC/MOC)!
            const int ax = 740, ay = 185, arad = 132;
            for (int i = 0; i < B4v1Brain::kAudN; ++i) {
                int x = ax + static_cast<int>(brain.cochlea.geom.helix_x[i] * arad);
                int y = ay + static_cast<int>(brain.cochlea.geom.helix_y[i] * arad);
                int e = std::min(255, static_cast<int>(fr0.tract_env[i]) * 2);
                uint32_t col = mk_rgb(20 + (e >> 2), 45 + e, 40 + (e >> 1));
                if (brain.cochlea.l0_tract.spike[i] > 0) col = mk_rgb(255, 245, 70);
                draw_dot(fb.data(), kHudW, kHudH, x, y, (brain.cochlea.l0_tract.spike[i] > 0) ? 3 : 2, col);
            }
            auto draw_afov_ring = [&](int idx) {
                if (idx < 0 || idx >= B4v1Brain::kAudN) return;
                int fx = ax + static_cast<int>(brain.cochlea.geom.helix_x[idx] * arad);
                int fy = ay + static_cast<int>(brain.cochlea.geom.helix_y[idx] * arad);
                for (int a = 0; a < 24; ++a) {
                    double th = FibConsts::kTwoPi * a / 24.0;
                    put_px(fb.data(), kHudW, kHudH, fx + static_cast<int>(std::cos(th) * 8.0),
                           fy + static_cast<int>(std::sin(th) * 8.0), mk_rgb(255, 215, 45));
                }
            };
            draw_afov_ring(brain.brainstem.fovea_lo_idx);
            draw_afov_ring(brain.brainstem.fovea_hi_idx);

            // 4. Inverse Cochlear Motor (233) + SC(89) + Pulvinar(13) OR Live Dual Nautilus Spirals ([N])!
            const int mx = 1020, my = 185, mrad = 132;
            if (!nautilus_view) {
                for (int i = 0; i < B4v1Brain::kAudN; ++i) {
                    int x = mx + static_cast<int>(brain.cochlea.geom.helix_x[i] * mrad);
                    int y = my + static_cast<int>(brain.cochlea.geom.helix_y[i] * mrad);
                    int e = std::min(255, static_cast<int>(brain.vocal.tract_coupled_q8[i]));
                    uint32_t col = (e > 8) ? mk_rgb(255, 70 + (e >> 1), 115 + (e >> 1)) : mk_rgb(26, 32, 42);
                    draw_dot(fb.data(), kHudW, kHudH, x, y, (e > 25) ? 3 : 2, col);
                }
                for (int s = 0; s < B4v1Brain::kSCN; ++s) {
                    if (brain.sc.spike[s] > 0) {
                        int x = mx + static_cast<int>(brain.retina.sc_disk.pos_x[s] * (mrad * 0.85f));
                        int y = my + static_cast<int>(brain.retina.sc_disk.pos_y[s] * (mrad * 0.85f));
                        draw_dot(fb.data(), kHudW, kHudH, x, y, 4, mk_rgb(255, 50, 255));
                    }
                }
                // Pulvinar13 ring indicators in center of Motor disk
                for (int h = 0; h < Pulvinar13::kN; ++h) {
                    double th = FibConsts::kTwoPi * h / Pulvinar13::kN;
                    int x = mx + static_cast<int>(std::cos(th) * 24.0);
                    int y = my + static_cast<int>(std::sin(th) * 24.0);
                    uint32_t col = (brain.pulvinar.layer.spike[h] > 0) ? mk_rgb(90, 240, 255) : mk_rgb(45, 55, 70);
                    draw_dot(fb.data(), kHudW, kHudH, x, y, 3, col);
                }
            } else {
                // Live 5-Chamber Dual Logarithmic Nautilus Spirals (`34 -> 55 -> 89 -> 144 -> 233`)!
                // Cyan = Visual Nautilus, Green = Auditory Nautilus, Magenta = Cross-Siphuncle Interference!
                static constexpr double kRadii[5] = { 22.0, 38.0, 62.0, 92.0, 126.0 };
                for (size_t k = 0; k < 5; ++k) {
                    const auto& cv = *brain.nautilus.naut_vis.chambers[k];
                    const auto& ca = *brain.nautilus.naut_aud.chambers[k];
                    const int nk = cv.N;
                    const double r_vis = kRadii[k];
                    const double r_aud = kRadii[k] - 5.0;
                    for (int i = 0; i < nk; ++i) {
                        double ang = FibConsts::kTwoPi * (static_cast<double>(i) / static_cast<double>(nk)) +
                                     static_cast<double>(k) * 0.6180339;
                        int xv = mx + static_cast<int>(std::cos(ang) * r_vis);
                        int yv = my + static_cast<int>(std::sin(ang) * r_vis);
                        bool v_on = (cv.out_l5.spike[i] > 0 || cv.out_l5.ca[i] >= 36);
                        bool v_tr = (cv.trn_local.spike[i] > 0);
                        uint32_t col_v = v_on ? mk_rgb(60, 230, 255) : (v_tr ? mk_rgb(130, 105, 45) : mk_rgb(24, 34, 46));
                        draw_dot(fb.data(), kHudW, kHudH, xv, yv, v_on ? 2 : 1, col_v);

                        int xa = mx + static_cast<int>(std::cos(ang) * r_aud);
                        int ya = my + static_cast<int>(std::sin(ang) * r_aud);
                        bool a_on = (ca.out_l5.spike[i] > 0 || ca.out_l5.ca[i] >= 36);
                        uint32_t col_a = a_on ? mk_rgb(60, 240, 130) : mk_rgb(20, 32, 28);
                        if (k == 4 && (brain.nautilus.recalled_aud_233[i] > 45 || brain.nautilus.recalled_vis_233[i] > 45)) {
                            col_a = mk_rgb(255, 70, 230); // Cross-Modal Siphuncle interference burst!
                        }
                        draw_dot(fb.data(), kHudW, kHudH, xa, ya, a_on ? 2 : 1, col_a);
                    }
                }
                // Central Siphuncle core pulse indicator
                uint32_t core_c = (brain.nautilus.last_cross_v2a_active > 0 || brain.nautilus.last_cross_a2v_active > 0)
                                    ? mk_rgb(255, 80, 235) : mk_rgb(55, 65, 85);
                draw_dot(fb.data(), kHudW, kHudH, mx, my, 5, core_c);
            }

            // 5. Bottom Spectrum & Cortical Strips (Cochlea green / Premotor pink / WHAT blue / VisL4 cyan)
            for (int i = 0; i < B4v1Brain::kAudN; ++i) {
                int bx = 36 + i * 4;
                int ah = std::min(80, static_cast<int>(fr0.tract_env[i]) >> 1);
                int mh = std::min(80, static_cast<int>(brain.vocal.tract_coupled_q8[i]) >> 2);
                for (int y0 = 0; y0 < ah; ++y0) {
                    put_px(fb.data(), kHudW, kHudH, bx,     480 - y0, mk_rgb(50, 220, 140));
                    put_px(fb.data(), kHudW, kHudH, bx + 1, 480 - y0, mk_rgb(50, 220, 140));
                }
                for (int y0 = 0; y0 < mh; ++y0) {
                    put_px(fb.data(), kHudW, kHudH, bx + 2, 480 - y0, mk_rgb(255, 95, 130));
                }
                if (brain.hemi_L.l23.spike[i] > 0) {
                    draw_dot(fb.data(), kHudW, kHudH, bx + 1, 496, 2, mk_rgb(130, 180, 255)); // Left Hemi L2/3
                }
                if (brain.hemi_R.l23.spike[i] > 0) {
                    draw_dot(fb.data(), kHudW, kHudH, bx + 1, 508, 2, mk_rgb(255, 200, 90));  // Right Hemi L2/3
                }
                if (i == brain.brainstem.fovea_lo_idx || i == brain.brainstem.fovea_hi_idx) {
                    draw_dot(fb.data(), kHudW, kHudH, bx + 1, 392, 3, mk_rgb(255, 215, 45));  // Auditory Fovea marker!
                }
            }

            // 6. Live Gaze & Saccade Mini-Camera Panel (`160x120`, Bottom-Right: x=988..1148, y=396..516)
            {
                constexpr int gx0 = 988, gy0 = 396, gw = 160, gh = 120;
                if (bgra_l) {
                    for (int y = 0; y < gh; ++y) {
                        const uint8_t* row = bgra_l + static_cast<size_t>((y * 2) * kCamW) * 4;
                        for (int x = 0; x < gw; ++x) {
                            const uint8_t* px = row + static_cast<size_t>(x * 2) * 4;
                            put_px(fb.data(), kHudW, kHudH, gx0 + x, gy0 + y, mk_rgb(px[2], px[1], px[0]));
                        }
                    }
                } else {
                    for (int y = 0; y < gh; ++y)
                        for (int x = 0; x < gw; ++x)
                            put_px(fb.data(), kHudW, kHudH, gx0 + x, gy0 + y, mk_rgb(22, 26, 34));
                }
                // Border frame
                uint32_t bcol = (brain.saccade_hold_ms > 0) ? mk_rgb(255, 230, 60) : mk_rgb(70, 90, 115);
                for (int x = 0; x < gw; ++x) {
                    put_px(fb.data(), kHudW, kHudH, gx0 + x, gy0, bcol);
                    put_px(fb.data(), kHudW, kHudH, gx0 + x, gy0 + gh - 1, bcol);
                }
                for (int y = 0; y < gh; ++y) {
                    put_px(fb.data(), kHudW, kHudH, gx0, gy0 + y, bcol);
                    put_px(fb.data(), kHudW, kHudH, gx0 + gw - 1, gy0 + y, bcol);
                }
                // Draw cyan saccade trail of recent fixation jumps
                auto draw_seg = [&](int x0, int y0, int x1, int y1, uint32_t c) {
                    int steps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
                    if (steps <= 0) return;
                    for (int s = 0; s <= steps; ++s) {
                        int px = x0 + ((x1 - x0) * s) / steps;
                        int py = y0 + ((y1 - y0) * s) / steps;
                        put_px(fb.data(), kHudW, kHudH, px, py, c);
                    }
                };
                for (int k = 0; k < trail_len; ++k) {
                    int px0 = gx0 + (trail_x[k] >> 1);
                    int py0 = gy0 + (trail_y[k] >> 1);
                    int px1 = (k + 1 < trail_len) ? (gx0 + (trail_x[k + 1] >> 1)) : (gx0 + (brain.retina.gaze_x >> 1));
                    int py1 = (k + 1 < trail_len) ? (gy0 + (trail_y[k + 1] >> 1)) : (gy0 + (brain.retina.gaze_y >> 1));
                    draw_seg(px0, py0, px1, py1, mk_rgb(50, 220, 255));
                    draw_dot(fb.data(), kHudW, kHudH, px0, py0, 1, mk_rgb(50, 220, 255));
                }
                // Live foveal gaze reticle (red=SC motion saccade, gold=FEF curiosity, cyan=calm)
                int cx = gx0 + (brain.retina.gaze_x >> 1);
                int cy = gy0 + (brain.retina.gaze_y >> 1);
                uint32_t rcol = (sacc_last_kind == 1) ? mk_rgb(255, 85, 70)
                                : ((sacc_last_kind == 2) ? mk_rgb(255, 220, 60) : mk_rgb(80, 240, 255));
                for (int a = 0; a < 36; ++a) {
                    double th = FibConsts::kTwoPi * a / 36.0;
                    put_px(fb.data(), kHudW, kHudH, cx + static_cast<int>(std::cos(th) * 14.0),
                           cy + static_cast<int>(std::sin(th) * 14.0), rcol);
                }
                for (int d = -6; d <= 6; ++d) {
                    put_px(fb.data(), kHudW, kHudH, cx + d, cy, rcol);
                    put_px(fb.data(), kHudW, kHudH, cx, cy + d, rcol);
                }
            }

            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth       = kHudW;
            bmi.bmiHeader.biHeight      = -kHudH;
            bmi.bmiHeader.biPlanes      = 1;
            bmi.bmiHeader.biBitCount    = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            HDC hdc = GetDC(hwnd);
            if (hdc) {
                SetDIBitsToDevice(hdc, 0, 0, kHudW, kHudH, 0, 0, 0, kHudH, fb.data(), &bmi, DIB_RGB_COLORS);
                HGDIOBJ old_font = hud_font ? SelectObject(hdc, hud_font) : nullptr;
                SetBkMode(hdc, TRANSPARENT);
                SetTextColor(hdc, RGB(215, 232, 248));
                auto txt = [&](int x, int y, const char* s) { TextOutA(hdc, x, y, s, static_cast<int>(std::strlen(s))); };

                const char* rmode[5] = { "", "1:Color", "2:Magno", "3:Parvo", "4:Konio" };
                char h1[128];
                std::snprintf(h1, sizeof(h1), "RETINA F17=1597 [%-7s]", rmode[retina_view]);
                txt(55,  24, h1);
                txt(355, 24, "STEREO DEPTH + LOOM");
                txt(615, 24, "HELICAL COCHLEA (233, F_oct=34)");
                txt(890, 24, nautilus_view ? "DUAL NAUTILUS (34..233) + SIPH" : "VOCAL (233) + SC(89) + PULV(13)");
                txt(36, 372, "Cochlea (green) | Vocal (pink) | Left Hemi L2/3 (blue) | Right Hemi L2/3 (gold)");
                char gz_hdr[96];
                std::snprintf(gz_hdr, sizeof(gz_hdr), "GAZE(%3d,%3d) S:%3llu/%3llu",
                              brain.retina.gaze_x, brain.retina.gaze_y,
                              static_cast<unsigned long long>(sacc_sc_cnt),
                              static_cast<unsigned long long>(sacc_fef_cnt));
                txt(978, 372, gz_hdr);

                double hz = (elapsed_s > 0.05) ? (static_cast<double>(brain.tick_count) / elapsed_s) : 0.0;
                uint64_t ltp_all = brain.aud_what_bridge.ltp_events + brain.vis_what_bridge.ltp_events + brain.motor_seq.seq_ltp;
                char l1[256], l2[256], l3[256];
                std::snprintf(l1, sizeof(l1),
                              "B4 v1.0 | %6.1f Hz (%5.1f us) | %6zu n (%2s %dT) | SCN:%2d VLPO:%2d B:%3d | Hipp CA3:%3d SWR:%4llu Cons:%6llu Eng:%4d",
                              hz, ema_us, brain.total_neurons(),
                              brain.neocortex.use_multicore ? "MT" : "1T",
                              b4::B4ThreadPool::global().thread_count(),
                              brain.circadian.last_scn_spikes, brain.circadian.last_vlpo_spikes,
                              brain.circadian.iprgc_blue_q8,
                              brain.hipp.ca3_primed_count,
                              static_cast<unsigned long long>(brain.hipp.total_swr_events),
                              static_cast<unsigned long long>(brain.total_sleep_consol_ltp),
                              brain.circadian.engram_stats.last_primed_neurons);
                int af1 = (brain.brainstem.fovea_lo_idx >= 0) ? static_cast<int>(brain.cochlea.geom.freq_hz[brain.brainstem.fovea_lo_idx]) : 0;
                int af2 = (brain.brainstem.fovea_hi_idx >= 0) ? static_cast<int>(brain.cochlea.geom.freq_hz[brain.brainstem.fovea_hi_idx]) : 0;
                char bg_lbl[16];
                std::snprintf(bg_lbl, sizeof(bg_lbl), "%s%s",
                              brain.bg.gpi_locked ? "GPi" : "D1",
                              brain.bg.stn_stop_active ? "/STN" : "");
                std::snprintf(l2, sizeof(l2),
                              "F0:%3d[%3s] AFov:%4d/%4dHz | Lang:%-5s(W:%3d B44:%3d) | BG:%-7s LC:%3d | Naut V/A:%3d/%3d Siph:%6llu | LTP:%7llu",
                              fr0.best_pitch_hz, fr0.is_tonal ? "WHS" : (fr0.best_pitch_hz > 0 ? "VOC" : "---"),
                              af1, af2,
                              brain.lang.mode_name(), brain.lang.last_wern_spikes, brain.lang.last_ba44_spikes,
                              bg_lbl,
                              brain.lc_ne_q8,
                              brain.nautilus.last_vis_out_233, brain.nautilus.last_aud_out_233,
                              static_cast<unsigned long long>(brain.nautilus.total_cross_ltp),
                              static_cast<unsigned long long>(ltp_all));
                if (snap_banner_ms > 0) snap_banner_ms = std::max(0, snap_banner_ms - 33);
                const char* live_state = (snap_banner_ms > 0)
                    ? snap_banner.c_str()
                    : (brain.circadian.is_sleeping
                        ? (brain.circadian.is_daytime_nap
                            ? "DAYTIME NAP"
                            : (brain.hipp.swr_active ? "SLEEP + SWR REPLAY" : "SLEEP (TRN CLOSED)"))
                        : (brain.circadian.wake_pulse_ms > 0
                            ? "SCN WAKE PULSE"
                            : (brain.lang.force_inner_speech
                                ? "INNER SPEECH"
                                : (brain.vocal.is_speaking() ? "SPEAKING" : "listening"))));
                std::snprintf(l3, sizeof(l3),
                              "[1-4]Ret [N]Naut=%-3s [B]PAG=%-3s [M]Mir=%-3s [I]Inn=%-3s [T]MT=%-3s [L]LTP=%-3s [S]Sac=%-3s [W]Save [O]Load [R]Rst | %-18s",
                              nautilus_view ? "ON" : "OFF",
                              brain.pag.enabled ? "ON" : "OFF", brain.enable_mirror ? "ON" : "OFF",
                              brain.lang.force_inner_speech ? "ON" : "OFF",
                              brain.neocortex.use_multicore ? "ON" : "OFF",
                              brain.enable_learning ? "ON" : "OFF",
                              auto_saccade ? "ON" : "OFF",
                              live_state);
                txt(36, 540, l1);
                txt(36, 570, l2);
                txt(36, 600, l3);
                if (old_font) SelectObject(hdc, old_font);
                ReleaseDC(hwnd, hdc);
            }
        }

        // Periodic console telemetry (every 1.0 s)
        if (std::chrono::duration<double>(tick_t1 - t_last_log).count() >= 1.0) {
            t_last_log = tick_t1;
            double hz = static_cast<double>(brain.tick_count) / std::max(0.01, elapsed_s);
            int l0m = 0, l1m = 0;
            for (int i = 0; i < B4v1Brain::kVisN; ++i) { l0m += brain.retina.cur_luma[0][i]; l1m += brain.retina.cur_luma[1][i]; }
            std::printf("[t=%4.1fs] %6.1f Hz | %5.1f us | Luma=%.0f/%.0f B=%d %s(Ov=%d) | RMS=%d(Fl=%d) Az=%+d F0=%d | SC=%llu CA3=%d SWR=%llu\n",
                        elapsed_s, hz, ema_us,
                        static_cast<double>(l0m) / B4v1Brain::kVisN,
                        static_cast<double>(l1m) / B4v1Brain::kVisN,
                        brain.circadian.iprgc_blue_q8,
                        brain.circadian.is_sleeping ? (brain.circadian.is_daytime_nap ? "NAP" : "SLEEP") : "WAKE",
                        brain.circadian.last_overload_q8,
                        aud_l.total_rms, brain.aud_noise_floor_q8 >> 8, brain.brainstem.last_az_q8, aud_l.best_pitch_hz,
                        static_cast<unsigned long long>(brain.total_sc_binds),
                        brain.hipp.ca3_primed_count,
                        static_cast<unsigned long long>(brain.hipp.total_swr_events));
            std::fflush(stdout);
        }

        // Pace cleanly to exact ~1000 Hz (1 tick = 1 ms)
        t_next += std::chrono::microseconds(1000);
        auto now_p = std::chrono::steady_clock::now();
        if (t_next > now_p + std::chrono::milliseconds(5)) t_next = now_p;
        while (now_p < t_next) {
            auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(t_next - now_p).count();
            if (rem_us > 1200) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else               std::this_thread::yield();
            now_p = std::chrono::steady_clock::now();
        }
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n[B4 v1.0] Clean shutdown: %llu ticks in %.2f s (%.1f Hz, %.1f us/tick)\n",
                static_cast<unsigned long long>(brain.tick_count), total_s,
                static_cast<double>(brain.tick_count) / std::max(0.01, total_s), ema_us);

    if (hud_font) DeleteObject(hud_font);
    if (hwnd) DestroyWindow(hwnd);
    timeEndPeriod(1);
    speaker.stop();
    mic0.stop();
    mic1.stop();
    cam0.stop();
    cam1.stop();
    b4::CameraMF::shutdown_mf();
    return 0;
}
