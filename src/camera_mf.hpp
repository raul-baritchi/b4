#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <strmif.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace b4 {

struct CameraInfo {
    int index = 0;
    std::string name;
};

struct NativeVideoMode {
    int width = 0;
    int height = 0;
    double fps = 0.0;
    std::string subtype;
};

class CameraMF {
public:
    CameraMF() = default;
    ~CameraMF() { close(); }

    CameraMF(const CameraMF&) = delete;
    CameraMF& operator=(const CameraMF&) = delete;

    static bool init_mf() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) {
            return false;
        }
        hr = MFStartup(MF_VERSION);
        return SUCCEEDED(hr);
    }

    static void shutdown_mf() {
        MFShutdown();
        CoUninitialize();
    }

    static std::string guid_to_subtype_name(const GUID& g) {
        if (g == MFVideoFormat_NV12)  return "NV12";
        if (g == MFVideoFormat_YUY2)  return "YUY2";
        if (g == MFVideoFormat_MJPG)  return "MJPG";
        if (g == MFVideoFormat_RGB32) return "RGB32";
        if (g == MFVideoFormat_RGB24) return "RGB24";
        if (g == MFVideoFormat_I420)  return "I420";
        if (g == MFVideoFormat_IYUV)  return "IYUV";
        char fourcc[5] = {
            static_cast<char>(g.Data1 & 0xFF),
            static_cast<char>((g.Data1 >> 8) & 0xFF),
            static_cast<char>((g.Data1 >> 16) & 0xFF),
            static_cast<char>((g.Data1 >> 24) & 0xFF),
            '\0'
        };
        return std::string(fourcc);
    }

    static std::vector<CameraInfo> enumerate() {
        std::vector<CameraInfo> list;
        IMFAttributes* attrs = nullptr;
        if (FAILED(MFCreateAttributes(&attrs, 1))) return list;
        attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                       MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);

        IMFActivate** devices = nullptr;
        UINT32 count = 0;
        if (SUCCEEDED(MFEnumDeviceSources(attrs, &devices, &count))) {
            for (UINT32 i = 0; i < count; ++i) {
                list.push_back(CameraInfo{static_cast<int>(i), read_friendly_name(devices[i])});
                devices[i]->Release();
            }
            CoTaskMemFree(devices);
        }
        attrs->Release();
        return list;
    }

    // Query all hardware-supported native capture modes of camera `cam_index`
    static std::vector<NativeVideoMode> list_native_modes(int cam_index) {
        std::vector<NativeVideoMode> modes;
        IMFMediaSource* src = nullptr;
        std::string dummy_name;
        if (!activate_camera(cam_index, &src, dummy_name)) return modes;

        IMFSourceReader* reader = nullptr;
        if (SUCCEEDED(MFCreateSourceReaderFromMediaSource(src, nullptr, &reader)) && reader) {
            for (DWORD idx = 0;; ++idx) {
                IMFMediaType* mt = nullptr;
                HRESULT hr = reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, idx, &mt);
                if (FAILED(hr) || !mt) break;

                UINT32 w = 0, h = 0, num = 0, den = 1;
                GUID sub{};
                MFGetAttributeSize(mt, MF_MT_FRAME_SIZE, &w, &h);
                MFGetAttributeRatio(mt, MF_MT_FRAME_RATE, &num, &den);
                mt->GetGUID(MF_MT_SUBTYPE, &sub);

                NativeVideoMode m;
                m.width = static_cast<int>(w);
                m.height = static_cast<int>(h);
                m.fps = (den > 0) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
                m.subtype = guid_to_subtype_name(sub);
                modes.push_back(m);
                mt->Release();
            }
            reader->Release();
        }
        src->Shutdown();
        src->Release();
        return modes;
    }

    enum class PixelFmt { None, NV12, YUY2, RGB32 };

    // Opens camera `cam_index`, selecting the smallest native mode >= (min_w, min_h)
    // with the highest native FPS (minimizing USB bandwidth & decode latency).
    bool open(int cam_index, int min_w = 160, int min_h = 120, bool prefer_rgb32 = false) {
        close();

        if (!activate_camera(cam_index, &source_, name_)) return false;

        IMFAttributes* reader_attrs = nullptr;
        MFCreateAttributes(&reader_attrs, 1);
        if (reader_attrs) {
            reader_attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
        }
        HRESULT hr = MFCreateSourceReaderFromMediaSource(source_, reader_attrs, &reader_);
        if (reader_attrs) reader_attrs->Release();
        if (FAILED(hr) || !reader_) {
            close();
            return false;
        }

        // Inspect native modes to pick optimal (lowest resolution >= min_w x min_h, highest FPS)
        int best_w = 0, best_h = 0;
        double best_fps = 0.0;
        for (DWORD idx = 0;; ++idx) {
            IMFMediaType* mt = nullptr;
            if (FAILED(reader_->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, idx, &mt)) || !mt) {
                break;
            }
            UINT32 w = 0, h = 0, num = 0, den = 1;
            MFGetAttributeSize(mt, MF_MT_FRAME_SIZE, &w, &h);
            MFGetAttributeRatio(mt, MF_MT_FRAME_RATE, &num, &den);
            double fps = (den > 0) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
            mt->Release();

            if (static_cast<int>(w) >= min_w && static_cast<int>(h) >= min_h) {
                const int64_t area = static_cast<int64_t>(w) * h;
                const int64_t best_area = static_cast<int64_t>(best_w) * best_h;
                bool better = (best_w == 0) ||
                              (fps > best_fps + 0.5) ||
                              (std::abs(fps - best_fps) <= 0.5 && area < best_area);
                if (better) {
                    best_w = static_cast<int>(w);
                    best_h = static_cast<int>(h);
                    best_fps = fps;
                }
            }
        }
        target_fps_ = best_fps;

        const GUID gray_candidates[] = { MFVideoFormat_NV12, MFVideoFormat_YUY2, MFVideoFormat_RGB32 };
        const PixelFmt gray_fmts[]   = { PixelFmt::NV12, PixelFmt::YUY2, PixelFmt::RGB32 };
        const GUID rgb_candidates[]  = { MFVideoFormat_RGB32, MFVideoFormat_NV12, MFVideoFormat_YUY2 };
        const PixelFmt rgb_fmts[]    = { PixelFmt::RGB32, PixelFmt::NV12, PixelFmt::YUY2 };
        const GUID* candidates = prefer_rgb32 ? rgb_candidates : gray_candidates;
        const PixelFmt* fmts   = prefer_rgb32 ? rgb_fmts       : gray_fmts;

        bool configured = false;
        if (best_w > 0 && best_h > 0) {
            for (int c = 0; c < 3 && !configured; ++c) {
                IMFMediaType* mt = nullptr;
                if (SUCCEEDED(MFCreateMediaType(&mt))) {
                    mt->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
                    mt->SetGUID(MF_MT_SUBTYPE, candidates[c]);
                    MFSetAttributeSize(mt, MF_MT_FRAME_SIZE,
                                       static_cast<UINT32>(best_w),
                                       static_cast<UINT32>(best_h));
                    if (SUCCEEDED(reader_->SetCurrentMediaType(
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, mt))) {
                        fmt_ = fmts[c];
                        configured = true;
                    }
                    mt->Release();
                }
            }
        }

        // Fallback without frame size constraint
        if (!configured) {
            for (int c = 0; c < 3 && !configured; ++c) {
                IMFMediaType* mt = nullptr;
                if (SUCCEEDED(MFCreateMediaType(&mt))) {
                    mt->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
                    mt->SetGUID(MF_MT_SUBTYPE, candidates[c]);
                    if (SUCCEEDED(reader_->SetCurrentMediaType(
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, mt))) {
                        fmt_ = fmts[c];
                        configured = true;
                    }
                    mt->Release();
                }
            }
        }

        if (!configured || !refresh_media_type()) {
            close();
            return false;
        }
        normalize_uvc_controls();
        return true;
    }

    void close() {
        if (reader_) {
            reader_->Release();
            reader_ = nullptr;
        }
        if (source_) {
            source_->Shutdown();
            source_->Release();
            source_ = nullptr;
        }
        src_w_ = 0;
        src_h_ = 0;
        stride_ = 0;
        fmt_ = PixelFmt::None;
    }

    bool read_gray(uint8_t* dst, int dst_w, int dst_h, int max_retries = 10) {
        if (!reader_ || !dst || dst_w <= 0 || dst_h <= 0) return false;

        for (int attempt = 0; attempt < max_retries; ++attempt) {
            DWORD stream_idx = 0;
            DWORD flags = 0;
            LONGLONG timestamp = 0;
            IMFSample* sample = nullptr;

            HRESULT hr = reader_->ReadSample(
                MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                &stream_idx, &flags, &timestamp, &sample);

            if (FAILED(hr)) return false;

            if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
                refresh_media_type();
            }

            if (!sample) {
                if (flags & MF_SOURCE_READERF_ENDOFSTREAM) return false;
                continue;
            }

            IMFMediaBuffer* buf = nullptr;
            hr = sample->ConvertToContiguousBuffer(&buf);
            if (FAILED(hr) || !buf) {
                sample->Release();
                continue;
            }

            BYTE* raw = nullptr;
            DWORD max_len = 0;
            DWORD cur_len = 0;
            hr = buf->Lock(&raw, &max_len, &cur_len);
            bool ok = false;
            if (SUCCEEDED(hr) && raw && src_w_ > 0 && src_h_ > 0) {
                downsample_to_gray(raw, cur_len, dst, dst_w, dst_h);
                ok = true;
                buf->Unlock();
            }
            buf->Release();
            sample->Release();
            if (ok) return true;
        }
        return false;
    }

    // Read full-color top-down BGRA frame (dst_w * dst_h * 4 bytes) for Magno/Parvo/Konio separation
    bool read_bgra(uint8_t* dst, int dst_w, int dst_h, int max_retries = 10) {
        if (!reader_ || !dst || dst_w <= 0 || dst_h <= 0) return false;

        for (int attempt = 0; attempt < max_retries; ++attempt) {
            DWORD stream_idx = 0;
            DWORD flags = 0;
            LONGLONG timestamp = 0;
            IMFSample* sample = nullptr;

            HRESULT hr = reader_->ReadSample(
                MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                &stream_idx, &flags, &timestamp, &sample);

            if (FAILED(hr)) return false;

            if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
                refresh_media_type();
            }

            if (!sample) {
                if (flags & MF_SOURCE_READERF_ENDOFSTREAM) return false;
                continue;
            }

            IMFMediaBuffer* buf = nullptr;
            hr = sample->ConvertToContiguousBuffer(&buf);
            if (FAILED(hr) || !buf) {
                sample->Release();
                continue;
            }

            BYTE* raw = nullptr;
            DWORD max_len = 0;
            DWORD cur_len = 0;
            hr = buf->Lock(&raw, &max_len, &cur_len);
            bool ok = false;
            if (SUCCEEDED(hr) && raw && src_w_ > 0 && src_h_ > 0) {
                copy_to_bgra(raw, cur_len, dst, dst_w, dst_h);
                ok = true;
                buf->Unlock();
            }
            buf->Release();
            sample->Release();
            if (ok) return true;
        }
        return false;
    }

    int src_width() const noexcept { return src_w_; }
    int src_height() const noexcept { return src_h_; }
    double target_fps() const noexcept { return target_fps_; }
    const std::string& name() const noexcept { return name_; }
    const char* fmt_name() const noexcept {
        switch (fmt_) {
            case PixelFmt::NV12:  return "NV12";
            case PixelFmt::YUY2:  return "YUY2";
            case PixelFmt::RGB32: return "RGB32";
            default:              return "None";
        }
    }

private:
    static std::string read_friendly_name(IMFActivate* dev) {
        WCHAR* wname = nullptr;
        UINT32 len = 0;
        std::string name = "Unknown Camera";
        if (SUCCEEDED(dev->GetAllocatedString(
                MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, &wname, &len)) && wname) {
            int nbytes = WideCharToMultiByte(CP_UTF8, 0, wname, -1, nullptr, 0, nullptr, nullptr);
            if (nbytes > 1) {
                name.resize(static_cast<size_t>(nbytes - 1));
                WideCharToMultiByte(CP_UTF8, 0, wname, -1, name.data(), nbytes, nullptr, nullptr);
            }
            CoTaskMemFree(wname);
        }
        return name;
    }

    static bool activate_camera(int cam_index, IMFMediaSource** out_src, std::string& out_name) {
        IMFAttributes* attrs = nullptr;
        if (FAILED(MFCreateAttributes(&attrs, 1))) return false;
        attrs->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                       MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);

        IMFActivate** devices = nullptr;
        UINT32 count = 0;
        HRESULT hr = MFEnumDeviceSources(attrs, &devices, &count);
        attrs->Release();
        if (FAILED(hr) || cam_index < 0 || static_cast<UINT32>(cam_index) >= count) {
            if (devices) {
                for (UINT32 i = 0; i < count; ++i) devices[i]->Release();
                CoTaskMemFree(devices);
            }
            return false;
        }

        out_name = read_friendly_name(devices[cam_index]);
        hr = devices[cam_index]->ActivateObject(IID_PPV_ARGS(out_src));
        for (UINT32 i = 0; i < count; ++i) devices[i]->Release();
        CoTaskMemFree(devices);
        return SUCCEEDED(hr) && (*out_src != nullptr);
    }

    bool refresh_media_type() {
        IMFMediaType* cur = nullptr;
        if (FAILED(reader_->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &cur))) {
            return false;
        }
        UINT32 w = 0, h = 0;
        MFGetAttributeSize(cur, MF_MT_FRAME_SIZE, &w, &h);
        src_w_ = static_cast<int>(w);
        src_h_ = static_cast<int>(h);

        GUID sub{};
        if (SUCCEEDED(cur->GetGUID(MF_MT_SUBTYPE, &sub))) {
            if (sub == MFVideoFormat_NV12)       fmt_ = PixelFmt::NV12;
            else if (sub == MFVideoFormat_YUY2)  fmt_ = PixelFmt::YUY2;
            else if (sub == MFVideoFormat_RGB32) fmt_ = PixelFmt::RGB32;
        }

        UINT32 stride_u32 = 0;
        if (SUCCEEDED(cur->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride_u32))) {
            stride_ = static_cast<int>(static_cast<int32_t>(stride_u32));
        } else {
            if (fmt_ == PixelFmt::NV12)       stride_ = src_w_;
            else if (fmt_ == PixelFmt::YUY2)  stride_ = src_w_ * 2;
            else if (fmt_ == PixelFmt::RGB32) stride_ = src_w_ * 4;
            else                              stride_ = src_w_;
        }
        cur->Release();
        return src_w_ > 0 && src_h_ > 0;
    }

    // Ensure symmetric stereo image brightness across dual identical cameras by unlocking any
    // lingering manual exposure/white-balance overrides and restoring hardware default tone controls.
    void normalize_uvc_controls() noexcept {
        if (!source_) return;
        IAMCameraControl* cc = nullptr;
        if (SUCCEEDED(source_->QueryInterface(IID_PPV_ARGS(&cc))) && cc) {
            long mn = 0, mx = 0, st = 0, def = 0, dfl = 0;
            if (SUCCEEDED(cc->GetRange(CameraControl_Exposure, &mn, &mx, &st, &def, &dfl))) {
                if (dfl & CameraControl_Flags_Auto) {
                    cc->Set(CameraControl_Exposure, def, CameraControl_Flags_Auto);
                }
            }
            cc->Release();
        }
        IAMVideoProcAmp* vpa = nullptr;
        if (SUCCEEDED(source_->QueryInterface(IID_PPV_ARGS(&vpa))) && vpa) {
            static constexpr long kProps[] = {
                VideoProcAmp_Brightness,
                VideoProcAmp_Contrast,
                VideoProcAmp_Saturation,
                VideoProcAmp_WhiteBalance,
                VideoProcAmp_BacklightCompensation,
                VideoProcAmp_Gain
            };
            for (long prop : kProps) {
                long mn = 0, mx = 0, st = 0, def = 0, dfl = 0;
                if (SUCCEEDED(vpa->GetRange(prop, &mn, &mx, &st, &def, &dfl))) {
                    long flags = (dfl & VideoProcAmp_Flags_Auto) ? VideoProcAmp_Flags_Auto : VideoProcAmp_Flags_Manual;
                    vpa->Set(prop, def, flags);
                }
            }
            vpa->Release();
        }
    }

    void downsample_to_gray(const uint8_t* raw, DWORD cur_len,
                            uint8_t* dst, int dst_w, int dst_h) const noexcept {
        const bool bottom_up = (stride_ < 0);
        const int abs_stride = bottom_up ? -stride_ : stride_;
        if (abs_stride == 0) return;

        // Fast 1:1 native luminance copy for NV12 (zero per-pixel math)
        if (fmt_ == PixelFmt::NV12 && !bottom_up && dst_w == src_w_ && dst_h == src_h_) {
            if (abs_stride == src_w_ && static_cast<DWORD>(src_w_ * src_h_) <= cur_len) {
                std::memcpy(dst, raw, static_cast<size_t>(src_w_) * static_cast<size_t>(src_h_));
                return;
            }
            for (int y = 0; y < dst_h; ++y) {
                const size_t off = static_cast<size_t>(y) * static_cast<size_t>(abs_stride);
                if (off + static_cast<size_t>(dst_w) <= cur_len) {
                    std::memcpy(dst + static_cast<size_t>(y) * dst_w, raw + off, static_cast<size_t>(dst_w));
                }
            }
            return;
        }

        for (int dy = 0; dy < dst_h; ++dy) {
            int sy = (dy * src_h_) / dst_h;
            if (bottom_up) sy = (src_h_ - 1) - sy;
            const size_t row_off = static_cast<size_t>(sy) * static_cast<size_t>(abs_stride);
            if (row_off >= cur_len) continue;
            const uint8_t* srow = raw + row_off;
            uint8_t* drow = dst + static_cast<size_t>(dy) * dst_w;

            if (fmt_ == PixelFmt::NV12) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    drow[dx] = srow[sx];
                }
            } else if (fmt_ == PixelFmt::YUY2) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    drow[dx] = srow[sx * 2];
                }
            } else if (fmt_ == PixelFmt::RGB32) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    const uint8_t* px = srow + sx * 4;
                    drow[dx] = static_cast<uint8_t>((px[0] * 29u + px[1] * 150u + px[2] * 77u) >> 8);
                }
            }
        }
    }

    void copy_to_bgra(const uint8_t* raw, DWORD cur_len,
                      uint8_t* dst, int dst_w, int dst_h) const noexcept {
        const bool bottom_up = (stride_ < 0);
        const int abs_stride = bottom_up ? -stride_ : stride_;
        if (abs_stride == 0) return;

        // Fast 1:1 RGB32 copy
        if (fmt_ == PixelFmt::RGB32 && dst_w == src_w_ && dst_h == src_h_) {
            const size_t row_bytes = static_cast<size_t>(dst_w) * 4;
            for (int dy = 0; dy < dst_h; ++dy) {
                int sy = bottom_up ? (src_h_ - 1 - dy) : dy;
                size_t off = static_cast<size_t>(sy) * static_cast<size_t>(abs_stride);
                if (off + row_bytes <= cur_len) {
                    std::memcpy(dst + static_cast<size_t>(dy) * row_bytes, raw + off, row_bytes);
                }
            }
            return;
        }

        for (int dy = 0; dy < dst_h; ++dy) {
            int sy = (dy * src_h_) / dst_h;
            if (bottom_up) sy = (src_h_ - 1) - sy;
            size_t row_off = static_cast<size_t>(sy) * static_cast<size_t>(abs_stride);
            if (row_off >= cur_len) continue;
            const uint8_t* srow = raw + row_off;
            uint8_t* drow = dst + static_cast<size_t>(dy) * dst_w * 4;

            if (fmt_ == PixelFmt::RGB32) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    std::memcpy(drow + dx * 4, srow + sx * 4, 4);
                }
            } else if (fmt_ == PixelFmt::NV12) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    uint8_t y = srow[sx];
                    drow[dx * 4 + 0] = y; drow[dx * 4 + 1] = y; drow[dx * 4 + 2] = y; drow[dx * 4 + 3] = 255;
                }
            } else if (fmt_ == PixelFmt::YUY2) {
                for (int dx = 0; dx < dst_w; ++dx) {
                    int sx = (dx * src_w_) / dst_w;
                    uint8_t y = srow[sx * 2];
                    drow[dx * 4 + 0] = y; drow[dx * 4 + 1] = y; drow[dx * 4 + 2] = y; drow[dx * 4 + 3] = 255;
                }
            }
        }
    }

    IMFMediaSource* source_ = nullptr;
    IMFSourceReader* reader_ = nullptr;
    std::string name_;
    int src_w_ = 0;
    int src_h_ = 0;
    int stride_ = 0;
    double target_fps_ = 0.0;
    PixelFmt fmt_ = PixelFmt::None;
};

// Decoupled background capture thread with wait-free atomic triple-buffering.
// The neural clock NEVER blocks waiting for USB frames.
class AsyncCameraMF {
public:
    AsyncCameraMF() = default;
    ~AsyncCameraMF() { stop(); }

    AsyncCameraMF(const AsyncCameraMF&) = delete;
    AsyncCameraMF& operator=(const AsyncCameraMF&) = delete;

    bool start(int cam_index, int retina_w, int retina_h) {
        stop();

        retina_w_ = retina_w;
        retina_h_ = retina_h;
        const size_t n = static_cast<size_t>(retina_w) * static_cast<size_t>(retina_h);
        for (int i = 0; i < 3; ++i) {
            buffers_[i].assign(n, 0);
        }
        back_idx_ = 0;
        mid_state_.store(1u, std::memory_order_relaxed); // slot 1, dirty = 0
        front_idx_ = 2;
        frames_captured_.store(0, std::memory_order_relaxed);
        ready_.store(false, std::memory_order_relaxed);
        open_ok_.store(false, std::memory_order_relaxed);
        stop_req_.store(false, std::memory_order_relaxed);

        worker_ = std::thread([this, cam_index]() { run_worker(cam_index); });

        // Wait briefly until camera open succeeds or fails
        while (!ready_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!open_ok_.load(std::memory_order_acquire)) {
            stop();
            return false;
        }
        return true;
    }

    void stop() {
        stop_req_.store(true, std::memory_order_release);
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    // Wait-free read of the latest retinal grayscale frame (never blocks!)
    // Returns pointer to W*H grayscale buffer and sets `is_new` if a fresh USB frame arrived.
    const uint8_t* latest_gray(bool* is_new = nullptr) noexcept {
        uint32_t st = mid_state_.load(std::memory_order_acquire);
        bool fresh = (st & 4u) != 0;
        if (fresh) {
            uint32_t old = mid_state_.exchange(front_idx_ & 3u, std::memory_order_acq_rel);
            front_idx_ = old & 3u;
        }
        if (is_new) *is_new = fresh;
        return buffers_[front_idx_].data();
    }

    uint64_t frames_captured() const noexcept { return frames_captured_.load(std::memory_order_relaxed); }
    int src_width() const noexcept { return src_w_; }
    int src_height() const noexcept { return src_h_; }
    const std::string& name() const noexcept { return name_; }
    const char* fmt_name() const noexcept { return fmt_name_.c_str(); }

private:
    void run_worker(int cam_index) {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        const bool com_inited = SUCCEEDED(hr);

        CameraMF cam;
        if (!cam.open(cam_index, retina_w_, retina_h_)) {
            open_ok_.store(false, std::memory_order_release);
            ready_.store(true, std::memory_order_release);
            if (com_inited) CoUninitialize();
            return;
        }

        src_w_ = cam.src_width();
        src_h_ = cam.src_height();
        name_ = cam.name();
        fmt_name_ = cam.fmt_name();
        open_ok_.store(true, std::memory_order_release);
        ready_.store(true, std::memory_order_release);

        while (!stop_req_.load(std::memory_order_acquire)) {
            if (cam.read_gray(buffers_[back_idx_].data(), retina_w_, retina_h_, 3)) {
                uint32_t old = mid_state_.exchange((back_idx_ & 3u) | 4u, std::memory_order_acq_rel);
                back_idx_ = old & 3u;
                frames_captured_.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        cam.close();
        if (com_inited) CoUninitialize();
    }

    int retina_w_ = 0;
    int retina_h_ = 0;
    int src_w_ = 0;
    int src_h_ = 0;
    std::string name_;
    std::string fmt_name_;

    std::vector<uint8_t> buffers_[3];
    uint32_t back_idx_ = 0;
    std::atomic<uint32_t> mid_state_{1u};
    uint32_t front_idx_ = 2;

    std::atomic<uint64_t> frames_captured_{0};
    std::atomic<bool> ready_{false};
    std::atomic<bool> open_ok_{false};
    std::atomic<bool> stop_req_{false};
    std::thread worker_;
};

// Decoupled background BGRA (RGB32) capture thread with wait-free atomic triple-buffering.
// Used by full-color Magno / Parvo (R, G) / Konio (B) retina separation.
class AsyncCameraBGRA {
public:
    AsyncCameraBGRA() = default;
    ~AsyncCameraBGRA() { stop(); }

    AsyncCameraBGRA(const AsyncCameraBGRA&) = delete;
    AsyncCameraBGRA& operator=(const AsyncCameraBGRA&) = delete;

    bool start(int cam_index, int w, int h) {
        stop();
        w_ = w;
        h_ = h;
        const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
        for (int i = 0; i < 3; ++i) buffers_[i].assign(nbytes, 0);
        back_idx_ = 0;
        mid_state_.store(1u, std::memory_order_relaxed);
        front_idx_ = 2;
        frames_captured_.store(0, std::memory_order_relaxed);
        ready_.store(false, std::memory_order_relaxed);
        open_ok_.store(false, std::memory_order_relaxed);
        stop_req_.store(false, std::memory_order_relaxed);

        worker_ = std::thread([this, cam_index]() { run_worker(cam_index); });
        while (!ready_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!open_ok_.load(std::memory_order_acquire)) {
            stop();
            return false;
        }
        return true;
    }

    void stop() {
        stop_req_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    const uint8_t* latest_bgra(bool* is_new = nullptr) noexcept {
        uint32_t st = mid_state_.load(std::memory_order_acquire);
        bool fresh = (st & 4u) != 0;
        if (fresh) {
            uint32_t old = mid_state_.exchange(front_idx_ & 3u, std::memory_order_acq_rel);
            front_idx_ = old & 3u;
        }
        if (is_new) *is_new = fresh;
        return buffers_[front_idx_].data();
    }

    uint64_t frames_captured() const noexcept { return frames_captured_.load(std::memory_order_relaxed); }
    int src_width() const noexcept { return src_w_; }
    int src_height() const noexcept { return src_h_; }
    const std::string& name() const noexcept { return name_; }
    const char* fmt_name() const noexcept { return fmt_name_.c_str(); }

private:
    void run_worker(int cam_index) {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        const bool com_inited = SUCCEEDED(hr);

        CameraMF cam;
        if (!cam.open(cam_index, w_, h_, /*prefer_rgb32=*/true)) {
            open_ok_.store(false, std::memory_order_release);
            ready_.store(true, std::memory_order_release);
            if (com_inited) CoUninitialize();
            return;
        }

        src_w_ = cam.src_width();
        src_h_ = cam.src_height();
        name_ = cam.name();
        fmt_name_ = cam.fmt_name();
        open_ok_.store(true, std::memory_order_release);
        ready_.store(true, std::memory_order_release);

        while (!stop_req_.load(std::memory_order_acquire)) {
            if (cam.read_bgra(buffers_[back_idx_].data(), w_, h_, 3)) {
                uint32_t old = mid_state_.exchange((back_idx_ & 3u) | 4u, std::memory_order_acq_rel);
                back_idx_ = old & 3u;
                frames_captured_.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        cam.close();
        if (com_inited) CoUninitialize();
    }

    int w_ = 0, h_ = 0;
    int src_w_ = 0, src_h_ = 0;
    std::string name_;
    std::string fmt_name_;

    std::vector<uint8_t> buffers_[3];
    uint32_t back_idx_ = 0;
    std::atomic<uint32_t> mid_state_{1u};
    uint32_t front_idx_ = 2;

    std::atomic<uint64_t> frames_captured_{0};
    std::atomic<bool> ready_{false};
    std::atomic<bool> open_ok_{false};
    std::atomic<bool> stop_req_{false};
    std::thread worker_;
};

} // namespace b4
