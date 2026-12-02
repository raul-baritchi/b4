#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <malloc.h>
#include <new>
#include <vector>

namespace b4 {

// 64-byte cache-line & AVX2 aligned buffer (padded to multiples of 32 elements)
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count, T init_val = T{}, size_t extra_tail = 0) {
        resize(count, init_val, extra_tail);
    }

    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void resize(size_t count, T init_val = T{}, size_t extra_tail = 0) {
        release();
        if (count == 0) return;
        capacity_ = ((count + extra_tail) + 31) & ~size_t(31);
        size_ = count;
        data_ = static_cast<T*>(_aligned_malloc(capacity_ * sizeof(T), 64));
        if (!data_) throw std::bad_alloc();
        for (size_t i = 0; i < capacity_; ++i) {
            data_[i] = init_val;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return capacity_; }

    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }

private:
    void release() noexcept {
        if (data_) {
            _aligned_free(data_);
            data_ = nullptr;
            size_ = 0;
            capacity_ = 0;
        }
    }

    T* data_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

// Pure-integer uniform parameters for all dyadic neurons (layer-agnostic)
struct NeuronParams {
    static constexpr uint16_t kCaMax = 256;
    static constexpr int kCaShift = 8; // 2^8 = 256

    int16_t base_theta = 110;   // Base firing threshold (>= 1)
    int16_t w_prox = 85;        // Proximal fixed differential input weight (0..1024)
    int16_t w_dist = 75;        // Distal efference-copy Mixer weight (0..255)
    uint16_t delta_ca = 48;     // Local Ca2+ influx per spike (0..256)
    uint8_t leak_v_shift = 3;   // Fast leak on V_pos / V_neg (~1/8 per tick)
    uint8_t leak_ca_shift = 5;  // Slow leak on Ca2+ (~1/32 per tick)
    uint8_t weber_shift = 3;    // Weber-Fechner contrast scaling: +((Vp + Vn) >> weber_shift), >=16 off
    uint8_t ca_theta_shift = 3; // Local Ca2+ threshold adaptation: +(ca >> ca_theta_shift), >=16 off
};

// Uniform Retinotopic Layer of Dyadic Integer Neurons (SoA, 64B aligned)
// State: 8 bytes/neuron (v_pos, v_neg, theta, ca) + 1 byte/neuron spike output (-1, 0, +1).
// Every neuron is identical and layer-agnostic:
//   - Proximal port (A +, B -): fixed differential pair from immediate neighbor layer
//   - Distal port (D): variable Mixer input from 2 stages away, modulated by local Ca2+
struct RetinotopicLayer {
    int width = 0;
    int height = 0;
    size_t count = 0;

    AlignedBuffer<int16_t> v_pos;
    AlignedBuffer<int16_t> v_neg;
    AlignedBuffer<int16_t> theta;
    AlignedBuffer<uint16_t> ca;
    AlignedBuffer<int8_t> spike;

    RetinotopicLayer() = default;

    RetinotopicLayer(int w, int h, int16_t init_theta = 110, size_t spike_tail = 0)
        : width(w),
          height(h),
          count(static_cast<size_t>(w) * static_cast<size_t>(h)),
          v_pos(count, 0),
          v_neg(count, 0),
          theta(count, init_theta),
          ca(count, 0),
          spike(count, 0, spike_tail) {}

    void reset(int16_t init_theta) {
        std::memset(v_pos.data(), 0, v_pos.capacity() * sizeof(int16_t));
        std::memset(v_neg.data(), 0, v_neg.capacity() * sizeof(int16_t));
        std::memset(ca.data(), 0, ca.capacity() * sizeof(uint16_t));
        std::memset(spike.data(), 0, spike.capacity() * sizeof(int8_t));
        for (size_t i = 0; i < theta.capacity(); ++i) {
            theta[i] = init_theta;
        }
    }

    size_t index(int x, int y) const noexcept {
        return static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
    }

    static inline int16_t sat_add_i16(int16_t a, int16_t b) noexcept {
        int32_t s = static_cast<int32_t>(a) + static_cast<int32_t>(b);
        return static_cast<int16_t>(s > 32767 ? 32767 : s);
    }

    // Scalar reference kernel on range [i_begin, i_end): 100% pure integer, exact ground truth
    void step_range_scalar(const NeuronParams& p,
                           const int8_t* in_prox_a,
                           const int8_t* in_prox_b,
                           const int8_t* in_dist,
                           size_t i_begin,
                           size_t i_end) noexcept {
        if (i_end > count) i_end = count;
        if (i_begin >= i_end) return;
        const uint32_t v_mask = (1u << p.leak_v_shift) - 1u;
        const uint32_t ca_mask = (1u << p.leak_ca_shift) - 1u;
        const int16_t w_p = p.w_prox;
        const int16_t w_d = p.w_dist;

        for (size_t i = i_begin; i < i_end; ++i) {
            // 1. Ceiling integer leak (decays cleanly down to 0 without stalling)
            uint16_t vp_u = static_cast<uint16_t>(v_pos[i]);
            uint16_t vn_u = static_cast<uint16_t>(v_neg[i]);
            uint16_t ca_u = ca[i];

            uint16_t leak_vp = static_cast<uint16_t>((static_cast<uint32_t>(vp_u) + v_mask) >> p.leak_v_shift);
            uint16_t leak_vn = static_cast<uint16_t>((static_cast<uint32_t>(vn_u) + v_mask) >> p.leak_v_shift);
            uint16_t leak_ca = static_cast<uint16_t>((static_cast<uint32_t>(ca_u) + ca_mask) >> p.leak_ca_shift);

            int16_t vp = static_cast<int16_t>(vp_u > leak_vp ? vp_u - leak_vp : 0);
            int16_t vn = static_cast<int16_t>(vn_u > leak_vn ? vn_u - leak_vn : 0);
            uint16_t ca_val = static_cast<uint16_t>(ca_u > leak_ca ? ca_u - leak_ca : 0);

            // 2. Proximal fixed differential pair: A (+), B (-)
            if (in_prox_a) {
                const int8_t sa = in_prox_a[i];
                if (sa > 0)      vp = sat_add_i16(vp, w_p);
                else if (sa < 0) vn = sat_add_i16(vn, w_p);
            }
            if (in_prox_b) {
                const int8_t sb = in_prox_b[i];
                if (sb > 0)      vn = sat_add_i16(vn, w_p);
                else if (sb < 0) vp = sat_add_i16(vp, w_p);
            }

            // 3. Distal variable input (Mixer controlled by local Ca2+: exc -> shunting -> inh)
            if (in_dist) {
                const int8_t sd = in_dist[i];
                if (sd != 0) {
                    const int16_t inh_part = static_cast<int16_t>(
                        (static_cast<uint32_t>(w_d) * ca_val) >> NeuronParams::kCaShift);
                    const int16_t exc_part = static_cast<int16_t>(w_d - inh_part);
                    if (sd > 0) {
                        vp = sat_add_i16(vp, exc_part);
                        vn = sat_add_i16(vn, inh_part);
                    } else {
                        vn = sat_add_i16(vn, exc_part);
                        vp = sat_add_i16(vp, inh_part);
                    }
                }
            }

            // 4. Effective threshold: base + Weber-Fechner contrast scaling + local Ca2+ adaptation
            int16_t th_eff = theta[i];
            if (p.weber_shift < 16) {
                const uint32_t sum = static_cast<uint32_t>(vp) + static_cast<uint32_t>(vn);
                const uint32_t weber = sum >> p.weber_shift;
                th_eff = sat_add_i16(th_eff, static_cast<int16_t>(weber > 32767u ? 32767u : weber));
            }
            if (p.ca_theta_shift < 16) {
                const int16_t ca_adapt = static_cast<int16_t>(ca_val >> p.ca_theta_shift);
                th_eff = sat_add_i16(th_eff, ca_adapt);
            }

            // 5. Dyadic balance comparison, subtractive reset, and local Ca2+ influx
            const int16_t diff_pos = vp > vn ? static_cast<int16_t>(vp - vn) : int16_t(0);
            const int16_t diff_neg = vn > vp ? static_cast<int16_t>(vn - vp) : int16_t(0);

            int8_t sp = 0;
            if (diff_pos >= th_eff) {
                sp = 1;
                vp = static_cast<int16_t>(vp - th_eff);
                uint32_t next_ca = static_cast<uint32_t>(ca_val) + p.delta_ca;
                ca_val = static_cast<uint16_t>(next_ca > NeuronParams::kCaMax ? NeuronParams::kCaMax : next_ca);
            } else if (diff_neg >= th_eff) {
                sp = -1;
                vn = static_cast<int16_t>(vn - th_eff);
                uint32_t next_ca = static_cast<uint32_t>(ca_val) + p.delta_ca;
                ca_val = static_cast<uint16_t>(next_ca > NeuronParams::kCaMax ? NeuronParams::kCaMax : next_ca);
            }

            v_pos[i] = vp;
            v_neg[i] = vn;
            ca[i] = ca_val;
            spike[i] = sp;
        }
    }

    // Scalar reference kernel over full layer
    void step_scalar(const NeuronParams& p,
                     const int8_t* in_prox_a,
                     const int8_t* in_prox_b,
                     const int8_t* in_dist) noexcept {
        step_range_scalar(p, in_prox_a, in_prox_b, in_dist, 0, count);
    }

    // AVX2 SIMD kernel on aligned range [i_begin, i_end): 16 neurons/iter, 100% bit-exact with scalar!
    void step_range_avx2(const NeuronParams& p,
                         const int8_t* in_prox_a,
                         const int8_t* in_prox_b,
                         const int8_t* in_dist,
                         size_t i_begin,
                         size_t i_end) noexcept {
        if (i_end > count) i_end = count;
        if (i_begin >= i_end) return;
        if ((i_begin & 15u) != 0) {
            step_range_scalar(p, in_prox_a, in_prox_b, in_dist, i_begin, i_end);
            return;
        }
        const __m256i zero = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi16(1);
        const __m256i all_ones = _mm256_set1_epi16(-1);
        const __m256i v_mask = _mm256_set1_epi16(static_cast<int16_t>((1u << p.leak_v_shift) - 1u));
        const __m256i ca_mask = _mm256_set1_epi16(static_cast<int16_t>((1u << p.leak_ca_shift) - 1u));
        const __m256i w_p = _mm256_set1_epi16(p.w_prox);
        const __m256i w_d = _mm256_set1_epi16(p.w_dist);
        const __m256i delta_ca_v = _mm256_set1_epi16(static_cast<int16_t>(p.delta_ca));
        const __m256i ca_max_v = _mm256_set1_epi16(static_cast<int16_t>(NeuronParams::kCaMax));
        const __m256i max_i16 = _mm256_set1_epi16(32767);

        const __m128i shift_v = _mm_cvtsi32_si128(p.leak_v_shift);
        const __m128i shift_ca = _mm_cvtsi32_si128(p.leak_ca_shift);
        const __m128i shift_web = _mm_cvtsi32_si128(p.weber_shift < 16 ? p.weber_shift : 16);
        const __m128i shift_ca_th = _mm_cvtsi32_si128(p.ca_theta_shift < 16 ? p.ca_theta_shift : 16);
        const bool use_weber = (p.weber_shift < 16);
        const bool use_ca_th = (p.ca_theta_shift < 16);

        int16_t* vp_ptr = v_pos.data();
        int16_t* vn_ptr = v_neg.data();
        const int16_t* th_ptr = theta.data();
        uint16_t* ca_ptr = ca.data();
        int8_t* sp_ptr = spike.data();

        const size_t n_vec = i_end & ~size_t(15);
        for (size_t i = i_begin; i < n_vec; i += 16) {
            __m256i vp = _mm256_load_si256(reinterpret_cast<const __m256i*>(vp_ptr + i));
            __m256i vn = _mm256_load_si256(reinterpret_cast<const __m256i*>(vn_ptr + i));
            __m256i th = _mm256_load_si256(reinterpret_cast<const __m256i*>(th_ptr + i));
            __m256i ca_v = _mm256_load_si256(reinterpret_cast<const __m256i*>(ca_ptr + i));

            // 1. Ceiling leak
            __m256i leak_vp = _mm256_srl_epi16(_mm256_adds_epu16(vp, v_mask), shift_v);
            __m256i leak_vn = _mm256_srl_epi16(_mm256_adds_epu16(vn, v_mask), shift_v);
            __m256i leak_ca = _mm256_srl_epi16(_mm256_adds_epu16(ca_v, ca_mask), shift_ca);

            vp = _mm256_subs_epu16(vp, leak_vp);
            vn = _mm256_subs_epu16(vn, leak_vn);
            ca_v = _mm256_subs_epu16(ca_v, leak_ca);

            // 2. Proximal fixed differential inputs A (+), B (-)
            if (in_prox_a) {
                __m256i sa = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_prox_a + i)));
                __m256i sa_pos = _mm256_cmpgt_epi16(sa, zero);
                __m256i sa_neg = _mm256_cmpgt_epi16(zero, sa);
                vp = _mm256_adds_epi16(vp, _mm256_and_si256(w_p, sa_pos));
                vn = _mm256_adds_epi16(vn, _mm256_and_si256(w_p, sa_neg));
            }
            if (in_prox_b) {
                __m256i sb = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_prox_b + i)));
                __m256i sb_pos = _mm256_cmpgt_epi16(sb, zero);
                __m256i sb_neg = _mm256_cmpgt_epi16(zero, sb);
                vn = _mm256_adds_epi16(vn, _mm256_and_si256(w_p, sb_pos));
                vp = _mm256_adds_epi16(vp, _mm256_and_si256(w_p, sb_neg));
            }

            // 3. Distal variable Mixer input controlled by local Ca2+
            if (in_dist) {
                __m256i sd = _mm256_cvtepi8_epi16(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_dist + i)));
                __m256i sd_pos = _mm256_cmpgt_epi16(sd, zero);
                __m256i sd_neg = _mm256_cmpgt_epi16(zero, sd);

                __m256i inh_part = _mm256_srli_epi16(_mm256_mullo_epi16(w_d, ca_v), NeuronParams::kCaShift);
                __m256i exc_part = _mm256_sub_epi16(w_d, inh_part);

                __m256i dist_vp = _mm256_or_si256(_mm256_and_si256(exc_part, sd_pos),
                                                  _mm256_and_si256(inh_part, sd_neg));
                __m256i dist_vn = _mm256_or_si256(_mm256_and_si256(inh_part, sd_pos),
                                                  _mm256_and_si256(exc_part, sd_neg));
                vp = _mm256_adds_epi16(vp, dist_vp);
                vn = _mm256_adds_epi16(vn, dist_vn);
            }

            // 4. Effective threshold: base + Weber-Fechner + Ca2+ adaptation
            __m256i th_eff = th;
            if (use_weber) {
                __m256i sum = _mm256_adds_epu16(vp, vn);
                __m256i weber = _mm256_srl_epi16(sum, shift_web);
                weber = _mm256_min_epu16(weber, max_i16);
                th_eff = _mm256_adds_epi16(th_eff, weber);
            }
            if (use_ca_th) {
                __m256i ca_adapt = _mm256_srl_epi16(ca_v, shift_ca_th);
                th_eff = _mm256_adds_epi16(th_eff, ca_adapt);
            }

            // 5. Dyadic comparison (overflow-free: diff_pos, diff_neg, th_eff all in [0, 32767])
            __m256i diff_pos = _mm256_subs_epu16(vp, vn);
            __m256i diff_neg = _mm256_subs_epu16(vn, vp);

            __m256i fire_pos = _mm256_andnot_si256(_mm256_cmpgt_epi16(th_eff, diff_pos), all_ones);
            __m256i fire_neg = _mm256_andnot_si256(_mm256_cmpgt_epi16(th_eff, diff_neg), all_ones);
            fire_neg = _mm256_andnot_si256(fire_pos, fire_neg);

            // Subtractive reset
            vp = _mm256_sub_epi16(vp, _mm256_and_si256(th_eff, fire_pos));
            vn = _mm256_sub_epi16(vn, _mm256_and_si256(th_eff, fire_neg));

            // Local Ca2+ influx
            __m256i fired = _mm256_or_si256(fire_pos, fire_neg);
            ca_v = _mm256_min_epi16(ca_max_v, _mm256_adds_epi16(ca_v, _mm256_and_si256(delta_ca_v, fired)));

            // Pack spikes (-1, 0, +1) -> 16x int8
            __m256i sp16 = _mm256_sub_epi16(_mm256_and_si256(one, fire_pos),
                                            _mm256_and_si256(one, fire_neg));
            __m256i sp_packed = _mm256_packs_epi16(sp16, zero);
            sp_packed = _mm256_permute4x64_epi64(sp_packed, 0xD8);

            _mm256_store_si256(reinterpret_cast<__m256i*>(vp_ptr + i), vp);
            _mm256_store_si256(reinterpret_cast<__m256i*>(vn_ptr + i), vn);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ca_ptr + i), ca_v);
            _mm_store_si128(reinterpret_cast<__m128i*>(sp_ptr + i), _mm256_castsi256_si128(sp_packed));
        }
        if (n_vec < i_end) {
            step_range_scalar(p, in_prox_a, in_prox_b, in_dist, n_vec, i_end);
        }
    }

    // AVX2 SIMD kernel over full layer: 16 uniform neurons per iteration, bit-exact with step_scalar
    void step_avx2(const NeuronParams& p,
                   const int8_t* in_prox_a,
                   const int8_t* in_prox_b,
                   const int8_t* in_dist) noexcept {
        step_range_avx2(p, in_prox_a, in_prox_b, in_dist, 0, count);
    }

    // Clear spikes on an invalidated Morton tile range so stale spikes never leak downstream
    void clear_spikes_range(size_t i_begin, size_t i_end) noexcept {
        if (i_end > count) i_end = count;
        if (i_begin < i_end) std::memset(spike.data() + i_begin, 0, i_end - i_begin);
    }

    // Check if all neurons in [i_begin, i_end) are fully at rest (vp == vn == ca == spike == 0)
    bool is_range_quiet(size_t i_begin, size_t i_end) const noexcept {
        if (i_end > count) i_end = count;
        const int16_t* vp = v_pos.data();
        const int16_t* vn = v_neg.data();
        const uint16_t* ca_p = ca.data();
        const int8_t* sp = spike.data();
        for (size_t i = i_begin; i < i_end; ++i) {
            if (vp[i] != 0 || vn[i] != 0 || ca_p[i] != 0 || sp[i] != 0) return false;
        }
        return true;
    }

    // Direct photoreceptor drive for Layer 0 (grayscale 0..255 -> v_pos)
    void inject_retina_pixels(const uint8_t* gray_pixels, uint8_t pixel_shift = 1) noexcept {
        for (size_t i = 0; i < count; ++i) {
            int16_t drive = static_cast<int16_t>(static_cast<uint16_t>(gray_pixels[i]) >> pixel_shift);
            v_pos[i] = sat_add_i16(v_pos[i], drive);
        }
    }
};

// Full-Resolution Dilated Retinotopic Differential Hierarchy (Zero Parity Blind-Spots!)
// Every layer keeps exact W x H retinotopic alignment:
//   - Odd layers  (1, 3, 5...): horizontal overlapping diff (x, y) (+) vs (x + d, y) (-)
//   - Even layers (2, 4, 6...): vertical   overlapping diff (x, y) (+) vs (x, y + d) (-)
//   - Dilation doubles every 2 stages: d = 1, 1, 2, 2, 4, 4, ... (multiscale receptive fields!)
//   - Distal efference copy for L >= 2: direct 1:1 aligned pointer from L-2 at (x, y) (ZERO copy!)
//   - Top-down update order guarantees exact 1-tick/hop causality:
//       * Direct efference copy L-2 -> L arrives in 1 tick
//       * Differentiated path   L-2 -> L-1 -> L arrives in 2 ticks
class RetinotopicHierarchy {
public:
    NeuronParams params;
    int width = 0;
    int height = 0;
    std::vector<RetinotopicLayer> layers;

    RetinotopicHierarchy(int retina_w, int retina_h, int num_layers, NeuronParams p = {})
        : params(p),
          width(retina_w),
          height(retina_h),
          shifted_b_(static_cast<size_t>(retina_w) * static_cast<size_t>(retina_h), 0) {
        layers.reserve(static_cast<size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            layers.emplace_back(retina_w, retina_h, params.base_theta);
        }
    }

    size_t total_neurons() const noexcept {
        return layers.size() * static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    static int layer_dilation(int l) noexcept {
        return (l <= 0) ? 0 : (1 << ((l - 1) / 2));
    }

    // Build shifted inhibitory neighbor array B with border clamping (no wraparound)
    const int8_t* build_prox_b(int l) noexcept {
        const auto& prev = layers[static_cast<size_t>(l - 1)];
        const int8_t* src = prev.spike.data();
        int8_t* dst = shifted_b_.data();
        const int d = layer_dilation(l);
        const bool horiz = ((l % 2) == 1);

        if (horiz) {
            const int d_clamped = std::min(d, width);
            const int copy_len = width - d_clamped;
            for (int y = 0; y < height; ++y) {
                const int8_t* srow = src + static_cast<size_t>(y) * width;
                int8_t* drow = dst + static_cast<size_t>(y) * width;
                if (copy_len > 0) {
                    std::memcpy(drow, srow + d_clamped, static_cast<size_t>(copy_len));
                }
                const int8_t border_val = srow[width - 1];
                for (int x = copy_len; x < width; ++x) {
                    drow[x] = border_val;
                }
            }
        } else {
            const int d_clamped = std::min(d, height);
            const int copy_rows = height - d_clamped;
            if (copy_rows > 0) {
                std::memcpy(dst,
                            src + static_cast<size_t>(d_clamped) * width,
                            static_cast<size_t>(copy_rows) * static_cast<size_t>(width));
            }
            const int8_t* last_row = src + static_cast<size_t>(height - 1) * width;
            for (int y = copy_rows; y < height; ++y) {
                std::memcpy(dst + static_cast<size_t>(y) * width, last_row, static_cast<size_t>(width));
            }
        }
        return dst;
    }

    // Advance entire hierarchy by 1 tick (top-down for exact 1-tick causality per stage)
    void step(const uint8_t* retina_gray, bool use_avx2 = true, uint8_t pixel_shift = 1) noexcept {
        for (int l = static_cast<int>(layers.size()) - 1; l >= 1; --l) {
            const int8_t* prox_a = layers[static_cast<size_t>(l - 1)].spike.data();
            const int8_t* prox_b = build_prox_b(l);
            const int8_t* dist = (l >= 2) ? layers[static_cast<size_t>(l - 2)].spike.data() : nullptr;

            if (use_avx2) {
                layers[static_cast<size_t>(l)].step_avx2(params, prox_a, prox_b, dist);
            } else {
                layers[static_cast<size_t>(l)].step_scalar(params, prox_a, prox_b, dist);
            }
        }

        // Layer 0 (Retina): direct pixel drive, no proximal/distal spikes
        if (retina_gray) {
            layers[0].inject_retina_pixels(retina_gray, pixel_shift);
        }
        if (use_avx2) {
            layers[0].step_avx2(params, nullptr, nullptr, nullptr);
        } else {
            layers[0].step_scalar(params, nullptr, nullptr, nullptr);
        }
    }

private:
    AlignedBuffer<int8_t> shifted_b_;
};

// ============================================================================
//  UNIVERSAL HOT / COLD ARCHITECTURE FOR THE ENTIRE CNS
//  - Hot path (`RetinotopicLayer`): 8+1 B/neuron, untouched AVX2 performance.
//  - Cold metadata (`NeuronCold` + 64-bit `NeuronAddr`): NEVER touched inside
//    the hot AVX2 loop! Used for cortical addressing, hemifields, adjacency
//    wiring, plasticity, and global Konio Kernel modulation.
// ============================================================================

enum class Laterality : uint8_t {
    Left      = 0,
    Right     = 1,
    Midline   = 2,
    Bilateral = 3,
};

enum class Structure : uint8_t {
    Unknown     = 0,
    Retina      = 1,
    SC          = 2,  // Superior Colliculus
    IOR         = 3,  // World-space Inhibition of Return
    LGN         = 4,  // Lateral Geniculate Nucleus (visual thalamus)
    MGN         = 5,  // Medial Geniculate Nucleus (auditory thalamus)
    TRN         = 6,  // Thalamic Reticular Nucleus (attentional gate)
    Pulvinar    = 7,
    V1          = 8,
    V2          = 9,
    V4          = 10,
    MT          = 11,
    A1          = 12,
    A2          = 13,
    IC          = 14, // Inferior Colliculus (auditory localization)
    STS         = 15, // Audio-visual association
    KonioKernel = 16, // Sparse, fast CNS-wide control & binding kernel
    EyeMotor    = 17, // Brainstem PPRF / riMLF oculomotor burst neurons
    VocalMotor  = 18, // Vocal tract / speech output motor neurons
    Cochlea     = 19, // Zero-FFT integer tonotopic cochlea (acoustic fovea)
    LSO         = 20, // Lateral Superior Olive (binaural spectral-ILD)
};

enum class Channel : uint8_t {
    Generic    = 0,
    Magno      = 1,
    ParvoR     = 2,
    ParvoG     = 3,
    ParvoRG    = 4, // Red-Green opponent
    Konio      = 5, // Blue-Yellow + global CNS kernel
    AudioL     = 6,
    AudioR     = 7,
    Multimodal = 8,
    Motor      = 9,
    Control    = 10,
};

enum class NeuronRole : uint8_t {
    Internal    = 0,
    Input       = 1, // Sensory / thalamic recipient (e.g. L4)
    OutFF       = 2, // Cortico-cortical feedforward (e.g. L2/3)
    OutFB       = 3, // Cortico-thalamic feedback (e.g. L6)
    OutMotor    = 4, // Subcortical / motor projection (e.g. L5)
    Modulator   = 5, // Konio / TRN global control & gating
};

// Bit-packed 64-bit universal CNS neuron address:
//   [ 1: 0] laterality : 2 bits  (Left / Right / Midline / Bilateral)
//   [ 9: 2] structure  : 8 bits  (Retina, SC, LGN, TRN, V1, A1, KonioKernel, ...)
//   [13:10] channel    : 4 bits  (Magno, ParvoR, ParvoG, ParvoRG, Konio, Audio, ...)
//   [17:14] layer      : 4 bits  (0..15)
//   [21:18] role       : 4 bits  (Internal, Input, OutFF, OutFB, OutMotor, Modulator)
//   [37:22] topo_id    : 16 bits (exact retinal rhombus 0..4095 or auditory band)
//   [45:38] pos_x      : 8 bits  (signed int8_t -127..+127: Left < 0, Right >= 0)
//   [53:46] pos_y      : 8 bits  (signed int8_t -127..+127: Up < 0, Down >= 0)
//   [63:54] sub_id     : 10 bits (orientation / sub-column / reserved)
struct NeuronAddr {
    uint64_t raw = 0;

    static constexpr NeuronAddr pack(Laterality lat,
                                     Structure st,
                                     Channel ch,
                                     uint8_t layer,
                                     NeuronRole role,
                                     uint16_t topo_id,
                                     int8_t pos_x,
                                     int8_t pos_y,
                                     uint16_t sub_id = 0) noexcept {
        uint64_t v = 0;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(lat) & 0x3u)) << 0;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(st))) << 2;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(ch) & 0xFu)) << 10;
        v |= (static_cast<uint64_t>(layer & 0xFu)) << 14;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(role) & 0xFu)) << 18;
        v |= (static_cast<uint64_t>(topo_id)) << 22;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(pos_x))) << 38;
        v |= (static_cast<uint64_t>(static_cast<uint8_t>(pos_y))) << 46;
        v |= (static_cast<uint64_t>(sub_id & 0x3FFu)) << 54;
        return NeuronAddr{v};
    }

    constexpr Laterality laterality() const noexcept { return static_cast<Laterality>(raw & 0x3u); }
    constexpr Structure  structure()  const noexcept { return static_cast<Structure>((raw >> 2) & 0xFFu); }
    constexpr Channel    channel()    const noexcept { return static_cast<Channel>((raw >> 10) & 0xFu); }
    constexpr uint8_t    layer()      const noexcept { return static_cast<uint8_t>((raw >> 14) & 0xFu); }
    constexpr NeuronRole role()       const noexcept { return static_cast<NeuronRole>((raw >> 18) & 0xFu); }
    constexpr uint16_t   topo_id()    const noexcept { return static_cast<uint16_t>((raw >> 22) & 0xFFFFu); }
    constexpr int8_t     pos_x()      const noexcept { return static_cast<int8_t>((raw >> 38) & 0xFFu); }
    constexpr int8_t     pos_y()      const noexcept { return static_cast<int8_t>((raw >> 46) & 0xFFu); }
    constexpr uint16_t   sub_id()     const noexcept { return static_cast<uint16_t>((raw >> 54) & 0x3FFu); }

    // Explicit spatial quadrant & hemifield helpers (O(1), zero external LUT lookup!)
    constexpr uint8_t hemicamp() const noexcept { return pos_x() < 0 ? 0u : 1u; } // 0 = left, 1 = right
    constexpr bool    is_left()  const noexcept { return pos_x() < 0; }
    constexpr bool    is_upper() const noexcept { return pos_y() < 0; }
    // Quadrant: 0=Top-Left, 1=Top-Right, 2=Bottom-Left, 3=Bottom-Right
    constexpr uint8_t quadrant() const noexcept {
        return static_cast<uint8_t>((pos_x() >= 0 ? 1u : 0u) | (pos_y() >= 0 ? 2u : 0u));
    }
};

static_assert(sizeof(NeuronAddr) == 8, "NeuronAddr must be exactly 64 bits");

// Cold structural & routing vectors (NEVER touched inside the hot AVX2 loop!)
struct NeuronCold {
    std::vector<NeuronAddr> addr;       // Universal 64-bit cortical + spatial address
    std::vector<int16_t>    base_theta; // Anatomical resting threshold (for drift-free Konio/TRN modulation)
    std::vector<int32_t>    konio_ctrl; // Index into global KonioKernel (-1 if unlinked)
    std::vector<int32_t>    src_prox_a; // Optional explicit wiring indices (empty for regular/Fibonacci layers)
    std::vector<int32_t>    src_prox_b;
    std::vector<int32_t>    src_dist;
    std::vector<uint16_t>   flags;      // Bitmask (e.g., active channel mask, parvo_K, plasticity)

    void resize(size_t n, int16_t init_theta = 110) {
        addr.assign(n, NeuronAddr{0});
        base_theta.assign(n, init_theta);
        konio_ctrl.assign(n, -1);
        flags.assign(n, 0);
        src_prox_a.clear();
        src_prox_b.clear();
        src_dist.clear();
    }
};

// Universal CNS Neuron Population = Hot AVX2 core + Cold addressing/routing vectors
struct NeuronPopulation {
    RetinotopicLayer hot;
    NeuronCold cold;

    NeuronPopulation() = default;

    NeuronPopulation(int w, int h, int16_t init_theta = 110, size_t spike_tail = 0)
        : hot(w, h, init_theta, spike_tail) {
        cold.resize(hot.count, init_theta);
    }

    size_t count() const noexcept { return hot.count; }

    // Slow-cadence (e.g. 50-100 Hz) Konio Kernel / TRN global threshold modulation:
    // Modulates `hot.theta` around `cold.base_theta` -> ZERO cost inside hot `step_avx2`!
    // Positive Konio spike lowers threshold (opens gate / boosts attention);
    // Negative Konio spike raises threshold (closes gate / suppresses).
    void apply_konio_gate(const int8_t* konio_spikes, size_t konio_count, int16_t mod_delta) noexcept {
        if (!konio_spikes || konio_count == 0) return;
        const size_t n = hot.count;
        int16_t* live_th = hot.theta.data();
        const int16_t* base_th = cold.base_theta.data();
        const int32_t* klink = cold.konio_ctrl.data();

        for (size_t i = 0; i < n; ++i) {
            int32_t m = klink[i];
            if (m < 0 || static_cast<size_t>(m) >= konio_count) continue;
            int8_t ksp = konio_spikes[m];
            int32_t th = static_cast<int32_t>(base_th[i]);
            if (ksp > 0)      th -= mod_delta; // open gate (more sensitive)
            else if (ksp < 0) th += mod_delta; // close gate (suppress)
            live_th[i] = static_cast<int16_t>(std::clamp<int32_t>(th, 12, 32000));
        }
    }

    // Helper: inject opponent integer signals directly into (v_pos, v_neg)
    // E.g. Parvo R-G opponency (R -> v_pos, G -> v_neg) or Konio B-Y (B -> v_pos, (R+G)/2 -> v_neg)
    void inject_opponent(const int32_t* pos_in, const int32_t* neg_in,
                         const uint8_t* active_mask = nullptr, uint8_t shift = 1) noexcept {
        const size_t n = hot.count;
        int16_t* vp = hot.v_pos.data();
        int16_t* vn = hot.v_neg.data();
        for (size_t i = 0; i < n; ++i) {
            if (active_mask && active_mask[i] == 0) continue;
            if (pos_in && pos_in[i] > 0) {
                vp[i] = RetinotopicLayer::sat_add_i16(vp[i], static_cast<int16_t>(pos_in[i] >> shift));
            }
            if (neg_in && neg_in[i] > 0) {
                vn[i] = RetinotopicLayer::sat_add_i16(vn[i], static_cast<int16_t>(neg_in[i] >> shift));
            }
        }
    }
};

} // namespace b4
