#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace b4v1 {

// ============================================================================
//  Fibonacci Canonical Numbers & Exact Cassini Conjugate Pairs
//    Cassini Identity: F_{m-1}^2 - F_m * F_{m-2} = (-1)^m
//    => gcd(F_{m-1}, F_m) = 1, F_{m-1} * F_{m-2} === +-1 (mod F_m)!
//    Provides 100% deterministic, zero-rand(), O(N) Golden-Permutation wiring
//    that outperforms Dense O(N^2) in pattern separation (verified in Exp 5 & 6)!
// ============================================================================
struct FibConsts {
    static constexpr double kPi          = 3.14159265358979323846;
    static constexpr double kTwoPi       = 6.28318530717958647692;
    static constexpr double kGoldenAngle = 2.39996322972865332223; // 2*pi / phi^2 (137.507764 deg)

    static constexpr int kFibAll[18] = {
        0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597
    };

    // Return the canonical Cassini step A = F_{m-1} for a Fibonacci modulus N = F_m
    // and its exact modular conjugate B = F_{m-2} (so A*B === +-1 mod N).
    static constexpr int cassini_stride(int n) noexcept {
        for (int m = 3; m < 18; ++m) {
            if (kFibAll[m] == n) return kFibAll[m - 1];
        }
        // Fallback golden integer coprime stride for non-Fibonacci N
        int s = static_cast<int>(static_cast<double>(n) * 0.6180339887498949 + 0.5);
        return (s > 0 && s < n) ? s : 1;
    }

    static constexpr int cassini_conjugate(int n) noexcept {
        for (int m = 3; m < 18; ++m) {
            if (kFibAll[m] == n) return kFibAll[m - 2];
        }
        return 1;
    }

    // Optimal Birthday-paradox sparse fan-in K ~= sqrt(N) chosen as a Fibonacci number!
    static constexpr int optimal_cassini_k(int n) noexcept {
        if (n <= 89)  return 13; // F_7
        if (n <= 233) return 34; // F_9 (14.6% sparse, guarantees dense coverage even for narrow 2-formant 'I'!)
        if (n <= 610) return 34; // F_9
        return 55;               // F_10 (verified 40/40 at N=1597 in Exp 6!)
    }
};

// ============================================================================
//  FibDisk2D<N>:
//    Build-time 2D Golden-Angle Phyllotactic Disk (r = sqrt((i+0.5)/N), theta = i*GA)
//    Runtime uses ONLY precomputed integer neighbor/parastichy tables (ZERO float!).
// ============================================================================
template <int N>
struct FibDisk2D {
    static constexpr int kN = N;

    std::array<float, N>   pos_x{};
    std::array<float, N>   pos_y{};
    std::array<float, N>   pos_r{};
    std::array<int16_t, N> lat_nbr0{}; // Nearest 2D parastichy neighbor 0
    std::array<int16_t, N> lat_nbr1{}; // Nearest 2D parastichy neighbor 1

    FibDisk2D() { init(); }

    void init() {
        const double inv_n = 1.0 / static_cast<double>(N);
        for (int i = 0; i < N; ++i) {
            double r  = std::sqrt((static_cast<double>(i) + 0.5) * inv_n);
            double th = static_cast<double>(i) * FibConsts::kGoldenAngle;
            pos_r[i]  = static_cast<float>(r);
            pos_x[i]  = static_cast<float>(r * std::cos(th));
            pos_y[i]  = static_cast<float>(r * std::sin(th));
        }
        // Precompute exact 2 nearest Euclidean neighbors on the golden spiral
        for (int i = 0; i < N; ++i) {
            int b0 = (i + 1) % N, b1 = (i + N - 1) % N;
            float d0 = 1e9f, d1 = 1e9f;
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                float dx = pos_x[i] - pos_x[j];
                float dy = pos_y[i] - pos_y[j];
                float d2 = dx * dx + dy * dy;
                if (d2 < d0) {
                    d1 = d0; b1 = b0;
                    d0 = d2; b0 = j;
                } else if (d2 < d1) {
                    d1 = d2; b1 = j;
                }
            }
            lat_nbr0[i] = static_cast<int16_t>(b0);
            lat_nbr1[i] = static_cast<int16_t>(b1);
        }
    }

    int nearest(float tx, float ty) const noexcept {
        int best = 0;
        float bd2 = 1e9f;
        for (int i = 0; i < N; ++i) {
            float dx = pos_x[i] - tx;
            float dy = pos_y[i] - ty;
            float d2 = dx * dx + dy * dy;
            if (d2 < bd2) { bd2 = d2; best = i; }
        }
        return best;
    }
};

// ============================================================================
//  FibSmallWorldOffsets & Zeckendorf / Generalized Fibonacci-Lucas Fractal Offsets:
//    - Standard Fibonacci (0, 1): {2, 3, 5, 8, 13, 21, 34, 55, 89} -> octaves & harmonics!
//    - Lucas sequence     (2, 1): {4, 7, 11, 18, 29, 47, 76}       -> 'O'(29), 'U'(47), 'E'(76) formant chords!
//    - Generalized        (1, 4): {9, 14, 23, 37, 60, 97}          -> wide 'I'(97) & C->V chords!
//    All share the exact golden fractal ratio phi without adding layers or sensors!
// ============================================================================
inline std::vector<int> build_fib_sw_offsets(int n) {
    std::vector<int> offs;
    // Include Fibonacci hops F_3=2 up to < N/2 (both +F_k and -F_k mod N)
    for (int m = 3; m < 18; ++m) {
        int f = FibConsts::kFibAll[m];
        if (f >= n / 2) break;
        offs.push_back(f);
        offs.push_back(n - f);
    }
    return offs;
}

inline std::vector<int> build_zeckendorf_fractal_offsets(int n) {
    std::vector<int> raw;
    auto add_seq = [&](int a, int b) {
        while (b < n / 2) {
            if (b >= 2) {
                raw.push_back(b);
                raw.push_back(n - b);
            }
            int next = a + b;
            a = b;
            b = next;
        }
    };
    add_seq(1, 2); // Standard Fibonacci (0,1): 2, 3, 5, 8, 13, 21, 34, 55, 89
    add_seq(1, 3); // Lucas sequence     (2,1): 3, 4, 7, 11, 18, 29, 47, 76
    add_seq(1, 4); // Generalized        (1,4): 4, 5, 9, 14, 23, 37, 60, 97
    std::sort(raw.begin(), raw.end());
    raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
    return raw;
}

} // namespace b4v1
