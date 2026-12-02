# Step 02 - Fibonacci Geometry, Pyramids, Closed-Loop TRN & Cassini O(N) Bridges

This step introduces the geometric and connectivity primitives that replace dense $O(N^2)$ weight matrices with uniform Fibonacci/Cassini $O(N)$ structures:

- `b4_v1/core/fib_geometry.hpp` - Vogel golden-angle disk, Fibonacci prime ladder (`13..1597`), Cassini coprime stride (`144 mod 233`), and Zeckendorf/Lucas fractal offsets (`29, 47, 76, 97`).
- `b4_v1/core/fib_pyramid.hpp` - Multi-scale Fibonacci pyramid (`VisualPyramid1597`: `1597->987->610->377->233`).
- `b4_v1/core/fib_trn.hpp` - `ClosedLoopTRN<N>` with covert distractor suppression, weak-target rescue, and 1:1 corollary discharge.
- `b4_v1/core/cassini_carpet.hpp` - `CassiniBridge<A, B, Fan>` bidirectional $O(N)$ associative memory + `CassiniCarpet<233>` standing-wave sheet.

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
