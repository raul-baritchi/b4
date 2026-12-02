# Step 03 - Binocular Retina, VisualHelix34, Helical Cochlea & Binaural SOC

This step introduces the pure-integer multimodal sensory front-ends (zero FFT, zero timestamps):

- `b4_v1/sensory/fib_retina.hpp` - Binocular Vogel Retina (`2 x 1597`), Horizontal Cell `H1` luminance adaptation (AE/ISO), parallel `Magno / Parvo R-G / Konio B-Y`, stereo disparity & looming.
- `b4_v1/core/topo_atlas.hpp` - Exact topographic coordinate atlas (`FibTopoAtlas`), `VisualThalamoV1` (LGN Magno/Parvo/Konio + 4x Foveal Orientations + V1 L6), and `VisualHelix34` (`34 n = F_9`, isomorphic to `F_oct = 34`).
- `b4_v1/sensory/helical_cochlea_wasapi.hpp` - `HelicalCochlea` (`233` log-frequency bands, `F_oct = 34`, Licklider F0) + `AuditoryBrainstem` Superior Olivary Complex (`LSO_L/R + MNTB + Bayesian MSO -> Decussated IC_L/R`).
- `b4_v1/core/thalamo_a1.hpp` - `ThalamoA1` (MGB Magno/Konio/Parvo -> A1 4x STRF + Binaural EE/EI stripes).

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
