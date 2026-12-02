# Step 05 - Visual Hierarchy, Dual-Hemisphere Neocortex (164k, 8T) & Language

This step scales B4 to full cortical hierarchy and multi-core determinism:

- `b4_v1/core/visual_hierarchy.hpp` - `VisualHierarchyV1` (`3,207 n`): V2 CO Stripes (Border-Ownership + Junctions), Dorsal MT motion-surge detector, Ventral V4/IT, and LIP.
- `b4_v1/core/laminar_neocortex.hpp` - Dual-Hemisphere 4-layer sheets (`Hemi_L` fast Gamma vs `Hemi_R` slow Theta) bridged by `CorpusCallosum233` (`6 ms` delay).
- `b4_v1/core/scalable_neocortex.hpp` + `src/b4_pool.hpp` - `ScalableNeocortex6L` (`164,352 n`, `64` macro-columns, `TileSleep`) executing with bit-exact `1T == 8T` determinism (`diff = 0`).
- `b4_v1/core/language_cortex_v1.hpp` - Hickok & Poeppel `LanguageCortexV1` (`Wernicke 610 + Broca BA44 377 + BA45 89`).

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
