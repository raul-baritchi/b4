# Step 07 - Hippocampus, Circadian Sleep (SCN <-> VLPO), Process-S Nap & BrainSnapshot

This step introduces biological multi-timescale memory, sleep consolidation, and sleep-dissociated persistence:

- `b4_v1/core/hippocampus_v1.hpp` - `HippocampusV1` (`EC -> DG` sparse pattern separation -> `CA3` recurrent completion -> `CA1` SWR replay).
- `b4_v1/core/circadian_sleep.hpp` - `CircadianSleepV1` (`SCN <-> VLPO` flip-flop, dawn blue-light wake, Process-S daytime nap) + `IntrinsicEngramPlasticity` (Level-3 `theta[i]` engrams).
- `b4_v1/core/brain_snapshot.hpp` - `B4SNAP01` TLV binary snapshot + FNV-1a 64-bit checksum + `.json` report + `diff` engine (100% manual, strictly dissociated from biological sleep).

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
