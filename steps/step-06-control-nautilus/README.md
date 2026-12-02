# Step 06 - Executive Basal Ganglia, Dual Nautilus Predictive Coding & Pulvinar13 Resonant Tuner

This step connects wide cortical sheets via lateral standing-wave control (no narrow PFC bottleneck):

- `b4_v1/core/executive_bg_sys2.hpp` - `BasalGangliaV1` (`D1-Go`, `D2-NoGo`, `GPi/SNr`, `STN Hyperdirect Stop`) + `System2EpistemicV1` (`BAC`, `MD`, `ACC`, `FEF`, `LC-NE`).
- `b4_v1/core/nautilus_ganglia.hpp` - `DualNautilusCoupler` (`Vis 34..233 <-> Aud 34..233`) with bipolar Predictive Coding (`E+` surprise -> LTP, `E-` omission -> LTD) and Cross-Modal Siphuncle.
- `b4_v1/brain/b4_v1_brain.hpp` - `Pulvinar13` (`BG -> TRN_Pulv -> Pulvinar13` lateral WTA fretboard + `20 ms` Bayesian distal echo cavity).

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
