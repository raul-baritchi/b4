# Step 08 - Complete Unified Brain (55/55 Eval Suite), Resonance Probe & Live Stereo Agent

This step builds the complete 215,271-neuron B4 v1.0 system and all four end-user executables:

1. `b4_v1_eval.exe` - Full 55-test deterministic verification suite (`T1..T55`: AVX2 == Scalar, 1T == 8T, E2E visual-to-voice naming, 2.2x zoom-invariant same-color letters, sleep consolidation, binaural SOC, Pulvinar13 causal ablation).
2. `b4_v1_probe.exe` - Zero-FFT pure-integer spectral & retinal hologram resonance probe.
3. `b4_v1_inspect.exe` - Offline `B4SNAP01` snapshot inspector and sleep diff tool.
4. `b4_v1_live.exe` - Live `1000 Hz` binocular-binaural autonomous agent (2x USB cameras, 2x microphones, native WASAPI voice, English ASCII cockpit HUD).

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings across all 4 executables and **`55 / 55 PASSED`** in `b4_v1_eval.exe`.
