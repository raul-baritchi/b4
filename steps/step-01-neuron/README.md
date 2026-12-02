# Step 01 - Uniform Dyadic Integer Neuron (`neuron.hpp`)

This first step isolates the single atomic building block used identically across all `215,271` neurons of B4 v1.0.

## Core Properties
1. **8-Byte Pure-Integer State** (`SoA`, 64-byte aligned): `int16_t v_pos`, `int16_t v_neg`, `int16_t theta`, `uint16_t ca`, plus `int8_t spike in {-1, 0, +1}`.
2. **Ceiling Integer Leak**: decays cleanly to exact `0` with zero floating-point drift.
3. **Ca2+-Modulated Distal Mixer**: distal input (`pd`) facilitates when resting (`ca` low) and automatically shunts when fatigued (`ca` high).
4. **Bayesian Distal Inequality**: when `w_dist * (1 << leak_v_shift) < base_theta`, distal prediction alone causes **0 hallucinations** in silence, yet rescues sub-threshold proximal coincidence cleanly.
5. **Bit-Exact `AVX2 == Scalar`**: `_mm256` vector kernel produces `0` bit differences against the reference scalar loop.

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED` (`Silence`, `Bayesian Distal Confirmation`, `Bit-Exact AVX2 == Scalar`, `Throughput`).
