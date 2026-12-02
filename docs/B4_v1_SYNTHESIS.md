# B4 v1.0 - Architectural Synthesis (Mathematics, Computation, Biology & Robotics)

> **An autonomous multimodal spiking brain in C++20**, built exclusively from uniform pure-integer dyadic neurons (`AVX2 == Scalar` bit-exact), with zero backpropagation, zero FFT, zero floating-point math on neural/DSP hot paths, and zero hardcoded letter or phoneme dictionaries.

---

## 1. Quick Profile & Verified Invariants

| Dimension | Verified Value (`b4_v1_eval.exe`) |
|---|---|
| **Uniform B4 Neurons (`AVX2`)** | **215,271** (structurally identical across the entire brain; `neuron.hpp`) |
| **Plastic `CassiniBridge` Synapses** | **330,809** ($O(N)$ coprime topology, zero dense $O(N^2)$ matrices) |
| **SIMD & Multi-Core Determinism** | `AVX2 == Scalar`: `diff = 0` (`T1`) / `1T == 8T`: `diff = 0` (`T22`) |
| **Real-Time Throughput** | **`646 us / tick`** @ `1000 Hz` (`1.5x` real-time on desktop CPU) |
| **Silence & Zero Hallucinations** | `0` spikes, `0` PCM, `0` SC, `0` LTP with zero input (`T2`) |
| **Deterministic Verification Suite** | **`55 / 55 PASSED`**, **`0` warnings** (`-std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic`) |
| **External Dependencies** | **Zero** (pure C++20 + Win32 / WASAPI / MediaFoundation / GDI) |
| **Live Hardware Validation** | Repeatable live camera-to-voice letter association & naming (`A`, `U`) |

---

## 2. Mathematical Foundation

### 2.1 The Uniform Dyadic B4 Neuron (`8 B` state + `1 B` spike)
Every one of the `215,271` neurons executes the exact same pure-integer discrete recurrence (`int16_t v_pos, v_neg, theta`, `uint16_t ca`, `int8_t spike in {-1, 0, +1}`):

1. **Ceiling integer leak** (decays cleanly to exact `0` with zero residual drift):
   $$V_p \leftarrow V_p - \left\lceil \frac{V_p}{2^{s_v}} \right\rceil, \qquad V_n \leftarrow V_n - \left\lceil \frac{V_n}{2^{s_v}} \right\rceil, \qquad Ca \leftarrow Ca - \left\lceil \frac{Ca}{2^{s_{ca}}} \right\rceil$$
2. **Differential proximal pair** (`pa` excitatory `+w_prox`, `pb` inhibitory `-w_prox`) + **$Ca^{2+}$-modulated distal Mixer** (`pd`):
   $$w_{\text{inh}} = \left\lfloor \frac{w_{\text{dist}} \cdot Ca}{256} \right\rfloor, \qquad w_{\text{exc}} = w_{\text{dist}} - w_{\text{inh}}$$
   *(At rest, distal feedback facilitates; when $Ca^{2+}$ is elevated after firing, the same distal channel automatically shifts to shunting inhibition, preventing runaway reverberation.)*
3. **Weber-Fechner contrast + local $Ca^{2+}$ adaptive threshold**:
   $$\theta_{\text{eff}} = \theta_i + \left\lfloor \frac{V_p + V_n}{2^{s_w}} \right\rfloor + \left\lfloor \frac{Ca}{2^{s_\theta}} \right\rfloor$$
   Fires `spike = +1` if $V_p - V_n \ge \theta_{\text{eff}}$ (or `-1` if $V_n - V_p \ge \theta_{\text{eff}}$), resetting `v_pos = v_neg = 0` and adding local calcium $Ca \leftarrow \min(256, Ca + \Delta Ca)$.

### 2.2 Bayesian Distal Inequality (Zero-Hallucination Guarantee)
Across all predictive coding, thalamic bypass (`LGN -> V4`, `Thal -> L5`), Siphuncle, and `Pulvinar13` resonant echo pathways:
$$V_{\text{eq,dist}} = w_{\text{dist}} \cdot 2^{\text{leak\_v\_shift}} < \theta_{\text{base}}$$
For example, in `Pulvinar13`: $10 \times 2^3 = 80 < 90$. A distal prediction **can never trigger a spike alone**; it exclusively lowers the gap to threshold when paired with genuine proximal sensory coincidence.

### 2.3 Fibonacci, Cassini, Zeckendorf/Lucas Geometry & Helical Isomorphism
- **Fibonacci / prime layer sizes**: all layers live on the $F_k$ ladder: `13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597`.
- **Vogel Retinal Disk**: `1597` photoreceptors arranged on a golden-angle spiral ($\varphi \approx 137.508^\circ$) with log-polar foveal magnification (`377` Parvo fovea, `144` Konio anchors) and an exact topographic coordinate atlas (`FibTopoAtlas`, `L6 -> TRN` loop error `0.035`).
- **$O(N)$ Associative Networking via Cassini's Identity**:
  $$F_{n-1} F_{n+1} - F_n^2 = (-1)^n \implies \gcd(144, 233) = 1$$
  `CassiniBridge<A, B, Fan>` wires each neuron with a small fixed Fibonacci fanout (`13..34`) using coprime Cassini strides (`144 mod 233`), yielding uniform $O(N)$ mixing without dense $O(N^2)$ weight matrices and bidirectional `A <-> B` recall (`10/10` in `T5`).
- **Zeckendorf / Lucas Fractal Chords**: on `N = 233`, offsets `29, 47, 76, 97` (`T27`) build constructive multi-feature interference without periodic aliasing.
- **Tonotopic <-> Retinotopic Helical Isomorphism (`F_9 = 34`)**:
  - **Auditory (`HelicalCochlea`)**: `233` log-frequency bands (`7 oct x 34 nodes/octave`, `F_oct = 34`). Pitch shifts translate the spectrum by an exact integer step while preserving relative formant intervals (`cos(110 Hz, 240 Hz) = 0.964` in `T6`).
  - **Visual (`VisualHelix34`)**: `34` log-polar neurons (`6 log-r rings x 4 V1 orientations + V2 junctions + scale carrier`), isomorphic to `F_oct = 34` -> `2.2x` zoom-invariant naming (`0.65x -> 1.45x`) of same-color letters (`T53`, `T54`).

---

## 3. Computational Architecture

- **64-byte aligned `SoA` memory layout** (`AlignedBuffer<T>`, padded to 32-element multiples) - zero heap allocations in the `1000 Hz` loop.
- **Bit-exact AVX2 SIMD**: the `_mm256` kernel matches the reference scalar path bit-for-bit across all `215,271` neurons (`T1 diff = 0`), eliminating floating-point drift and non-determinism.
- **Deterministic multi-core execution (`B4ThreadPool`)**: the 6-layer neocortical sheet (`ScalableNeocortex6L`, `164,352 n`, `64` macro-columns) executes across 8 threads with exact deterministic reduction (`1T == 8T diff = 0`, `T22`).
- **TileSleep & Biological Multi-Rate Scheduling**:
  - `1000 Hz` (`1 ms`): Retina, Cochlea + Binaural SOC, LGN/MGB, TRN, V1/A1, SC, Pulvinar13, BG, Premotor/Vocal.
  - `250 Hz` (`4 ms`, Gamma cadence): Hippocampus (`DG/CA3/CA1`) and `DualNautilus` (`naut_vis <-> naut_aud`).
  - `TileSleep`: inactive neocortical macro-columns skip computation cleanly (`0` idle overhead).
- **Observability & Sleep-Dissociated Persistence**:
  - Structured binary snapshot `B4SNAP01` (TLV + `FNV-1a 64-bit` checksum + `.json` telemetry + `diff` engine in `b4_v1_inspect.exe`) triggered strictly manually (`[W]`/`[O]`/`--load`), **100% dissociated** from biological `SCN <-> VLPO` sleep.
  - Zero-FFT spectral probe (`b4_v1_probe.exe`): pure-integer autocorrelation and cross-correlation (`4..83 Hz`, Theta/Alpha/Beta/Gamma bands).

---

## 4. Biological Architecture

### 4.1 Signal Flow & Standing-Wave Control

```mermaid
flowchart LR
    subgraph SENS["1. Sensory (Binocular + Binaural)"]
        RET["Vogel Retina 2x1597<br/>H1 AE/ISO | Magno/Parvo/Konio | Stereo"]
        COCH["HelicalCochlea 233<br/>F_oct=34 | SOC LSO/MNTB/MSO -> IC"]
    end

    subgraph THAL["2. First-Order Thalamus & TRN Gate"]
        LGN["LGN + V1 4xOri + VisualHelix34"]
        MGB["MGB + A1 4xSTRF (0/90/+-45 deg)"]
        TRN["TRN_vis & TRN_aud<br/>L6 Spotlight + 1:1 Corollary + VLPO Gate"]
    end

    subgraph CTX["3. Wide Cortex (No Narrow Bottleneck)"]
        VH["V2/MT/V4/IT/LIP (3,207 n)<br/>Color x VisualHelix34 -> WHAT (233)"]
        HEMI["Hemi_L (Gamma) <-> Callosum 6ms <-> Hemi_R (Theta)<br/>+ Neocortex 6L (164,352 n)"]
        NAUT["DualNautilus (Vis 34..233 <-> Aud 34..233)<br/>Siphuncle + Predictive Coding (E+ / E-)"]
    end

    subgraph CTRL["4. Lateral Tuning & Executive Control"]
        SC["SC (89 n) A/V Coincidence"]
        BG["Basal Ganglia (89 n)<br/>D1-Go | D2-NoGo | GPi | STN"]
        PULV["TRN_Pulv (13) -> Pulvinar13 (13)<br/>Lateral Fretboard + 20ms Echo -> L1 Distal"]
        SYS2["System 2 (2,322 n)<br/>BAC | MD | ACC | FEF | LC-NE"]
    end

    subgraph MEM["5. Memory & Biological Sleep"]
        HIPP["Hippocampus DG/CA3/CA1 + SWR"]
        SLEEP["SCN <-> VLPO | Process-S Nap | SHY"]
    end

    subgraph MOT["6. Language & Native Vocal Tract"]
        LANG["Wernicke 610 | Broca BA44/45 | Spt/PM"]
        VOC["PAG34 | ArticulatoryGanglion | InverseCochlearVocal<br/>+ BabbleCal Reafference"]
    end

    RET --> LGN --> VH --> HEMI
    COCH --> MGB --> HEMI
    LGN --> NAUT
    COCH --> NAUT
    TRN -.-> LGN
    TRN -.-> MGB
    RET --> SC
    COCH --> SC
    VH --> SC
    SC --> BG
    BG -->|"Lateral Fretboard"| PULV
    PULV -->|"L1 Distal Phase (ch2..ch4)"| NAUT
    VH --> HIPP
    COCH --> HIPP
    SLEEP -.->|"Sleep Gate + SHY"| TRN
    HIPP -->|"SWR Replay"| VH
    VH --> LANG --> VOC
    VOC -.->|"1:1 Corollary"| TRN
    HEMI --> SYS2
```

### 4.2 Wide Cortex + Lateral Standing-Wave Tuning (`BG -> TRN_Pulv -> Pulvinar13`)
The cortex **does not narrow** into a low-dimensional PFC bottleneck: sensory and associative sheets remain wide (`233`, `34..233`, `164k`). Dimensional selection and standing-wave tuning happen **laterally**:
1. **`BG -> TRN_Pulv -> Pulvinar13`**: Basal Ganglia selectively engages lateral GABAergic shunting (`trn_pulv`, acting like frets on a guitar string) to mute competing modes while a `20 ms` Bayesian distal echo cavity locks constructive Vis <-> Aud interference and phase-aligns `DualNautilus` via **L1 distal projections** (`NautV <-> A` sync rises from `+0.102` to **`+0.578`**; causal ablation `T55`: `ON = 0.654 > OFF = 0.392`).
2. **Bipolar Predictive Coding (`DualNautilus`)**: each chamber (`34 -> 55 -> 89 -> 144 -> 233`) splits slow Ventral state (Theta) from fast Dorsal error (Gamma): `E+` (`+1` surprise -> LTP) vs. `E-` (`-1` omission -> LTD, `T43`/`T44`).

### 4.3 Four Levels of Memory, Plasticity & Homeostasis
| Level | Biological Mechanism | Time Scale | Function |
|---|---|---|---|
| **Level 1** | Local $Ca^{2+}$ trace & `wm_tract` | `10-300 ms` | Working memory, chronological `C -> V` phonetic order (`S -> A`) |
| **Level 2** | `CassiniBridge` + Hippocampus (`DG -> CA3 -> CA1`) | seconds-minutes | Fast episodic binding, strictly gated by `SC x BG D1-Go` |
| **Level 3** | Intrinsic excitability on `theta[i]` (`Engrams`) | minutes-hours | Lowered firing threshold on coherently active neurons; outlives $Ca^{2+}$ (`T30`) |
| **Level 4** | `SCN <-> VLPO` Sleep + Process-S Nap + `SWR` + `SHY` | sleep/wake cycles | Hippocampus -> Neocortex consolidation with 0 sleep-talking (`T32`) + `SHY` normalization (`T50`) |

### 4.4 Sensory-Motor Hardware Embodiment (The Sculpted Binocular-Binaural Head)
- **Physical Rig**: Two circular USB webcams (**Logitech Brio 300**, each with an integrated front-facing microphone) mounted inside a hand-sculpted organic cranial/owl facial disc (`docs/assets/b4_stereo_head.jpg`):
  - **Prominent central septum**: acts as a real physical **head-shadow acoustic baffle**, generating high-frequency `ILD` cues for `LSO/MNTB` (`T51`) while low frequencies diffract naturally around the septum.
  - **Porous recessed orbits**: act simultaneously as optical lens hoods (suppressing side glare) and acoustic baffles damping internal reflections, at a biological inter-ocular baseline (`~6-7 cm`) for stereo disparity.
- **Vision**: Binocular stereo retina (`2 x 1597`), horizontal cell `H1` adaptation (AE/ISO, `T40`), parallel `Magno` / `Parvo` / `Konio` streams, corticotectal `V2/V4 -> SC` static object attention (`T41`), and scale-invariant `VisualHelix34`.
- **Hearing**: Zero-FFT `HelicalCochlea` (`233` bands) + **Superior Olivary Complex** (`LSO_L/R + MNTB + Bayesian MSO -> Decussated IC`, zero timestamps, smooth proportional azimuth, `T51`) + descending Auditory Fovea (`L5/Wernicke/Broca -> MOC -> OHC Q-factor`, `T26`).
- **Voice & Language**: Pure integer `InverseCochlearVocal` + `ArticulatoryGanglion` (`PA/BA/GA/MA/SA`, `T47`) + `PAG34` + `BabbleCal` closed-loop reafference calibration (`T48`) + `Wernicke / Broca BA44-BA45` (`T19`/`T20`).

---

## 5. Embodied Robotics Extension & Contradictory Command Resolution

B4's uniform neuron, pyramid, and Basal Ganglia circuits map directly to real-time (`1000 Hz`) robotic joint and actuator control - without relying on closed proprietary motion controllers.

### 5.1 Why B4 Natively Handles Contradictory Commands Safely
Conventional robot controllers often deadlock, oscillate violently, or average incompatible targets (e.g., steering straight into an obstacle between a "left" and "right" command). B4 resolves motor conflict natively across three nested timescales:
1. **Cell-Level Co-Contraction (Dyadic Agonist/Antagonist Shunting, `< 1 ms`)**:
   - Each B4 neuron encodes push-pull torque directly (`spike = +1` flex / CW, `spike = -1` extend / CCW, `0` hold), with $Ca^{2+}$ acting as natural velocity damping.
   - When equal opposing drives arrive simultaneously (`v_pos ~= v_neg`), net torque cancels to `0` while Weber-Fechner (`+(v_pos + v_neg) >> weber_shift`) raises `eff_theta` -> **safe physiological stiffening / hold-in-place** instead of chattering.
2. **Executive Conflict Freeze (`ACC -> STN Hyperdirect Stop`, `1 ms`)**:
   - Already verified in `T15`, `T16`, and `T18`: incompatible simultaneous hypotheses or sudden obstacles trigger **ACC conflict -> STN Hyperdirect Freeze**, immediately clamping motor disinhibition until conflict clears.
3. **Winner-Take-All Action Commitment (`BG D1-Go / GPi` + `TRN_Pulv` Fretboard, `5-20 ms`)**:
   - Tonic `GPi` inhibition prevents mixing two incompatible motor plans; lateral `TRN` shunting commits cleanly to a single winning synergy once evidence breaks the tie.

### 5.2 Calibration Without Hardcoded Inverse Kinematics (`BabbleCal` + `E+/E-`)
- **Proprioceptive Helix**: each joint maps encoder angle onto a compact Fibonacci band (`21` or `34` neurons) plus a `delta` band for angular velocity and motor current/load.
- **Self-Supervised Motor Babbling (`PAG34` + `BabbleCal`)**: the robot explores safe joint motions, observes its own end-effector/head motion in the stereo retina + encoders, and learns inverse kinematics and eye-hand / **vestibulo-ocular (VOR)** calibration via gated `CassiniBridge` plasticity.
- **Forward Cerebellar Model (`Nautilus` `T43`/`T44` + `TRN` 1:1 Corollary)**: subtracts predicted self-motion from sensors; unexpected `E+` error immediately flags physical collisions or unknown payloads.

### 5.3 Open Low-Level Hardware Interfaces (Bypassing Proprietary Black Boxes)
Because commercial robots typically lock low-level torque/position loops behind proprietary firmware, the B4 robotics path targets **100% open low-level buses**:
- **Minimal First Rig (2-DOF Pan-Tilt Neck)**: an `ESP32` driving two open-bus smart servos (e.g., **Feetech STS3215** or **Dynamixel XL330** via USB-TTL) directly beneath the sculpted B4 binocular head - turning virtual `SC + FEF + IC azimuth` saccades into physical head orienting with closed-loop VOR calibration.
- **Multi-DOF Open Arms & Direct-Torque Actuators**: open-source **SO-100 / LeRobot** serial-bus arms (`STS3215` with real-time position/speed/load telemetry) or true `1 kHz` FOC/CAN-bus BLDC drivers (**SimpleFOC**, **ODrive**, **VESC**, **Damiao / MIT** actuators).
- **Deterministic Pure-Integer Physics Sandbox (`step-09`)**: a zero-dependency C++20 2-DOF/multi-joint simulator to test motor babbling, collision `E+` detection, and contradictory-command resolution (`ACC -> STN -> BG WTA`) bit-for-bit before connecting hardware.

---

## 6. Staged Git Repository Roadmap (9 Atomic Steps)

Each step builds cleanly with `0` warnings and ships its own minimal verification binary so any reader can understand B4 incrementally from first principles:

| Step / Tag | Minimal Scope | Key Modules | Verification |
|---|---|---|---|
| **`step-01-neuron`** | Pure-integer dyadic neuron + Bayesian distal mixer + bit-exact `AVX2 == Scalar` | `neuron.hpp` | `4/4` (`S1.1..S1.4`) |
| **`step-02-geometry`** | Fibonacci/Vogel disks, pyramids, `ClosedLoopTRN`, `CassiniBridge` $O(N)$, Zeckendorf/Lucas | `fib_geometry`, `fib_pyramid`, `fib_trn`, `cassini_carpet` | `T3`, `T5`, `T27` |
| **`step-03-senses`** | Binocular retina (`H1`, Magno/Parvo/Konio), `VisualHelix34`, Helical Cochlea + Binaural SOC + `A1` | `fib_retina`, `topo_atlas`, `helical_cochlea`, `thalamo_a1` | `T6`, `T23`, `T40`, `T45`, `T46`, `T51`, `T53` |
| **`step-04-vocal`** | `InverseCochlearVocal`, `PAG34`, `ArticulatoryGanglion`, `BabbleCal`, 1:1 corollary | `inverse_cochlear_wasapi` | `T7`, `T9`, `T47`, `T48` |
| **`step-05-cortex`** | `V1->V2/MT/V4/IT/LIP`, Dual-Hemisphere + Callosum `6 ms`, `ScalableNeocortex6L` (`164k`, 8T), Language | `visual_hierarchy`, `laminar_neocortex`, `scalable_neocortex`, `language_cortex_v1` | `T13`, `T14`, `T17`, `T19..T22`, `T24`, `T25`, `T28` |
| **`step-06-control-nautilus`** | `SC(89)`, `BasalGangliaV1`, `System2`, `DualNautilus` (`E+/E-`) + **`BG -> TRN_Pulv -> Pulvinar13`** | `executive_bg_sys2`, `nautilus_ganglia`, `b4_v1_brain` | `T4`, `T11`, `T15`, `T16`, `T18`, `T33..T39`, `T43`, `T44`, `T55` |
| **`step-07-memory-sleep`** | Hippocampus (`DG/CA3/CA1 + SWR`), `theta[i]` Engrams, `SCN <-> VLPO`, Process-S Nap, `SHY`, `B4SNAP01` | `hippocampus_v1`, `circadian_sleep`, `brain_snapshot`, `b4_v1_inspect` | `T29..T32`, `T49`, `T50` |
| **`step-08-live-and-e2e`** | Live stereo agent (`b4_v1_live`), zero-FFT resonance probe (`b4_v1_probe`), full `55/55` suite | `b4_v1_live`, `b4_v1_probe`, `b4_v1_eval`, `build.bat` | `T8`, `T10`, `T41`, `T42`, `T52`, `T54` (`55/55`) |
| **`step-09-robotics`** | Embodied 2-DOF/multi-joint sandbox: proprioceptive helix, `BabbleCal` IK/VOR, contradictory-command `ACC -> STN -> BG` resolution, open serial/CAN bus bridge | `motor_joint_sandbox` (planned) | Deterministic conflict + VOR + collision tests |
