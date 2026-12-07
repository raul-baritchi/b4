# Chapter 2: Koniocellular Optimization and the Closed-Loop Corticothalamic Engine

> **Author:** Raoul Baritzki (`raoul.baritzki@gmail.com` / `b04.ro`, Cluj-Napoca, Romania)  
> **Mathematical Formalization & Engineering Collaboration:** Antigravity / Gemini  
> **Previous Chapter:** [Chapter 1 — The Mathematics of Structured Dyadic Neurons, Fibonacci-Prime Architectures, and Koniocellular Channel Control](B4_MATH_CH1_STRUCTURED_NEURONS_KONIO.md)  
> **Scope:** Mathematical optimization of sparse Koniocellular matrix control and complete formalization of B4's multi-order closed-loop corticothalamic circuits (`LGN/MGB <-> V1/A1 L6 <-> TRN`, `L5 <-> Pulvinar13 / MD <-> L1`, and pure-neuronal System I/II arbitration). Core circuits map directly to the open-source **B4 v1.0** codebase in this repository, alongside **B4 v2.0** R&D extensions (`84 / 84` verified invariants).

---

## 1. Conceptual Genesis: From Dual-Camera Submatrix Similarity to an Embodied "Little Organism"

Modern frontier AI treats intelligence primarily as disembodied statistical compression over massive static text corpora. The **B4** project began from an orthogonal premise — and a far more modest, biologically grounded ambition: not to build an abstract AGI or ASI, but an **embodied sensorimotor little organism** (*"un omuleț"*) that earns direct causal access to the physical environment in which it lives.

The entire architecture grew out of a single foundational prototype built during the earliest experiments (originally explored with Gemini 1.5 Pro): **two live camera feeds driving two carpets of pure-integer dyadic neurons, coupled across two submatrices under an explicit local similarity/coincidence constraint**. That first experiment revealed two decisive principles that still govern the full B4 brain:

1. **Coincidence Replaces Global Backpropagation:** When two sensory or cortico-thalamic sheets continuously match local spatiotemporal patterns under opponent (`ON`/`OFF`) balance and a strict similarity/coincidence criterion, coherent physical structure locks rapidly while uncorrelated noise cancels without global error gradients.
2. **Feedback Loops Require a Thalamic Gatekeeper:** Naively closing a feedback loop between cortical carpets immediately causes either uncontrolled epileptic runaway or permanent superposition blur. Biology solved this twice — through **Koniocellular matrix gain control** (sparse contextual modulators optimizing dense core channels) and through **closed-loop corticothalamic gating** (`L6 -> TRN` first-order searchlights [1, 2, 3] and `L5 -> Pulvinar / MD -> L1` higher-order trans-thalamic routing [4, 5, 6]).

This chapter formalizes both optimizations mathematically and proves why their combination keeps B4 stable, sparse, zero-hallucination, and L3-cache-resident in real time (`1000 Hz`).

---

## 2. Mathematical Optimization of Koniocellular (`Konio`) Control

### 2.1 Sparse Matrix-to-Core Complexity Reduction

Consider a dense lemniscal/core sensory sheet of size $N_P$ (e.g., foveal visual Parvo or fine tonotopic auditory Parvo) requiring contextual gain modulation, background rejection, and cross-areal routing. Implementing context directly via dense all-to-all lateral modulation requires $O(N_P^2)$ synapses. B4 instead factors contextual control through a sparse **Koniocellular matrix layer** of size $N_K \ll N_P$ linked via a deterministic Voronoi / Bark partition $\kappa : \{0,\dots,N_P-1\} \to \{0,\dots,N_K-1\}$ stored in Compressed Sparse Row (CSR) form:

| Modality | Core (Parvo) Size $N_P$ | Matrix (Konio) Size $N_K$ | Active Core-to-Matrix Fan-Out $\bar{f} = N_P / N_K$ | Dense Contextual Cost $N_P^2$ | B4 Konio CSR Cost $N_K + N_P$ | Reduction Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Visual Extrafoveolar Rhombuses** (`VisualThalamoV1`) | `343` (`377 - 34`) | `42` active cores (of `144`) | `8.17` satellites / rhombus | `117,649` | `385` | **`305.6x`** |
| **Auditory Bark Clusters** (`ThalamoA1`) | `233` ($F_{13}$) | `34` ($F_9$) | `6.85` satellites / band | `54,289` | `267` | **`203.3x`** |
| **V4 Segregated Color Globs** (`b4_v1_brain`) | `233` (`WHAT` sheet) | `4 × 29 = 116` even slots | `0%` inter-color overlap | `54,289` | `116` | **`468.0x`** |

**Theorem 2.1 (Optimal Sparse Matrix-Control Factorization).** *Let $\mathcal{S} = \{S_0, \dots, S_{N_K - 1}\}$ be a disjoint spatial/spectral partition of a core sheet of size $N_P$ with mean cluster radius $\bar{f} = N_P / N_K \approx 7\text{--}8$. Evaluating contextual salience at the coarse matrix scale $N_K$ and broadcasting a binary gate $K_{\mathrm{on}}(k) \in \{0, 1\}$ plus a Bayesian distal pulse $d_i$ to each satellite $i \in S_k$ reduces contextual computation from $O(N_P^2)$ to $O(N_K + N_P)$ while preserving 100% spatial/spectral resolution of the proximal core signal.*

*Proof.* Bottom-up spatial/spectral resolution is carried intact on each individual satellite's proximal input $r_i$ ($i \in \{0,\dots,N_P-1\}$), which is never downsampled. Only the slowly varying chromatic/spectral-contrast envelope is pooled across $S_k$ (cost $N_P$ additions) and integrated by $N_K$ matrix neurons (cost $N_K$ AVX2 updates). Broadcasting $(K_{\mathrm{on}}(\kappa(i)), d_i)$ touches each satellite exactly once via CSR index $\kappa(i)$, yielding total complexity $O(N_K + N_P)$. $\square$

### 2.2 Nonlinear Foveation, Opponent Channels, and Zero-Crosstalk V4 Color Globs

At the retinal front end ([`b4_v1/sensory/fib_retina.hpp`](../b4_v1/sensory/fib_retina.hpp), $N = F_{17} = 1597$ per eye), B4 combines golden-angle phyllotaxis with biological **nonlinear radial foveation** to allocate $2.5\times$ denser sampling near the virtual gaze center without breaking uniform Fibonacci indexing:

$$r_{\mathrm{bio}}(i) = 0.45\, r_i + 0.55\, r_i^2, \qquad \mathbf{p}_{\mathrm{fov}}(i) = \frac{r_{\mathrm{bio}}(i)}{r_i}\,\mathbf{p}_{\mathrm{disk}}(i), \qquad r_i = \sqrt{\frac{i + 1/2}{1597}}.$$

Three opponent pathways extract orthogonal physical observables from raw BGRA frames in pure integer arithmetic:
- **Magno (`rgc`, 1597 n):** transient luminance change with an *anti-boiling-frog* reference $Y_{\mathrm{ref}}$ that updates only on genuine supra-deadband transitions, plus Horizontal-Cell (`H1`) global auto-exposure shift subtraction.
- **Parvo (`rgc_parvo`, 1597 n; LGN strictly foveal `0..376`):** red-green opponency $C_{RG}(i) = R_i - G_i \in [-255, +255]$ plus local spatial contrast (anti-Troxler fading).
- **Konio (`rgc_konio`, 1597 n; LGN sparse `144 n`):** blue-yellow opponency $C_{BY}(i) = B_i - \lfloor(R_i + G_i)/2\rfloor \in [-255, +255]$ plus slow chromatic drift.

Downstream in the Ventral `WHAT` sheet ($N = 233$ prime), B4 implements primate **V4 segregated color globs** [7] on a number-theoretic even-only sub-lattice of stride $8$:

$$j(c, b) = 2c + 8b, \qquad c \in \{0:\text{Red},\; 1:\text{Green},\; 2:\text{Blue},\; 3:\text{Yellow}\}, \qquad b \in \{0,\dots,28\}.$$

Because $\gcd(8, 233) = 1$ and every occupied index is **even** while every odd index acts as an empty lateral guard band, adjacent colors never collide on proximal lateral inhibition ports (`pb[i]`), guaranteeing **$0\%$ inter-color crosstalk** while allowing `VisualHelix34` shape indices $b \in [0..25]$ to select exact scale-invariant Color $\times$ Shape slots directly inside `WHAT`.

### 2.3 Signal-to-Noise Gain Scheduling: Visual vs. Auditory Konio Control

Konio control acts simultaneously as a **multiplicative proximal gain valve** and a **distal coincidence modulator**. Let $G_{\mathrm{on}}$ and $G_{\mathrm{off}}$ denote the effective proximal gain when the owning Konio nucleus is active ($K_{\mathrm{on}} = 1$) vs. silent ($K_{\mathrm{on}} = 0$):

1. **Visual Extrafoveolar Rhombuses (`VisualThalamoV1`, $i \in [34, 376]$):**
   $$M_{\mathrm{eff}}^{\mathrm{vis}}(i) = \begin{cases}
   \lfloor 1.5\, |r_i| \rfloor + 22 & (K_{\mathrm{on}} = 1,\; \text{plus distal } d_i = \mathrm{sgn}(r_i)), \\
   \lfloor 0.75\, |r_i| \rfloor & (K_{\mathrm{on}} = 0,\; d_i = 0).
   \end{cases}$$
   The relative **salience-to-clutter gain ratio** is $\Gamma_{\mathrm{vis}} = G_{\mathrm{on}}/G_{\mathrm{off}} > 2.0\times$, while the central tritanopic Foveola ($i \in [0, 33]$) remains unrestrained ($1.0\times$) for maximal R-G spatial acuity.

2. **Auditory Bark Clusters (`ThalamoA1`, $i \in [0, 232]$):**
   $$M_{\mathrm{eff}}^{\mathrm{aud}}(i) = \begin{cases}
   \lfloor 1.5\, M_0(i) \rfloor + 20 & (K_{\mathrm{on}}^{\mathrm{aud}} = 1,\; \text{plus strictly Bayesian distal } d_i = +1,\; V_{\mathrm{eq}} = 73 < 96), \\
   \lfloor 0.5\, M_0(i) \rfloor & (K_{\mathrm{on}}^{\mathrm{aud}} = 0,\; d_i = 0).
   \end{cases}$$
   The relative **formant-to-hiss gain ratio** is $\Gamma_{\mathrm{aud}} = G_{\mathrm{on}}/G_{\mathrm{off}} > 3.0\times$. Combined with the global-mean subtraction $C_k = \max(0, \max_{i \in B_k} E_i - \bar{E} - 8)$, stationary broadband room hiss yields $C_k = 0 \implies K_{\mathrm{on}}^{\mathrm{aud}} = 0$ across all 34 Bark bands, collapsing background noise before it can trigger false cortical LTP (`T45`: intact `5,370` vs. Konio-lesioned `2,413` spikes, a `2.23×` empirical SNR gain).

---

## 3. First-Order Closed-Loop Corticothalamic Circuit (`LGN/MGB <-> L6 <-> TRN`)

```mermaid
flowchart TB
    subgraph FO ["First-Order Corticothalamic Loop (Exact 1:1 FibTopoAtlas Coordinates)"]
        SENS["Sensory Input (Retina 1597 / Cochlea 233)"] --> GATE["TRN Shunting Gate (drive + fac - inh >= 0)"]
        GATE --> THAL["Thalamic Relay (LGN Magno/Parvo/Konio or MGB)"]
        THAL --> L4["Primary Cortex L4 (V1 Bino + 4x Fovea Ori / A1 4x STRF)"]
        THAL -. "Direct Bypass (V_eq = 85 < 105)" .-> L5["Deep Cortex L5 (Constantinople & Bruno)"]
        L4 --> L23["Supragranular L2/3 (AST Gamma-L / Theta-R)"]
        L23 --> L5
        L4 --> L6["Corticothalamic L6 (Slow Sustained Spotlight)"]
        L5 --> L6
        L6 -- "1:1 Center-Excite (+24 Vis / +18 Aud)" --> THAL
        L6 -- "Center Disinhibit + Fib Surround Inhibit" --> TRN["ClosedLoopTRN (1597 Vis / 233 Aud)"]
        COR["1:1 Vocal Corollary Discharge"] --> TRN
        VLPO["VLPO Circadian Sleep Gate"] --> TRN
        TRN -. "Strictly Shunting GABA_A + Contrast Fac (+28)" .-> GATE
    end
```

### 3.1 Zero-Aliasing Topographic Closure (`FibTopoAtlas`)

A subtle failure mode in artificial corticothalamic models is **index aliasing**: projecting across mismatched layer sizes via modulo (`i % 233`) scrambles spatial neighborhoods so that top-down `L6` feedback returns to a *different* retinotopic location than the bottom-up `L4` input that evoked it, turning center-facilitation into spatial smear.

B4 eliminates all modulo aliasing in visual-thalamic loops via `FibTopoAtlas` ([`b4_v1/core/topo_atlas.hpp`](../b4_v1/core/topo_atlas.hpp)). Every multi-scale map — Retina/LGN/TRN (`1597`), Konio (`144`), V2/V4/Hemi (`233`), Superior Colliculus (`89`), MD (`34`), and the Optic-Chiasm split onto `ScalableNeocortex6L` (`16 × 16 = 256` macro-columns: Left Hemisphere `mu = 0..7` $\leftarrow$ Right field $x \ge 0$, Right Hemisphere `mu = 8..15` $\leftarrow$ Left field $x < 0$) — is precomputed once by exact Euclidean nearest-neighbor projection on the shared unit disk:

$$m_{A \to B}(i) = \arg\min_{j \in \{0,\dots,N_B-1\}} \big\|\mathbf{p}_A(i) - \mathbf{p}_B(j)\big\|_2^2.$$

Thus, every closed loop `Retina -> LGN -> V1 L4 -> V1 L6 -> LGN/TRN` and `V1 -> Hemi L/R L6 -> TRN_vis` returns to the **exact same physical coordinate** `(pos_x, pos_y)`.

### 3.2 Canonical Briggs & Usrey Spotlight, Corollary Discharge, and Sleep Gate (`ClosedLoopTRN<N>`)

Each primary thalamus is wrapped by a uniform dyadic inhibitory shell `ClosedLoopTRN<N>` ([`b4_v1/core/fib_trn.hpp`](../b4_v1/core/fib_trn.hpp), $N = 1597$ visual, $N = 233$ auditory, $\theta_{\mathrm{base}} = 105, \lambda_v = 4, \lambda_{\mathrm{Ca}} = 6$) implementing four simultaneous biological gating laws [1, 2, 3]:

1. **Center-Excite / Surround-Inhibit Searchlight:**  
   Given a topographic cortical `L6` + `SC` + `MD` spotlight mask $c_i \in \{0, 1\}$, an unattended node $i$ ($c_i = 0$) checks its local Fibonacci surround $U_i = \bigvee_{\delta \in \{\pm 2, \pm 5\}} c_{(i+\delta)\bmod N}$:
   - **Attended Center ($c_i = 1$):** TRN is *disinhibited* ($V_{\mathrm{trn},i}^- \leftarrow V_{\mathrm{trn},i}^+$) and outputs contrast-gain facilitation $\mathrm{fac}_i = +28$ (plus 1:1 `L6` direct relay boost `+24` in `LGN` / `+18` in `MGB`), while global saturation still applies a mild brake (`inh = 36`) if $> 10\%$ of the map fires simultaneously.
   - **Unattended Surround ($U_i = 1$ or other distractors):** TRN receives $+48$ excitatory drive plus distal confirmation (`pd = 1`), generating strong shunting inhibition:
     $$\mathrm{inh}_i = \min\!\left(360,\; 125\cdot \mathbb{I}[s_{\mathrm{trn},i} > 0] + \left\lfloor \frac{\mathrm{Ca}_{\mathrm{trn},i}}{2} \right\rfloor + 96\cdot \mathbb{I}[\exists j:\, c_j = 1]\right).$$

2. **Strictly Shunting Drive Gating (Zero Silence Hallucinations):**  
   `ClosedLoopTRN::gate_drive` applies facilitation and inhibition *strictly conditional on non-zero input polarity*, clamping to zero rather than flipping sign:
   $$d_i^{\mathrm{gated}} = \begin{cases}
   \max\!\big(0,\; \min(260,\; d_i + \mathrm{fac}_i - \mathrm{inh}_i)\big) & \text{if } d_i > 0, \\
   -\max\!\big(0,\; \min(260,\; |d_i| + \mathrm{fac}_i - \mathrm{inh}_i)\big) & \text{if } d_i < 0, \\
   0 & \text{if } d_i = 0.
   \end{cases}$$
   Consequently, attentional facilitation (`fac_i = +28`) can *never* hallucinate stimuli on empty pixels or silent frequency bands, and inhibition (`inh_i <= 360`) can *never* evoke inverted rebound spikes.

3. **1-to-1 Vocal Corollary Discharge (`TRN_aud`):**  
   While B4 vocalizes, its motor tract (`vocal.tract_coupled_q8[i]`) directly excites `TRN_aud` on the exact frequency bands currently being spoken (`cor_q8[i] > 24`):
   $$D_{\mathrm{cor},i} = \min\!\left(110,\; \left\lfloor \frac{\mathrm{cor}_i}{2} \right\rfloor + 28\right), \qquad \mathrm{inh}_i^{\mathrm{cor}} = \min\!\left(360,\; 95 + 110\cdot \mathbb{I}[s_{\mathrm{trn},i} > 0] + \left\lfloor \frac{\mathrm{Ca}_{\mathrm{trn},i}}{2} \right\rfloor\right).$$
   This suppresses self-echo band-by-band while leaving all non-spoken frequency bands open so the agent can still be interrupted by the user's voice.

4. **VLPO Circadian Sleep Closure & Subcortical Arousal Bypass:**  
   During `VLPO` sleep (`sleep_gate_q8 > 0`), `TRN` switches from selective spotlight to tonic/spindle sensory closure ($\mathrm{inh}_i = \min(360, \mathrm{sleep\_gate\_q8} + 115\cdot \mathbb{I}[s_{\mathrm{trn},i}>0] + \lfloor \mathrm{Ca}_{\mathrm{trn},i}/2 \rfloor)$), isolating cortex for internal `CA3` replay and `SHY` renormalization. Meanwhile, subcortical `ipRGC` dawn blue-light detection (`~480 nm`) and high-frequency acoustic salience (`> 1.3 kHz`) **bypass cortical TRN** directly to the `SCN` wake pacemaker, guaranteeing biological awakenability.

### 3.3 Direct Thalamus $\to$ Deep L5 Bypass and Hemispheric Temporal Decussation

In classical textbook diagrams, thalamus drives only Layer 4; however, Constantinople & Bruno [8] demonstrated monosynaptic thalamic projections directly onto deep Layer 5 pyramidal neurons. In B4's dual-hemisphere `LaminarSheet<233>` ([`b4_v1/core/laminar_neocortex.hpp`](../b4_v1/core/laminar_neocortex.hpp)), the chiasm-split `lgn_bypass_233` (`Konio 144 + Foveal Parvo 377`) connects directly to the distal port of `l5` with $w_d = 22, \lambda_v = 2, \theta_{\mathrm{base}} = 105$:

$$V_{\mathrm{eq,dist}}^{L5} = (22 - 1)\cdot 2^2 + 1 = 85 \;\le\; 88 \;<\; 105.$$

Again obeying Chapter 1's Bayesian Zero-Hallucination Inequality, the direct thalamic shortcut never fires `L5` alone, yet accelerates and rescues borderline `L4 -> L2/3 -> L5` motor/decision outputs while maintaining airtight split-brain hemispheric isolation. Simultaneously, the two hemispheres implement Poeppel's **Asymmetric Sampling in Time (AST)** [9] purely via dyadic leak shifts:
- **Left Hemisphere (`hemi_L`, Fast Gamma):** $\lambda_v = 2, \lambda_{\mathrm{Ca}} = 4$ ($20\text{--}40\text{ ms}$ integration) for rapid consonant bursts and lexical transitions.
- **Right Hemisphere (`hemi_R`, Slow Theta):** $\lambda_v = 4\text{--}5, \lambda_{\mathrm{Ca}} = 6\text{--}7$ ($128\text{--}200\text{ ms}$ integration) for sustained vowels, prosody, and binocular stereo depth.

---

## 4. Higher-Order Trans-Thalamic Routing (`L5 <-> Pulvinar13 / MD <-> L1`)

Guillery & Sherman [4, 5] and Halassa & Kastner [10] established that higher-order thalamic nuclei (`Pulvinar`, `Mediodorsal Thalamus`) are not passive relays: they form **trans-thalamic cortico-thalamo-cortical loops** (`Area A L5 -> Higher-Order Thalamus -> Area B L1/L4`) that synchronize distant cortical areas on demand [6] without requiring dense $O(N^2)$ direct cortico-cortical wiring. B4 implements two complementary higher-order thalamic engines.

### 4.1 `Pulvinar13`: Trans-Thalamic Standing-Wave Resonant Cavity

`Pulvinar13` ([`b4_v1/brain/b4_v1_brain.hpp`](../b4_v1/brain/b4_v1_brain.hpp)) comprises just $F_7 = 13$ prime relay neurons paired 1:1 with $13$ fast lateral GABAergic `trn_pulv` neurons ($26$ neurons total) — proving that inter-areal phase synchronization does **not** require a high-dimensional bottleneck:

1. **Multi-Modal Prime-Mode Folding & Cross-Modal Coincidence Bonus:**  
   Visual Apex (`233`), `VisualHelix34` (`34`), Auditory Pyramid `L2` (`89`) + `L6` (`13`), and Superior Colliculus (`89`) fold onto $h \in \mathbb{Z}_{13}$ via prime index residues (`i % 13`). Since $13$ is coprime to $34, 89, 233$, distinct spatial/spectral assemblies hash cleanly across modes. Each mode $h$ receives:
   $$D_h = \min(110,\; 32 v_h + 26 u_h) + \min(85,\; 28 a_h) + \min(90,\; 45 c_h) + 24\cdot \mathbb{I}[\mathrm{Vis}_h \land \mathrm{Aud}_h].$$

2. **Executive Basal Ganglia $\to$ `TRN_Pulv` "Guitar Fretboard" Tuning:**  
   Let $D_{\max} = \max_h (D_h + 45\cdot \mathbb{I}[s_{\mathrm{aud13},h} \ne 0])$. The Basal Ganglia tune `trn_pulv` via a sharp WTA threshold:
   $$\tau_{\mathrm{WTA}} = \begin{cases}
   \lfloor D_{\max} / 2 \rfloor & \text{if } \mathrm{BG\;D1\text{-}Go} = 1 \quad (50\%\text{ sharp selection}), \\
   \lfloor 3 D_{\max} / 8 \rfloor & \text{otherwise} \quad (37.5\%\text{ permissive tuning}).
   \end{cases}$$
   Any off-mode channel with drive $< \tau_{\mathrm{WTA}}$ excites `trn_pulv[h]`, which immediately collapses that mode (`vp = vn = pa = pd = 0`), while `MT surge`, non-speech `STN-Stop`, or `VLPO sleep` globally quenches all 13 modes and flushes the echo ring.

3. **The `20 ms` Bayesian Standing-Wave Echo Cavity (`50 Hz` Gamma / `25 Hz` Beta):**  
   Each Pulvinar spike enters a `20 ms` ring buffer (`kEchoMs = 20`) and returns $20\text{ ms}$ later onto its own **distal port** (`w_dist = 10, leak_v_shift = 3, base_theta = 90`):
   $$V_{\mathrm{eq,dist}}^{\mathrm{Pulv}} = (10 - 1)\cdot 2^3 + 1 = 73 \;\le\; 80 \;<\; 90.$$
   In silence, the cavity is mathematically guaranteed to emit **zero self-sustaining hallucinations**. When constructive Visual + Auditory waves collide rhythmically near `50 Hz` (or sub-harmonics `25 Hz`), the returning `20 ms` distal echo locks the resonant mode and broadcasts phase-locking pulses to chambers `89, 144, 233` of `DualNautilus` (`T55`), synchronizing visual and auditory binding windows exactly as observed in primate Pulvinar by Saalmann et al. [6].

### 4.2 Mediodorsal Thalamus (`MD`) Pure-Neuronal Half-Center Oscillator (`B4 v2.0` Extension)

When cross-feature occlusion occurs (e.g., a red Parvo pen crossing a blue Konio pen), parallel System I processing risks feature superposition and CA3 overload. `Sys1Sys2Arbiter` (*B4 v2.0 private R&D extension*) resolves this through a **100% pure-neuronal corticothalamic oscillator** with **zero software timers**:

```mermaid
flowchart LR
    XJ["v2_xjunc / E+ Surprise"] --> ACC["ACC Conflict (34 n)"]
    ACC --> S2["sys2_gate (34 n)"]
    ACC --> STN["stn_clutch (13 n) -> Lock Overt Speech (Inner Speech ON)"]
    S2 --> MD0["MD Slot 0: Parvo Gate (34 n, Ca fatigue)"]
    S2 --> MD1["MD Slot 1: Konio Gate (34 n, Ca fatigue)"]
    MD0 -. "Cross-Inhibit (+32 while Ca < 110)" .-> MD1
    MD1 -. "Cross-Inhibit (+32 while Ca < 110)" .-> MD0
    MD0 --> WM0["L6 wm_slot[0] (233 n, Parvo Object)"]
    MD1 --> WM1["L6 wm_slot[1] (233 n, Konio Object)"]
    WM0 --> BAC["bac_resolved (34 n, ~350 ms Ca Hold) -> Release to System I"]
    WM1 --> BAC
```

- Two competing Mediodorsal populations `md_slot[0]` (`kGateParvoOnly`) and `md_slot[1]` (`kGateKonioOnly`) share parameters $\theta_{\mathrm{base}} = 80, \Delta_{\mathrm{Ca}} = 20, \lambda_{\mathrm{Ca}} = 7, \sigma_{\mathrm{Ca}} = 1$.
- While the active slot $s \in \{0, 1\}$ remains unfatigued ($\mathrm{Ca}_i < 110$ on $\ge 16/34$ neurons), it injects $+32$ inhibitory drive onto the opposite slot's $V^-$, locking the thalamic `TRN_vis` spotlight onto one feature channel.
- As the active slot fires, its local $\mathrm{Ca}_i$ climbs until $\mathrm{Ca}_i \ge 110$ ($\sim 40\text{ ms}$, Theta switching cadence). Cross-inhibition lifts automatically while $\sigma_{\mathrm{Ca}} = 1$ raises the fatigued slot's own threshold by $+\mathrm{Ca}_i/2$, allowing the rested opposite slot to ignite cleanly and bind the second object into `wm_slot[1]`.
- Once `wm_slot[0]` and `wm_slot[1]` hold distinct, low-overlap representations, `bac_resolved` ($\Delta_{\mathrm{Ca}} = 200, \lambda_{\mathrm{Ca}} = 8 \implies \sim 350\text{ ms}$ pure-neuronal calcium hold) quiets `acc_conflict`, unlocks the `stn_clutch`, and returns executive control cleanly to fast System I.

---

## 5. Closed-Loop Stability Proof and L3-Cache Optimality

### 5.1 Theorem 2.2: Four-Barrier Anti-Runaway Boundedness

Recurrent corticothalamic architectures historically suffer from seizure-like positive feedback whenever `L6 -> Thalamus -> L4 -> L6` loop gain exceeds unity. B4's closed loop is provably bounded across all timescales by **four orthogonal mathematical barriers**:

**Theorem 2.2 (Closed-Loop Corticothalamic Boundedness).** *Across any bounded sensory input stream, every closed corticothalamic and trans-thalamic loop in B4 remains strictly bounded with zero self-sustaining silence hallucinations and bounded peak cortical sparsity.*

*Proof Sketch (Four Independent Invariants):*
1. **Zero-Input Rest Stability (Theorem 1 + Strictly Shunting TRN):** Every long-range modulatory/bypass/echo feedback port (`v1_rhomb_blob`, `mgb_parvo`, `A1 STRFs`, `v4_form`, `L5 bypass`, `Pulvinar13` echo, `out_l5` Siphuncle, `v2_bridge`) satisfies $w_d \cdot 2^{\lambda_v} < \theta_{\mathrm{base}}$, while `ClosedLoopTRN::gate_drive` maps $d_i = 0 \mapsto 0$ identically. Hence the rest state $(V^\pm, \mathrm{Ca}, s) = \mathbf{0}$ is an exact absorbing fixed point in silence.
2. **Fast Single-Neuron Self-Limitation ($\sim 1\text{--}30\text{ ms}$):** Whenever a neuron fires repeatedly, local $\mathrm{Ca}_i$ rises toward $256$, simultaneously (a) raising $\theta_{\mathrm{eff},i}$ by $+\lfloor \mathrm{Ca}_i / 2^{\sigma_{\mathrm{Ca}}} \rfloor$ and (b) rotating the distal $\mathrm{Ca}^{2+}$ Mixer into **net inhibition** ($\Delta(V^+ - V^-) < 0$ for $\mathrm{Ca}_i > 128$), turning sustained feedback into intrinsic burst termination.
3. **Mesoscale Thalamic Braking ($\sim 1\text{--}50\text{ ms}$):** `ClosedLoopTRN` injects automatic global inhibition `glob_drive` whenever active relay spikes exceed $N/10$; `CanonicalGanglion::trn_local` imposes strict shunting $V^- \le V^+$ on echoes and losing hypotheses ($< 75\%$ of peak); `ScalableNeocortex6L` enforces `TRN` lateral $k$-WTA competition (retaining at most `top 64 / 256` unclamped macro-columns when $> 80$ are driven).
4. **Macro-Timescale Homeostatic Closure (minutes $\to$ hours):** Chronic elevation of Level-3 primed engrams (`|theta[i] - base_theta| >= 12`) and `CA3` load raises `overload_q8`, accelerating Process-S adenosine accumulation until `VLPO` closes `TRN` (`sleep_gate_q8 > 0`) and `SHY` homeostatic renormalization pulls $\theta_i \to \theta_{\mathrm{base}}$ and downscales saturated bridges (verified across a `21.22 h` continuous live run with `53` autonomous sleep cycles). $\square$

### 5.2 Computational & Cache-Residency Optimality

Factoring global cortical communication through **Konio matrix gating**, **Cassini $O(N\sqrt{N})$ sparse bridges**, and **trans-thalamic `Pulvinar13`/`MD` routing** eliminates the $O(N^2)$ memory-bandwidth wall:

| Architectural Coupling Strategy | Asymptotic Synapse Scaling | Memory Footprint (at B4 scale) | Runtime Cost per `1 ms` Tick | Biological Correlate |
| :--- | :---: | :---: | :---: | :--- |
| Dense All-to-All Cortico-Cortical | $O(N^2)$ | $> 50\text{ GB}$ (DRAM-bound) | $> 100\text{ ms}$ (non-real-time) | Non-biological |
| Sparse Cassini Bridges (`CassiniBridge`) | $O(N\sqrt{N})$ | $\sim 1.5\text{ MB}$ (L3-resident) | Event-driven $O(\text{spikes}\cdot K)$ | Long-range white-matter fasciculi |
| Konio Matrix Gating (`Rhombuses` / `Bark`) | $O(N_K + N_P)$ | $< 8\text{ KB}$ (L1-resident) | $< 10\;\mu\text{s}$ | Koniocellular / MGBd matrix [11, 12] |
| Trans-Thalamic `Pulvinar13` / `MD` Routing | $O(N_{\mathrm{hub}} + N)$ | $< 4\text{ KB}$ (L1-resident) | $< 5\;\mu\text{s}$ | Higher-order thalamus [4, 6, 10] |
| **Complete B4 Brain (`215k–233k n`, `331k–785k syn`)** | **Hybrid Sparse-Thalamic** | **L3-Cache Resident** | **`~0.65–1.05 ms` (`~950–1,500 Hz`)** | **Full Embodied Closed Loop** |

---

## 6. Repository Source Code Cross-Reference

- **Stereo Golden-Angle Retina, Nonlinear Foveation & Magno/Parvo/Konio Pathways:** [`b4_v1/sensory/fib_retina.hpp`](../b4_v1/sensory/fib_retina.hpp)
- **Zero-Aliasing Topographic Atlas & Visual `LGN Konio -> Parvo` Rhombuses:** [`b4_v1/core/topo_atlas.hpp`](../b4_v1/core/topo_atlas.hpp)
- **Auditory `MGBd Konio -> MGBv Parvo -> A1` Circuit:** [`b4_v1/core/thalamo_a1.hpp`](../b4_v1/core/thalamo_a1.hpp)
- **First-Order `ClosedLoopTRN<N>` (Spotlight, 1:1 Corollary Discharge, Sleep Gate):** [`b4_v1/core/fib_trn.hpp`](../b4_v1/core/fib_trn.hpp)
- **Dual-Hemisphere `LaminarSheet<233>` (`Thalamus -> L5` Bypass & AST):** [`b4_v1/core/laminar_neocortex.hpp`](../b4_v1/core/laminar_neocortex.hpp)
- **Higher-Order `Pulvinar13` Standing-Wave Cavity & V4 Color Globs:** [`b4_v1/brain/b4_v1_brain.hpp`](../b4_v1/brain/b4_v1_brain.hpp)
- **6-Layer Neocortex `L1` Matrix Umbrellas:** [`b4_v1/core/scalable_neocortex.hpp`](../b4_v1/core/scalable_neocortex.hpp)
- **System I/II `MD` Pure-Neuronal Half-Center Oscillator & Pulvinar Compositional Binder:** *B4 v2.0 private R&D extension*

---

## 7. References

1. **Crick, F. (1984).** Function of the thalamic reticular complex: the searchlight hypothesis. *Proceedings of the National Academy of Sciences (PNAS)*, 81(14), 4586–4590. https://doi.org/10.1073/pnas.81.14.4586
2. **Briggs, F., & Usrey, W. M. (2008).** Emerging views of corticothalamic function. *Current Opinion in Neurobiology*, 18(4), 403–407. https://doi.org/10.1016/j.conb.2008.09.002
3. **McAlonan, K., Cavanaugh, J., & Wurtz, R. H. (2008).** Guarding the gateway to cortex with attention in visual thalamus. *Nature*, 456(7220), 391–394. https://doi.org/10.1038/nature07382
4. **Guillery, R. W., & Sherman, S. M. (2002).** Thalamic relay functions and their role in corticocortical communication: generalizations from the visual system. *Neuron*, 33(2), 163–175. https://doi.org/10.1016/S0896-6273(01)00582-7
5. **Sherman, S. M., & Guillery, R. W. (2002).** The role of the thalamus in the flow of information to the cortex. *Philosophical Transactions of the Royal Society of London. Series B: Biological Sciences*, 357(1428), 1695–1708. https://doi.org/10.1098/rstb.2002.1161
6. **Saalmann, Y. B., Pinsk, M. A., Wang, L., Li, X., & Kastner, S. (2012).** The pulvinar regulates information transmission between cortical areas based on attention demands. *Science*, 337(6095), 753–756. https://doi.org/10.1126/science.1223082
7. **Conway, B. R., Moeller, S., & Tsao, D. Y. (2007).** Specialized color modules in macaque extrastriate cortex. *Neuron*, 56(3), 560–573. https://doi.org/10.1016/j.neuron.2007.10.008
8. **Constantinople, C. M., & Bruno, R. M. (2013).** Deep cortical layers are activated directly by thalamus. *Science*, 340(6140), 1591–1594. https://doi.org/10.1126/science.1236425
9. **Poeppel, D. (2003).** The analysis of speech in different temporal integration windows: cerebral lateralization as "asymmetric sampling in time." *Speech Communication*, 41(1), 245–255. https://doi.org/10.1016/S0167-6393(02)00107-3
10. **Halassa, M. M., & Kastner, S. (2017).** Thalamic functions in distributed cognitive control. *Nature Neuroscience*, 20(12), 1669–1679. https://doi.org/10.1038/s41593-017-0020-1
11. **Hendry, S. H. C., & Reid, R. C. (2000).** The koniocellular pathway in primate vision. *Annual Review of Neuroscience*, 23, 127–153. https://doi.org/10.1146/annurev.neuro.23.1.127
12. **Jones, E. G. (2001).** The thalamic matrix and thalamocortical synchrony. *Trends in Neurosciences*, 24(10), 595–601. https://doi.org/10.1016/S0166-2236(00)01922-6
