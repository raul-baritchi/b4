# Chapter 1: The Mathematics of Structured Dyadic Neurons, Fibonacci-Prime Architectures, and Koniocellular Channel Control in B4

> **Author:** Raoul Baritzki (`raoul.baritzki@gmail.com` / `b04.ro`, Cluj-Napoca, Romania)  
> **Mathematical Formalization & Engineering Collaboration:** Antigravity / Gemini  
> **Continuation:** [Chapter 2 — Koniocellular Optimization and the Closed-Loop Corticothalamic Engine](B4_MATH_CH2_KONIO_OPTIMIZATION_CORTICOTHALAMIC.md)  
> **Codebase Grounding:** Core equations map directly to the open-source pure-integer C++20/AVX2 **B4 v1.0** implementation in this repository (`55 / 55` public invariants, bit-exact `AVX2 == Scalar` and `1T == MT`), together with architectural extensions verified in the private **B4 v2.0** R&D suite (`84 / 84` total invariants).

---

## 1. Introduction and Design Axioms

Most artificial neural networks treat neurons as featureless scalar nonlinearities connected by dense floating-point matrices trained via global backpropagation. Biological brains operate under diametrically opposed constraints: local integer-like discrete events (action potentials), segregated dendritic compartments with distinct biophysical roles (proximal drivers vs. distal modulators), multi-scale geometric topology without random dense wiring, and distinct thalamocortical channels (Magnocellular, Parvocellular, and Koniocellular) where sparse matrix nuclei dynamically gate and contextualize high-acuity core streams.

The **B4** architecture formalizes these biological principles into a compact, 100% deterministic, **pure-integer** dynamical system governed by five axioms:

1. **Uniform Structural Atomicity:** Every neuron across all `215,271` (`v1.0`) / `232,937` (`v2.0`) units (retina, LGN, MGB, V1–V4, A1, Fibonacci Pyramids, Dual Nautilus Ganglia, Hippocampus, Basal Ganglia, Cerebellum, and 6-layer Neocortex) obeys the *exact same* layer-agnostic dyadic integer kernel ([`src/neuron.hpp`](../src/neuron.hpp)), occupying $8\text{ bytes}$ of state plus $1\text{ byte}$ of ternary spike output.
2. **Zero Floating-Point Runtime and Zero PRNG:** All runtime membrane dynamics, plasticity updates, and topological indices use exact integer arithmetic and bit-shifts. Every structural connection is deterministically generated from Fibonacci-Prime and Cassini number-theoretic identities, guaranteeing bit-exact reproducibility across scalar vs. AVX2 SIMD execution and single-thread vs. multi-thread schedules.
3. **Proximal-Driver vs. Distal-Modulator Separation:** Every structured neuron possesses a fixed differential proximal compartment (driver) and a $\mathrm{Ca}^{2+}$-modulated distal compartment (efference-copy / matrix modulator), directly formalizing the neuroanatomical driver/modulator dichotomy [1] and active apical coincidence detection [2, 3]. Proper parameter sizing guarantees a provable **Bayesian Zero-Hallucination Inequality**: distal context alone can *never* evoke a false spike, yet rescues sub-threshold proximal coincidences.
4. **Logarithmic Golden-Ratio Hierarchy:** Sensory sheets, compression pyramids, associative bridges, and recursive ganglia are dimensioned exclusively on Fibonacci numbers $F_m$ (preferring Fibonacci primes $13, 89, 233, 1597$) and golden-angle phyllotaxis [4], eliminating harmonic aliasing and yielding $O(N\sqrt{N})$ deterministic small-world wiring.
5. **Koniocellular Matrix Control:** Across both vision (`LGN Konio -> Parvo`, Visual Rhombuses, `V4` bypass, `L1` umbrellas) and audition (`MGBd Konio -> MGBv Parvo -> A1`), sparse Koniocellular matrix nuclei [5, 6] act as contextual gain controllers and Bayesian phase-confirmers over denser Parvocellular and cortical channels.

---

## 2. The Structured Dyadic Integer Neuron

### 2.1 State Space and Parameter Tuple

Each neuron $i$ is a discrete-time dynamical system updated at $\Delta t = 1\text{ ms}$ (`1000 Hz`). Its state at tick $t \in \mathbb{N}$ is an integer 4-tuple plus a signed ternary spike:

$$\mathbf{x}_i(t) = \big(V_i^+(t),\; V_i^-(t),\; \theta_i(t),\; \mathrm{Ca}_i(t)\big) \in \mathbb{Z}_{\ge 0}^4, \qquad s_i(t) \in \{-1, 0, +1\}$$

where:
- $V_i^+, V_i^- \in [0, 32767]$ (`int16_t`) are the opponent positive (`ON` / excitatory) and negative (`OFF` / inhibitory) membrane accumulators;
- $\theta_i \in [32, 32767]$ (`int16_t`) is the neuron's individual intrinsic threshold (also serving as its Level-3 excitability engram);
- $\mathrm{Ca}_i \in [0, \mathrm{Ca}_{\max}]$ (`uint16_t`, with $\mathrm{Ca}_{\max} = 2^8 = 256$) is the slow local intracellular calcium trace.

Each population is parameterized by the pure-integer tuple:

$$\mathcal{P} = \big(\theta_{\mathrm{base}},\; w_p,\; w_d,\; \Delta_{\mathrm{Ca}},\; \lambda_v,\; \lambda_{\mathrm{Ca}},\; \sigma_W,\; \sigma_{\mathrm{Ca}}\big)$$

with shift exponents $\lambda_v, \lambda_{\mathrm{Ca}} \in \mathbb{N}$ and $\sigma_W, \sigma_{\mathrm{Ca}} \in \mathbb{N}$ (disabled when $\ge 16$). Let $\mathrm{sat}_{16}(z) \triangleq \min(32767, z)$ denote saturating 16-bit addition.

### 2.2 Exact Ceiling-Division Leak (Zero Quantization Stall)

A classic pathology of fixed-point leaky integrate-and-fire neurons is **floor-shift quantization stall**: using $\lfloor x / 2^\lambda \rfloor$, any state $1 \le x < 2^\lambda$ suffers zero decay and remains permanently frozen above rest. B4 eliminates this pathology using exact **ceiling-division bit-shift leak**:

$$L_\lambda(x) \triangleq \left\lfloor \frac{x + (2^\lambda - 1)}{2^\lambda} \right\rfloor = \left\lceil \frac{x}{2^\lambda} \right\rceil$$

At the start of tick $t$, all three state accumulators decay cleanly toward zero:

$$\begin{aligned}
V_i^+(t^-) &= \max\!\big(0,\; V_i^+(t-1) - L_{\lambda_v}(V_i^+(t-1))\big), \\
V_i^-(t^-) &= \max\!\big(0,\; V_i^-(t-1) - L_{\lambda_v}(V_i^-(t-1))\big), \\
\mathrm{Ca}_i(t^-) &= \max\!\big(0,\; \mathrm{Ca}_i(t-1) - L_{\lambda_{\mathrm{Ca}}}(\mathrm{Ca}_i(t-1))\big).
\end{aligned}$$

**Proposition 1 (Finite-Time Exact Zero Relaxation).** *For every initial state $x_0 \ge 1$ and shift $\lambda \ge 0$, $L_\lambda(x) \ge 1$ for all $x \ge 1$. Consequently, in the absence of input, $x(t)$ decreases strictly monotonically and reaches exact zero in finite time:*

$$T_0(x_0) \le \left\lceil 2^\lambda \ln\!\left(\frac{x_0}{2^\lambda}\right) \right\rceil_+ + 2^\lambda.$$

*Proof.* Whenever $x \ge 2^\lambda$, $x - \lceil x/2^\lambda \rceil \le x(1 - 2^{-\lambda})$, yielding exponential contraction down to $2^\lambda$ in at most $\lceil 2^\lambda \ln(x_0/2^\lambda) \rceil$ ticks. Once $1 \le x \le 2^\lambda$, $\lceil x/2^\lambda \rceil = 1$, so $x$ decrements by exactly $1$ per tick and hits $0$ in $x \le 2^\lambda$ ticks. $\square$

### 2.3 Proximal Differential Compartment and Distal $\mathrm{Ca}^{2+}$ Mixer

Each neuron integrates three ternary spike ports — proximal excitatory $a_i \in \{-1,0,+1\}$, proximal inhibitory $b_i \in \{-1,0,+1\}$, and distal efference/matrix $d_i \in \{-1,0,+1\}$ — plus any pre-accumulated saturating integer synaptic drive $(D_i^+, D_i^-)$:

1. **Proximal Differential Pair $(a_i, b_i)$:**
   $$\begin{aligned}
   V_i^+ &\leftarrow \mathrm{sat}_{16}\!\big(V_i^+ + w_p \cdot \mathbb{I}[a_i > 0] + w_p \cdot \mathbb{I}[b_i < 0]\big), \\
   V_i^- &\leftarrow \mathrm{sat}_{16}\!\big(V_i^- + w_p \cdot \mathbb{I}[a_i < 0] + w_p \cdot \mathbb{I}[b_i > 0]\big).
   \end{aligned}$$

2. **Distal Efference-Copy $\mathrm{Ca}^{2+}$ Mixer ($d_i \ne 0$):**  
   The distal weight $w_d$ is dynamically partitioned between the aligned and opponent membrane channels according to the neuron's own local calcium concentration $\mathrm{Ca}_i(t^-)$:

   $$I_{\mathrm{inh}} = \left\lfloor \frac{w_d \cdot \mathrm{Ca}_i(t^-)}{2^8} \right\rfloor, \qquad I_{\mathrm{exc}} = w_d - I_{\mathrm{inh}}$$

   $$\begin{cases}
   V_i^+ \leftarrow \mathrm{sat}_{16}(V_i^+ + I_{\mathrm{exc}}),\quad V_i^- \leftarrow \mathrm{sat}_{16}(V_i^- + I_{\mathrm{inh}}) & \text{if } d_i = +1, \\
   V_i^- \leftarrow \mathrm{sat}_{16}(V_i^- + I_{\mathrm{exc}}),\quad V_i^+ \leftarrow \mathrm{sat}_{16}(V_i^+ + I_{\mathrm{inh}}) & \text{if } d_i = -1.
   \end{cases}$$

**Remark (Intrinsic Excitatory $\to$ Shunting $\to$ Inhibitory Phase Rotation).** Consider the net differential push $\Delta(V_i^+ - V_i^-)$ delivered by a positive distal spike $d_i = +1$:

$$\Delta(V_i^+ - V_i^-) = I_{\mathrm{exc}} - I_{\mathrm{inh}} = w_d - 2\left\lfloor \frac{w_d \cdot \mathrm{Ca}_i}{256} \right\rfloor \approx w_d \left(1 - \frac{\mathrm{Ca}_i}{128}\right)$$

while the common-mode sum always increases by $I_{\mathrm{exc}} + I_{\mathrm{inh}} = w_d$. Thus, a single distal synapse smoothly rotates through three biophysical regimes without extra interneurons:
- **$\mathrm{Ca}_i = 0$ (Quiescent):** Purely facilitatory ($\Delta = +w_d$), priming the neuron for coincidence detection.
- **$\mathrm{Ca}_i = 128$ (Mid-Active):** Purely shunting ($\Delta = 0$, common-mode $+w_d$), raising the Weber-Fechner contrast barrier.
- **$\mathrm{Ca}_i = 256$ (Saturated):** Purely sign-inverting inhibitory ($\Delta = -w_d$), self-terminating sustained bursts and generating intrinsic gamma/theta phase oscillations in feedback loops.

### 2.4 Weber-Fechner Contrast Threshold, Ternary Firing, and Reset

The effective firing threshold combines the intrinsic engram $\theta_i$, a **Weber-Fechner common-mode contrast term**, and **local $\mathrm{Ca}^{2+}$ spike-frequency adaptation**:

$$\theta_{\mathrm{eff},i}(t) = \mathrm{sat}_{16}\!\left(\theta_i(t) + \left\lfloor \frac{V_i^+ + V_i^-}{2^{\sigma_W}} \right\rfloor + \left\lfloor \frac{\mathrm{Ca}_i(t^-)}{2^{\sigma_{\mathrm{Ca}}}} \right\rfloor\right).$$

**Proposition 2 (Hardware Michelson-Contrast Invariance).** *At rest ($\mathrm{Ca}_i = 0$), firing in the positive polarity requires $V_i^+ - V_i^- \ge \theta_i + \lfloor(V_i^+ + V_i^-)/2^{\sigma_W}\rfloor$. Neglecting the integer floor (which tightens the bound by $< 1$), the normalized Michelson contrast must satisfy:*

$$\frac{|V_i^+ - V_i^-|}{V_i^+ + V_i^-} \ge 2^{-\sigma_W} + \frac{\theta_i}{V_i^+ + V_i^-}.$$

*Therefore, arbitrary common-mode luminance, balanced E/I background, or uniform room noise ($V_i^+ \approx V_i^- \gg \theta_i$) cannot force false spikes unless relative contrast exceeds $2^{-\sigma_W}$ ($12.5\%$ for $\sigma_W=3$, $6.25\%$ for $\sigma_W=4$).*

The ternary firing rule, subtractive reset (which preserves excess charge for rate-coding linearity), and calcium update are:

$$s_i(t) = \begin{cases}
+1 & \text{if } V_i^+ - V_i^- \ge \theta_{\mathrm{eff},i}(t), \\
-1 & \text{if } V_i^- - V_i^+ \ge \theta_{\mathrm{eff},i}(t), \\
0 & \text{otherwise,}
\end{cases}$$

$$\begin{aligned}
V_i^+(t) &= V_i^+ - \theta_{\mathrm{eff},i}(t)\cdot \mathbb{I}[s_i(t) = +1], \\
V_i^-(t) &= V_i^- - \theta_{\mathrm{eff},i}(t)\cdot \mathbb{I}[s_i(t) = -1], \\
\mathrm{Ca}_i(t) &= \min\!\big(256,\; \mathrm{Ca}_i(t^-) + \Delta_{\mathrm{Ca}}\cdot \mathbb{I}[s_i(t) \ne 0]\big).
\end{aligned}$$

### 2.5 Theorem 1: The Bayesian Zero-Hallucination Inequality

A central problem in recurrent and top-down predictive architectures is **hallucinatory runaway**: top-down expectations, cross-modal cues, or Koniocellular matrix projections triggering phantom spikes in the absence of bottom-up sensory evidence. B4 solves this *structurally* at the single-neuron level.

**Theorem 1 (Bayesian Zero-Hallucination Bound).** *Suppose neuron $i$ begins at rest ($V_i^+(0) = V_i^-(0) = \mathrm{Ca}_i(0) = 0$) and receives sustained distal-only stimulation $d_i(t) \equiv +1$ (or symmetrically $-1$) for all $t \ge 1$, with zero proximal drive ($a_i = b_i = D_i^\pm = 0$). Then:*
1. *Its membrane state converges monotonically from below to the exact discrete fixed point*
   $$V_{\mathrm{eq,dist}} = (w_d - 1)\cdot 2^{\lambda_v} + 1 \;\le\; w_d \cdot 2^{\lambda_v}.$$
2. *If the population parameters satisfy the strict design inequality*
   $$w_d \cdot 2^{\lambda_v} < \theta_i$$
   *(or even more tightly, $V_{\mathrm{eq,dist}} < \theta_i + \lfloor V_{\mathrm{eq,dist}}/2^{\sigma_W} \rfloor$), then $s_i(t) = 0$ for all $t \ge 1$ — **strictly zero hallucinations** from distal context alone.*
3. *Conversely, whenever a weak sub-threshold proximal event supplies charge $P_i \in \big[\theta_{\mathrm{eff},i} - V_{\mathrm{eq,dist}},\; \theta_{\mathrm{eff},i}\big)$ coincident with the distal wave, the combined state crosses threshold ($P_i + V_{\mathrm{eq,dist}} \ge \theta_{\mathrm{eff},i}$), yielding exact **Bayesian coincidence rescue**.*

*Proof.* Since $s_i = 0$ and $\mathrm{Ca}_i = 0$, the distal Mixer injects $I_{\mathrm{exc}} = w_d, I_{\mathrm{inh}} = 0$ each tick, so $V^-(t) \equiv 0$ and $V^+(t) = f(V^+(t-1))$ where $f(v) = v - \lceil v / 2^{\lambda_v} \rceil + w_d$. Notice $f$ is non-decreasing in $v$ because $v \mapsto v - \lceil v / 2^{\lambda_v} \rceil$ has step difference $0$ or $1$. At $v^* = (w_d - 1)2^{\lambda_v} + 1$, we have $\lceil v^* / 2^{\lambda_v} \rceil = w_d$, hence $f(v^*) = v^*$. For any $0 \le v < v^*$, $\lceil v / 2^{\lambda_v} \rceil \le w_d - 1$, hence $f(v) \ge v + 1$ and $f(v) \le f(v^*) = v^*$. By induction from $V^+(0) = 0$, $V^+(t)$ increases monotonically to $v^* \le w_d \cdot 2^{\lambda_v}$. Since $V^-(t) = 0$ and $\theta_{\mathrm{eff},i} \ge \theta_i > w_d \cdot 2^{\lambda_v} \ge v^*$, the firing condition $V^+(t) \ge \theta_{\mathrm{eff},i}$ is never satisfied. $\square$

| B4 Module (Distal Role) | $w_d$ | $\lambda_v$ | $V_{\mathrm{eq,dist}}$ (Exact) | Upper Bound $w_d 2^{\lambda_v}$ | $\theta_{\mathrm{base}}$ | Hallucination Margin |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `VisualThalamoV1::v1_rhomb_blob` (Konio core $\to$ V1 Blob) | `10` | `3` | `73` | `80` | `96` | $+23$ (exact), $+16$ (bound) |
| `ThalamoA1::mgb_parvo` (MGBd Konio $\to$ MGBv Parvo) | `10` | `3` | `73` | `80` | `96` | $+23$ (exact), $+16$ (bound) |
| `ThalamoA1::a1_sustained` (MGBd Konio $\to$ A1 0° STRF) | `10` | `3` | `73` | `80` | `104` | $+31$ (exact), $+24$ (bound) |
| `ThalamoA1::a1_burst / sweep` (MGBd Konio $\to$ A1 90°/±45°) | `20` | `2` | `77` | `80` | `100` | $+23$ (exact), $+20$ (bound) |
| `VisualHierarchyV1::v4_form` (LGN Konio/Parvo $\to$ V4 Bypass) | `20` | `2` | `77` | `80` | `92` | $+15$ (exact), $+12$ (bound) |
| `CanonicalGanglion::out_l5` (Siphuncle & Pulvinar13 confirm) | `22` | `2` | `85` | `88` | `105` | $+20$ (exact), $+17$ (bound) |
| `V2ContinuityCortex::v2_bridge` (`v2.0` amodal flanker) | `10` | `3` | `73` | `80` | `96` | $+23$ (exact), $+16$ (bound) |
| `ThalamoRewireCortexV2::bind_sheet` (`v2.0` Pulvinar Color $\times$ Shape) | `14` (`wp=26`) | `2` | `53` (`101` prox) | `56` (`104` prox) | `130` | Conjunctive AND: `157 > 134` |

### 2.6 Level-3 Intrinsic Excitability Engrams ($\theta_i$)

Rather than storing memory solely in synaptic weights, B4 implements biological CREB/CaMKII **intrinsic excitability allocation** [7] and sleep-time **Synaptic Homeostasis (SHY)** [8] directly on $\theta_i(t)$ ([`b4_v1/core/circadian_sleep.hpp`](../b4_v1/core/circadian_sleep.hpp), zero extra RAM):

$$\theta_i(t) = \begin{cases}
\max\!\big(\theta_{\mathrm{base}} - 22,\; \theta_i(t-1) - 1\big) & \text{if wake, } g_{\mathrm{learn}} = 1 \land \big(\mathrm{Ca}_i \ge 88 \lor (s_i > 0 \land \mathrm{Ca}_i \ge 48)\big), \\
\min\!\big(\theta_{\mathrm{base}} + 24,\; \theta_i(t-1) + 1\big) & \text{if wake, } g_{\mathrm{learn}} = 0 \land \mathrm{Ca}_i \ge 248 \text{ (anti-runaway brake)}, \\
\theta_i(t-1) + \mathrm{sgn}\!\big(\theta_{\mathrm{base}} - \theta_i(t-1)\big) & \text{if sleep homeostatic SHY tick}.
\end{cases}$$

Primed engrams ($\theta_i < \theta_{\mathrm{base}}$) persist indefinitely after fast $(V^\pm, \mathrm{Ca})$ traces decay to zero, yet remain safe from spontaneous hallucinations because $\Delta\theta_{\max} = 22$ keeps $\theta_i \ge 32 > 0$.

---

## 3. Fibonacci-Prime Geometry and the Structured Pyramid

### 3.1 Number-Theoretic Topology: Golden Phyllotaxis, Helical Cochlea, and Cassini Wiring

B4 replaces Cartesian grids and random connectivity with three deterministic constructions built on the Fibonacci sequence $F_m = \{1,1,2,3,5,8,13,21,34,55,89,144,233,377,610,987,1597\}$ and the golden ratio $\phi = (1+\sqrt{5})/2$:

1. **2D Isotropic Golden-Angle Phyllotaxis (`FibDisk2D<N>`, Vogel's model [4]):**  
   Each node $i \in \{0,\dots,N-1\}$ is positioned on the unit disk at:
   $$r_i = \sqrt{\frac{i + 1/2}{N}}, \qquad \varphi_i = i \cdot \alpha_G, \qquad \alpha_G = \frac{2\pi}{\phi^2} = 2\pi(2 - \phi) \approx 2.39996323\text{ rad } (137.5078^\circ).$$
   Because $\alpha_G / (2\pi)$ is maximally irrational (continued fraction $[0; 2, 1, 1, 1, \dots]$), sampling is uniform in area ($dA = \text{const}$) with zero cardinal aliasing. Moreover, prefix slices $i < F_k$ form exact concentric circular sub-regions: inside the $F_{17} = 1597$ Retina, $i \in [0, 376]$ ($F_{14} = 377$) defines the exact circular **Fovea** ($r_{\mathrm{fov}} = \sqrt{377/1597} \approx 0.4859$), and $i \in [0, 33]$ ($F_9 = 34$) defines the central **Foveola** ($r_{\mathrm{foveola}} = \sqrt{34/1597} \approx 0.1459$).

2. **1D Helical Tonotopic Cochlea (`HelicalCochlea`):**  
   The auditory sheet spans $N = F_{13} = 233$ log-spaced frequency bands with exact octave period $F_{\mathrm{oct}} = F_9 = 34$ bands/octave. Pitch shifts correspond to pure translations $i \mapsto i + 34$, while octave-invariant **chroma** projects onto $c = i \bmod 34 \in \mathbb{Z}_{34}$. By isomorphism, B4's scale-invariant visual descriptor `VisualHelix34` also maps onto $F_9 = 34$ neurons, placing visual form and auditory chroma in the *exact same* 34-dimensional basis.

3. **Cassini Golden-Permutation Sparse Wiring (`CassiniBridge<N_A, N_B, K>`):**  
   By **Cassini's Identity**,
   $$F_{m-1}^2 - F_m F_{m-2} = (-1)^m \implies \gcd(F_{m-1}, F_m) = 1 \;\land\; F_{m-1} F_{m-2} \equiv \pm 1 \pmod{F_m}.$$
   Choosing a Fibonacci prime $N_A = F_m$ (such as $89, 233, 1597$) and birthday-paradox sparse fan-in $K = F_r \approx \sqrt{\max(N_A, N_B)}$ ($K \in \{13, 21, 34, 55\}$), each target neuron $j \in \{0,\dots,N_B-1\}$ draws deterministic presynaptic indices:
   $$\mathrm{src}(j, k) = \left(j \cdot F_{m-1} + k \cdot F_{m-2} + \frac{k(k+1)}{2}\right) \bmod N_A, \qquad k \in \{0,\dots,K-1\}.$$
   The triangular quadratic term $k(k+1)/2$ breaks residual shift symmetry while $F_{m-1}, F_{m-2}$ ensure maximal discrepancy across $\mathbb{Z}_{N_A}$. Stored as a static Compressed Sparse Row (CSR) reverse map, projection touches *only* active spiking axons ($O(\text{spikes} \cdot K)$), outperforming dense $O(N^2)$ bridges in pattern separation (`40/40` at $N=1597$) with $11\times\text{--}29\times$ fewer synapses.

4. **Zeckendorf & Generalized Fibonacci-Lucas Fractal Chords:**  
   Intra-chamber associative recurrence (`CanonicalGanglion::ventral`) uses the deduplicated union of modular offsets $\pm b \pmod N$ ($2 \le b < N/2$) from three golden-ratio recurrences $u_{n+1} = u_n + u_{n-1}$:
   $$\mathcal{O}_N = \Big\{\pm b \bmod N \;:\; 2 \le b < \tfrac{N}{2},\; b \in \underbrace{\{2,3,5,8,13,21,34,55,89\}}_{\text{Fibonacci }(1,2)} \cup \underbrace{\{3,4,7,11,18,29,47,76\}}_{\text{Lucas }(1,3)} \cup \underbrace{\{4,5,9,14,23,37,60,97\}}_{\text{Generalized }(1,4)}\Big\}.$$
   This covers octaves, harmonic intervals, and wide vowel-formant chords without dense $O(N^2)$ recurrence.

### 3.2 The Fibonacci Prime Pyramid (`FibonacciPyramid<Ns...>`)

A B4 sensory pyramid consists of $L$ dyadic layers whose cardinalities shrink along the Fibonacci sequence (decimation factor $F_m / F_{m-1} \to \phi \approx 1.618$ per stage):
- **Visual Pyramid (`VisualPyramid1597`, 2D Golden Disk):** $1597 \to 987 \to 610 \to 377 \to 233$ ($L = 5$).
- **Auditory Pyramid (`AuditoryPyramid233`, 1D Monotonic Helix):** $233 \to 144 \to 89 \to 55 \to 34 \to 21 \to 13$ ($L = 7$).

All spatial adjacency tables are precomputed once at build time into pure integers (`child0[l][i]`, `child1[l][i]`, `lat_nbr0[l][i]`, `lat_nbr1[l][i]`, and ancestor map $\pi_{l,m}(i) = \texttt{anc\_parent}[l][m][i]$ for $l < m$). At tick $t$, each level $l \ge 1$ receives:
- **Proximal feedforward** from its two nearest spatial children at $l-1$: child $c_0$ via port $a_i^{(l)} = s_{c_0}^{(l-1)}(t-1)$, and child $c_1$ directly onto $V^\pm$ with weight $w_p$.
- **Lateral parastichy inhibition** via port $B$ from its two nearest same-level neighbors:
  $$b_i^{(l)}(t) = \mathrm{sgn}\!\Big(s_{\mathrm{nbr}_0(i)}^{(l)}(t-1) + s_{\mathrm{nbr}_1(i)}^{(l)}(t-1)\Big).$$
- **Distal efference feedback** $d_i^{(l)}(t)$ determined by one of four canonical topologies (`PyrTopo`):

| Topology | Distal Efference Rule $d_i^{(l)}(t)$ ($l < L-1$) | Emergent Dynamical Regime |
| :--- | :--- | :--- |
| **`T0_OpenLoop`** | $d_i^{(l)}(t) = 0$ | Pure feedforward edge/envelope extraction |
| **`T1_Linear1Hop`** | $d_i^{(l)}(t) = s_{\pi_{l,l+1}(i)}^{(l+1)}(t-1)$ | Local 1-hop predictive sharpening |
| **`T2_MultiLevel`** | $d_i^{(l)}(t) = \mathrm{sgn}\!\left(\sum_{m=l+1}^{L-1} s_{\pi_{l,m}(i)}^{(m)}(t-1)\right)$ | Multi-scale ancestral resonator (**Theta/Alpha $6\text{--}10\text{ Hz}$**) |
| **`T3_MetaEffer`** | $d_i^{(l)}(t) = s_{E,\;\pi_{l,l+1}(i)}^{(l)}(t-1)$ via auxiliary layer $E^{(l)}$ | *Efference of an Efference*: **Gamma $40\text{ Hz}$ band-pass + click immunity** |

In **`T3_MetaEffer`**, each inter-level feedback channel $k \in \{0,\dots,L-2\}$ is itself an explicit dyadic layer $E^{(k)}$ ($\theta_{\mathrm{base}} = 80$) whose proximal port receives $s^{(k+1)}(t-1)$ and whose distal port receives the higher efference layer $s_E^{(k+1)}(\pi_{k+1,k+2}(i), t-1)$. Because both $E^{(k)}$ and $L^{(k)}$ apply the $\mathrm{Ca}^{2+}$ Mixer, single-tick impulsive clicks fail to recruit the second-order efference loop while sustained rhythmic patterns phase-lock cleanly in the $40\text{ Hz}$ Gamma band.

---

## 4. The Canonical Ganglion and Coupled Nautilus Spirals

### 4.1 The $5N$-Neuron Canonical Ganglion (`CanonicalGanglion`)

Instead of hard-coding bespoke microcircuits for every cortical or subcortical area, B4 defines a single scale-invariant **Canonical Ganglion** of arbitrary Fibonacci cardinality $N = F_m$, composed of exactly $5$ aligned dyadic populations ($5N$ neurons total):

```mermaid
flowchart LR
    EXT["External / FF Drive"] --> L4["1. in_l4 (N) - Granular Arrival"]
    FB["Inward FB / Echo"] --> L4
    TRN["4. trn_local (N) - Strictly Shunting WTA (V- <= V+)"] -. "GABA_A Shunt" .-> L4
    TRN -. "GABA_A Shunt" .-> L5
    L4 --> VENT["2. ventral (N) - Slow Theta WHAT + Zeckendorf + theta_i"]
    L4 --> DORS["3. dorsal (N) - Fast Gamma E+/E- Prediction Error"]
    PRED["Top-Down SST Pred (onto V-)"] -. "Subtracted" .-> DORS
    VENT --> L5["5. out_l5 (N) - Decision Output"]
    DORS --> L5
    SIPH["Siphuncle / Pulvinar Confirm (w_d=22)"] -. "Bayesian Distal (0 Hallucinations)" .-> L5
```

1. **Granular Arrival (`in_l4`, $\lambda_v=3$) & Strictly Shunting Local Septal Gate (`trn_local`, $\lambda_v=3$):**  
   Let $d_i = \max(0, \mathrm{ed}_i) + \max(0, \mathrm{fd}_i)$ be the sum of feedforward external drive $\mathrm{ed}_i$ and feedback drive $\mathrm{fd}_i$, with chamber peak $D_{\max} = \max_j d_j$ and Winner-Take-All threshold $\tau_{\mathrm{WTA}} = \lfloor 3 D_{\max} / 4 \rfloor$.
   - *WTA & Refractory Anti-Ping-Pong Excitation of `trn_local`:* For $D_{\max} \ge 60$, losing hypotheses ($0 < d_i < \tau_{\mathrm{WTA}}$) excite `trn_local` by $+135$; pure feedback echoes onto recently active neurons ($\mathrm{ed}_i = 0 \land \mathrm{fd}_i > 0 \land (\mathrm{Ca}_{L5,i} \ge 16 \lor \mathrm{Ca}_{L4,i} \ge 16)$) excite `trn_local` by $+145$; winning hypotheses ($\mathrm{ed}_i > 0 \land d_i \ge \tau_{\mathrm{WTA}}$) **disinhibit** `trn_local` ($V_{\mathrm{trn},i}^- \leftarrow V_{\mathrm{trn},i}^+$).
   - *Strictly Shunting $\mathrm{GABA}_A$ Inhibition:* The inhibitory conductance applied onto `in_l4` (and analogously `out_l5`) is clamped by $V^+$:
     $$I_{\mathrm{shunt},i} = 120\cdot \mathbb{I}[s_{\mathrm{trn},i} > 0] + \left\lfloor \frac{\mathrm{Ca}_{\mathrm{trn},i}}{2} \right\rfloor + 180\cdot \mathbb{I}[\mathrm{echo}_i],$$
     $$V_{L4,i}^- \leftarrow \min\!\Big(V_{L4,i}^+,\; \mathrm{sat}_{16}\big(V_{L4,i}^- + I_{\mathrm{shunt},i}\big)\Big).$$

   **Proposition 3 (Zero Rebound-Spike Stability).** *Because $V_{L4,i}^- \le V_{L4,i}^+$ is maintained as a hard invariant, shunting inhibition can drive the differential voltage $V_{L4,i}^+ - V_{L4,i}^-$ arbitrarily close to $0$ (suppressing competing waves and inter-chamber echoes), but can **never** invert polarity to produce spurious $s_i = -1$ rebound spikes.*

2. **Ventral Slow-Theta WHAT Branch (`ventral`, $\lambda_v = 4, \lambda_{\mathrm{Ca}} = 6$):**  
   Receives $+125$ onto $V^+$ when $s_{L4,i} > 0$, sustains identity across $\sim 16\text{--}64\text{ ms}$, holds Level-3 intrinsic engrams $\theta_i(t)$, and evaluates intra-chamber Zeckendorf chord coincidence on its distal port ($w_d = 55$):
   $$h_i = \sum_{j:\, s_{\mathrm{vent},j}(t-1) > 0} \sum_{\delta \in \mathcal{O}_N} \mathbb{I}\big[(j - \delta) \bmod N = i\big], \qquad d_{\mathrm{vent},i}(t) = \mathbb{I}[h_i \ge 2].$$

3. **Dorsal Fast-Gamma Change & Native Bipolar Prediction-Error Branch (`dorsal`, $\lambda_v = 2, \lambda_{\mathrm{Ca}} = 4$):**  
   In open mode ($\mathrm{pred}_{\mathrm{td}} = \mathbf{0}$), `dorsal` detects sharp onsets ($+145$ on $0 \to 1$ transition vs. $+55$ sustained). In **Predictive Coding mode** [9, 10], `dorsal` subtracts the top-down SST generative prediction $P_i^{\mathrm{td}}$ directly onto its opponent membrane channel $V^-$:
   $$V_{\mathrm{dors},i}^+ \leftarrow \mathrm{sat}_{16}\!\big(V_{\mathrm{dors},i}^+ + 145\cdot \mathbb{I}[s_{L4,i} > 0]\big), \qquad V_{\mathrm{dors},i}^- \leftarrow \mathrm{sat}_{16}\!\big(V_{\mathrm{dors},i}^- + P_i^{\mathrm{td}}\big).$$
   The dyadic neuron's native ternary spike immediately yields **bipolar prediction error** in a *single* population:
   $$s_{\mathrm{dors},i}(t) = \begin{cases}
   +1 & (E^+) \text{ Positive surprise: bottom-up reality exceeds prediction,} \\
   -1 & (E^-) \text{ Omission error: expected stimulus failed to arrive,} \\
   0 & \text{Exact predictive cancellation (minimal firing energy).}
   \end{cases}$$

4. **Decision & Siphuncle Output (`out_l5`, $\lambda_v = 2, w_d = 22, \theta_{\mathrm{base}} = 105$):**  
   Fuses Ventral ($+85$) and Dorsal ($+65$) under `trn_local` shunting (plus a weak $+22$ sub-threshold persistence nudge when `in_l4`/`ventral` is primed with live external drive), while its distal port receives long-range intra-spiral or cross-modal **Siphuncle confirmation** $d_{\mathrm{out},i} \in \{0, 1\}$. By Theorem 1, $V_{\mathrm{eq,dist}} = 85 \le 88 < 105$, guaranteeing zero Siphuncle hallucinations while rescuing borderline constructive coincidences.

### 4.2 Logarithmic Fibonacci Nautilus Spiral (`NautilusSpiralV1`) and Bipolar Predictive Coding

Chaining $C = 5$ Canonical Ganglia of logarithmically growing Fibonacci cardinalities $N_k \in \{34, 55, 89, 144, 233\}$ produces a **Nautilus Spiral** ($5 \times 555 = 2,775$ uniform neurons):
- **Inner chambers** ($34, 55$) encode coarse, pitch/scale-invariant identity; **outer chambers** ($89, 144, 233$) expand capacity by $\phi$ per shell for fine compositional detail.
- **Outward Feedforward Links** ($k \to k+1$): each neuron $i$ projects to two adjacent scaled targets $j_0 = \lfloor i N_{k+1}/N_k \rfloor$, $j_1 = (j_0 + 1) \bmod N_{k+1}$ with plastic Q8 weights $w_0, w_1 \in [64, 195]$. When Predictive Coding is active, feedforward LTP ($+10$) fires *only* on unresolved positive surprise ($e_i^{(k)} = s_{\mathrm{dors},i}^{(k)} > 0$), automatically halting redundant learning once stimuli are explained.
- **Inward Top-Down Predictive Coding Links** ($k+1 \to k$): plastic weights $w_{\mathrm{pred}} \in [0, 210]$ (initialized naively to $0$) project $P_j^{\mathrm{td}} = \min\!\big(155, \sum_i \lfloor w_{\mathrm{pred}}(i \to j)/2 \rfloor\big)$ whenever source $i$ is active ($s_{L5,i}^{(k+1)} > 0 \lor \mathrm{Ca}_{\mathrm{vent},i}^{(k+1)} \ge 36 \lor \mathrm{antic}_i^{(k+1)} > 0$). Learning obeys the exact **bipolar error-sign fixed-point rule**:
  $$\Delta w_{\mathrm{pred}}(i \to j) = \begin{cases}
  +10 & \text{if } e_j^{(k)} = +1 \quad (\text{LTP on } E^+\text{ surprise}), \\
  -12 & \text{if } e_j^{(k)} = -1 \quad (\text{LTD on } E^-\text{ omission}), \\
  0 & \text{if } e_j^{(k)} = 0 \quad (\text{exact fixed-point convergence}).
  \end{cases}$$
- **Causal $24\text{ ms}$ Temporal Anticipation (`TemporalPredLink`):** Each chamber $k \ge 1$ maintains a $24\text{ ms}$ circular delay line of strictly bottom-up `in_l4` reality ($a_i(t) = \mathbb{I}[s_{L4,i} > 0 \lor \mathrm{Ca}_{L4,i} \ge 28]$) wired via $K_{\mathrm{fan}} = 21 = F_8$ deterministic Cassini sources per target. Target $j$ raises anticipatory expectation $\mathrm{antic}_j(t) = \mathbb{I}\!\left[\sum_{s=1}^{21} w_{j,s}\cdot a_{\mathrm{src}(j,s)}(t - 24) \ge 120\right]$, which pre-injects top-down predictions into chamber $k-1$ *before* $B$ arrives. Weights learn causal transitions ($A(t-24) \to B(t)$ with $A$ off at $t$: $+14$, cap $200$) and extinguish on lower-chamber $E^-$ omission errors ($-16$).
- **Intra-Spiral Skip Siphuncle ($k \to k+2$) & Cross-Modal Dual Nautilus Siphuncle (`DualNautilusCoupler`):** Two coupled spirals (`naut_vis` and `naut_aud`, both $34 \to 55 \to 89 \to 144 \to 233$) exchange bidirectional plastic Cassini Siphuncle confirmations across their dense outer chambers ($89 \leftrightarrow 89, 144 \leftrightarrow 144, 233 \leftrightarrow 233$), optionally phase-locked via `Pulvinar13` distal pulses on chambers $2..4$.

---

## 5. Koniocellular (`Konio`) Control Over the Other Channels

The unifying systems-level principle of B4 is **asymmetric inter-channel control**: rather than treating color/context channels as isolated parallel feature maps, B4 implements the biological distinction between **Core / Lemniscal drivers** (Parvocellular & Magnocellular) and **Matrix / Koniocellular modulators** across four anatomical levels.

```mermaid
flowchart TB
    subgraph VIS ["Visual Koniocellular Hierarchy (FibTopoAtlas)"]
        RET["Retina (1597): Foveola (34) Pure Parvo + 42 Konio Rhombuses (343)"]
        KK["konio_kernel (144) - Sparse Whole-Field B-Y Matrix"]
        LP["lgn_parvo_rg (377) - 0..33 Unrestrained | 34..376 Konio-Gated"]
        BLOB["v1_rhomb_blob (144) - Crown Parvo+Ori + Bayesian Konio Distal"]
        V4["v4_form (233) - LGN Konio/Parvo Distal Bypass (w_d=20)"]
        L1["Neocortex 6L L1 Umbrellas (256) - Apical BAC Coincidence"]
        RET --> KK
        RET --> LP
        KK -- "Rhombus Gate (1.5x vs 0.75x + Distal)" --> LP
        KK -. "Bayesian Distal (V_eq=73 < 96)" .-> BLOB
        LP --> BLOB
        KK -. "Bayesian Bypass (V_eq=77 < 92)" .-> V4
        KK -. "Matrix L1 Tuft (+52)" .-> L1
    end

    subgraph AUD ["Auditory Koniocellular Mirror (ThalamoA1)"]
        COCH["Helical Cochlea (F_13 = 233, F_oct = 34)"]
        MK["mgb_konio (34) - 1 Matrix Core per ~7 Bark Satellites"]
        MP["mgb_parvo (233) - Fine Tonotopic Satellites"]
        A1["A1 4x STRFs (0 deg, 90 deg, +-45 deg)"]
        COCH --> MK
        COCH --> MP
        MK -- "Bark Gate (1.5x vs 0.5x + Bayesian Distal)" --> MP
        MK -. "Bayesian Distal (V_eq <= 80 < 100)" .-> A1
        MP --> A1
    end
```

### 5.1 Visual Rhombuses and the Tritanopic Foveola (`FibTopoAtlas` & `VisualThalamoV1`)

On the $1597$-node golden-angle retinal disk, B4 defines a dual-resolution chromatic mosaic matching primate retinal anatomy [5, 11]:
- **Central Tritanopic Foveola ($\mathcal{F}_0 = \{0,\dots,33\}$, $F_9 = 34$ nodes, $r < 0.146$):** Pure high-acuity Parvo R-G cones with **zero Koniocellular S-cone nuclei**, faithfully reproducing human foveolar tritanopia [11].
- **Extrafoveolar Fovea ($\mathcal{F}_{\mathrm{ext}} = \{34,\dots,376\}$, $343$ Parvo satellites, $0.146 \le r \le 0.486$):** Partitioned into exact Voronoi cells around the extrafoveolar nuclei of the $144$-node `konio_kernel` lattice ($r_k \ge 0.14$):
  $$\kappa(i) = \arg\min_{k \in \{0,\dots,143\},\; r_k \ge 0.14} \big\|\mathbf{p}_{\mathrm{ret}}(i) - \mathbf{p}_{\mathrm{konio}}(k)\big\|_2^2, \qquad i \in \mathcal{F}_{\mathrm{ext}}.$$
  This deterministic Voronoi partition yields exactly **$42$ active extrafoveolar Visual Rhombuses** (mean $\approx 8.2$ Parvo satellites per Konio nucleus), stored in CSR arrays (`rhomb_sat_off`, `rhomb_sat_idx`).

**Emergent Psychophysical Prediction (Averted Parafoveal Blue Tracking).** Because S-cone/Konio density is identically zero inside $\mathcal{F}_0$ ($r < 0.146$) and peaks immediately on the surrounding annulus of the $42$ Visual Rhombuses ($0.15 \le r \le 0.49$), pure high-contrast R-G targets lock directly onto the central Foveola, whereas pure blue-yellow targets naturally stabilize along the **parafoveal rim of maximal Konio rhombus density** — an exact emergent match to human averted blue vision, independently confirmed during live webcam sessions!

### 5.2 Exact Visual `Konio -> Parvo` and `Konio -> V1 / V4 / L1` Control Laws

Define the active state of Konio nucleus $k$ via either immediate firing or sustained calcium trace:

$$K_{\mathrm{on}}(k) \triangleq \mathbb{I}\!\big[s_k^{\mathrm{K}} \ne 0 \;\lor\; \mathrm{Ca}_k^{\mathrm{K}} \ge 24\big] \in \{0, 1\}.$$

1. **Extrafoveolar LGN `Konio -> Parvo` Gating ([`b4_v1/core/topo_atlas.hpp`](../b4_v1/core/topo_atlas.hpp)):**  
   Given raw foveal Parvo drive $r_i$, TRN facilitation $F_i$, and TRN inhibition $I_i$:
   - Inside the tritanopic Foveola ($i < 34$): unrestrained high-acuity relay, $M_{\mathrm{eff}}(i) = |r_i| + F_i - I_i$, $d_i^{\mathrm{P}} = 0$.
   - Inside the $42$ extrafoveolar Visual Rhombuses ($34 \le i < 377$, owned by core $k = \kappa(i)$):
     $$M_{\mathrm{eff}}(i) = \begin{cases}
     |r_i| + \left\lfloor \dfrac{|r_i|}{2} \right\rfloor + 22 + F_i - I_i & \text{if } K_{\mathrm{on}}(k) = 1 \quad (\approx 1.5\times \text{ facilitation}), \\[8pt]
     \left\lfloor \dfrac{3|r_i|}{4} \right\rfloor + F_i - I_i & \text{if } K_{\mathrm{on}}(k) = 0 \quad (0.75\times \text{ restraint}),
     \end{cases}$$
     coupled with aligned distal injection $d_i^{\mathrm{P}} = K_{\mathrm{on}}(k) \cdot \mathrm{sgn}(r_i)$ ($w_d = 52$ when $r_i \ne 0$, defaulting to $+1$ if Konio-recruited). Thus, an active Konio rhombus nucleus opens a $2\times$ relative gain window across its entire crown of $\sim 8$ Parvo satellites while an inactive Konio zone dampens peripheral clutter.

2. **V1 Cytochrome-Oxidase Rhombus Blobs (`v1_rhomb_blob`, `144 n`):**  
   Each blob $k$ integrates spike hits $H_k$ across its owned satellite crown $S_k = \{i \in \mathcal{F}_{\mathrm{ext}} : \kappa(i) = k\}$:
   $$H_k = \sum_{i \in S_k} \Big(2\cdot \mathbb{I}\big[s_i^{\mathrm{P}} \ne 0\big] + \mathbb{I}\big[\exists\, o \in \{0,1,2,3\}:\; s_{o,i}^{\mathrm{V1}} \ne 0\big]\Big),$$
   $$D_k^{\mathrm{blob}} = \min\!\big(185,\; H_k \cdot (9 + 17\cdot K_{\mathrm{on}}(k))\big), \qquad d_k^{\mathrm{blob}} = K_{\mathrm{on}}(k) \cdot \mathbb{I}[S_k \ne \emptyset].$$
   With $w_d = 10, \lambda_v = 3, \theta_{\mathrm{base}} = 96$, the distal Konio confirmation strictly satisfies Theorem 1 ($V_{\mathrm{eq}} = 73 < 96$), while multiplicative satellite gain jumps nearly $3\times$ ($26$ vs. $9$) when the Konio core confirms its crown.

3. **Direct Monosynaptic `LGN (Konio + Parvo) -> V4` Bayesian Bypass ([`b4_v1/brain/b4_v1_brain.hpp`](../b4_v1/brain/b4_v1_brain.hpp)):**  
   Motivated by direct V1-bypassing koniocellular geniculate projections to extrastriate cortex [12], Konio ($144$) and foveal Parvo ($377$) spikes project directly onto `v4_form` ($233$) via exact `(x,y)` atlas coordinates (`konio_to_v2`, `ret_to_v2`) onto the distal port ($w_d = 20, \lambda_v = 2 \implies V_{\mathrm{eq}} = 77 < 92$). Even if V1–V2 contour signals are degraded or borderline, monosynaptic Konio confirmation rescues V4 object recognition (`T25`, `T46`) with zero hallucinations in darkness.

4. **Thalamocortical Matrix `Konio -> L1 Umbrellas -> Pyramidal Apical Tuft` ([`b4_v1/core/scalable_neocortex.hpp`](../b4_v1/core/scalable_neocortex.hpp)):**  
   In B4's 256-macro-column 6-layer Neocortex (`ScalableNeocortex6L`), `konio_kernel` projects directly via `atlas.konio_to_macro[k]` into superficial Layer 1 (`l1_umbrella`, $+52$ conditional on active column drive $\ge 40$), mirroring the widespread superficial matrix projections described by Jones [6]. Layer 1 spikes drive the distal apical tuft of deep Layer 5 pyramidal neurons, implementing Larkum's **Backpropagation-Activated Calcium (BAC) coincidence detection** [2, 3]: sensory L4 input (basal) + matrix Konio context (apical) $\implies$ burst amplification.

### 5.3 Exact Auditory Homolog: `MGBd Konio -> MGBv Parvo -> A1` (`ThalamoA1`)

Audition in B4 mirrors the visual rhombus architecture with mathematical precision on the $N = 233$ helical cochlea:
- **Bark Critical-Band Matrix (`mgb_konio`, $F_9 = 34$ nuclei):** Each Konio nucleus $k$ owns a contiguous Bark cluster $B_k = \{i \in [0, 232] : \lfloor 34 i / 233 \rfloor = k\}$ of $\approx 7$ fine tonotopic `mgb_parvo` satellites.
- **Spectral-Contrast & Transient Filter (Flat Room-Hiss Immunity):** Let $E_i = \texttt{tract\_env}[i]$, $\bar{E} = \frac{1}{233}\sum_i E_i$, and $\Delta E_i = \texttt{delta\_env}[i]$. Nucleus $k$ computes:
  $$C_k = \max\!\Big(0,\; \max_{i \in B_k} E_i - \bar{E} - 8\Big), \qquad T_k = \max\!\Big(0,\; \max_{i \in B_k} |\Delta E_i| - 12\Big),$$
  $$D_k^{\mathrm{K}} = \min\!\Big(220,\; \min\!\big(165, \lfloor 3 C_k / 2 \rfloor\big) + \min\!\big(145, 2 T_k\big)\Big).$$
  For flat broadband room hiss ($E_i \approx \bar{E}$, $\Delta E_i \approx 0$), $C_k = T_k = 0 \implies D_k^{\mathrm{K}} = 0$, silencing `mgb_konio` cleanly.
- **`MGB_Konio -> MGB_Parvo` Control Law ([`b4_v1/core/thalamo_a1.hpp`](../b4_v1/core/thalamo_a1.hpp)):**  
  Each satellite $i \in B_k$ first computes a Mexican-hat local contrast $M_0(i) = \min(185,\; (E_i - \lfloor 3(E_{i-5} + E_{i+5})/8 \rfloor) + \lfloor (E_i - \bar{E})/2 \rfloor) + 18\cdot \mathbb{I}[s_i^{A1,L6} > 0]$, gated by its Bark Konio nucleus $K_{\mathrm{on}}^{\mathrm{aud}}(k) = \mathbb{I}[s_k^{\mathrm{MK}} > 0 \lor \mathrm{Ca}_k^{\mathrm{MK}} \ge 24]$:
  $$M_{\mathrm{eff}}(i) = \begin{cases}
  M_0(i) + \left\lfloor \dfrac{M_0(i)}{2} \right\rfloor + 20 + F_i - I_i & \text{if } K_{\mathrm{on}}^{\mathrm{aud}}(k) = 1 \quad (1.5\times \text{ boost} + \text{Bayesian distal } d_i = +1), \\[8pt]
  \left\lfloor \dfrac{M_0(i)}{2} \right\rfloor + F_i - I_i & \text{if } K_{\mathrm{on}}^{\mathrm{aud}}(k) = 0 \quad (0.5\times \text{ restraint, } d_i = 0).
  \end{cases}$$
  Crucially, `mgb_parvo` ($w_d = 10, \lambda_v = 3 \implies V_{\mathrm{eq}} = 73 < 96$) and all four `A1` STRF sheets (`0°` sustained vowels, `90°` plosive bursts, `±45°` rising/falling FM sweeps, $V_{\mathrm{eq}} \le 80 < 100$) strictly satisfy Theorem 1. Consequently, lesioning `mgb_konio` (`T45` ablation) cuts `mgb_parvo` formant transmission by more than $2\times$ (`5,370 -> 2,413` spikes), proving causal matrix facilitation without hallucination.

### 5.4 System II Orthogonal Feature Spotlight and Trans-Thalamic Binding (`B4 v2.0` Extension)

In the `B4 v2.0` architectural extension, Koniocellular vs. Parvocellular separation becomes an active **executive control handle** for solving occlusion and compositional binding:

1. **System II Feature-Spotlight Gating (`V2ContinuityCortex` + `Sys1Sys2Arbiter`):**  
   Oriented contours are represented on two orthogonal 4-orientation sheets on `FibDisk2D<233>`: `parvo_ori[4]` (R-G) and `konio_ori[4]` (B-Y). When two differently colored objects cross (e.g., a red pen occluding a blue pen), `v2_xjunc` detects the spatial conflict and escalates to System II (`ACC -> MD -> TRN_vis`), implementing Crick's thalamic reticular searchlight [13] by switching the spotlight between `kGateParvoOnly` and `kGateKonioOnly` on alternating serial passes. Shunting the non-attended channel via proximal port $B$ isolates one clean object per pass, while the 3-hop collinear association field (`v2_bridge`, strictly Bayesian: $w_d = 10, \lambda_v = 3 \implies V_{\mathrm{eq}} = 73 < 96$) amodally bridges the occluded gap *only* under bilateral collinear bracketing.

2. **Trans-Thalamic Compositional AND-Gate (`ThalamoRewireCortexV2::bind_sheet`):**  
   To bind *Color* (`v4_color`) and *Shape* (`it_shape`) zero-shot without combinatorial neuron explosion, `pulv_relay` ($F_9 = 34$) translates Color L5 output into a distal L1 phase wave on `bind_sheet` ($233\text{ n}$, $\theta_{\mathrm{base}} = 130, \lambda_v = 2, w_p = 26, w_d = 14$):
   - Shape alone (proximal): $V_{\mathrm{eq,prox}} = (26 - 1)\cdot 4 + 1 = 101 < 130 \implies 0$ spikes.
   - Color alone (Pulvinar distal): $V_{\mathrm{eq,dist}} = (14 - 1)\cdot 4 + 1 = 53 < 130 \implies 0$ spikes.
   - **Coincident Color $\times$ Shape:** $V_{\mathrm{eq,both}} = (40 - 1)\cdot 4 + 1 = 157 > 130 + \lfloor 157/32 \rfloor = 134 \implies$ conjunctive binding fires cleanly for novel unseen combinations (e.g., *Red Ball* after learning only *Red Pencil* and *Blue Ball*).

---

## 6. Information-Theoretic Observability and Empirical Verification

### 6.1 Multi-Timescale Shannon Entropy Telemetry

To keep a `215k–233k`-neuron spiking brain a **Glass Box** rather than an opaque black box, B4 continuously evaluates spatial Shannon entropy [14] across $11$ Regions of Interest (ROIs) on three distinct biophysical timescales (computed outside the `1000 Hz` core at `4 Hz` / `1 Hz`):

$$H(p) = -\sum_{i:\, p_i > 0} p_i \log_2 p_i \quad [\text{bits}], \qquad \hat{H}(p) = \frac{H(p)}{\log_2 N} \in [0, 1]$$

where $p_i = x_i / \sum_{j=1}^N x_j$ is normalized over:
1. **Fast Activation Entropy $H_{\mathrm{act}}$ (`4 Hz`, $250\text{ ms}$ spike window):** measures instantaneous representational dispersion.
2. **Medium Calcium Trace Entropy $H_{\mathrm{Ca}}$ (`4 Hz`):** measures active working-memory trace distribution.
3. **Slow Engram Entropy $H_\theta$ (`1 Hz`, $x_i = \max(0, \theta_{\mathrm{base}} - \theta_i)$):** measures long-term Level-3 memory allocation across each sheet.
4. **Synaptic Weight Entropy $H_W$ (`1 Hz`, 8-bin histogram $\in [0, 3]\text{ bits}$):** tracks differentiation vs. saturation of major plastic Cassini bridges (`aud_w`, `vis_w`, `siph_w`).

**Criticality Sweet Spot ($\sigma \approx 1$) and Sensory Stochastic Resonance.** In finite-diameter small-world networks (diameter $\le 6$ hops via Fibonacci/Zeckendorf chords), $\hat{H}_{\mathrm{act}} \to 0\%$ signals subcritical silence/collapse, whereas $\hat{H}_{\mathrm{act}} \to 100\%$ signals supercritical saturation where all patterns become indistinguishable. Productive, discriminative computation operates near the **critical branching regime** ($\sigma \approx 1$ [15], $\hat{H}_{\mathrm{act}} \in [35\%, 65\%]$, active sparsity $5\%\text{--}30\%$). In live optical testing, localized high-contrast lighting with subtle AC temporal modulation outperforms uniform omnidirectional illumination, consistent with sensory **stochastic resonance** [16] lifting sub-threshold distal coincidences across the Weber-Fechner contrast threshold.

Furthermore, B4's architecture reflects a key comparative-neuroscience insight: **nuclear / ganglionic assemblies** (`DualNautilus`, `Hippocampus`, `Basal Ganglia` — analogous to the avian forebrain, which achieves complex cognition and vocal imitation via cortex-like canonical connectivity organized in nuclear clusters rather than a six-layer laminar neocortex [17]) maintain compact, high-selectivity entropy profiles and direct interpretability, whereas multi-laminar neocortical sheets (`ScalableNeocortex6L`) require strict `TRN` lateral $k$-WTA competition (`top 64/256`) to stay below supercritical saturation.

### 6.2 Verified Architectural Benchmarks

All core mathematical properties derived above are verified continuously by B4's deterministic test suites (`55/55` in public `v1.0.0`, `60/60` + `24/24` = **`84 / 84 PASSED`** in full `v2.0` R&D, `0` compiler warnings):

| Invariant / Test ID | Mathematical Property Verified | Verified Quantitative Result |
| :--- | :--- | :--- |
| `T1`, `T22` | Bit-exact pure-integer determinism (`AVX2 == Scalar`, `1T == MT`) | `diff = 0` across all `215k–233k` neurons |
| `T10` | Real-time L3-cache execution throughput | `646–676 us/tick` (`> 1,450 Hz` vs. `1,000 Hz` real time) |
| `T23`, `T25`, `T46` | Visual `Konio -> Parvo` Rhombus gating & `LGN -> V4` Bayesian bypass | `0` dark hallucinations; significant rescue under V1 degradation |
| `T45` | Auditory `MGBd Konio -> MGBv Parvo -> A1` causal facilitation | Intact `5,370` vs. Konio-lesioned `2,413` spikes (`2.23x` gain) |
| `T38`, `T39`, `T58` | Dual Nautilus bipolar Predictive Coding ($E^+/E^-$), $24\text{ ms}$ anticipation, Cross-Siphuncle | Exact $E^+ \to 0$ convergence, $E^-$ omission detection, zero cross-talk |
| `T56–T60` (`v2.0` R&D) | 1-shot Hippocampal recall, direct cortical vocal readout, autonomous SCN sleep & SHY | `53` sleep cycles / `21.2 h` live run; `rhythm_maturity = 100%` |
| `P1–P6` (`v2.0` R&D, `24/24`) | System II `Parvo`/`Konio` spotlight, amodal bridging, Pulvinar Color $\times$ Shape AND-gate, SHY rewiring | Zero-shot *Red Ball* binding (`0` single-feature hallucinations); `10x+` reach at fixed synapse budget |

---

## 7. Repository Source Code Cross-Reference

- **Dyadic Pure-Integer Neuron & AVX2 Kernel:** [`src/neuron.hpp`](../src/neuron.hpp)
- **Fibonacci Geometry, Phyllotaxis, Cassini & Zeckendorf Offsets:** [`b4_v1/core/fib_geometry.hpp`](../b4_v1/core/fib_geometry.hpp)
- **Structured Fibonacci Prime Pyramid (`T0–T3`):** [`b4_v1/core/fib_pyramid.hpp`](../b4_v1/core/fib_pyramid.hpp)
- **Sparse Cassini Associative Bridges:** [`b4_v1/core/cassini_carpet.hpp`](../b4_v1/core/cassini_carpet.hpp)
- **Canonical Ganglion, Nautilus Spiral, Bipolar PC & Dual Siphuncle:** [`b4_v1/core/nautilus_ganglia.hpp`](../b4_v1/core/nautilus_ganglia.hpp)
- **Visual Rhombuses, Tritanopic Foveola & `LGN Konio -> Parvo`:** [`b4_v1/core/topo_atlas.hpp`](../b4_v1/core/topo_atlas.hpp)
- **Auditory `MGBd Konio -> MGBv Parvo -> A1` STRFs:** [`b4_v1/core/thalamo_a1.hpp`](../b4_v1/core/thalamo_a1.hpp)
- **Higher Visual Hierarchy & `LGN -> V4` Bypass:** [`b4_v1/core/visual_hierarchy.hpp`](../b4_v1/core/visual_hierarchy.hpp)
- **Neocortex 6L Matrix `Konio -> L1 Umbrellas`:** [`b4_v1/core/scalable_neocortex.hpp`](../b4_v1/core/scalable_neocortex.hpp)
- **Level-3 Intrinsic Engrams ($\theta_i$) & Circadian Sleep SHY:** [`b4_v1/core/circadian_sleep.hpp`](../b4_v1/core/circadian_sleep.hpp)
- **System II `Parvo`/`Konio` Spotlight, Pulvinar Compositional Binder & Shannon Entropy Observatory:** *B4 v2.0 private R&D extension*

---

## 8. References

1. **Sherman, S. M., & Guillery, R. W. (1998).** On the actions that one nerve cell can have on another: Distinguishing "drivers" from "modulators." *Proceedings of the National Academy of Sciences (PNAS)*, 95(12), 7121–7126. https://doi.org/10.1073/pnas.95.12.7121
2. **Larkum, M. E., Zhu, J. J., & Sakmann, B. (1999).** A new cellular mechanism for coupling inputs arriving at different cortical layers. *Nature*, 398(6725), 338–341. https://doi.org/10.1038/18686
3. **Larkum, M. E. (2013).** A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. *Trends in Neurosciences*, 36(3), 141–151. https://doi.org/10.1016/j.tins.2012.11.006
4. **Vogel, H. (1979).** A better way to construct the sunflower head. *Mathematical Biosciences*, 44(3–4), 179–189. https://doi.org/10.1016/0025-5564(79)90080-4
5. **Hendry, S. H. C., & Reid, R. C. (2000).** The koniocellular pathway in primate vision. *Annual Review of Neuroscience*, 23, 127–153. https://doi.org/10.1146/annurev.neuro.23.1.127
6. **Jones, E. G. (2001).** The thalamic matrix and thalamocortical synchrony. *Trends in Neurosciences*, 24(10), 595–601. https://doi.org/10.1016/S0166-2236(00)01922-6
7. **Josselyn, S. A., & Tonegawa, S. (2020).** Memory engrams: Recalling the past and imagining the future. *Science*, 367(6473), eaaw4325. https://doi.org/10.1126/science.aaw4325
8. **Tononi, G., & Cirelli, C. (2014).** Sleep and the price of plasticity: From synaptic and cellular homeostasis to memory consolidation and integration. *Neuron*, 81(1), 12–34. https://doi.org/10.1016/j.neuron.2013.12.025
9. **Rao, R. P. N., & Ballard, D. H. (1999).** Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87. https://doi.org/10.1038/4580
10. **Keller, G. B., & Mrsic-Flogel, T. D. (2018).** Predictive processing: A canonical cortical computation. *Neuron*, 100(2), 424–435. https://doi.org/10.1016/j.neuron.2018.10.003
11. **Williams, D. R., MacLeod, D. I. A., & Hayhoe, M. M. (1981).** Foveal tritanopia. *Vision Research*, 21(9), 1341–1356. https://doi.org/10.1016/0042-6989(81)90242-X
12. **Sincich, L. C., Park, K. F., Wohlgemuth, M. J., & Horton, J. C. (2004).** Bypassing V1: a direct geniculate input to area MT. *Nature Neuroscience*, 7(10), 1123–1128. https://doi.org/10.1038/nn1318
13. **Crick, F. (1984).** Function of the thalamic reticular complex: the searchlight hypothesis. *Proceedings of the National Academy of Sciences (PNAS)*, 81(14), 4586–4590. https://doi.org/10.1073/pnas.81.14.4586
14. **Shannon, C. E. (1948).** A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
15. **Beggs, J. M., & Plenz, D. (2003).** Neuronal avalanches in neocortical circuits. *The Journal of Neuroscience*, 23(35), 11167–11177. https://doi.org/10.1523/JNEUROSCI.23-35-11167.2003
16. **Wiesenfeld, K., & Moss, F. (1995).** Stochastic resonance and the benefits of noise: from ice ages to crayfish and SQUIDs. *Nature*, 373(6509), 33–36. https://doi.org/10.1038/373033a0
17. **Stacho, M., Herold, C., Rook, N., Wagner, H., Axer, M., Amunts, K., & Güntürkün, O. (2020).** A cortex-like canonical circuit in the avian forebrain. *Science*, 369(6511), eabc5534. https://doi.org/10.1126/science.abc5534
