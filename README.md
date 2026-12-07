# B4 v1.0 - Autonomous Multimodal Spiking Brain (Pure Integer + AVX2)

![B4 Sculpted Binocular-Binaural Head](docs/assets/b4_stereo_head.jpg)

**B4 v1.0** is a real-time (`1000 Hz`), zero-dependency C++20 autonomous multimodal spiking brain built from **215,271 uniform dyadic integer neurons** (`AVX2 == Scalar` bit-exact) and **330,809 sparse O(N) Cassini synapses** - with **zero floating-point math in neural/DSP hot paths**, **zero FFT**, **zero backpropagation**, and **zero hardcoded vowel/letter dictionaries**.

- **Physical Embodiment**: Two circular USB webcams (Logitech Brio 300 with integrated front microphones) housed inside a hand-sculpted cranial/owl facial disc. The prominent central septum acts as a physical head-shadow acoustic baffle (driving high-frequency `ILD` in `LSO/MNTB`), while the porous recessed orbits act as optical hoods and acoustic dampers.
- **Full Architectural Synthesis**: See [docs/B4_v1_SYNTHESIS.md](docs/B4_v1_SYNTHESIS.md) for the compact mathematical, computational, and biological specification.
- **Formal Mathematical Papers**:
  - **Chapter 1** — [Structured Dyadic Neurons, Fibonacci-Prime Architectures, and Koniocellular Channel Control](docs/B4_MATH_CH1_STRUCTURED_NEURONS_KONIO.md) *(with 17 peer-reviewed references & exact proofs)*
  - **Chapter 2** — [Koniocellular Optimization and the Closed-Loop Corticothalamic Engine](docs/B4_MATH_CH2_KONIO_OPTIMIZATION_CORTICOTHALAMIC.md) *(with 12 peer-reviewed references & stability proofs)*

---

## Key Verified Metrics

| Metric | Verified Result |
|---|---|
| Uniform B4 Neurons (`AVX2`) | `215,271` (`8 B` state + `1 B` spike) |
| Plastic `CassiniBridge` Synapses | `330,809` (`O(N)` coprime topology) |
| Bit-Exact Determinism | `AVX2 == Scalar` (`diff = 0`) & `1T == 8T` (`diff = 0`) |
| Real-Time Speed | `~646 us / tick` (`1.5x` real-time @ `1000 Hz`) |
| Evaluation Suite | `55 / 55 PASSED`, `0` compiler warnings |
| External Dependencies | `0` (pure C++20 + Win32 / WASAPI / MediaFoundation / GDI) |

---

## Staged Learning & Build Roadmap

To keep the architecture transparent and verifiable from first principles, this repository is built incrementally in **9 self-contained steps** (run `verify_all_steps.bat` from the root to compile and verify every step end-to-end with `0` warnings):

| Step | Focus | Status |
|---|---|---|
| [`step-01-neuron`](steps/step-01-neuron/) | Uniform dyadic integer B4 neuron + Bayesian distal mixer + bit-exact `AVX2 == Scalar` | **Ready (4/4)** |
| [`step-02-geometry`](steps/step-02-geometry/) | Fibonacci/Vogel disks, pyramids, `ClosedLoopTRN`, `CassiniBridge` `O(N)`, Zeckendorf/Lucas | **Ready (4/4)** |
| [`step-03-senses`](steps/step-03-senses/) | Binocular retina (`H1`, Magno/Parvo/Konio), `VisualHelix34`, Helical Cochlea + SOC binaural + `A1` | **Ready (4/4)** |
| [`step-04-vocal`](steps/step-04-vocal/) | `InverseCochlearVocal`, `PAG34`, `ArticulatoryGanglion`, self-hearing echo & whistle | **Ready (4/4)** |
| [`step-05-cortex`](steps/step-05-cortex/) | `V1->V2/MT/V4/IT/LIP`, Dual-Hemisphere + Callosum `6 ms`, `ScalableNeocortex6L` (`164k`, 8T), Language | **Ready (4/4)** |
| [`step-06-control-nautilus`](steps/step-06-control-nautilus/) | `SC(89)`, `BasalGangliaV1`, `System2`, `DualNautilus` (`E+/E-`), `BG -> TRN_Pulv -> Pulvinar13` | **Ready (4/4)** |
| [`step-07-memory-sleep`](steps/step-07-memory-sleep/) | Hippocampus (`DG/CA3/CA1 + SWR`), `theta[i]` Engrams, `SCN <-> VLPO`, Process-S Nap, `SHY`, `B4SNAP01` | **Ready (4/4)** |
| [`step-08-live-and-e2e`](steps/step-08-live-and-e2e/) | Live stereo agent (`b4_v1_live`), resonance probe (`b4_v1_probe`), full `55/55` evaluation suite | **Ready (55/55)** |
| [`step-09-robotics`](steps/step-09-robotics/) | Embodied open-bus robotics: contradictory-command `ACC -> STN -> BG` safety, `BabbleCal` VOR, collision brake | **Ready (4/4)** |

---

## Symbiotic `B4 <-> Ollama` Zero-Backprop MicroRouter (`tools/b4_microrouter.py`)

B4 can act as a **`1000 Hz` embodied System-I sensory probe & zero-backprop MoE router** coupled asynchronously to small local or LAN **Ollama** experts (e.g., `qwen2.5:0.5b` + `qwen2.5:1.5b`), with **zero backpropagation on the router** and zero external Python dependencies:

- **3-Factor Hebbian Integer Routing (`W[state][expert]` in Q8):** Routes between `E0 (B4_AUTONOMOUS)`, `E1 (FAST_REFLEX)`, and `E2 (DELIBERATIVE)` using B4's own intrinsic `delta_VTA` (System II conflict resolution, learning-progress bursts, Shannon entropy criticality `[35%..65%]`, and overload relief). As B4 internalizes patterns into its own synapses/engrams, `E0` naturally outcompetes external LLM calls.
- **Bilateral Embodied Grounding:** B4 physically learns from Ollama's top-down actions (synaptic LTP & intrinsic `theta[i]` engrams), while Ollama adapts to B4's real environment via a rolling 5-episode memory of recent physical `State -> Action -> dVTA` outcomes injected in-context.

```bash
# Quick test with any local or LAN Ollama server (zero webcam required via --sim):
python tools/b4_microrouter.py --host 127.0.0.1:11434 --probe --pull
python tools/b4_microrouter.py --host 127.0.0.1:11434 --sim --steps 8
```

---

## License & Commercial Use

Copyright (c) 2026 **Raoul Baritzki** (`raoul.baritzki@gmail.com` / `b04.ro`). All rights reserved.

- **Open-Source Community License (`GNU AGPLv3`)**: B4 v1.0 is freely available for research, education, personal use, and open-source development under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)). Any derivative work or network service using B4 under AGPLv3 must release its complete source code under AGPLv3.
- **Commercial License**: If you wish to integrate B4 into closed-source commercial software, embedded hardware, or proprietary robotic systems without AGPLv3 copyleft obligations, a separate commercial license is available directly from the author.
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) for invariants, verification (`verify_all_steps.bat`), and dual-license contribution terms.
