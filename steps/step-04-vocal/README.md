# Step 04 - Native Inverse-Cochlear Vocal Tract, PAG34 & Articulatory Ganglion

This step demonstrates B4's native vocal motor system - synthesizing speech and pure tones directly from helical neural spikes with zero hardcoded vowel tables or FFT:

- `b4_v1/motor/inverse_cochlear_wasapi.hpp`:
  - `InverseCochlearVocal`: 233-band inverse-cochlear resonator + glottal F0 source + physical articulatory tract (`PA / BA / GA / MA / SA`).
  - `PAG34`: 34-neuron mammalian periaqueductal gray curiosity/babbling initiator with conversational turn-taking suppression.
  - `ArticulatoryGanglion`: 34 Konio phase cores + 55 Parvo place satellites for consonant occlusion, VOT, and nasality.

## Build & Verify
```bat
build.bat
```
Expected: `0` warnings and `4 / 4 PASSED`.
