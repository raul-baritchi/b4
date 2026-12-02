# Contributing to B4

Contributions, bug reports, hardware ports, and experiments from the community are warmly welcome!

## Guidelines
1. **Preserve Core Invariants**:
   - Uniform pure-integer B4 dyadic neuron (`src/neuron.hpp`) - zero floating-point math in neural/DSP hot paths.
   - Zero external dependencies, zero FFT, zero backpropagation, zero hardcoded phoneme/letter dictionaries.
   - `0` compiler warnings under `-std=c++20 -O3 -mavx2 -Wall -Wextra -Wpedantic`.
   - Bit-exact determinism: `AVX2 == Scalar` (`diff = 0`) and `1T == Multi-Thread` (`diff = 0`).
   - Run `verify_all_steps.bat` before submitting a Pull Request.
2. **Language**: All code, comments, tests, and documentation in this repository must be in plain ASCII English.
3. **Licensing of Contributions**:
   - By submitting a Pull Request, you agree that your contribution is licensed under the repository's **GNU AGPLv3** license AND grant the project author (**Raoul Baritzki** / `b04.ro`) a non-exclusive right to include your contribution under the project's **Dual Commercial License** option, so the codebase can remain dual-licensed cleanly.
   - Include a standard Developer Certificate of Origin sign-off (`Signed-off-by: Your Name <email>`) in commit messages.
